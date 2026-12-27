#!/usr/bin/env python3
"""OCR plat dari hasil plate_infer.py: baca beberapa crop per plat, voting, validasi format, gabung duplikat.

Instalasi:
  pip install fast-plate-ocr rapidocr-onnxruntime opencv-python numpy

Pemakaian:
  # proses satu folder hasil plate_infer.py (butuh plates.csv dan crops/)
  python plate_ocr.py --run plate_out/dashcam_20261020_114247

  # uji cepat pada satu/lebih gambar crop
  python plate_ocr.py --image crop1.jpg crop2.jpg

  # pilih mesin: both (bawaan) = OCR khusus plat + OCR umum, plate = hanya OCR plat, rapid = hanya OCR umum
  python plate_ocr.py --run <folder> --engine plate

Keluaran (di dalam folder --run):
  plates_ocr.csv     satu baris per track: teks plat, validitas format, tingkat keyakinan, bacaan mentah
  plates_unique.csv  satu baris per plat unik (track duplikat digabung)
  unique/            crop terbaik per plat unik, dinamai sesuai teks plat
"""
import argparse
import csv
import os
import re
import shutil
import sys
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PLATE_RE = re.compile(r"^([A-Z]{1,2})(\d{1,4})([A-Z]{0,3})$")
D2L = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}   # angka -> huruf (blok huruf)
L2D = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "T": "7"}
RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}

KNOWN_PREFIX = set("A B D E F G H K L M N P R S T W Z".split()) | set(
    "AA AB AD AE AG BA BB BD BE BG BH BK BL BM BN BP DA DB DC DD DE DG DH DK DL DM DN DP DR DS DT "
    "EA EB ED KB KH KT KU PA PB".split())
UNKNOWN_PREFIX_PENALTY = 1.5


# ------------------------------------------------------------------ normalisasi format plat
def clean(text):
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def _best_parse(s):
    """Pecah s menjadi huruf(1-2) + angka(1-4) + huruf(0-3) dengan koreksi minimum. -> (teks, biaya) atau None."""
    n, best = len(s), None
    if not 4 <= n <= 9:
        return None
    for a in (1, 2):
        for c in range(0, 4):
            b = n - a - c
            if not 1 <= b <= 4:
                continue
            out, cost, ok = [], 0, True
            for part, is_letter in ((s[:a], True), (s[a:a + b], False), (s[a + b:], True)):
                for ch in part:
                    if is_letter:
                        if ch.isalpha():
                            out.append(ch)
                        elif ch in D2L:
                            out.append(D2L[ch]); cost += 1
                        else:
                            ok = False; break
                    else:
                        if ch.isdigit():
                            out.append(ch)
                        elif ch in L2D:
                            out.append(L2D[ch]); cost += 1
                        else:
                            ok = False; break
                if not ok:
                    break
            if not ok or not any(ch.isalpha() for ch in s[:a]) or not any(ch.isdigit() for ch in s[a:a + b]):
                continue
            prefix = "".join(out[:a])
            key = (cost + (0.0 if prefix in KNOWN_PREFIX else UNKNOWN_PREFIX_PENALTY), abs(b - 4), abs(c - 3))
            if best is None or key < best[0]:
                best = (key, "".join(out), cost)
    return None if best is None else (best[1], best[2], best[0][0])


def normalize(raw):
    """-> (teks, biaya_koreksi, valid). Jika tidak bisa diparse, kembalikan teks bersih apa adanya (valid=False)."""
    s = clean(raw)
    if not s:
        return "", 0, False
    full = _best_parse(s)
    best = None if full is None else ((full[2], -len(s)), full[0], full[1])
    for i in range(len(s)):
        for j in range(i + 4, min(len(s), i + 9) + 1):
            if (i, j) == (0, len(s)):
                continue
            dropped = len(s) - (j - i)
            q = _best_parse(s[i:j])
            if q and dropped <= 4 and q[1] <= 2:
                cand = ((q[2] + dropped, -(j - i)), q[0], q[1] + dropped)
                if best is None or cand[0] < best[0]:
                    best = cand
    if best:
        return best[1], best[2], True
    return s, 0, False


# ------------------------------------------------------------------ OCR
def _detect_ort_cuda(device=None):
    """Deteksi apakah ONNX Runtime mendukung CUDAExecutionProvider sesuai preferensi ALPR_DEVICE."""
    pref = (device if device is not None else os.environ.get("ALPR_DEVICE", "auto")).strip().lower()
    if pref in ("cpu", "mps"):
        return False
    try:
        import onnxruntime
        has_cuda = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        has_cuda = False
    if not has_cuda and (pref.startswith("cuda") or pref.isdigit()):
        print(f"[OCR] CUDA diminta ({pref}) tetapi CUDAExecutionProvider tidak tersedia; fallback ke CPU.")
    return has_cuda


class RapidEngine:
    family = "rapid"
    share = 1.0

    def __init__(self, use_cuda=None):
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            sys.exit("Paket OCR belum ada. Jalankan: pip install rapidocr-onnxruntime")
        want_cuda = _detect_ort_cuda() if use_cuda is None else bool(use_cuda)
        if want_cuda:
            try:
                self.ocr = RapidOCR(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
                self.device = "cuda"
                return
            except Exception as e:
                print(f"[RapidOCR] Gagal inisialisasi CUDA ({e}); fallback ke CPU.")
        self.ocr = RapidOCR()
        self.device = "cpu"

    def read(self, img):
        res, _ = self.ocr(img)
        return [(np.array(b, dtype=float), str(t), float(c)) for b, t, c in (res or [])]

    def variants(self, img, n):
        return variants(img, n)

    def read_text(self, img):
        raw, conf = line_text(self.read(img))
        return [("rapid", raw, conf)]


_LOAD_LOCK = threading.Lock()


class PlateEngine:
    family = "plate"
    MODELS = (("plate-s", "cct-s-v2-global-model"), ("plate-xs", "cct-xs-v2-global-model"))

    def __init__(self, models=None, device=None):
        try:
            from fast_plate_ocr import LicensePlateRecognizer
        except ImportError:
            sys.exit("Paket OCR plat belum ada. Jalankan: pip install fast-plate-ocr")
        try:
            import onnxruntime
            onnxruntime.set_default_logger_severity(3)
        except Exception:
            pass
        target_device = device if device in ("cuda", "cpu") else ("cuda" if _detect_ort_cuda(device) else "cpu")
        self.device = target_device
        self.models = []
        for tag, name in (models or self.MODELS):
            with _LOAD_LOCK:
                try:
                    rec, used_device = self._load(LicensePlateRecognizer, name, target_device)
                    self.device = used_device
                except Exception as e:
                    cache = Path.home() / ".cache" / "fast-plate-ocr" / name
                    sys.exit(f"Gagal memuat model plat '{name}': {e}\n"
                             f"Model diunduh dari github.com ke {cache}. Hapus folder itu lalu coba lagi, dan pastikan "
                             f"koneksi ke github.com tidak diblok (proxy/antivirus). Atau pakai --engine rapid.")
            self.models.append([tag, rec, False])
        self.share = 1.0 / len(self.models)

    @staticmethod
    def _load(cls, name, device="cpu"):
        candidates = ["cuda", "cpu"] if device == "cuda" else ["cpu"]
        last_err = None
        for dev in candidates:
            try:
                return cls(name, device=dev), dev
            except Exception as e:
                last_err = e
                if dev == "cuda":
                    print(f"[PlateOCR] Gagal memuat '{name}' di CUDA ({e}); mencoba fallback ke CPU.")
                    continue
                try:
                    return cls(name, device=dev, force_download=True), dev
                except Exception as e2:
                    last_err = e2
        raise last_err if last_err is not None else RuntimeError(f"Gagal memuat model '{name}'")

    def variants(self, img, n):
        h, w = img.shape[:2]
        y, x = int(h * 0.08), int(w * 0.08)
        out = [img, img[y:h - y, x:w - x], cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)]
        return out[:max(1, n)]

    def read_text(self, img):
        res = []
        for m in self.models:
            tag, rec, gray = m
            try:
                p = rec.run(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if gray else img, return_confidence=True)[0]
            except Exception:
                if gray:
                    continue
                m[2] = gray = True
                try:
                    p = rec.run(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), return_confidence=True)[0]
                except Exception:
                    continue
            raw = p.plate.rstrip("_")
            if not raw:
                continue
            probs = np.asarray(p.char_probs, dtype=float)[:len(raw)]
            res.append((tag, raw, float(probs.mean()) if probs.size else 0.0))
        return res


def line_text(items, keep_ratio=0.65):
    if not items:
        return "", 0.0
    hs = [b[:, 1].max() - b[:, 1].min() for b, _, _ in items]
    hmax = max(hs)
    keep = sorted([it for it, h in zip(items, hs) if h >= keep_ratio * hmax], key=lambda it: it[0][:, 0].min())
    text = "".join(t for _, t, _ in keep)
    total = sum(max(1, len(t)) for _, t, _ in keep)
    conf = sum(c * max(1, len(t)) for _, t, c in keep) / total
    return text, conf


def variants(img, n):
    out = []
    for scale in (1, 2, 3)[:max(1, n)]:
        im = img if scale == 1 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        m = 60 if scale == 3 else max(6, int(0.1 * max(im.shape[:2])))
        out.append(cv2.copyMakeBorder(im, m, m, m, m, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return out


def read_crops(engines, paths, nvar=3, min_conf=0.2):
    engines = list(engines) if isinstance(engines, (list, tuple)) else [engines]
    readings = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None or min(img.shape[:2]) < 8:
            continue
        for eng in engines:
            for vi, im in enumerate(eng.variants(img, nvar), 1):
                for tag, raw, conf in eng.read_text(im):
                    if not raw or conf < min_conf:
                        continue
                    text, cost, valid = normalize(raw)
                    if not text:
                        continue
                    w = conf * (0.85 ** cost) * (1.0 if valid else 0.3) * eng.share
                    readings.append(dict(raw=clean(raw), text=text, conf=conf, cost=cost, valid=valid, w=w,
                                         crop=str(p), variant=vi, engine=eng.family, model=tag))
    return readings


# ------------------------------------------------------------------ voting
def vote(readings):
    if not readings:
        return None
    pool = [r for r in readings if r["valid"]] or readings
    by_len = defaultdict(float)
    for r in pool:
        by_len[len(r["text"])] += r["w"]
    length = max(by_len, key=by_len.get)
    grp = [r for r in pool if len(r["text"]) == length]
    chars = []
    for i in range(length):
        sc = defaultdict(float)
        for r in grp:
            sc[r["text"][i]] += r["w"]
        chars.append(max(sc, key=sc.get))
    cons = "".join(chars)
    whole = defaultdict(float)
    for r in grp:
        whole[r["text"]] += r["w"]
    best_whole = max(whole, key=whole.get)
    valid = any(r["valid"] for r in pool)
    final = cons if (PLATE_RE.match(cons) or not valid) else best_whole

    total_w = sum(r["w"] for r in readings) or 1e-9
    match = [r for r in readings if r["text"] == final]
    agreement = sum(r["w"] for r in match) / total_w
    crops_match = len({r["crop"] for r in match})
    fams = {r.get("engine", "rapid") for r in readings}
    fams_ok = fams <= {r.get("engine", "rapid") for r in match}
    if valid and agreement >= 0.6 and len(match) >= 4 and crops_match >= 3 and fams_ok:
        rel = "HIGH"
    elif valid and agreement >= 0.35 and len(match) >= 2:
        rel = "MEDIUM"
    else:
        rel = "LOW"
    counts, who = defaultdict(int), defaultdict(set)
    for r in readings:
        counts[r["text"]] += 1
        who[r["text"]].add(r.get("engine", "rapid"))
    show_who = len(fams) > 1
    summary = " | ".join(f"{t} x{c}" + (f" [{'+'.join(sorted(who[t]))}]" if show_who else "")
                         for t, c in sorted(counts.items(), key=lambda kv: -kv[1])[:4])
    return dict(text=final, valid=bool(PLATE_RE.match(final)), reliability=rel, agreement=agreement,
                n_readings=len(readings), n_match=len(match), evidence=sum(r["w"] for r in match),
                summary=summary)


# ------------------------------------------------------------------ plat dinas Polri: angka + kode Polda (romawi)
def _roman(n):
    out = ""
    for v, r in ((40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out, n = out + r, n - v
    return out


DINAS_CODES = {_roman(n) for n in range(1, 41)}
_DINAS_RAW = re.compile(r"^(\d{3,5})([A-Z][A-Z0-9]{0,5})$")
# Huruf yang sering muncul saat OCR umum membaca angka romawi, mis. VII -> VM / VH / V11
_TO_ROMAN = {"1": "I", "L": "I", "J": "I", "M": "II", "H": "II", "N": "II", "U": "II", "W": "VI", "Y": "V"}


def parse_dinas(raw, codes=None):
    """'14322VM' -> ('14322-VII', biaya_koreksi). None bila bukan pola plat dinas Polri."""
    m = _DINAS_RAW.match(clean(raw))
    if not m or m[1][0] == "0":
        return None
    kode, cost = m[2], 0
    if kode not in DINAS_CODES:
        out = ""
        for ch in kode:
            if ch in "IVX":
                out += ch
            elif ch in _TO_ROMAN:
                out += _TO_ROMAN[ch]
                cost += 1
            else:
                return None
        kode = out
    if kode not in DINAS_CODES or (codes and kode not in codes):
        return None
    return f"{m[1]}-{kode}", cost


def vote_all(readings, dinas=True, codes=None):
    """vote() untuk plat umum, ditambah plat dinas Polri. Dinas dipilih bila buktinya lebih kuat dan >= 2 bacaan cocok."""
    umum = vote(readings)
    if not dinas or not readings:
        return umum
    skor, jumlah, sumber, total = defaultdict(float), defaultdict(int), defaultdict(set), 0.0
    bukti_umum = 0.0
    for r in readings:
        hasil = parse_dinas(r["raw"], codes)
        if hasil is None:
            total += r["w"]
            if r["valid"]:
                bukti_umum += r["w"]
            continue
        share = r["w"] / max(r["conf"] * (0.85 ** r["cost"]) * (1.0 if r["valid"] else 0.3), 1e-9)
        w = r["conf"] * (0.85 ** hasil[1]) * share
        total += w
        skor[hasil[0]] += w
        jumlah[hasil[0]] += 1
        sumber[hasil[0]].add(r["crop"])
    if not skor:
        return umum
    text = max(skor, key=skor.get)
    if jumlah[text] < 2 or sum(skor.values()) <= bukti_umum:
        return umum
    agreement = skor[text] / max(total, 1e-9)
    if agreement >= 0.6 and jumlah[text] >= 4 and len(sumber[text]) >= 3:
        rel = "HIGH"
    elif agreement >= 0.35:
        rel = "MEDIUM"
    else:
        rel = "LOW"
    return dict(text=text, valid=True, reliability=rel, agreement=agreement, n_readings=len(readings),
                n_match=jumlah[text], evidence=skor[text], summary=umum["summary"] if umum else "", dinas=True)


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def to_seconds(s):
    s = str(s)
    try:
        if "T" in s:
            return datetime.fromisoformat(s).timestamp()
        h, m, sec = s.split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    except (ValueError, TypeError):
        return 0.0


def merge_tracks(rows, merge_edit, merge_window):
    groups = {}
    for r in rows:
        g = groups.setdefault(r["plate_text"], dict(text=r["plate_text"], rows=[], evidence=0.0, absorbed=[]))
        g["rows"].append(r)
        g["evidence"] += r["_evidence"]
    ordered = sorted(groups.values(), key=lambda g: (RANK[max(g["rows"], key=lambda r: r["_evidence"])["reliability"]],
                                                     -g["evidence"]))

    def rel(g):
        return max(g["rows"], key=lambda r: r["_evidence"])["reliability"]

    def span(g):
        return min(to_seconds(r["first_time"]) for r in g["rows"]), max(to_seconds(r["last_time"]) for r in g["rows"])

    merged = []
    for g in ordered:
        target = None
        if merge_edit > 0:
            for m in merged:
                if abs(len(m["text"]) - len(g["text"])) > merge_edit or lev(m["text"], g["text"]) > merge_edit:
                    continue
                if rel(m) == "HIGH" and rel(g) == "HIGH":
                    continue
                (a0, a1), (b0, b1) = span(m), span(g)
                if max(0.0, max(a0, b0) - min(a1, b1)) <= merge_window:
                    target = m
                    break
        if target is None:
            merged.append(g)
        else:
            target["rows"].extend(g["rows"])
            target["evidence"] += g["evidence"]
            target["absorbed"].append(g["text"])
    return merged


def resolve(path, run_dir):
    p = Path(path)
    if p.exists():
        return p
    alt = run_dir / "crops" / p.name
    return alt if alt.exists() else p


def ocr_track(r, run_dir, engines, args):
    run_dir = Path(run_dir)
    paths = [resolve(p, run_dir) for p in (r.get("crop_paths") or r.get("crop_path") or "").split("|") if p]
    res = vote(read_crops(engines, paths, args.variants, args.min_conf))
    row = dict(track_id=r["track_id"], first_time=r["first_time"], last_time=r["last_time"],
               plate_w_px=r.get("plate_w_px", ""), ocr_ready=r.get("ocr_ready", ""),
               crops_used=len(paths), best_crop=str(paths[0]) if paths else "")
    if res is None:
        row.update(plate_text="", valid_format=0, reliability="LOW", agreement=0, n_readings=0,
                   readings="(tidak terbaca)", _evidence=0.0)
    else:
        row.update(plate_text=res["text"], valid_format=int(res["valid"]), reliability=res["reliability"],
                   agreement=round(res["agreement"], 2), n_readings=res["n_readings"],
                   readings=res["summary"], _evidence=res["evidence"])
    return row


def build_unique(out_rows, args):
    readable = [r for r in out_rows if r["plate_text"] and (r["valid_format"] or not args.drop_invalid)]
    urows = []
    for g in merge_tracks(readable, args.merge_edit, args.merge_window):
        top = max(g["rows"], key=lambda r: r["_evidence"])
        urows.append(dict(plate_text=g["text"], reliability=top["reliability"], valid_format=top["valid_format"],
                          sightings=len(g["rows"]), track_ids="+".join(str(r["track_id"]) for r in g["rows"]),
                          first_seen=min(g["rows"], key=lambda r: to_seconds(r["first_time"]))["first_time"],
                          last_seen=max(g["rows"], key=lambda r: to_seconds(r["last_time"]))["last_time"],
                          merged_variants="+".join(g["absorbed"]), best_crop=top["best_crop"]))
    urows.sort(key=lambda r: (RANK[r["reliability"]], -int(r["sightings"])))
    return urows, len(readable)


def write_outputs(out_rows, run_dir, args):
    run_dir = Path(run_dir)
    cols = ["track_id", "first_time", "last_time", "plate_w_px", "ocr_ready", "crops_used", "plate_text",
            "valid_format", "reliability", "agreement", "n_readings", "readings", "best_crop"]
    with open(run_dir / "plates_ocr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)

    urows, n_readable = build_unique(out_rows, args)
    udir = run_dir / "unique"
    if udir.exists():
        shutil.rmtree(udir)
    udir.mkdir()
    ucols = ["plate_text", "reliability", "valid_format", "sightings", "track_ids", "first_seen", "last_seen",
             "merged_variants", "best_crop"]
    used_names = set()
    for u in urows:
        name = f"{u['plate_text']}_{u['reliability']}"
        while name in used_names:
            name += "_x"
        used_names.add(name)
        src, crop = u["best_crop"], ""
        if src and Path(src).exists():
            crop = str(udir / f"{name}.jpg")
            shutil.copy2(src, crop)
        u["best_crop"] = crop
    with open(run_dir / "plates_unique.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ucols)
        w.writeheader()
        w.writerows(urows)
    return urows, n_readable


def process_run(run_dir, engine, args):
    run_dir = Path(run_dir)
    src = run_dir / "plates.csv"
    if not src.exists():
        sys.exit(f"Tidak ada {src}")
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    out_rows = []
    for k, r in enumerate(rows, 1):
        if args.only_ready and r.get("ocr_ready") == "0":
            continue
        row = ocr_track(r, run_dir, engine, args)
        out_rows.append(row)
        print(f"[{k}/{len(rows)}] track {row['track_id']:>4} -> {row['plate_text'] or '-':<10} {row['reliability']:<6} "
              f"setuju {row['agreement']:.2f} | {row['readings']}", flush=True)

    urows, n_readable = write_outputs(out_rows, run_dir, args)
    cnt = defaultdict(int)
    for r in urows:
        cnt[r["reliability"]] += 1
    print(f"\n{len(rows)} track -> {len(urows)} plat unik "
          f"(HIGH {cnt['HIGH']}, MEDIUM {cnt['MEDIUM']}, LOW {cnt['LOW']}); "
          f"{n_readable - len(urows)} track duplikat digabung")
    print(f"Tulis: {run_dir / 'plates_ocr.csv'}\n       {run_dir / 'plates_unique.csv'}\n       {run_dir / 'unique'}/")
    return urows


def process_images(paths, engine, args):
    readings = read_crops(engine, paths, args.variants, args.min_conf)
    for r in readings:
        print(f"  {Path(r['crop']).name} {r.get('model', 'rapid')} v{r['variant']}: mentah={r['raw']!r} -> {r['text']} "
              f"(conf {r['conf']:.2f}, koreksi {r['cost']}, {'valid' if r['valid'] else 'TIDAK valid'})")
    res = vote(readings)
    if res is None:
        print("Tidak ada teks terbaca.")
        return None
    print(f"\nHasil: {res['text']} | valid={res['valid']} | {res['reliability']} | setuju {res['agreement']:.2f} "
          f"({res['n_match']}/{res['n_readings']} bacaan)")
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="OCR plat dari hasil plate_infer.py",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="folder hasil plate_infer.py (berisi plates.csv dan crops/)")
    g.add_argument("--image", nargs="+", help="uji cepat pada gambar crop")
    p.add_argument("--engine", choices=["both", "plate", "rapid"], default="both",
                   help="both = OCR khusus plat + OCR umum; plate = hanya OCR plat; rapid = hanya OCR umum")
    p.add_argument("--variants", type=int, default=3, choices=[1, 2, 3], help="jumlah varian baca per crop per mesin")
    p.add_argument("--min-conf", type=float, default=0.2, help="abaikan bacaan dengan confidence OCR di bawah ini")
    p.add_argument("--only-ready", action="store_true", help="lewati track dengan ocr_ready=0")
    p.add_argument("--drop-invalid", action="store_true", help="jangan masukkan bacaan berformat tidak valid ke plates_unique.csv")
    p.add_argument("--merge-edit", type=int, default=1, help="gabungkan plat yang beda <= N karakter bila waktunya berdekatan")
    p.add_argument("--merge-window", type=float, default=8.0, help="jarak waktu maksimum (detik) untuk penggabungan beda-karakter")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    eng = ([PlateEngine()] if a.engine in ("both", "plate") else []) + ([RapidEngine()] if a.engine in ("both", "rapid") else [])
    if a.run:
        process_run(a.run, eng, a)
    else:
        process_images(a.image, eng, a)

