#!/usr/bin/env python3
"""Deteksi + tracking plat dari video file atau stream RTSP.

Untuk setiap plat yang terlacak (satu track = satu plat yang bergerak melewati kamera),
skrip menyimpan SATU crop terbaik (paling besar, paling yakin, paling tajam) dan satu baris CSV.
Crop dan CSV inilah masukan untuk tahap OCR.

Instalasi:
  pip install ultralytics lapx opencv-python

Contoh:
  # video file, simpan video berlabel
  python plate_infer.py --weights best.pt --source rekaman.mp4 --save-video

  # rekaman dari kamera yang ikut bergerak (dashcam): kompensasi gerakan kamera
  python plate_infer.py --weights best.pt --source dashcam.mp4 --save-video --moving-camera

  # CCTV RTSP (tampilkan jendela, tekan q untuk berhenti)
  python plate_infer.py --weights best.pt --source "rtsp://user:pass@192.168.1.10:554/stream1" --show

  # webcam
  python plate_infer.py --weights best.pt --source 0 --show

Hasil ada di <out>/<nama_run>/ : crops/*.jpg, plates.csv, annotated.mp4 (jika --save-video)

Mengurangi plat ganda (satu plat tersimpan dua kali):
  * track yang terpecah (ID berganti karena plat sempat tertutup/bergetar) digabung kembali bila muncul
    dalam --lost-sec detik dan posisi/ukurannya berdekatan (atur --merge-dist, 0 = nonaktif)
  * kotak yang hampir seluruhnya berada di dalam kotak lain pada frame yang sama dianggap satu plat
  * --moving-camera memakai BoT-SORT dengan kompensasi gerakan kamera (disarankan untuk dashcam)
"""
import argparse
import csv
import math
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

STREAM_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://")


# ------------------------------------------------------------------ util
def is_stream(src):
    s = str(src).lower()
    return s.startswith(STREAM_PREFIXES) or s.isdigit()


def mask_url(src):
    """Sembunyikan user:password pada URL stream agar tidak tercetak di log/layar."""
    return re.sub(r"(://)[^/@\s]*@", r"\1***@", str(src))


def fmt_time(t, live):
    if live:
        return datetime.fromtimestamp(t).isoformat(timespec="milliseconds")
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def sharpness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def inter_over_min(a, b):
    """Luas irisan dibagi luas kotak yang lebih kecil (1.0 = kotak kecil sepenuhnya di dalam kotak besar)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    amin = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (ix * iy) / amin if amin > 0 else 0.0


# ------------------------------------------------------------------ sumber frame
class FileReader:
    """Membaca video file berurutan. Frame yang dilewati (vid-stride) hanya di-grab, tidak di-decode penuh."""

    live = False

    def __init__(self, path, stride=1):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"Tidak bisa membuka video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.stride = max(1, stride)
        self.ended_early = False     # True bila video habis jauh sebelum jumlah frame di header
        self.read_frames = 0

    def frames(self):
        idx = -1
        while True:
            if not self.cap.grab():
                self.read_frames = idx + 1
                if self.total and self.read_frames < 0.98 * self.total:
                    self.ended_early = True
                return
            idx += 1
            if idx % self.stride:
                continue
            ok, frame = self.cap.retrieve()
            if not ok:
                return
            yield idx, idx / self.fps, frame

    def close(self):
        self.cap.release()


class StreamReader:
    """Membaca RTSP/webcam di thread terpisah dan hanya menyimpan frame TERBARU.

    - Kalau inference lebih lambat dari kamera, frame lama dibuang (tidak ada lag yang menumpuk).
    - Kalau koneksi putus atau kamera macet, otomatis mencoba menyambung lagi (backoff 1s -> 30s).
    """

    live = True

    def __init__(self, src, log=print):
        self.src = int(src) if str(src).isdigit() else str(src)
        self.log = log
        self.cond = threading.Condition()
        self.stop_evt = threading.Event()
        self.frame, self.ts, self.seq = None, 0.0, 0
        self.fps = 0.0
        self.total = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _open(self):
        if isinstance(self.src, str):
            try:
                cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])
            except (TypeError, cv2.error):
                cap = cv2.VideoCapture(self.src)
        else:
            cap = cv2.VideoCapture(self.src)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        return cap

    def _run(self):
        delay = 1.0
        while not self.stop_evt.is_set():
            cap = self._open()
            if not cap.isOpened():
                cap.release()
                self.log(f"[stream] gagal membuka, coba lagi dalam {delay:.0f}s")
                self.stop_evt.wait(delay)
                delay = min(delay * 2, 30.0)
                continue
            self.log("[stream] tersambung")
            delay = 1.0
            fails = 0
            while not self.stop_evt.is_set():
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails >= 5:
                        break
                    time.sleep(0.1)
                    continue
                fails = 0
                with self.cond:
                    self.frame, self.ts = frame, time.time()
                    self.seq += 1
                    self.cond.notify_all()
            cap.release()
            if not self.stop_evt.is_set():
                self.log("[stream] terputus, menyambung ulang...")
                self.stop_evt.wait(1.0)

    def frames(self):
        last, idx = 0, 0          # seq=0 berarti "belum ada frame"; tunggu sampai seq > 0
        while not self.stop_evt.is_set():
            with self.cond:
                self.cond.wait_for(lambda: self.seq != last or self.stop_evt.is_set(), timeout=1.0)
                if self.stop_evt.is_set():
                    return
                if self.seq == last:
                    continue
                last, frame, ts = self.seq, self.frame, self.ts
            yield idx, ts, frame
            idx += 1

    def close(self):
        self.stop_evt.set()
        with self.cond:
            self.cond.notify_all()
        self.thread.join(timeout=3)


# ------------------------------------------------------------------ pelacak plat berbasis waktu
class PlateTracker:
    """Memberi ID pada tiap plat. Dirancang untuk FPS rendah (CPU).

    ByteTrack mencocokkan plat lewat tumpang tindih kotak antar frame. Di FPS rendah plat sudah berpindah
    jauh, jadi ID-nya tidak terbentuk. Pelacak ini memakai jarak, kecepatan, dan waktu sebenarnya.
    Plat yang tiba-tiba muncul berlawanan dengan arah laju dianggap kendaraan BARU, bukan lanjutan yang lama.
    """

    def __init__(self, lost_sec=2.0, back_tol=0.8):
        self.lost_sec, self.back_tol = lost_sec, back_tol
        self.tracks, self.next_id = {}, 1

    def _cost(self, tr, c, w, t):
        dt = max(t - tr["t"], 1e-3)
        ratio = w / tr["w"]
        if not 0.4 <= ratio <= 2.5:
            return None
        mw, step = (w + tr["w"]) / 2, min(dt, 1.0)
        travel = tr["c"] - tr["c0"]
        dist = float(np.linalg.norm(travel))
        if dist > mw and float(np.dot(c - tr["c"], travel / dist)) < -self.back_tol * mw:
            return None                                   # mundur jauh = kendaraan berikutnya
        d = float(np.linalg.norm(c - (tr["c"] + tr["v"] * step))) / mw
        gate = 1.2 + 4.0 * step if tr["hits"] > 1 else 1.5 + 6.0 * step
        return d if d <= gate else None

    def update(self, t, boxes, confs=None):
        self.tracks = {k: tr for k, tr in self.tracks.items() if t - tr["t"] <= self.lost_sec}
        dets = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], dtype=float), max(float(b[2] - b[0]), 1.0))
                for b in boxes]
        pairs = []
        for i, (c, w) in enumerate(dets):
            for k, tr in self.tracks.items():
                cost = self._cost(tr, c, w, t)
                if cost is not None:
                    pairs.append((cost, i, k))
        ids, used = [None] * len(dets), set()
        for _, i, k in sorted(pairs):
            if ids[i] is None and k not in used:
                ids[i] = k
                used.add(k)
        for i, (c, w) in enumerate(dets):
            tr = self.tracks.get(ids[i])
            if tr is None:
                ids[i], self.next_id = self.next_id, self.next_id + 1
                self.tracks[ids[i]] = dict(c=c, c0=c, w=w, t=t, v=np.zeros(2), hits=1)
                continue
            v = (c - tr["c"]) / max(t - tr["t"], 1e-3)
            tr["v"] = v if tr["hits"] == 1 else 0.6 * v + 0.4 * tr["v"]
            tr.update(c=c, w=w, t=t, hits=tr["hits"] + 1)
        return ids


# ------------------------------------------------------------------ pengumpul crop terbaik per plat
class Track:
    __slots__ = ("key", "ids", "first_frame", "last_frame", "first_t", "last_t", "hits", "crops", "last_box")

    def __init__(self, tid, frame_idx, t, box):
        self.key, self.ids = tid, [tid]
        self.first_frame = self.last_frame = frame_idx
        self.first_t = self.last_t = t
        self.hits = 0
        self.crops = []           # daftar [skor, waktu, crop, conf], maksimal topk
        self.last_box = tuple(float(v) for v in box)


class PlateCollector:
    CSV_HEADER = ["track_id", "first_time", "last_time", "first_frame", "last_frame", "detections",
                  "best_conf", "plate_w_px", "plate_h_px", "ocr_ready", "crop_path", "merged_ids", "crop_paths"]

    def __init__(self, out_dir, live, lost_sec=2.0, min_hits=3, min_plate_w=60, pad=0.1,
                 merge_dist=1.0, contain_thr=0.75, topk=5, crop_gap=0.3, on_flush=None, on_drop=None):
        self.out_dir = Path(out_dir)
        self.crops_dir = self.out_dir / "crops"
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.live, self.lost_sec, self.min_hits = live, lost_sec, min_hits
        self.min_plate_w, self.pad = min_plate_w, pad
        self.merge_dist, self.contain_thr = merge_dist, contain_thr
        self.topk, self.crop_gap = max(1, topk), crop_gap
        self.on_flush = on_flush   # Hook callback ketika satu plat selesai di-flush
        self.on_drop = on_drop     # Hook callback ketika satu plat dibuang: on_drop(track_id, alasan)
        self.tracks = {}          # key -> Track (key = ID tracker pertama yang membuat track itu)
        self.alias = {}           # ID tracker lain -> key track yang sama
        self.saved = self.ready = self.merged_count = 0
        self._f = open(self.out_dir / "plates.csv", "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(self.CSV_HEADER)
        self._f.flush()

    # ---- bantu
    def _resolve(self, tid):
        return self.alias.get(tid, tid)

    def _suppress_nested(self, boxes, confs):
        """Kotak yang >= contain_thr luasnya berada di dalam kotak ber-confidence lebih tinggi dianggap duplikat."""
        order = sorted(range(len(boxes)), key=lambda i: -float(confs[i]))
        kept, dup_of = [], {}
        for i in order:
            for j in kept:
                if inter_over_min(boxes[i], boxes[j]) >= self.contain_thr:
                    dup_of[i] = j
                    break
            else:
                kept.append(i)
        return kept, dup_of

    def _find_candidate(self, box, t, seen):
        """Track yang baru saja hilang, posisi dan ukurannya mirip dengan kotak baru -> kemungkinan plat yang sama."""
        if self.merge_dist <= 0:
            return None
        w, h = box[2] - box[0], box[3] - box[1]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_d = None, None
        for tr in self.tracks.values():
            if tr.key in seen or t - tr.last_t > self.lost_sec:
                continue
            ob = tr.last_box
            ow, oh = ob[2] - ob[0], ob[3] - ob[1]
            if ow <= 0 or oh <= 0 or w <= 0 or h <= 0:
                continue
            d = math.hypot(cx - (ob[0] + ob[2]) / 2, cy - (ob[1] + ob[3]) / 2)
            ratio = math.sqrt((w * h) / (ow * oh))
            if d <= self.merge_dist * max(w, ow) and 0.5 <= ratio <= 2.0 and (best_d is None or d < best_d):
                best, best_d = tr, d
        return best

    def _absorb(self, into_key, from_key):
        a, b = self.tracks[into_key], self.tracks.pop(from_key)
        a.hits += b.hits
        if b.first_t < a.first_t:
            a.first_t, a.first_frame = b.first_t, b.first_frame
        a.crops.extend(b.crops)
        a.crops.sort(key=lambda c: -c[0])
        del a.crops[self.topk:]
        a.ids.extend(x for x in b.ids if x not in a.ids)
        for k, v in list(self.alias.items()):
            if v == from_key:
                self.alias[k] = into_key
        self.alias[from_key] = into_key
        self.merged_count += 1

    # ---- utama
    def update(self, frame_idx, t, frame, boxes, confs, ids):
        H, W = frame.shape[:2]
        kept, dup_of = self._suppress_nested(boxes, confs) if len(boxes) else ([], {})

        # 1) deteksi yang ID-nya sudah punya track hidup
        resolved, seen, new_dets = {}, set(), []
        for i in kept:
            if ids[i] is None:
                continue
            key = self._resolve(ids[i])
            if key in self.tracks:
                resolved[i] = key
                seen.add(key)
            else:
                self.alias.pop(ids[i], None)
                new_dets.append(i)

        # 2) ID baru: coba lanjutkan track yang baru hilang, kalau tidak ada buat track baru
        for i in new_dets:
            tid = ids[i]
            cand = self._find_candidate(boxes[i], t, seen)
            if cand is not None:
                self.alias[tid] = cand.key
                cand.ids.append(tid)
                self.merged_count += 1
                resolved[i] = cand.key
                seen.add(cand.key)
            else:
                self.tracks[tid] = Track(tid, frame_idx, t, boxes[i])
                resolved[i] = tid
                seen.add(tid)

        # 3) kotak ganda pada plat yang sama: ID-nya dilebur ke track kotak utama
        for i, j in dup_of.items():
            tid = ids[i]
            if tid is None or j not in resolved:
                continue
            key, old = resolved[j], self._resolve(ids[i])
            if old in self.tracks and old != key:
                self._absorb(key, old)
            elif old != key:
                self.alias[tid] = key
                if tid not in self.tracks[key].ids:
                    self.tracks[key].ids.append(tid)

        # 4) simpan crop terbaik
        for i, key in resolved.items():
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            conf = float(confs[i])
            bw, bh = x2 - x1, y2 - y1
            px, py = bw * self.pad, bh * self.pad
            cx1, cy1 = int(max(0, x1 - px)), int(max(0, y1 - py))
            cx2, cy2 = int(min(W, x2 + px)), int(min(H, y2 + py))
            if cx2 - cx1 < 2 or cy2 - cy1 < 2 or key not in self.tracks:
                continue
            tr = self.tracks[key]
            tr.last_frame, tr.last_t, tr.last_box = frame_idx, t, (x1, y1, x2, y2)
            tr.hits += 1
            crop = frame[cy1:cy2, cx1:cx2]
            sh = sharpness(crop)
            self._offer(tr, conf * bw * bh * (sh / (sh + 100.0)), t, crop, conf)

        # 5) track yang sudah lama hilang dianggap selesai
        for key in [k for k, tr in self.tracks.items() if t - tr.last_t > self.lost_sec]:
            self._flush(key)

    def _offer(self, tr, score, t, crop, conf):
        """Simpan sampai topk crop terbaik, minimal crop_gap detik satu sama lain (agar bervariasi antar frame)."""
        for c in tr.crops:
            if abs(c[1] - t) < self.crop_gap:
                if score > c[0]:
                    c[0], c[1], c[2], c[3] = score, t, crop.copy(), conf
                return
        if len(tr.crops) < self.topk:
            tr.crops.append([score, t, crop.copy(), conf])
            return
        worst = min(tr.crops, key=lambda c: c[0])
        if score > worst[0]:
            worst[0], worst[1], worst[2], worst[3] = score, t, crop.copy(), conf

    def _flush(self, key):
        tr = self.tracks.pop(key)
        self.alias = {k: v for k, v in self.alias.items() if v != key}
        if tr.hits < self.min_hits or not tr.crops:   # deteksi sesaat = kemungkinan false positive
            if self.on_drop:
                self.on_drop(tr.ids[0], f"hanya terdeteksi {tr.hits}x (minimal {self.min_hits}x)")
            return
        crops = sorted(tr.crops, key=lambda c: -c[0])
        stamp = re.sub(r"[^0-9A-Za-z]+", "", fmt_time(tr.first_t, self.live))
        paths = []
        for rank, (_, _, img, conf) in enumerate(crops, 1):
            p = self.crops_dir / f"{stamp}_id{tr.ids[0]}_k{rank}_c{conf:.2f}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(str(p))
        best_conf = crops[0][3]
        h, w = crops[0][2].shape[:2]
        plate_w = w / (1 + 2 * self.pad)
        ocr_ready = int(plate_w >= self.min_plate_w)
        row = [tr.ids[0], fmt_time(tr.first_t, self.live), fmt_time(tr.last_t, self.live),
               tr.first_frame, tr.last_frame, tr.hits, f"{best_conf:.3f}",
               int(round(plate_w)), int(round(h / (1 + 2 * self.pad))),
               ocr_ready, paths[0], "+".join(str(i) for i in tr.ids), "|".join(paths)]
        self._w.writerow(row)
        self._f.flush()
        self.saved += 1
        self.ready += ocr_ready

        # Panggil callback hook jika ada
        if self.on_flush:
            row_dict = dict(zip(self.CSV_HEADER, row))
            row_dict["crop_times"] = [c[1] for c in crops]
            try:
                self.on_flush(row_dict, paths)
            except Exception as e:
                print(f"[Error callback flush]: {e}")

    def flush_all(self):
        for key in list(self.tracks):
            self._flush(key)
        self._f.close()


# ------------------------------------------------------------------ main loop
def draw(frame, boxes, confs, ids):
    for (x1, y1, x2, y2), conf, tid in zip(boxes, confs, ids):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
        label = f"#{tid} {conf:.2f}" if tid is not None else f"{conf:.2f}"
        cv2.putText(frame, label, (p1[0], max(12, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0), 2, cv2.LINE_AA)


def extract(result):
    b = result.boxes
    if b is None or len(b) == 0:
        return [], [], []
    xyxy = b.xyxy.cpu().numpy()
    confs = b.conf.cpu().numpy()
    ids = b.id.int().cpu().tolist() if b.id is not None else [None] * len(xyxy)
    return xyxy, confs, ids


def make_moving_camera_tracker(run_dir, track_buffer):
    """BoT-SORT + kompensasi gerakan kamera (GMC). Dibuat dari konfigurasi bawaan Ultralytics yang terpasang."""
    import yaml
    import ultralytics
    base = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml"
    cfg = yaml.safe_load(base.read_text())
    cfg["gmc_method"] = "sparseOptFlow"
    cfg["track_buffer"] = max(30, int(track_buffer))
    path = Path(run_dir) / "tracker_botsort_gmc.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def run(args, model=None, on_frame=None, should_stop=None, on_start=None, on_plate_flushed=None):
    """Jalankan pipeline. Untuk dipakai dari antarmuka lain (mis. Streamlit / Database pipeline):
      on_start(run_dir, reader)         dipanggil sekali sebelum loop (folder hasil sudah ada)
      on_frame(frame, info)             tiap frame, frame sudah digambari kotak
      should_stop()                     dicek tiap frame; True -> berhenti rapi
      on_plate_flushed(row_dict, paths) dipanggil setiap kali sebuah plat selesai lewat
    """
    src = args.source
    live = is_stream(src)
    if live and str(src).lower().startswith(("rtsp://", "rtsps://")):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                              "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
    if model is None:
        from ultralytics import YOLO
        model = YOLO(args.weights)

    name = ("live" if live else Path(str(src)).stem) + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out) / name
    reader = StreamReader(src) if live else FileReader(src, args.vid_stride)
    col = PlateCollector(run_dir, live, args.lost_sec, args.min_hits, args.min_plate_w, args.pad,
                         args.merge_dist, topk=args.topk, crop_gap=args.crop_gap, on_flush=on_plate_flushed)
    writer = None
    eff_fps = args.out_fps if live else (reader.fps / max(1, args.vid_stride))
    out_fps = eff_fps
    tracker = args.tracker
    if args.moving_camera:
        tracker = make_moving_camera_tracker(run_dir, eff_fps * args.lost_sec)

    print(f"Sumber : {mask_url(src)} ({'live' if live else f'file, {reader.total} frame, {reader.fps:.1f} fps'})")
    print(f"Output : {run_dir}")
    print(f"Tracker: {'BoT-SORT + kompensasi gerakan kamera' if args.moving_camera else tracker}")
    t0 = last_log = time.time()
    n = 0
    try:
        if on_start:
            on_start(run_dir, reader)
        for idx, t, frame in reader.frames():
            if should_stop and should_stop():
                break
            res = model.track(frame, persist=True, tracker=tracker, conf=args.conf, iou=args.iou,
                              imgsz=args.imgsz, verbose=False,
                              **({"device": args.device} if args.device is not None else {}))[0]
            boxes, confs, ids = extract(res)
            col.update(idx, t, frame, boxes, confs, ids)
            n += 1

            if args.save_video or args.show or on_frame:
                draw(frame, boxes, confs, ids)
            if args.save_video:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(run_dir / "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                writer.write(frame)
            if on_frame:
                on_frame(frame, dict(idx=idx, t=t, n=n, total=reader.total, fps=n / max(time.time() - t0, 1e-6),
                                     active=len(col.tracks), saved=col.saved, ready=col.ready))
            if args.show:
                cv2.imshow("plat", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            now = time.time()
            if now - last_log >= args.log_every:
                tot = f"/{reader.total}" if reader.total else ""
                print(f"[{fmt_time(t, live)}] frame {idx}{tot} | {n / (now - t0):.1f} fps proses | "
                      f"track aktif {len(col.tracks)} | plat tersimpan {col.saved}", flush=True)
                last_log = now
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nDihentikan pengguna.")
    finally:
        reader.close()
        col.flush_all()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    el = max(time.time() - t0, 1e-6)
    print(f"Selesai: {n} frame diproses ({n / el:.1f} fps)")
    if not live and getattr(reader, "ended_early", False):
        print(f"PERHATIAN: video berhenti di frame {reader.read_frames} dari {reader.total} menurut header. "
              f"File kemungkinan terpotong/rusak. Bagian setelah frame itu tidak bisa dibaca.")
    print(f"Plat tersimpan: {col.saved} (ocr_ready: {col.ready}) | track digabung: {col.merged_count}")
    print(f"CSV: {run_dir / 'plates.csv'}")
    args.result = dict(run_dir=str(run_dir), frames=n, saved=col.saved, ready=col.ready, merged=col.merged_count,
                       fps=n / el, live=live, total=getattr(reader, "total", 0),
                       ended_early=bool(getattr(reader, "ended_early", False)),
                       read_frames=getattr(reader, "read_frames", 0),
                       video=str(run_dir / "annotated.mp4") if args.save_video else "")
    return col.saved


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Deteksi + tracking plat dari video/RTSP",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--weights", required=True, help="path best.pt")
    p.add_argument("--source", required=True, help="path video, URL rtsp://..., atau indeks webcam (0)")
    p.add_argument("--out", default="plate_out", help="folder hasil")
    p.add_argument("--conf", type=float, default=0.25, help="ambang confidence (jangan terlalu tinggi, tracker butuh deteksi lemah)")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640, help="samakan/naikkan (960) jika plat kecil terlewat")
    p.add_argument("--device", default=None, help="mis. 0 atau cpu (default: otomatis)")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml atau botsort.yaml (diabaikan jika --moving-camera)")
    p.add_argument("--moving-camera", action="store_true", help="kamera ikut bergerak (dashcam): BoT-SORT + kompensasi gerakan kamera")
    p.add_argument("--vid-stride", type=int, default=1, help="proses tiap N frame (hanya untuk file; stream otomatis membuang frame lama)")
    p.add_argument("--min-hits", type=int, default=3, help="plat dengan deteksi lebih sedikit dari ini dibuang (false positive)")
    p.add_argument("--lost-sec", type=float, default=2.0, help="plat dianggap selesai setelah N detik tanpa deteksi; juga jendela waktu penggabungan track")
    p.add_argument("--merge-dist", type=float, default=1.0, help="gabungkan ID baru ke track yang baru hilang bila jarak pusat <= N x lebar plat (0 = nonaktif)")
    p.add_argument("--min-plate-w", type=int, default=60, help="lebar plat minimum (px) agar kolom ocr_ready=1")
    p.add_argument("--pad", type=float, default=0.1, help="margin crop (fraksi ukuran kotak)")
    p.add_argument("--topk", type=int, default=5, help="jumlah crop terbaik yang disimpan per plat (untuk voting OCR)")
    p.add_argument("--crop-gap", type=float, default=0.3, help="jarak waktu minimum (detik) antar crop yang disimpan")
    p.add_argument("--save-video", action="store_true", help="simpan annotated.mp4")
    p.add_argument("--out-fps", type=float, default=15.0, help="fps video keluaran untuk stream")
    p.add_argument("--show", action="store_true", help="tampilkan jendela (butuh layar; q = berhenti)")
    p.add_argument("--max-frames", type=int, default=0, help="berhenti setelah N frame (0 = tanpa batas)")
    p.add_argument("--log-every", type=float, default=10.0, help="detik antar log progres")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())

