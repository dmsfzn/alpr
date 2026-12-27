#!/usr/bin/env python3
"""Aplikasi Web Dashboard Dual-Camera ALPR (Flask + YOLO11 Tracking + OCR + SQLite).

Menyediakan:
  - Tampilan Web Dashboard di Browser (http://localhost:5000)
  - 2 Layar Live RTSP Kamera (Kamera 1 & Kamera 2) berdampingan via MJPEG Stream
  - Deteksi & Tracking Plat Motor (YOLO11)
  - Pembacaan OCR Otomatis & Penyimpanan ke Database SQLite
  - Tabel Log Real-Time & Bukti Foto Crop

Jalankan:
  python app.py
"""

import concurrent.futures
import os
import shutil
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, render_template, Response, request, jsonify, send_file, redirect, url_for, session
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# Import modul ALPR yang sudah ada
import plate_infer
import plate_ocr
import rtsp_proxy

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
# override=True: isi .env selalu menang atas nilai lama yang masih tersimpan di terminal/IDE
load_dotenv(ENV_FILE, override=True)


def stop_if_already_running():
    """Cegah app.py lama tetap melayani browser dengan pengaturan lama."""
    import socket
    port = int(os.environ.get("PORT", "5000"))
    with socket.socket() as s:
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"\n[BERHENTI] Port {port} masih dipakai, kemungkinan app.py lama belum ditutup.\n"
                             f"Tutup terminal lamanya dulu, lalu jalankan lagi.\n")


if __name__ == "__main__" and not os.environ.get("WERKZEUG_RUN_MAIN"):
    stop_if_already_running()

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "alpr_camera_security_secret_key_2026")

# Konfigurasi Model & Database
DEFAULT_MODEL_PATH = str(BASE_DIR / "best.pt") if (BASE_DIR / "best.pt").exists() else r"d:\te\best.pt"
MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
DB_PATH = os.environ.get("DB_PATH", "alpr_database.db")
UPLOAD_DIR = BASE_DIR / "uploads"


# ------------------------------------------------------------------------------
# PARAMETER PERCOBAAN (atur di .env, lalu jalankan ulang app.py)
# ------------------------------------------------------------------------------
def env_number(name, default, low, high, kind=float):
    raw = (os.environ.get(name) or str(default)).strip().replace(",", ".")
    try:
        value = kind(raw)
        if low <= value <= high:
            return value
    except ValueError:
        pass
    print(f"[Konfigurasi] {name}={raw} tidak valid (harus {low} sampai {high}), memakai {default}")
    return default


def env_choice(name, default, choices):
    raw = (os.environ.get(name) or default).strip().lower()
    if raw in choices:
        return raw
    print(f"[Konfigurasi] {name}={raw} tidak valid (pilihan: {', '.join(choices)}), memakai {default}")
    return default


# Deteksi YOLO
CONF = env_number("ALPR_CONF", 0.25, 0.01, 1)
IOU = env_number("ALPR_IOU", 0.5, 0.01, 1)
IMGSZ = env_number("ALPR_IMGSZ", 640, 160, 1920, int)
if IMGSZ % 32:
    IMGSZ = round(IMGSZ / 32) * 32
    print(f"[Konfigurasi] ALPR_IMGSZ harus kelipatan 32, dibulatkan ke {IMGSZ}")
# Pelacakan
TRACKER = env_choice("ALPR_TRACKER", "bytetrack", ("jarak", "bytetrack", "botsort"))
MIN_HITS = env_number("ALPR_MIN_HITS", 2, 1, 50, int)
LOST_SEC = env_number("ALPR_LOST_SEC", 2.0, 0.2, 30)
MERGE_DIST = env_number("ALPR_MERGE_DIST", 0.0 if TRACKER == "jarak" else 1.0, 0, 10)
# OCR
OCR_ENGINE = env_choice("ALPR_OCR_ENGINE", "both", ("both", "plate", "rapid"))
OCR_CROPS = env_number("ALPR_OCR_CROPS", 5, 1, 20, int)
OCR_VARIANTS = env_number("ALPR_OCR_VARIANTS", 3, 1, 3, int)
OCR_MIN_CONF = env_number("ALPR_OCR_MIN_CONF", 0.2, 0, 1)
OCR_WORKERS = env_number("ALPR_OCR_WORKERS", 3, 1, 8, int)
# Penyimpanan
MIN_AGREEMENT = env_number("ALPR_MIN_AGREEMENT", 0.20, 0, 1)
DUPLICATE_SEC = env_number("ALPR_DUPLICATE_SEC", 8.0, 0, 3600)
PLAT_DINAS = env_choice("ALPR_PLAT_DINAS", "on", ("on", "off")) == "on"
DINAS_KODE = {k.strip().upper() for k in os.environ.get("ALPR_DINAS_KODE", "").split(",") if k.strip()}
if DINAS_KODE - plate_ocr.DINAS_CODES:
    print(f"[Konfigurasi] ALPR_DINAS_KODE tidak dikenal: {', '.join(sorted(DINAS_KODE - plate_ocr.DINAS_CODES))}")
    DINAS_KODE &= plate_ocr.DINAS_CODES


def read_area(name):
    """Batas area baca dari .env: titik 'x,y' dalam persen lebar/tinggi gambar, dipisah spasi. Kosong = seluruh gambar."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    try:
        points = [tuple(float(v) for v in p.split(",")) for p in raw.replace(";", " ").split()]
        if len(points) >= 3 and all(len(p) == 2 and 0 <= p[0] <= 100 and 0 <= p[1] <= 100 for p in points):
            return np.array(points, dtype=np.float32)
    except ValueError:
        pass
    print(f"[Konfigurasi] {name} tidak valid (contoh: 30,25 65,30 60,100 0,100), memakai seluruh gambar")
    return None


AREAS = {1: read_area("ALPR_AREA_KAMERA1"), 2: read_area("ALPR_AREA_KAMERA2")}


def area_pixels(area, frame):
    h, w = frame.shape[:2]
    return (area * np.array([w, h], dtype=np.float32) / 100).astype(np.int32)


def keep_inside(area, frame, boxes, confs, ids):
    """Buang deteksi yang titik tengahnya di luar area."""
    poly = area_pixels(area, frame)
    keep = [i for i, b in enumerate(boxes)
            if cv2.pointPolygonTest(poly, (float(b[0] + b[2]) / 2, float(b[1] + b[3]) / 2), False) >= 0]
    return [boxes[i] for i in keep], [confs[i] for i in keep], [ids[i] for i in keep]


def config_lines():
    area = ", ".join(f"kamera {k}=" + ("seluruh gambar" if a is None else " ".join(f"{x:g},{y:g}" for x, y in a))
                     for k, a in AREAS.items())
    return [
        f"YOLO    : conf={CONF} iou={IOU} imgsz={IMGSZ}",
        f"Pelacak : {TRACKER} min_hits={MIN_HITS} lost_sec={LOST_SEC} merge_dist={MERGE_DIST}",
        f"OCR     : engine={OCR_ENGINE} crops={OCR_CROPS} variants={OCR_VARIANTS} "
        f"min_conf={OCR_MIN_CONF} workers={OCR_WORKERS}",
        f"Simpan  : min_agreement={MIN_AGREEMENT} duplicate_sec={DUPLICATE_SEC} "
        f"plat_dinas={'on' if PLAT_DINAS else 'off'} kode={','.join(sorted(DINAS_KODE)) or 'semua'}",
        f"Area    : {area}",
    ]


def print_config():
    print(f"[Konfigurasi] File    : {ENV_FILE}" + ("" if ENV_FILE.is_file() else "  <-- TIDAK DITEMUKAN"))
    print(f"[Konfigurasi] Database: {DB_PATH}")
    for line in config_lines():
        print(f"[Konfigurasi] {line}")


def vote_plate(readings):
    return plate_ocr.vote_all(readings, dinas=PLAT_DINAS, codes=DINAS_KODE)
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
db_lock = threading.Lock()

# Penomoran KOP
from report_number import init_report_number
init_report_number(app, DB_PATH)

# Identitas instansi untuk kop surat laporan. Atur lewat environment bila perlu, mis.:
#   ALPR_INSTANSI_NAMA="Dinas Perhubungan Kota X"
# Yang tidak diatur memakai teks bawaan di templates/reports.html.
INSTANSI = {
    key: os.environ[f"ALPR_INSTANSI_{key.upper()}"]
    for key in ("induk", "nama", "unit", "alamat", "kontak", "tempat")
    if os.environ.get(f"ALPR_INSTANSI_{key.upper()}")
}

# ------------------------------------------------------------------------------
# 1. DATABASE SQLITE & AUTENTIKASI
# ------------------------------------------------------------------------------
def init_db():
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        # Tabel Log Plat Nomor
        c.execute("""
        CREATE TABLE IF NOT EXISTS log_plat (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nomor_plat TEXT NOT NULL,
            keyakinan TEXT NOT NULL,
            kesepakatan REAL,
            waktu_terdeteksi TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            foto_crop TEXT,
            kamera_sumber TEXT,
            track_id INTEGER,
            jenis_kendaraan TEXT DEFAULT 'motor'
        )
        """)
        # Migrasi aman bila database lama belum memiliki kolom jenis_kendaraan
        c.execute("PRAGMA table_info(log_plat)")
        cols = [row[1] for row in c.fetchall()]
        if "jenis_kendaraan" not in cols:
            c.execute("ALTER TABLE log_plat ADD COLUMN jenis_kendaraan TEXT DEFAULT 'motor'")
            c.execute("UPDATE log_plat SET jenis_kendaraan = 'mobil' WHERE kamera_sumber LIKE '%Kamera 2%' OR LOWER(kamera_sumber) LIKE '%mobil%'")
            c.execute("UPDATE log_plat SET jenis_kendaraan = 'motor' WHERE jenis_kendaraan IS NULL OR kamera_sumber LIKE '%Kamera 1%' OR LOWER(kamera_sumber) LIKE '%motor%'")

        # Verifikasi operator: catatan yang ditandai palsu disembunyikan, tidak dihapus
        for kolom in ("ditandai_alasan TEXT", "ditandai_oleh TEXT", "ditandai_pada TIMESTAMP"):
            if kolom.split()[0] not in cols:
                c.execute(f"ALTER TABLE log_plat ADD COLUMN {kolom}")
        c.execute("CREATE VIEW IF NOT EXISTS plat_aktif AS SELECT * FROM log_plat WHERE ditandai_pada IS NULL")
        # Riwayat penandaan: hanya bertambah, tidak pernah diubah
        c.execute("""
        CREATE TABLE IF NOT EXISTS log_verifikasi (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plat_id INTEGER NOT NULL,
            aksi TEXT NOT NULL,
            alasan TEXT DEFAULT '',
            oleh TEXT NOT NULL,
            waktu TIMESTAMP NOT NULL
        )
        """)

        c.execute("CREATE INDEX IF NOT EXISTS idx_plat ON log_plat (nomor_plat)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_waktu ON log_plat (waktu_terdeteksi)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_jenis ON log_plat (jenis_kendaraan)")

        # Tabel Log Kamera Aktif / Mati
        c.execute("""
        CREATE TABLE IF NOT EXISTS log_kamera (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cam_id INTEGER NOT NULL,
            kamera_sumber TEXT NOT NULL,
            jenis_kendaraan TEXT NOT NULL,
            status TEXT NOT NULL,
            keterangan TEXT DEFAULT '',
            waktu TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_camlog_waktu ON log_kamera (waktu)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_camlog_cam ON log_kamera (cam_id)")

        # Tabel Pengguna (Login)
        c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT DEFAULT 'admin',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)

        # Buat user default admin jika belum ada
        admin_user = os.environ.get("ADMIN_USERNAME", "admin").strip() or "admin"
        admin_pass = os.environ.get("ADMIN_PASSWORD", "admin123")
        c.execute("SELECT id FROM users WHERE username = ?", (admin_user,))
        if not c.fetchone():
            default_hash = generate_password_hash(admin_pass)
            c.execute("INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                      (admin_user, default_hash, "admin"))

        conn.commit()
        conn.close()

def verify_user(username, password):
    """Verifikasi kecocokan username dan password dari database."""
    if not username or not password:
        return None
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ?", (username.strip(),))
        user = c.fetchone()
        conn.close()
        if user and check_password_hash(user['password_hash'], password):
            return dict(user)
        return None

def save_to_db(data):
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("""
        INSERT INTO log_plat (nomor_plat, keyakinan, kesepakatan, waktu_terdeteksi, foto_crop, kamera_sumber, track_id, jenis_kendaraan)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data["nomor_plat"],
            data["keyakinan"],
            data["kesepakatan"],
            data["waktu"],
            data["foto_crop"],
            data["kamera"],
            data["track_id"],
            data.get("jenis_kendaraan", "motor")
        ))
        conn.commit()
        conn.close()


def save_camera_log(cam_id, kamera_sumber, jenis_kendaraan, status, keterangan=""):
    """Catat status kamera AKTIF / MATI beserta alasannya ke SQLite."""
    waktu_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("""
        INSERT INTO log_kamera (cam_id, kamera_sumber, jenis_kendaraan, status, keterangan, waktu)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (cam_id, kamera_sumber, jenis_kendaraan, status, keterangan, waktu_str))
        conn.commit()
        conn.close()


# ------------------------------------------------------------------------------
# 2. WORKER KAMERA RTSP DENGAN ENCODING MJPEG STREAM
# ------------------------------------------------------------------------------
class SpeedMeter:
    """Mengukur kecepatan terkini: FPS, lama deteksi, dan lama menunggu frame dari kamera."""

    def __init__(self, window=5.0):
        self.window = window
        self.items = deque()      # (waktu frame tiba, detik menunggu, detik deteksi)
        self.last_done = None
        self.arrived = None
        self.waited = 0.0

    def frame_arrived(self):
        self.arrived = time.perf_counter()
        self.waited = self.arrived - self.last_done if self.last_done else 0.0

    def detect_done(self):
        self.items.append((self.arrived, self.waited, time.perf_counter() - self.arrived))
        while len(self.items) > 2 and self.arrived - self.items[0][0] > self.window:
            self.items.popleft()

    def frame_done(self):
        self.last_done = time.perf_counter()

    def fps(self):
        if len(self.items) < 2:
            return 0.0
        return (len(self.items) - 1) / max(self.items[-1][0] - self.items[0][0], 1e-5)

    def summary(self):
        n = max(len(self.items), 1)
        wait = sum(i[1] for i in self.items) / n * 1000
        detect = sum(i[2] for i in self.items) / n * 1000
        return f"{self.fps():.1f} FPS | deteksi {detect:.0f} ms | menunggu kamera {wait:.0f} ms"

class WebCameraWorker:
    def __init__(self, cam_id, name, rtsp_url, model, ocr_engines, ocr_executor, vehicle_type="motor"):
        self.cam_id = cam_id
        self.name = name
        self.rtsp_url = rtsp_url
        self.model = model
        self.ocr_engines = ocr_engines
        self.ocr_executor = ocr_executor
        self.vehicle_type = vehicle_type

        self.is_running = False
        self.is_live = plate_infer.is_stream(rtsp_url)
        self.thread = None
        self.latest_jpeg = None
        self.fps = 0.0
        self.lock = threading.Lock()
        self.recent_plates = {}
        self.stop_reason = ""

    def start(self):
        if self.is_running:
            return
        self.stop_reason = ""
        self.is_running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_reason = "Dihentikan operator"
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        with self.lock:
            self.latest_jpeg = None

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def _run_loop(self):
        out_dir = Path("plate_out") / f"cam_{self.cam_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Simpan pengaturan bersama hasilnya, supaya tiap percobaan jelas memakai nilai apa
        sumber = "kamera RTSP" if self.is_live else Path(self.rtsp_url).name
        (out_dir / "konfigurasi.txt").write_text(
            "\n".join([f"Sumber  : {sumber}", f"Database: {DB_PATH}", f"Model   : {MODEL_PATH} ({DEVICE})",
                       *config_lines()]) + "\n", encoding="utf-8")

        col = plate_infer.PlateCollector(
            out_dir, live=self.is_live, lost_sec=LOST_SEC, min_hits=MIN_HITS, min_plate_w=50,
            pad=0.1, merge_dist=MERGE_DIST, topk=OCR_CROPS, crop_gap=0.3,
            on_flush=self._on_plate_flush, on_drop=self._log_drop
        )
        # Pelacak sendiri per kamera: tahan FPS rendah, ID tidak tercampur antar kamera
        area = AREAS.get(self.cam_id)

        tracker = plate_infer.PlateTracker(lost_sec=LOST_SEC) if TRACKER == "jarak" else None

        reader = None
        # FPS & waktu proses dihitung dari frame dalam 5 detik terakhir
        meter = SpeedMeter(window=5.0)
        last_report = time.perf_counter()

        try:
            if self.is_live:
                reader = plate_infer.StreamReader(self.rtsp_url)
                save_camera_log(self.cam_id, self.name, self.vehicle_type, "AKTIF", "Streaming RTSP dimulai")
                frame_interval = 0.0
            else:
                reader = plate_infer.FileReader(self.rtsp_url)
                save_camera_log(
                    self.cam_id, self.name, self.vehicle_type, "AKTIF",
                    f"Pemutaran rekaman dimulai: {Path(self.rtsp_url).name}"
                )
                frame_interval = 1.0 / min(max(reader.fps, 1.0), 30.0)
                if TRACKER != "jarak" and reader.fps < 15:
                    print(f"[{self.name}] PERINGATAN: rekaman hanya {reader.fps:.0f} FPS. {TRACKER} butuh FPS lebih "
                          f"tinggi, banyak plat bisa hilang. Pakai rekaman FPS asli atau ALPR_TRACKER=jarak")

            for idx, t, frame in reader.frames():
                loop_start = time.time()
                if not self.is_running:
                    break
                meter.frame_arrived()

                # Inferensi deteksi & tracking YOLO11
                opts = dict(conf=CONF, iou=IOU, imgsz=IMGSZ, device=DEVICE, verbose=False, **PREDICT_EXTRA)
                if tracker is None:
                    res = self.model.track(frame, persist=True, tracker=f"{TRACKER}.yaml", **opts)[0]
                else:
                    res = self.model.predict(frame, **opts)[0]
                meter.detect_done()

                boxes, confs, ids = plate_infer.extract(res)
                if area is not None:
                    boxes, confs, ids = keep_inside(area, frame, boxes, confs, ids)
                if tracker is not None:
                    ids = tracker.update(t, boxes, confs)
                col.update(idx, t, frame, boxes, confs, ids)

                # Gambar bounding box & ID
                annotated = frame.copy()
                if area is not None:
                    cv2.polylines(annotated, [area_pixels(area, frame)], True, (255, 200, 0), 2, cv2.LINE_AA)
                plate_infer.draw(annotated, boxes, confs, ids)

                # Hitung FPS
                self.fps = meter.fps()
                if time.perf_counter() - last_report >= 10:
                    last_report = time.perf_counter()
                    print(f"[{self.name}] {meter.summary()}")

                # Label kamera & FPS
                cv2.putText(annotated, f"{self.name} | {self.fps:.1f} FPS", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)

                # Encode ke format JPEG untuk streaming web
                # Resize sedikit agar streaming ringan di jaringan
                h, w = annotated.shape[:2]
                target_w = 640
                target_h = int(h * (target_w / w))
                small_frame = cv2.resize(annotated, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                
                ret, buffer = cv2.imencode('.jpg', small_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    with self.lock:
                        self.latest_jpeg = buffer.tobytes()

                if frame_interval > 0:
                    elapsed_step = time.time() - loop_start
                    if elapsed_step < frame_interval:
                        time.sleep(frame_interval - elapsed_step)
                meter.frame_done()

        except Exception as e:
            if not self.stop_reason:
                self.stop_reason = f"Error koneksi: {e}"
            print(f"[Error WebCam {self.name}]: {e}")
        finally:
            if reader is not None:
                reader.close()
            col.flush_all()
            self.is_running = False
            default_reason = "Streaming berakhir / terputus" if self.is_live else "Pemutaran rekaman selesai"
            reason = self.stop_reason or default_reason
            save_camera_log(self.cam_id, self.name, self.vehicle_type, "MATI", reason)

    def _on_plate_flush(self, row_dict, crop_paths):
        """Dijalankan saat motor selesai melintas -> kirim ke task OCR async."""
        self.ocr_executor.submit(self._async_ocr_task, row_dict, crop_paths)

    def _log_drop(self, track_id, reason):
        print(f"[{self.name}] Plat #{track_id} TIDAK disimpan: {reason}")

    def _async_ocr_task(self, row_dict, crop_paths):
        try:
            readings = plate_ocr.read_crops(self.ocr_engines, crop_paths, nvar=OCR_VARIANTS, min_conf=OCR_MIN_CONF)
            groups = split_vehicles(readings, crop_paths, row_dict.get("crop_times"))
            if len(groups) > 1:
                print(f"[{self.name}] Plat #{row_dict['track_id']} berisi {len(groups)} kendaraan, dipisah")
            for n, (group_readings, group_paths, first_t) in enumerate(groups):
                waktu = row_dict["first_time"]
                if n > 0 and self.is_live:
                    waktu = plate_infer.fmt_time(first_t, True)
                self._save_vehicle(row_dict["track_id"], waktu, group_readings, group_paths)
        except Exception as e:
            print(f"[OCR Error {self.name}]: {e}")

    def _save_vehicle(self, track_id, waktu, readings, crop_paths):
        res = vote_plate(readings)
        if not res or not res["text"]:
            self._log_drop(track_id, "tulisan tidak terbaca OCR")
            return
        plat_text = res["text"]

        # Filter format plat nomor Indonesia
        if not res["valid"]:
            self._log_drop(track_id, f"format tidak sesuai plat Indonesia ({plat_text})")
            return

        # Buang bacaan kacau: mesin OCR hampir tidak sepakat satu sama lain
        if res["agreement"] < MIN_AGREEMENT:
            foto = crop_paths[0] if crop_paths else "-"
            self._log_drop(track_id, f"bacaan tidak meyakinkan ({plat_text}, {res['agreement']:.0%}), foto: {foto}")
            return

        # Anti-spam (jangan simpan plat yang sama dalam rentang ALPR_DUPLICATE_SEC)
        now = time.time()
        if now - self.recent_plates.get(plat_text, 0) < DUPLICATE_SEC:
            self._log_drop(track_id, f"{plat_text} baru saja disimpan (< {DUPLICATE_SEC:g} detik)")
            return
        self.recent_plates[plat_text] = now

        save_to_db({
            "nomor_plat": plat_text,
            "keyakinan": res["reliability"],
            "kesepakatan": round(res["agreement"], 2),
            "waktu": waktu if self.is_live else datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "foto_crop": crop_paths[0] if crop_paths else "",
            "kamera": self.name,
            "track_id": track_id,
            "jenis_kendaraan": self.vehicle_type
        })
        print(f"[{self.name}] Plat Tersimpan di DB: {plat_text} ({res['reliability']})")


def split_vehicles(readings, crop_paths, crop_times=None):
    """Pisahkan crop bila satu track ternyata berisi dua kendaraan berurutan.

    Dipisah hanya bila yakin: teks valid berbeda >= 3 karakter, tiap kelompok punya >= 2 crop,
    dan waktunya berurutan (tidak berselang-seling). Selain itu dianggap satu kendaraan.
    Hasil: daftar (readings, crop_paths, waktu_pertama).
    """
    single = [(readings, crop_paths, min(crop_times) if crop_times else None)]
    if not crop_times or len(crop_times) != len(crop_paths) or len(crop_paths) < 4:
        return single

    groups = []      # kelompok berurutan menurut waktu: {"text", "paths", "times"}
    for t, path in sorted(zip(crop_times, crop_paths)):
        res = vote_plate([r for r in readings if r["crop"] == str(path)])
        if not res or not res["valid"]:
            continue
        if groups and plate_ocr.lev(groups[-1]["text"], res["text"]) < 3:
            groups[-1]["paths"].append(path)
            groups[-1]["times"].append(t)
        else:
            groups.append({"text": res["text"], "paths": [path], "times": [t]})

    if len(groups) != 2 or any(len(g["paths"]) < 2 for g in groups):
        return single
    out = []
    for g in groups:
        ordered = [p for p in crop_paths if p in g["paths"]]     # urutan terbaik dulu
        out.append(([r for r in readings if r["crop"] in {str(p) for p in ordered}], ordered, min(g["times"])))
    return out


# ------------------------------------------------------------------------------
# 3. GLOBAL WORKERS & INFERENCE ENGINE
# ------------------------------------------------------------------------------
def _device_works(device):
    """Coba hitungan kecil di perangkat. is_available() saja tidak cukup: PyTorch bisa tidak mendukung GPU-nya."""
    import torch
    try:
        x = torch.rand(1, 3, 32, 32, device=device)
        torch.nn.functional.conv2d(x, torch.rand(4, 3, 3, 3, device=device)).sum().item()
        return True
    except Exception as e:
        print(f"[AI Server] {device} gagal dipakai: {(str(e) or type(e).__name__).splitlines()[0]}")
        return False


def pick_device(model_path, wanted="auto"):
    """Pilih perangkat sesuai ALPR_DEVICE (auto | cpu | cuda:0 | 0 | mps). Hasil: (device, path_model)."""
    import torch
    wanted = (wanted or "auto").strip().lower()
    if wanted.isdigit():
        wanted = f"cuda:{wanted}"
    openvino_dir = Path(model_path).with_name(Path(model_path).stem + "_openvino_model")
    has_openvino = str(model_path).endswith(".pt") and openvino_dir.is_dir()
    if has_openvino:
        try:
            import yaml
            size = yaml.safe_load((openvino_dir / "metadata.yaml").read_text(encoding="utf-8"))["imgsz"]
            size = max(size) if isinstance(size, (list, tuple)) else size
        except Exception:
            size = None
        if size != IMGSZ:
            print(f"[AI Server] Model OpenVINO dibuat untuk imgsz {size}, bukan {IMGSZ}. Jalankan percepat_model.py "
                  f"lagi bila ingin memakainya")
            has_openvino = False

    if wanted == "auto":
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0)
            if has_openvino and gpu.total_memory < 3.5e9:
                print(f"[AI Server] {gpu.name} memorinya kecil, OpenVINO di CPU diutamakan "
                      f"(isi ALPR_DEVICE=cuda:0 untuk memaksa GPU)")
            elif _device_works("cuda:0"):
                print(f"[AI Server] Memakai GPU: {gpu.name}")
                return "cuda:0", model_path
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() and _device_works("mps"):
            print("[AI Server] Memakai GPU Apple Silicon (MPS)")
            return "mps", model_path
        elif shutil.which("nvidia-smi"):
            if torch.version.cuda is None:
                print(f"[AI Server] Ada GPU NVIDIA, tapi PyTorch {torch.__version__} adalah versi CPU")
            else:
                print("[AI Server] Ada GPU NVIDIA, tapi tidak terbaca PyTorch. Coba perbarui driver NVIDIA")
    elif wanted != "cpu":
        if _device_works(wanted):
            print(f"[AI Server] Memakai {wanted} (dari ALPR_DEVICE)")
            return wanted, model_path
        print(f"[AI Server] ALPR_DEVICE={wanted} tidak bisa dipakai, pindah ke CPU")

    # Di CPU, versi OpenVINO (hasil percepat_model.py) lebih cepat bila tersedia
    print("[AI Server] Memakai CPU" + (" (OpenVINO)" if has_openvino else ""))
    return "cpu", str(openvino_dir) if has_openvino else model_path


init_db()
DEVICE, MODEL_PATH = pick_device(MODEL_PATH, os.environ.get("ALPR_DEVICE", "auto"))
PREDICT_EXTRA = {"half": True} if DEVICE.startswith("cuda") else {}   # FP16: lebih cepat di GPU NVIDIA
print(f"[AI Server] Memuat model YOLO11 dari: {MODEL_PATH}")
from ultralytics import YOLO
yolo_model = YOLO(MODEL_PATH, task="detect")

print("[AI Server] Memuat engine OCR (Fast-Plate + RapidOCR)...")
ocr_engines = []
if OCR_ENGINE in ("both", "plate"):
    ocr_engines.append(plate_ocr.PlateEngine())
if OCR_ENGINE in ("both", "rapid"):
    ocr_engines.append(plate_ocr.RapidEngine())
print("[AI Server] Device OCR: " + ", ".join(f"{e.family}={e.device}" for e in ocr_engines))
print_config()
ocr_executor = concurrent.futures.ThreadPoolExecutor(max_workers=OCR_WORKERS)

# Dictionary kamera aktif
cameras = {
    1: None,
    2: None
}


# ------------------------------------------------------------------------------
# 4. MIDDLEWARE & ROUTE AUTENTIKASI (LOGIN/LOGOUT)
# ------------------------------------------------------------------------------
@app.before_request
def require_login():
    """Memeriksa apakah pengguna sudah login sebelum mengakses rute aplikasi."""
    # Izinkan akses publik ke rute login dan file static
    allowed_endpoints = {'login', 'static'}
    if request.endpoint and request.endpoint in allowed_endpoints:
        return

    # Jika belum ada session login
    if 'user' not in session:
        # Jika request berasal dari API atau stream kamera, tolak dengan 401
        if request.path.startswith('/api/') or request.path.startswith('/video_feed/') or request.path.startswith('/crops/'):
            return jsonify({"status": "error", "message": "Unauthorized - Silakan login terlebih dahulu"}), 401
        # Jika membuka halaman di browser, arahkan ke halaman login
        return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Halaman Form Login."""
    # Jika sudah login, langsung ke dashboard
    if 'user' in session:
        return redirect(url_for('index'))

    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = verify_user(username, password)
        if user:
            session['user'] = user['username']
            session['role'] = user.get('role', 'admin')
            return redirect(url_for('index'))
        else:
            error = "Nama pengguna atau kata sandi salah. Periksa lagi, lalu coba masuk."

    return render_template('login.html', error=error, instansi=INSTANSI)

@app.route('/logout')
def logout():
    """Logout dan hapus sesi pengguna."""
    session.clear()
    return redirect(url_for('login'))


# ------------------------------------------------------------------------------
# 5. ROUTE FLASK WEB SERVER (DASHBOARD & API)
# ------------------------------------------------------------------------------
@app.route('/')
def index():
    """Halaman Live Camera Monitoring."""
    return render_template('index.html', user=session.get('user', 'admin'), active_page='live')

REPORT_TYPES = {
    'rekap_perlintasan': {
        'title': 'Rekapitulasi perlintasan kendaraan',
        'hint': 'Menampilkan daftar seluruh perlintasan kendaraan pada periode yang dipilih.'
    },
    'log_kamera': {
        'title': 'Log kamera aktif dan mati',
        'hint': 'Riwayat waktu kamera mulai aktif, berhenti, atau terputus pada masing-masing jalur.'
    },
    'statistik_jalur': {
        'title': 'Frekuensi dan plat unik per jalur',
        'hint': 'Dikelompokkan per plat unik: jumlah melintas, pertama terlihat, dan terakhir terlihat.'
    },
    'audit_sistem': {
        'title': 'Audit log teknis sistem',
        'hint': 'Detail teknis: ID record, track ID, skor voting OCR, nama file crop, dan catatan yang ditandai palsu.'
    }
}

@app.route('/reports')
@app.route('/reports/<report_type>')
def reports_page(report_type='rekap_perlintasan'):
    """Halaman Hasil Deteksi & Laporan per jenis laporan."""
    if report_type == 'monitoring_harian':
        report_type = 'log_kamera'
    if report_type not in REPORT_TYPES:
        report_type = 'rekap_perlintasan'
    meta = REPORT_TYPES[report_type]
    return render_template(
        'reports.html',
        user=session.get('user', 'admin'),
        active_page=f'reports_{report_type}',
        report_type=report_type,
        report_title=meta['title'],
        report_hint=meta['hint'],
        instansi=INSTANSI
    )

def generate_mjpeg(cam_id):
    """Generator streaming video MJPEG untuk browser."""
    while True:
        worker = cameras.get(cam_id)
        if worker and worker.is_running:
            frame_bytes = worker.get_jpeg()
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.04)  # ~25 FPS

@app.route('/video_feed/<int:cam_id>')
def video_feed(cam_id):
    """Endpoint feed video stream per kamera."""
    return Response(generate_mjpeg(cam_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def normalize_rtsp_url(url):
    """Encode username/password di URL RTSP agar karakter khusus (@ # / ? : %) terbaca benar.

    Aman untuk URL yang password-nya sudah di-encode (tidak di-encode dua kali).
    """
    scheme, sep, rest = url.partition("://")
    if not sep or scheme.lower() not in ("rtsp", "rtsps") or "@" not in rest:
        return url
    userinfo, _, address = rest.rpartition("@")
    user, colon, password = userinfo.partition(":")
    user = quote(unquote(user), safe="")
    password = quote(unquote(password), safe="")
    return f"{scheme}://{user}{colon}{password}@{address}"

def describe_rtsp_login(url):
    """Ringkasan login RTSP untuk log, tanpa menampilkan password."""
    rest = url.partition("://")[2]
    if "@" not in rest:
        return "TANPA username/password"
    user, _, password = rest.rpartition("@")[0].partition(":")
    return f"user={unquote(user)}, password={len(unquote(password))} karakter"

def _launch_camera_worker(cam_id, source, vehicle_type):
    """Menghentikan worker lama jika ada lalu memulai worker kamera/rekaman baru."""
    if cameras.get(cam_id) and cameras[cam_id].is_running:
        cameras[cam_id].stop()

    vtype = vehicle_type or ("motor" if cam_id == 1 else "mobil")
    label_jenis = "Motor" if vtype == "motor" else "Mobil"
    name = f"Kamera {cam_id} ({label_jenis})"
    worker = WebCameraWorker(
        cam_id=cam_id,
        name=name,
        rtsp_url=source,
        # ByteTrack/BoT-SORT menyimpan ID di dalam model, jadi tiap kamera butuh model sendiri
        model=yolo_model if TRACKER == "jarak" else YOLO(MODEL_PATH, task="detect"),
        ocr_engines=ocr_engines,
        ocr_executor=ocr_executor,
        vehicle_type=vtype
    )
    cameras[cam_id] = worker
    worker.start()
    return name

@app.route('/api/camera/<int:cam_id>/start', methods=['POST'])
def start_camera(cam_id):
    """Memulai streaming RTSP atau file rekaman lokal untuk kamera 1 (Motor) / kamera 2 (Mobil)."""
    data = request.get_json() or {}
    source = data.get('rtsp_url', '').strip()
    if not source:
        return jsonify({"status": "error", "message": "URL RTSP atau path rekaman tidak boleh kosong"}), 400
    if not plate_infer.is_stream(source) and not Path(source).is_file():
        return jsonify({"status": "error", "message": "File rekaman lokal tidak ditemukan"}), 400

    if source.lower().startswith(("rtsp://", "rtsps://")):
        source = normalize_rtsp_url(source)
        print(f"[Kamera {cam_id}] Login RTSP: {describe_rtsp_login(source)}")
        source = rtsp_proxy.local_url(source)  # hindari 401 karena FFmpeg tidak mendukung Digest SHA-256

    name = _launch_camera_worker(cam_id, source, data.get('vehicle_type'))
    return jsonify({"status": "ok", "message": f"{name} berhasil dimulai"})

@app.route('/api/camera/<int:cam_id>/upload', methods=['POST'])
def upload_camera_video(cam_id):
    """Mengunggah rekaman video dari komputer pengguna dan langsung memprosesnya."""
    file = request.files.get('video')
    if not file or not file.filename:
        return jsonify({"status": "error", "message": "Pilih file video rekaman terlebih dahulu"}), 400

    safe_name = secure_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        return jsonify({"status": "error", "message": "Format video harus .mp4, .avi, .mov, .mkv, atau .webm"}), 400

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOAD_DIR / f"cam_{cam_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}"
    file.save(save_path)

    name = _launch_camera_worker(cam_id, str(save_path), request.form.get('vehicle_type'))
    return jsonify({"status": "ok", "message": f"{name} memutar {safe_name}"})

@app.route('/api/camera/<int:cam_id>/stop', methods=['POST'])
def stop_camera(cam_id):
    """Menghentikan kamera."""
    if cameras.get(cam_id):
        cameras[cam_id].stop()
        cameras[cam_id] = None
    return jsonify({"status": "ok", "message": f"Kamera {cam_id} dihentikan"})

@app.route('/api/camera/status')
def camera_status():
    """Mengembalikan status kamera & FPS saat ini."""
    status = {}
    for cam_id in (1, 2):
        w = cameras.get(cam_id)
        status[f"cam_{cam_id}"] = {
            "is_running": bool(w and w.is_running),
            "fps": round(w.fps, 1) if w and w.is_running else 0.0
        }
    return jsonify(status)

@app.route('/api/plates')
def get_plates():
    """Mengambil data plat dari SQLite dengan filter kendaraan, rentang tanggal, keyakinan, dan pencarian."""
    vehicle = request.args.get('vehicle', 'all').lower().strip()
    date_from = request.args.get('date_from', '').strip()
    date_to = request.args.get('date_to', '').strip()
    keyakinan = request.args.get('keyakinan', 'all').upper().strip()
    search = request.args.get('search', '').upper().strip()
    try:
        limit = min(max(int(request.args.get('limit', 200)), 1), 1000)
    except ValueError:
        limit = 200

    # aktif = bawaan; ditandai = hanya yang ditandai palsu; semua = keduanya (dipakai halaman audit)
    status = request.args.get('status', 'aktif').lower().strip()
    clauses = [{"semua": "1=1", "ditandai": "ditandai_pada IS NOT NULL"}.get(status, "ditandai_pada IS NULL")]
    params = []

    if vehicle in ('motor', 'mobil'):
        clauses.append("LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = ?")
        params.append(vehicle)

    if date_from:
        clauses.append("substr(waktu_terdeteksi, 1, 10) >= ?")
        params.append(date_from)

    if date_to:
        clauses.append("substr(waktu_terdeteksi, 1, 10) <= ?")
        params.append(date_to)

    if keyakinan in ('HIGH', 'MEDIUM', 'LOW'):
        clauses.append("keyakinan = ?")
        params.append(keyakinan)

    if search:
        clauses.append("UPPER(nomor_plat) LIKE ?")
        params.append(f"%{search}%")

    where_sql = " AND ".join(clauses)
    query = f"""
        SELECT id, nomor_plat, keyakinan, kesepakatan, waktu_terdeteksi, foto_crop, kamera_sumber, track_id,
               ditandai_alasan, ditandai_oleh, ditandai_pada,
               COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END) AS jenis_kendaraan
        FROM log_plat
        WHERE {where_sql}
        ORDER BY id DESC
        LIMIT ?
    """
    params.append(limit)

    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute(query, params)
        rows = [dict(r) for r in c.fetchall()]
        conn.close()
    return jsonify(rows)

ALASAN_PALSU = {'bukan_plat', 'salah_baca', 'ganda', 'luar_jalur'}

def _ubah_tanda(aksi, alasan=None):
    """Tandai / kembalikan sejumlah catatan sekaligus dan simpan riwayatnya."""
    data = request.get_json(silent=True)
    ids = data.get('ids') if isinstance(data, dict) else None
    if not isinstance(ids, list) or not 1 <= len(ids) <= 500 or not all(type(i) is int for i in ids):
        return jsonify({"status": "error", "message": "Pilih 1 sampai 500 catatan"}), 400
    if aksi == 'tandai':
        alasan = data.get('alasan')
        if alasan not in ALASAN_PALSU:
            return jsonify({"status": "error", "message": "Pilih alasan penandaan"}), 400

    oleh = session['user']
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    syarat = "ditandai_pada IS NULL" if aksi == 'tandai' else "ditandai_pada IS NOT NULL"
    berubah = []
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            with conn:       # semua berhasil, atau tidak ada yang berubah
                for plat_id in dict.fromkeys(ids):
                    nilai = (alasan, oleh, waktu) if aksi == 'tandai' else (None, None, None)
                    cur = conn.execute(
                        f"UPDATE log_plat SET ditandai_alasan = ?, ditandai_oleh = ?, ditandai_pada = ? "
                        f"WHERE id = ? AND {syarat}", (*nilai, plat_id))
                    if cur.rowcount:
                        berubah.append(plat_id)
                        conn.execute("INSERT INTO log_verifikasi (plat_id, aksi, alasan, oleh, waktu) VALUES (?, ?, ?, ?, ?)",
                                     (plat_id, aksi, alasan or '', oleh, waktu))
        finally:
            conn.close()
    return jsonify({"status": "ok", "ids": berubah})

@app.route('/api/plates/tandai', methods=['POST'])
def mark_plates():
    """Tandai catatan sebagai deteksi palsu. Data tetap ada di database."""
    return _ubah_tanda('tandai')

@app.route('/api/plates/kembalikan', methods=['POST'])
def restore_plates():
    """Batalkan tanda palsu."""
    return _ubah_tanda('kembalikan')

@app.route('/api/stats')
def get_stats():
    """Mengambil statistik ringkas jumlah kendaraan motor, mobil, dan deteksi terbaru."""
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM plat_aktif")
        total = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM plat_aktif WHERE keyakinan = 'HIGH'")
        high = c.fetchone()[0]
        c.execute("""
            SELECT COUNT(*) FROM plat_aktif
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'motor'
        """)
        motor_count = c.fetchone()[0]
        c.execute("""
            SELECT COUNT(*) FROM plat_aktif
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'mobil'
        """)
        mobil_count = c.fetchone()[0]

        c.execute("""
            SELECT id, nomor_plat, keyakinan, waktu_terdeteksi, kamera_sumber
            FROM plat_aktif
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'motor'
            ORDER BY id DESC LIMIT 1
        """)
        lm = c.fetchone()
        latest_motor = dict(lm) if lm else None

        c.execute("""
            SELECT id, nomor_plat, keyakinan, waktu_terdeteksi, kamera_sumber
            FROM plat_aktif
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'mobil'
            ORDER BY id DESC LIMIT 1
        """)
        lc = c.fetchone()
        latest_mobil = dict(lc) if lc else None

        c.execute("""
            SELECT id, nomor_plat, keyakinan, kesepakatan, waktu_terdeteksi, foto_crop, kamera_sumber,
                   COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END) AS jenis_kendaraan
            FROM plat_aktif
            ORDER BY id DESC LIMIT 8
        """)
        recent = [dict(r) for r in c.fetchall()]
        conn.close()

    return jsonify({
        "total": total,
        "high": high,
        "motor_count": motor_count,
        "mobil_count": mobil_count,
        "latest_motor": latest_motor,
        "latest_mobil": latest_mobil,
        "recent": recent
    })

@app.route('/api/camera-logs')
def get_camera_logs():
    """Mengambil riwayat log status kamera aktif/mati dari SQLite."""
    vehicle = request.args.get('vehicle', 'all').lower().strip()
    date_from = request.args.get('date_from', '').strip()
    date_to = request.args.get('date_to', '').strip()
    search = request.args.get('search', '').upper().strip()
    try:
        limit = min(max(int(request.args.get('limit', 200)), 1), 1000)
    except ValueError:
        limit = 200

    clauses = ["1=1"]
    params = []

    if vehicle in ('motor', 'mobil'):
        clauses.append("LOWER(jenis_kendaraan) = ?")
        params.append(vehicle)

    if date_from:
        clauses.append("substr(waktu, 1, 10) >= ?")
        params.append(date_from)

    if date_to:
        clauses.append("substr(waktu, 1, 10) <= ?")
        params.append(date_to)

    if search:
        clauses.append("(UPPER(kamera_sumber) LIKE ? OR UPPER(status) LIKE ? OR UPPER(keterangan) LIKE ?)")
        params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])

    where_sql = " AND ".join(clauses)
    query = f"""
        SELECT id, cam_id, kamera_sumber, jenis_kendaraan, status, keterangan, waktu
        FROM log_kamera
        WHERE {where_sql}
        ORDER BY id DESC
        LIMIT ?
    """
    params.append(limit)

    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute(query, params)
        rows = [dict(r) for r in c.fetchall()]
        conn.close()
    return jsonify(rows)

@app.route('/crops/<path:filename>')
def serve_crop(filename):
    """Menyajikan foto bukti crop ke web browser."""
    file_path = Path(filename)
    if not file_path.is_absolute():
        file_path = Path.cwd() / file_path
    if file_path.exists():
        return send_file(file_path, mimetype='image/jpeg')
    return "Foto tidak ditemukan", 404


# ------------------------------------------------------------------------------
# 5. JALANKAN WEB SERVER
# ------------------------------------------------------------------------------
if __name__ == '__main__':
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    print("\n" + "="*60)
    print("DASHBOARD WEB DUAL-CAMERA ALPR AKTIF!")
    print(f"Buka di browser Anda: http://localhost:{port}")
    print("="*60 + "\n")
    app.run(host=host, port=port, debug=debug, threaded=True)

