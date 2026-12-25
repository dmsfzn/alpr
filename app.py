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
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote

import cv2
from dotenv import load_dotenv
from flask import Flask, render_template, Response, request, jsonify, send_file, redirect, url_for, session
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# Import modul ALPR yang sudah ada
import plate_infer
import plate_ocr
import rtsp_proxy

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "alpr_camera_security_secret_key_2026")

# Konfigurasi Model & Database
DEFAULT_MODEL_PATH = str(BASE_DIR / "best.pt") if (BASE_DIR / "best.pt").exists() else r"d:\te\best.pt"
MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
DB_PATH = os.environ.get("DB_PATH", "alpr_database.db")
UPLOAD_DIR = BASE_DIR / "uploads"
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

        col = plate_infer.PlateCollector(
            out_dir, live=self.is_live, lost_sec=2.0, min_hits=3, min_plate_w=50,
            pad=0.1, merge_dist=1.0, topk=5, crop_gap=0.3,
            on_flush=self._on_plate_flush
        )

        reader = None
        t0 = time.time()
        frame_count = 0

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

            for idx, t, frame in reader.frames():
                loop_start = time.time()
                if not self.is_running:
                    break

                # Inferensi deteksi & tracking YOLO11
                track_kwargs = {
                    "persist": True,
                    "tracker": "bytetrack.yaml",
                    "conf": 0.25,
                    "iou": 0.5,
                    "imgsz": 640,
                    "device": YOLO_DEVICE,
                    "verbose": False,
                }
                if YOLO_HALF:
                    track_kwargs["half"] = True
                res = self.model.track(frame, **track_kwargs)[0]

                boxes, confs, ids = plate_infer.extract(res)
                col.update(idx, t, frame, boxes, confs, ids)

                # Gambar bounding box & ID
                annotated = frame.copy()
                plate_infer.draw(annotated, boxes, confs, ids)

                # Hitung FPS
                frame_count += 1
                el = max(time.time() - t0, 1e-5)
                self.fps = frame_count / el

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

    def _async_ocr_task(self, row_dict, crop_paths):
        try:
            readings = plate_ocr.read_crops(self.ocr_engines, crop_paths, nvar=3, min_conf=0.2)
            res = plate_ocr.vote(readings)
            if not res or not res["text"]:
                return

            plat_text = res["text"]
            reliability = res["reliability"]
            agreement = round(res["agreement"], 2)
            valid = res["valid"]
            best_crop = crop_paths[0] if crop_paths else ""
            track_id = row_dict["track_id"]
            waktu_str = row_dict["first_time"] if self.is_live else datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Filter format plat nomor Indonesia
            if not valid:
                return

            # Anti-spam (jangan simpan plat yang sama dalam rentang 8 detik)
            now = time.time()
            if plat_text in self.recent_plates and (now - self.recent_plates[plat_text]) < 8.0:
                return
            self.recent_plates[plat_text] = now

            # Simpan ke Database SQLite
            data = {
                "nomor_plat": plat_text,
                "keyakinan": reliability,
                "kesepakatan": agreement,
                "waktu": waktu_str,
                "foto_crop": best_crop,
                "kamera": self.name,
                "track_id": track_id,
                "jenis_kendaraan": self.vehicle_type
            }
            save_to_db(data)
            print(f"[{self.name}] Plat Tersimpan di DB: {plat_text} ({reliability})")

        except Exception as e:
            print(f"[OCR Error {self.name}]: {e}")


# ------------------------------------------------------------------------------
# 3. GLOBAL WORKERS & INFERENCE ENGINE
# ------------------------------------------------------------------------------
def resolve_yolo_device():
    """Pilih device YOLO otomatis (CUDA GPU -> MPS -> CPU) atau sesuai env ALPR_DEVICE."""
    pref = os.environ.get("ALPR_DEVICE", "auto").strip().lower() or "auto"
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        torch = None
        cuda_ok = False
        mps_ok = False

    if pref == "cpu":
        return "cpu", False, "cpu"
    if pref == "mps":
        if mps_ok:
            return "mps", False, "mps (Apple Silicon)"
        print("[AI Server] MPS diminta tetapi tidak tersedia; fallback ke CPU.")
        return "cpu", False, "cpu"
    if pref.startswith("cuda") or pref.isdigit():
        if cuda_ok:
            idx = int(pref) if pref.isdigit() else (int(pref.split(":", 1)[1]) if ":" in pref else 0)
            if idx < torch.cuda.device_count():
                gpu_name = torch.cuda.get_device_name(idx)
                return f"cuda:{idx}", True, f"cuda:{idx} ({gpu_name}, FP16)"
            print(f"[AI Server] GPU index {idx} tidak ditemukan; fallback ke cuda:0.")
            gpu_name = torch.cuda.get_device_name(0)
            return "cuda:0", True, f"cuda:0 ({gpu_name}, FP16)"
        print(f"[AI Server] CUDA diminta ({pref}) tetapi PyTorch CUDA tidak tersedia; fallback ke CPU.")
        return "cpu", False, "cpu"

    # mode auto
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        return "cuda:0", True, f"cuda:0 ({gpu_name}, FP16)"
    if mps_ok:
        return "mps", False, "mps (Apple Silicon)"
    return "cpu", False, "cpu"


init_db()
YOLO_DEVICE, YOLO_HALF, YOLO_DEVICE_LABEL = resolve_yolo_device()
print(f"[AI Server] Memuat model YOLO11 dari: {MODEL_PATH}")
print(f"[AI Server] Device YOLO: {YOLO_DEVICE_LABEL}")
from ultralytics import YOLO
yolo_model = YOLO(MODEL_PATH)

print("[AI Server] Memuat engine OCR (Fast-Plate + RapidOCR)...")
ocr_engines = [plate_ocr.PlateEngine(), plate_ocr.RapidEngine()]
print(f"[AI Server] Device OCR: Fast-Plate={ocr_engines[0].device}, RapidOCR={ocr_engines[1].device}")
ocr_executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)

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
        'hint': 'Detail teknis: ID record, track ID, skor voting OCR, dan nama file crop.'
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
        model=yolo_model,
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

    clauses = ["1=1"]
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

@app.route('/api/stats')
def get_stats():
    """Mengambil statistik ringkas jumlah kendaraan motor, mobil, dan deteksi terbaru."""
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM log_plat")
        total = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM log_plat WHERE keyakinan = 'HIGH'")
        high = c.fetchone()[0]
        c.execute("""
            SELECT COUNT(*) FROM log_plat
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'motor'
        """)
        motor_count = c.fetchone()[0]
        c.execute("""
            SELECT COUNT(*) FROM log_plat
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'mobil'
        """)
        mobil_count = c.fetchone()[0]

        c.execute("""
            SELECT id, nomor_plat, keyakinan, waktu_terdeteksi, kamera_sumber
            FROM log_plat
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'motor'
            ORDER BY id DESC LIMIT 1
        """)
        lm = c.fetchone()
        latest_motor = dict(lm) if lm else None

        c.execute("""
            SELECT id, nomor_plat, keyakinan, waktu_terdeteksi, kamera_sumber
            FROM log_plat
            WHERE LOWER(COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END)) = 'mobil'
            ORDER BY id DESC LIMIT 1
        """)
        lc = c.fetchone()
        latest_mobil = dict(lc) if lc else None

        c.execute("""
            SELECT id, nomor_plat, keyakinan, kesepakatan, waktu_terdeteksi, foto_crop, kamera_sumber,
                   COALESCE(jenis_kendaraan, CASE WHEN kamera_sumber LIKE '%Kamera 2%' THEN 'mobil' ELSE 'motor' END) AS jenis_kendaraan
            FROM log_plat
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

