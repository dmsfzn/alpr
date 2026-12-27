# Dokumentasi Sistem Monitoring ALPR Dual-Camera

Aplikasi web **Automatic License Plate Recognition (ALPR)** berbasis **Flask, YOLO11, dan Multi-Engine OCR** untuk memantau **2 kamera RTSP secara bersamaan** (Jalur Motor & Jalur Mobil), membaca plat nomor kendaraan secara otomatis, menyimpan hasil ke database SQLite, serta mencetak laporan resmi dalam format PDF.

---

## 1. Struktur File Utama

| File / Folder | Fungsi |
| :--- | :--- |
| `app.py` | Server web Flask utama (autentikasi login, worker kamera RTSP, MJPEG stream, API, dan manajemen SQLite). |
| `plate_infer.py` | Modul deteksi & tracking plat nomor menggunakan **YOLO11** (`best.pt`) dan pelacak berbasis jarak & waktu (`PlateTracker`) untuk memilih crop plat terbaik. |
| `plate_ocr.py` | Modul pembacaan teks plat menggunakan voting **fast-plate-ocr** + **RapidOCR** beserta normalisasi format plat Indonesia. |
| `rtsp_proxy.py` | Perantara RTSP lokal agar kamera yang menawarkan Digest MD5 + SHA-256 tidak gagal login (401) di FFmpeg/OpenCV. |
| `percepat_model.py` | Mengubah model YOLO ke OpenVINO agar deteksi lebih cepat di komputer tanpa GPU NVIDIA RTX. |
| `templates/login.html` | Halaman login sebelum masuk ke sistem. |
| `templates/index.html` | **Form 1 — Live Camera Monitoring**: menampilkan 2 layar live RTSP (Kamera 1 Motor & Kamera 2 Mobil) beserta ringkasan singkat hasil deteksi terbaru. |
| `templates/reports.html` | **Halaman Laporan**: menampilkan 4 tab laporan terpisah (Rekap Perlintasan, Log Kamera, Frekuensi Plat, Audit Sistem) beserta generator cetak/PDF. |
| `templates/_topbar.html` | Bilah navigasi atas untuk berpindah antara halaman Pantau dan ke-5 tab laporan. |
| `.env.example` | Template konfigurasi environment yang disalin menjadi `.env` saat instalasi. |
| `requirements.txt` | Daftar dependensi Python yang dipasang ke dalam `.venv`. |
| `best.pt` | Bobot model YOLO11 untuk deteksi plat nomor. |
| `static/images/` | Folder penyimpanan logo aplikasi (`logo_app.png`) dan logo kop surat laporan (`logo_kop.png`). |
| `alpr_database.db` | Database SQLite otomatis yang menyimpan tabel `users`, `log_plat`, dan `log_kamera`. |
| `plate_out/` | Folder penyimpanan gambar potongan plat (*crop*) hasil tangkapan kamera. |

---

## 2. Alur Kerja Sistem

1. **Autentikasi Login**: Pengguna wajib masuk melalui `/login` sebelum mengakses live kamera, data plat, maupun laporan.
2. **Dual Live RTSP & Input Rekaman**:
   - **Kamera 1** dikhususkan untuk **Jalur Motor** (`jenis_kendaraan = 'motor'`).
   - **Kamera 2** dikhususkan untuk **Jalur Mobil** (`jenis_kendaraan = 'mobil'`).
   - Mendukung URL stream RTSP maupun **input file rekaman video sendiri** (via tombol **Pilih rekaman** atau path file lokal).
   - Kedua kamera berjalan di *background thread* terpisah agar streaming tetap lancar.
3. **Deteksi, Tracking & OCR**:
   - Saat kendaraan melintas, `plate_infer.py` melacak kotak plat nomor dan mengambil beberapa *crop* terbaik.
   - Setelah plat selesai melintas, `plate_ocr.py` membaca teks melalui voting dua mesin OCR secara asinkron.
   - Plat yang lolos format plat umum Indonesia atau plat dinas Polri (contoh `14322-VII`) otomatis disimpan ke `alpr_database.db` (dilengkapi proteksi *anti-spam* 8 detik agar kendaraan yang berhenti tidak tercatat berulang).
4. **Pemisahan Tampilan**:
   - **Halaman Live Camera (`/`)** fokus pada pemantauan video *real-time* dengan ringkasan singkat plat terbaru dan tombol navigasi ke halaman laporan.
   - **Halaman Hasil Deteksi & Laporan (`/reports`)** menampilkan tabel terpisah untuk Motor dan Mobil, filter tanggal, pencarian plat, serta pembuatan laporan resmi.

---

## 3. Penjelasan Jenis Laporan (Report)

Seluruh laporan menggunakan **template formal instansi** yang seragam (memuat logo kop surat, nama instansi, alamat, nomor registrasi, waktu cetak, tempat cetak, dicetak oleh operator yang login, kolom tanda tangan/TTD, serta tombol **Download as PDF** dan **Cetak Printer**).

### A. Laporan Per Satuan
- **Judul:** *Surat Bukti Deteksi Plat Nomor Kendaraan*
- **Diakses dari:** Tombol **`Report`** pada setiap baris data di tabel Motor maupun tabel Mobil.
- **Kegunaan:** Sebagai bukti resmi satu kali perlintasan kendaraan tertentu, lengkap dengan nomor plat, jenis kendaraan, pos kamera, waktu deteksi, skor keyakinan AI, dan **foto bukti crop** dari kamera.

### B. 4 Jenis Laporan Rekapitulasi (Sesuai Filter)
Dapat dibuat melalui tombol **`Buat Laporan Sesuai Filter`** dengan kombinasi filter **Range Tanggal** (*Hari Ini*, *7 Hari Terakhir*, *Semua*, atau pilih tanggal manual), **Opsi Kendaraan** (*Semua*, *Motor Saja*, atau *Mobil Saja*), dan **Pencarian**:

| No | Nama Laporan | Isi & Kegunaan |
| :--- | :--- | :--- |
| **1** | **Laporan Rekapitulasi Perlintasan Kendaraan** | Menampilkan daftar kronologis seluruh perlintasan kendaraan sesuai filter periode dan jenis kendaraan. Berguna untuk arsip daftar kendaraan yang masuk/keluar secara menyeluruh. |
| **2** | **Log Kamera Aktif & Mati** | Mencatat riwayat waktu kamera mulai aktif (`AKTIF`), dihentikan operator, atau terputus (`MATI`) beserta keterangannya pada masing-masing jalur. |
| **3** | **Laporan Frekuensi & Plat Unik Per Jalur** | Mengelompokkan data berdasarkan **nomor plat unik** untuk menghitung berapa kali kendaraan yang sama melintas (`x` kali), waktu pertama terlihat, dan terakhir terlihat. Berguna untuk memantau kendaraan yang sering keluar-masuk. |
| **4** | **Laporan Audit Log Teknis Sistem ALPR** | Menyajikan data teknis sistem per baris log: `ID Record`, `Track ID`, timestamp ISO lengkap, distribusi keyakinan (`HIGH/MEDIUM/LOW`), hasil voting OCR, dan nama berkas foto crop. Berguna untuk audit data dan pengecekan teknis operator/IT. |

---

## 4. Tutorial Instalasi & Menjalankan di Komputer Lain

### Prasyarat
- **Python 3.10 – 3.12** (disarankan **Python 3.12**) terpasang dengan `pip` dan `venv`.
- **Git** untuk clone repository.
- File model YOLO11 **`best.pt`** di folder root proyek.

### Langkah 1 — Clone Repository
```bash
git clone https://github.com/dmsfzn/alpr.git
cd alpr
```
*(Opsional)* Jika ingin memakai branch tertentu, misalnya `feat/log-kamera`:
```bash
git checkout feat/log-kamera
```

### Langkah 2 — Buat dan Aktifkan Virtual Environment (`.venv`)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> Jika muncul error execution policy di PowerShell, jalankan sekali:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

**Windows (Command Prompt / CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Langkah 3 — Install Dependensi
Pastikan `.venv` sudah aktif (muncul `(.venv)` di awal baris terminal), lalu jalankan:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Langkah 4 — Konfigurasi File `.env`
Salin file template `.env.example` menjadi `.env`:

**Windows (PowerShell / CMD):**
```powershell
copy .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

Buka `.env` dan sesuaikan nilainya:
```env
FLASK_SECRET_KEY=ganti-dengan-string-acak-yang-aman
HOST=0.0.0.0
PORT=5000
FLASK_DEBUG=false

MODEL_PATH=best.pt
DB_PATH=alpr_database.db
# Perangkat inferensi YOLO & OCR: auto | cpu | cuda:0 | mps
ALPR_DEVICE=auto

ADMIN_USERNAME=admin
ADMIN_PASSWORD=admin123

# Opsional: identitas instansi untuk kop surat laporan
# ALPR_INSTANSI_INDUK=
# ALPR_INSTANSI_NAMA=
# ALPR_INSTANSI_UNIT=
# ALPR_INSTANSI_ALAMAT=
# ALPR_INSTANSI_KONTAK=
# ALPR_INSTANSI_TEMPAT=
```
> **Catatan:**
> - `ALPR_DEVICE=auto` otomatis memakai GPU CUDA (jika tersedia dan paket CUDA terpasang), Apple Silicon MPS, atau fallback ke CPU.
> - `ADMIN_USERNAME` dan `ADMIN_PASSWORD` hanya dipakai saat pertama kali database dibuat (ketika user tersebut belum ada di tabel `users`).
> - Jika file `best.pt` diletakkan di folder lain, ubah `MODEL_PATH` ke path lengkap file model tersebut.
> - Jangan pernah meng-commit `.env` ke GitHub (sudah otomatis diabaikan oleh `.gitignore`).

### Langkah 4b — Percepat Deteksi (pilih sesuai komputer)
`pip install -r requirements.txt` di Windows memasang `torch` versi **CPU**, jadi GPU NVIDIA belum terpakai sebelum langkah ini dilakukan.

**A. Ada GPU NVIDIA RTX**
```powershell
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Hasilnya harus berakhiran `+cu128 True`. RTX seri 50 membutuhkan CUDA 12.8 ke atas.

*(Opsional)* OCR juga bisa memakai GPU. Bila gagal, OCR otomatis kembali ke CPU:
```powershell
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

**B. Tanpa GPU RTX (CPU saja)**
```powershell
pip install openvino
python percepat_model.py
```
Cukup dijalankan sekali. Ulangi setiap kali file model dilatih ulang atau diganti.

Biarkan `ALPR_DEVICE=auto`. Perangkat yang dipakai YOLO dan OCR ditampilkan di terminal saat `python app.py` dijalankan.

### Parameter Percobaan
Semua parameter deteksi, pelacakan, OCR, dan penyimpanan (`ALPR_CONF`, `ALPR_IMGSZ`, `ALPR_TRACKER`, `ALPR_OCR_ENGINE`, dan lainnya) diatur di `.env`. Penjelasannya ada di `.env.example`. Nilai yang aktif ditampilkan di terminal saat aplikasi dijalankan. Bila `ALPR_IMGSZ` diubah, jalankan `percepat_model.py` lagi.

### Langkah 5 — Jalankan Aplikasi
Pastikan `.venv` aktif, lalu jalankan:
```bash
python app.py
```
Atau langsung tanpa aktivasi manual di Windows PowerShell:
```powershell
.\.venv\Scripts\python.exe app.py
```

Buka browser dan akses:
```text
http://localhost:5000
```
Masuk menggunakan akun yang diatur di `.env` (default: **`admin`** / **`admin123`**).

---

## 5. Kustomisasi Logo

Untuk mengganti logo bawaan aplikasi dan kop surat laporan, cukup ganti file gambar berikut dengan format PNG (disarankan rasio persegi 200 × 200 px):
- **Logo Aplikasi (Login & Sidebar):** `static/images/logo_app.png`
- **Logo Kop Surat Laporan:** `static/images/logo_kop.png`

