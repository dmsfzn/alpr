# Dokumentasi Sistem Monitoring ALPR Dual-Camera

Aplikasi web **Automatic License Plate Recognition (ALPR)** berbasis **Flask, YOLO11, dan Multi-Engine OCR** untuk memantau **2 kamera RTSP secara bersamaan** (Jalur Motor & Jalur Mobil), membaca plat nomor kendaraan secara otomatis, menyimpan hasil ke database SQLite, serta mencetak laporan resmi dalam format PDF.

---

## 1. Struktur File Utama

| File / Folder | Fungsi |
| :--- | :--- |
| `app.py` | Server web Flask utama (autentikasi login, worker kamera RTSP, MJPEG stream, API, dan manajemen SQLite). |
| `plate_infer.py` | Modul deteksi & tracking plat nomor menggunakan **YOLO11** (`best.pt`) dan **ByteTrack/BoT-SORT** untuk memilih crop plat terbaik. |
| `plate_ocr.py` | Modul pembacaan teks plat menggunakan voting **fast-plate-ocr** + **RapidOCR** beserta normalisasi format plat Indonesia. |
| `templates/login.html` | Halaman login sebelum masuk ke sistem. |
| `templates/index.html` | **Form 1 — Live Camera Monitoring**: menampilkan 2 layar live RTSP (Kamera 1 Motor & Kamera 2 Mobil) beserta ringkasan singkat hasil deteksi terbaru. |
| `templates/reports.html` | **Form 2 — Hasil Deteksi & Laporan**: memisahkan tabel hasil Kamera 1 (Motor) dan Kamera 2 (Mobil), filter periode/kendaraan, serta generator laporan PDF/cetak. |
| `templates/_sidebar.html` | Sidebar navigasi yang dapat disembunyikan dan dimunculkan (*collapsible*) untuk berpindah antar form. |
| `static/images/` | Folder penyimpanan logo aplikasi (`logo_app.png`) dan logo kop surat laporan (`logo_kop.png`). |
| `alpr_database.db` | Database SQLite otomatis yang menyimpan tabel `users` (akun login) dan `log_plat` (riwayat deteksi plat). |
| `plate_out/` | Folder penyimpanan gambar potongan plat (*crop*) hasil tangkapan kamera. |

---

## 2. Alur Kerja Sistem

1. **Autentikasi Login**: Pengguna wajib masuk melalui `/login` sebelum mengakses live kamera, data plat, maupun laporan.
2. **Dual Live RTSP Streaming**:
   - **Kamera 1** dikhususkan untuk **Jalur Motor** (`jenis_kendaraan = 'motor'`).
   - **Kamera 2** dikhususkan untuk **Jalur Mobil** (`jenis_kendaraan = 'mobil'`).
   - Kedua kamera berjalan di *background thread* terpisah agar streaming tetap lancar.
3. **Deteksi, Tracking & OCR**:
   - Saat kendaraan melintas, `plate_infer.py` melacak kotak plat nomor dan mengambil beberapa *crop* terbaik.
   - Setelah plat selesai melintas, `plate_ocr.py` membaca teks melalui voting dua mesin OCR secara asinkron.
   - Plat yang lolos format plat nomor Indonesia otomatis disimpan ke `alpr_database.db` (dilengkapi proteksi *anti-spam* 8 detik agar kendaraan yang berhenti tidak tercatat berulang).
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

### B. 5 Jenis Laporan Rekapitulasi (Sesuai Filter)
Dapat dibuat melalui tombol **`Buat Laporan Sesuai Filter`** dengan kombinasi filter **Range Tanggal** (*Hari Ini*, *7 Hari Terakhir*, *Semua*, atau pilih tanggal manual), **Opsi Kendaraan** (*Semua*, *Motor Saja*, atau *Mobil Saja*), dan **Pencarian Nomor Plat**:

| No | Nama Laporan | Isi & Kegunaan |
| :--- | :--- | :--- |
| **1** | **Laporan Rekapitulasi Perlintasan Kendaraan** | Menampilkan daftar kronologis seluruh perlintasan kendaraan sesuai filter periode dan jenis kendaraan. Berguna untuk arsip daftar kendaraan yang masuk/keluar secara menyeluruh. |
| **2** | **Laporan Kendaraan Tervalidasi Tinggi (HIGH)** | Menyaring dan menampilkan hanya kendaraan dengan tingkat keyakinan pembacaan OCR `HIGH` beserta persentase akurasinya. Berguna untuk pelaporan atau verifikasi dengan tingkat kepastian data paling tinggi. |
| **3** | **Laporan Rekapitulasi Harian Per Tanggal** | Mengelompokkan data **per tanggal** dan menghitung jumlah Motor, jumlah Mobil, jumlah HIGH, total perlintasan per hari, serta rata-rata harian. Berguna untuk melihat tren volume lalu lintas harian. |
| **4** | **Laporan Frekuensi & Plat Unik Per Jalur** | Mengelompokkan data berdasarkan **nomor plat unik** untuk menghitung berapa kali kendaraan yang sama melintas (`x` kali), waktu pertama terlihat, dan terakhir terlihat. Berguna untuk memantau kendaraan yang sering keluar-masuk. |
| **5** | **Laporan Audit Log Teknis Sistem ALPR** | Menyajikan data teknis sistem per baris log: `ID Record`, `Track ID`, timestamp ISO lengkap, distribusi keyakinan (`HIGH/MEDIUM/LOW`), hasil voting OCR, dan nama berkas foto crop. Berguna untuk audit data dan pengecekan teknis operator/IT. |

---

## 4. Cara Menjalankan & Kredensial Default

1. Pastikan model YOLO11 `best.pt` tersedia di direktori aplikasi (`d:\map\best.pt`).
2. Jalankan server web melalui terminal:
   ```bash
   python app.py
   ```
3. Buka browser dan akses:
   ```text
   http://localhost:5000
   ```
4. Masuk menggunakan akun default:
   - **Username:** `admin`
   - **Password:** `admin123`

---

## 5. Kustomisasi Logo

Untuk mengganti logo bawaan aplikasi dan kop surat laporan, cukup ganti file gambar berikut dengan format PNG (disarankan rasio persegi 200 × 200 px):
- **Logo Aplikasi (Login & Sidebar):** `static/images/logo_app.png`
- **Logo Kop Surat Laporan:** `static/images/logo_kop.png`

