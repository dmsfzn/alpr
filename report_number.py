"""
Penomoran laporan ALPR.

Nomor urut dihitung per kode laporan per bulan, dan kembali ke 1 setiap awal bulan.
Nomor baru diambil (dipakai) saat operator menekan Unduh PDF.
Pratinjau hanya mengintip nomor berikutnya tanpa memakainya.

Contoh nomor: 3/20/12/RKP-RANMOR/XII/2026
              ^  ^  ^  ^          ^   ^
              |  |  |  kode       |   tahun
              |  |  bulan         bulan (romawi)
              |  tanggal
              urutan laporan bulan ini

Pemasangan di web_dual_alpr.py (setelah `app` dan `DB_PATH` dibuat):

    from report_number import init_report_number
    init_report_number(app, DB_PATH)

Rute /api/... di bawah ini ikut terlindungi oleh pengecekan login yang sudah ada.
"""
import re
import sqlite3
from datetime import datetime

from flask import jsonify, request, session

# Ubah di sini kalau susunan nomor perlu diganti.
NUMBER_FORMAT = "{seq}/{tanggal:02d}/{bulan:02d}/{kode}/{romawi}/{tahun}"

ROMAWI = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
KODE_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9-]{1,23}$")


def format_number(seq, kode, when):
    return NUMBER_FORMAT.format(
        seq=seq, tanggal=when.day, bulan=when.month,
        kode=kode, romawi=ROMAWI[when.month - 1], tahun=when.year,
    )


def init_report_number(app, db_path):
    def connect():
        # isolation_level=None: transaksi diatur manual (BEGIN IMMEDIATE) supaya
        # dua operator yang mengunduh bersamaan tidak mendapat nomor yang sama.
        conn = sqlite3.connect(db_path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    conn = connect()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS report_counter (
            kode     TEXT    NOT NULL,
            tahun    INTEGER NOT NULL,
            bulan    INTEGER NOT NULL,
            last_seq INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (kode, tahun, bulan)
        );
        CREATE TABLE IF NOT EXISTS report_number_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            nomor      TEXT    NOT NULL,
            kode       TEXT    NOT NULL,
            seq        INTEGER NOT NULL,
            dibuat     TEXT    NOT NULL,
            pengguna   TEXT
        );
    """)
    conn.close()

    def read_kode(raw):
        kode = (raw or "").strip().upper()
        if not KODE_PATTERN.match(kode):
            return None
        return kode

    @app.route("/api/report-number/next", methods=["GET"])
    def report_number_peek():
        """Nomor yang AKAN dipakai berikutnya (tidak memakai nomor)."""
        kode = read_kode(request.args.get("kode"))
        if not kode:
            return jsonify({"status": "error", "message": "Kode laporan tidak valid."}), 400
        now = datetime.now()
        conn = connect()
        try:
            row = conn.execute(
                "SELECT last_seq FROM report_counter WHERE kode=? AND tahun=? AND bulan=?",
                (kode, now.year, now.month),
            ).fetchone()
        finally:
            conn.close()
        seq = (row["last_seq"] if row else 0) + 1
        return jsonify({"status": "ok", "seq": seq, "nomor": format_number(seq, kode, now), "dipakai": False})

    @app.route("/api/report-number", methods=["POST"])
    def report_number_take():
        """Pakai nomor berikutnya. Dipanggil saat Unduh PDF."""
        data = request.get_json(silent=True) or {}
        kode = read_kode(data.get("kode"))
        if not kode:
            return jsonify({"status": "error", "message": "Kode laporan tidak valid."}), 400
        now = datetime.now()
        conn = connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT INTO report_counter (kode, tahun, bulan, last_seq) VALUES (?, ?, ?, 1)
                   ON CONFLICT (kode, tahun, bulan) DO UPDATE SET last_seq = last_seq + 1""",
                (kode, now.year, now.month),
            )
            seq = conn.execute(
                "SELECT last_seq FROM report_counter WHERE kode=? AND tahun=? AND bulan=?",
                (kode, now.year, now.month),
            ).fetchone()["last_seq"]
            nomor = format_number(seq, kode, now)
            conn.execute(
                "INSERT INTO report_number_log (nomor, kode, seq, dibuat, pengguna) VALUES (?, ?, ?, ?, ?)",
                (nomor, kode, seq, now.strftime("%Y-%m-%d %H:%M:%S"), session.get("user")),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return jsonify({"status": "ok", "seq": seq, "nomor": nomor, "dipakai": True})
