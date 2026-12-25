"""Perantara RTSP lokal untuk kamera yang menawarkan Digest MD5 + SHA-256 sekaligus.

FFmpeg/OpenCV hanya bisa Digest MD5, tapi memakai tawaran Digest TERAKHIR dari kamera.
Kalau yang terakhir SHA-256, login tidak dikirim dan hasilnya "401 Unauthorized".
Perantara ini membuang tawaran selain MD5 dari balasan 401. Data lain diteruskan utuh.

Pakai:  url_lokal = rtsp_proxy.local_url("rtsp://user:pass@kamera:554/path")
"""
import re
import socket
import threading

_ports = {}
_lock = threading.Lock()


def _is_md5(challenge):
    if not challenge.lower().startswith("digest "):
        return False
    m = re.search(r'algorithm="?([\w-]+)', challenge, re.I)
    return m is None or m[1].upper() == "MD5"


def _filter_401(head):
    """Sisakan hanya tawaran Digest MD5, kalau kamera memang menawarkannya."""
    lines, md5 = [], None
    for line in head.decode("latin1").split("\r\n"):
        key, _, value = line.partition(":")
        if key.strip().lower() != "www-authenticate":
            lines.append(line)
            continue
        for part in re.split(r",\s*(?=(?:Digest|Basic)\s)", value.strip(), flags=re.I):
            if md5 is None and _is_md5(part):
                md5 = part
    if md5 is None:
        return head
    lines.insert(1, "WWW-Authenticate: " + md5)
    return "\r\n".join(lines).encode("latin1")


def _close(*socks):
    for s in socks:
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        s.close()


def _client_to_camera(client, camera):
    try:
        while data := client.recv(65536):
            camera.sendall(data)
    except OSError:
        pass
    finally:
        _close(client, camera)


def _camera_to_client(camera, client):
    buf = bytearray()

    def fill(n):
        while len(buf) < n:
            data = camera.recv(65536)
            if not data:
                raise ConnectionError
            buf.extend(data)

    def forward(n):
        fill(n)
        client.sendall(buf[:n])
        del buf[:n]

    try:
        while True:
            fill(4)
            if buf[0] == 0x24:                       # paket video/audio: $ kanal panjang(2)
                forward(4 + int.from_bytes(buf[2:4], "big"))
                continue
            while (end := buf.find(b"\r\n\r\n")) < 0:
                if len(buf) > 65536:
                    raise ConnectionError
                fill(len(buf) + 1)
            head = bytes(buf[:end])
            del buf[:end + 4]
            length = re.search(rb"\r\ncontent-length:\s*(\d+)", head, re.I)
            if re.match(rb"RTSP/\d\.\d 401", head):
                head = _filter_401(head)
            client.sendall(head + b"\r\n\r\n")
            if length and int(length[1]):
                forward(int(length[1]))
    except OSError:
        pass
    finally:
        _close(client, camera)


def _handle(client, address):
    try:
        camera = socket.create_connection(address, timeout=8)
        camera.settimeout(None)
    except OSError as e:
        print(f"[rtsp_proxy] kamera tidak terjangkau: {type(e).__name__}")
        client.close()
        return
    threading.Thread(target=_client_to_camera, args=(client, camera), daemon=True).start()
    _camera_to_client(camera, client)


def _serve(server, address):
    while True:
        client, _ = server.accept()
        threading.Thread(target=_handle, args=(client, address), daemon=True).start()


def local_url(url):
    """Ubah URL kamera menjadi URL lokal yang lewat perantara. Selain rtsp:// dikembalikan apa adanya."""
    m = re.match(r"rtsp://(?:([^/?#]*)@)?([^/?#@:\[\]]+)(?::(\d+))?([/?].*)?$", url, re.I)
    if not m:
        return url
    userinfo, host, port, path = m[1], m[2], int(m[3] or 554), m[4] or ""
    with _lock:
        local = _ports.get((host, port))
        if local is None:
            server = socket.create_server(("127.0.0.1", 0))   # hanya bisa diakses dari komputer ini
            local = _ports[(host, port)] = server.getsockname()[1]
            threading.Thread(target=_serve, args=(server, (host, port)), daemon=True).start()
    login = f"{userinfo}@" if userinfo else ""
    return f"rtsp://{login}127.0.0.1:{local}{path}"
