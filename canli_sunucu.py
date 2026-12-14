"""Canlı sinek sayfası için yerel sunucu (sadece bu bilgisayar: 127.0.0.1:8765).
- Dosyaları sunar.
- POST /kontrol {"kayit": true/false}  -> kayıt aç/kapat
- POST /kontrol {"ortam": {...}}       -> ortamı değiştir (şeker/acı/su yerleri, rüzgâr, ev)
- POST /kontrol {"aclik": 0..1}         -> sineğin açlığını ayarla (0 tok, 1 çok aç)
- POST /kontrol {"dokun": true}        -> sineğin karnına bir kez dokun (0,5 sn)
- POST /kontrol {"dur": true}          -> dünyayı düzgünce durdur (kayıt açıksa önce kapatılır)
- POST /baslat                          -> dünyayı başlat (zaten çalışıyorsa bir şey yapmaz)
Sinek mahallesi (mahalle.html, kod/mahalle.py): aynı komutlar /mahalle/kontrol ve /mahalle/baslat altında;
  dokunma, açlık ve cVA sinek başına: {"dokun": "sinek1"}, {"aclik": 0..1, "sinek": "sinek2"}, {"cva": true, "sinek": "sinek1"}.
Aynı anda tek dünya çalışır (ikisi de bilgisayarı tam kullanıyor).
"""
import http.server, json, os, subprocess, time, threading

ROOT = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(ROOT, "canli")
KONTROL = os.path.join(LIVE, "kontrol.json")
DURUM = os.path.join(LIVE, "durum.json")
PY = os.path.join(ROOT, "venv3d", "Scripts", "python.exe")
SCRIPT = os.path.join(ROOT, "kod", "dunya3.py")
LOG = os.path.join(ROOT, "sonuc", "canli_calisma.txt")
M_KONTROL = os.path.join(LIVE, "mahalle_kontrol.json")
M_DURUM = os.path.join(LIVE, "mahalle_durum.json")
M_SCRIPT = os.path.join(ROOT, "kod", "mahalle.py")
M_LOG = os.path.join(ROOT, "sonuc", "mahalle_calisma.txt")
PROC = None
PROC_M = None
LOCK = threading.Lock()


def read_json(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {}


def write_json(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    for _ in range(20):
        try:
            os.replace(tmp, p); return
        except PermissionError:
            time.sleep(0.02)


def calisiyor(mahalle=False):
    """Dünya çalışıyor mu? (bu sunucunun başlattığı süreç ya da yeni güncellenen durum dosyası)"""
    pr, du = (PROC_M, M_DURUM) if mahalle else (PROC, DURUM)
    if pr is not None and pr.poll() is None:
        return True
    try:
        st = read_json(du)
        return (not st.get("done")) and (time.time() - os.path.getmtime(du) < 20) and not st.get("starting")
    except Exception:
        return False


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def _json(self, obj, code=200):
        out = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):
        global PROC, PROC_M
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self.send_error(400); return
        with LOCK:
            if self.path.startswith("/mahalle/kontrol"):
                cur = read_json(M_KONTROL)
                if "kayit" in body:
                    cur["kayit"] = bool(body["kayit"])
                if body.get("dur"):
                    cur["dur"] = True
                ad = str(body.get("sinek", ""))[:20]
                if "aclik" in body and ad:
                    try:
                        v = max(0.0, min(1.0, float(body["aclik"])))
                        ac = cur.setdefault("aclik", {})
                        ac[ad] = {"v": v, "n": int((ac.get(ad) or {}).get("n", 0)) + 1}
                    except Exception:
                        pass
                if "cva" in body and ad:
                    cur.setdefault("cva", {})[ad] = bool(body["cva"])
                if isinstance(body.get("dokun"), str):
                    dk = cur.setdefault("dokun", {}); k = body["dokun"][:20]
                    dk[k] = int(dk.get(k, 0) or 0) + 1
                if isinstance(body.get("ortam"), dict) and len(json.dumps(body["ortam"])) < 5000:
                    cur["ortam"] = body["ortam"]
                write_json(M_KONTROL, cur)
                self._json(cur); return
            if self.path.startswith("/mahalle/baslat"):
                if calisiyor(True):
                    self._json({"durum": "zaten çalışıyor"}); return
                if calisiyor(False):
                    self._json({"durum": "önce tek sinekli dünyayı durdur"}); return
                ort = read_json(M_KONTROL).get("ortam") or read_json(KONTROL).get("ortam")
                write_json(M_KONTROL, {"ortam": ort} if ort else {})
                write_json(M_DURUM, {"t": 0, "sinekler": [], "done": False, "starting": True, "elapsed": 0,
                                     "kayit": False, "kayit_dosya": None})
                logf = open(M_LOG, "w", encoding="utf-8")
                PROC_M = subprocess.Popen([PY, "-I", M_SCRIPT], cwd=os.path.dirname(M_SCRIPT),
                                          stdout=logf, stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self._json({"durum": "başlatıldı"}); return
            if self.path.startswith("/kontrol"):
                cur = read_json(KONTROL)
                if "kayit" in body:
                    cur["kayit"] = bool(body["kayit"])
                if body.get("dur"):
                    cur["dur"] = True
                if "aclik" in body:
                    try:
                        v = max(0.0, min(1.0, float(body["aclik"])))
                        cur["aclik"] = {"v": v, "n": int((cur.get("aclik") or {}).get("n", 0)) + 1}
                    except Exception:
                        pass
                if body.get("dokun"):
                    cur["dokun"] = int(cur.get("dokun", 0) or 0) + 1
                if isinstance(body.get("ortam"), dict) and len(json.dumps(body["ortam"])) < 5000:
                    cur["ortam"] = body["ortam"]
                write_json(KONTROL, cur)
                self._json(cur); return
            if self.path.startswith("/baslat"):
                if calisiyor():
                    self._json({"durum": "zaten çalışıyor"}); return
                if calisiyor(True):
                    self._json({"durum": "önce sinek mahallesini durdur"}); return
                ort = read_json(KONTROL).get("ortam")
                write_json(KONTROL, {"ortam": ort} if ort else {})
                write_json(DURUM, {"t": 0, "run_s": 0, "mode": "dur", "status": "Beyin kuruluyor (1-2 dakika sürer)…",
                                   "R": {}, "fired": [], "motor": [], "stim": [], "nfired": 0, "done": False,
                                   "starting": True, "elapsed": 0, "kayit": False, "kayit_dosya": None})
                logf = open(LOG, "w", encoding="utf-8")
                PROC = subprocess.Popen([PY, "-I", SCRIPT], cwd=os.path.dirname(SCRIPT),
                                        stdout=logf, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self._json({"durum": "başlatıldı"}); return
        self.send_error(404)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
