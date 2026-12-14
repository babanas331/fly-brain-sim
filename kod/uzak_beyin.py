import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Dünya tarafı (venv3d): ekran kartındaki beyin sunucusuna bağlanır. Beyin(n) ile aynı kullanım: girdi(), calis()."""
import os, sys, json, time, subprocess, socket
import numpy as np
from multiprocessing.connection import Client

BASE = _KOK
PY_GPU = os.path.join(BASE, "venvgpu", "Scripts", "python.exe")


def _bos_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class UzakBeyin:
    def __init__(self, n_sinek, gurultu_mv=1.75, log=None, tohum=0):
        self.B = n_sinek; port = _bos_port()
        self.proc = subprocess.Popen([PY_GPU, "-I", os.path.join(BASE, "kod", "beyin_sunucu.py"), str(port), str(n_sinek), str(gurultu_mv), str(tohum)],
                                     stdout=log or subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(600):                                  # beyin kurulumu ~10-20 sn
            if self.proc.poll() is not None: raise RuntimeError("beyin sunucusu açılamadı")
            try:
                self.c = Client(("127.0.0.1", port), authkey=b"sinek-mahallesi"); break
            except (ConnectionRefusedError, OSError):
                time.sleep(0.25)
        else:
            raise RuntimeError("beyin sunucusuna bağlanılamadı")
        self.N = json.loads(self.c.recv_bytes())["N"]; self.M = 0

    def girdi_noronlari(self, noronlar):
        self.M = len(noronlar)
        self.c.send_bytes(json.dumps({"komut": "girdi", "noronlar": [int(x) for x in noronlar]}).encode())
        assert self.c.recv_bytes() == b"tamam"

    def calis(self, hizlar, ms):
        """hizlar: (M, B) Hz -> ateşleme sayıları (B, N)"""
        self.c.send_bytes(json.dumps({"komut": "calis", "ms": ms}).encode())
        self.c.send_bytes(np.ascontiguousarray(hizlar, dtype=np.float32).tobytes())
        return np.frombuffer(self.c.recv_bytes(), dtype=np.uint8).reshape(self.B, self.N)

    def kapat(self):
        try:
            self.c.send_bytes(json.dumps({"komut": "bitir"}).encode()); self.c.close()
        except Exception:
            pass
        try: self.proc.wait(10)
        except Exception: self.proc.kill()
