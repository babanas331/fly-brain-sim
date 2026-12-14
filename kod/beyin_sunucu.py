"""Beyin sunucusu (ekran kartı, venvgpu): mahalledeki bütün sineklerin beyinlerini birlikte çalıştırır.
Dünya (venv3d) bu sunucuya yerel bağlantıyla (127.0.0.1) duyu girdilerini yollar, ateşleme sayılarını alır.
Kullanım: beyin_sunucu.py <port> <sinek_sayisi> [gurultu_mV] [tohum]"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from multiprocessing.connection import Listener
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin

port, B = int(sys.argv[1]), int(sys.argv[2])
sigma = float(sys.argv[3]) if len(sys.argv) > 3 else 1.75
tohum = int(sys.argv[4]) if len(sys.argv) > 4 else 0
br = Beyin(n_sinek=B, sigma=sigma, tohum=tohum)
print(f"beyin sunucusu hazır: {B} sinek, {br.N} nöron, port {port}", flush=True)
with Listener(("127.0.0.1", port), authkey=b"sinek-mahallesi") as ls:
    with ls.accept() as c:
        c.send_bytes(json.dumps({"N": br.N, "B": B}).encode())
        M = 0
        while True:
            m = json.loads(c.recv_bytes())
            if m["komut"] == "girdi":                      # hangi nöronlar duyu girdisi alacak
                ix = np.array(m["noronlar"], dtype=np.int64); M = len(ix)
                br.girdi(ix, np.zeros((M, B), np.float32)); c.send_bytes(b"tamam")
            elif m["komut"] == "calis":                    # hızlar (M x B, Hz) gelir, ateşleme sayıları (B x N) gider
                r = np.frombuffer(c.recv_bytes(), dtype=np.float32).reshape(M, B)
                br.girdi(br.girdi_ix.cpu().numpy(), r)
                cnt = br.calis(float(m["ms"]))
                c.send_bytes(np.minimum(cnt, 255).astype(np.uint8).tobytes())
            elif m["komut"] == "bitir":
                break
print("beyin sunucusu kapandı", flush=True)
