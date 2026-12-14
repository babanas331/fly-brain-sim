import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
for B in [int(x) for x in sys.argv[1].split(",")]:
    br = Beyin(B); foto = br.sec(br.a.cell_type == "R1-6"); br.girdi(foto, np.full(len(foto), 10.0))
    br.calis(20); torch.cuda.synchronize(); t = time.time(); br.calis(200); torch.cuda.synchronize(); d = (time.time() - t) / 0.2
    print(f"{B} sinek: 1 sinek-saniyesi = {d:.1f} sn (sinek başına {d/B:.1f} sn)", flush=True)
    del br; torch.cuda.empty_cache()
