import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin, BASE
from esitlik_ortak import girdi_ates
br = Beyin(1, sigma=0.0)
a = br.a; sug = br.sec((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"))
st, ix = girdi_ates(len(sug))
c = np.zeros(br.N, np.int64); ev = []
by = {}
for s, i in zip(st, ix): by.setdefault(int(s), []).append(int(i))
for k in range(5000):
    p = np.zeros(len(sug), np.float32); 
    if k in by: p[by[k]] = 1.0 / (0.1 / 1000)   # olasılık 1
    br.girdi(sug, p)
    cc = br.calis(0.1)[0]; c += cc
    for n in np.nonzero(cc)[0]: ev.append((n, k))
np.save(os.path.join(BASE, "sonuc", "esitlik_gpu.npy"), c)
np.save(os.path.join(BASE, "sonuc", "esitlik_gpu_ilk.npy"), np.array(ev).T)
print("gpu toplam ateşleme", c.sum())
