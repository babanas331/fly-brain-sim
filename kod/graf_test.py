import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
res = {}
for graf in [False, True]:
    br = Beyin(2, sigma=0.0, graf=graf)
    sug = br.sec((br.a.cell_class == "gustatory") & (br.a.cell_sub_class == "sugar"))
    r = np.zeros((len(sug), 2), np.float32); r[:, 0] = 10000; r[::3, 1] = 10000      # olasılık 1: rastgelelik yok
    br.girdi(sug, r)
    c = br.calis(50) + br.calis(173.3) + br.calis(200)        # hizasız parçalar da denensin
    res[graf] = c; print("graf" if graf else "doğrudan", "toplam", c.sum(axis=1))
print("aynı mı:", np.array_equal(res[False], res[True]))
