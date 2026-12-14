import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Meyve sineği beyni simülasyonu (Shiu ve ark. 2024 modeli, FlyWire 783).
Kullanım: python -I simule.py <deney_adi> <sure_ms>
Deneyler: seker, aci, su, temizlenme
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, _os.path.join(_KOK, r"model"))
import numpy as np
import pandas as pd
from brian2 import ms, prefs

import model

BASE = _KOK
PATH_COMP = BASE + r"\model\Completeness_783.csv"
PATH_CON = BASE + r"\model\Connectivity_783.parquet"
if len(sys.argv) > 3 and sys.argv[3] == "duzeltilmis":
    PATH_CON = BASE + r"\model\Connectivity_783_duzeltilmis.parquet"
SUFFIX = "_duz" if PATH_CON.endswith("duzeltilmis.parquet") else ""

name = sys.argv[1]
t_ms = float(sys.argv[2])

prefs.codegen.target = "cython"

comp = pd.read_csv(PATH_COMP, index_col=0)
id2i = {int(j): i for i, j in enumerate(comp.index.values)}
a = pd.read_csv(BASE + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)

SECIMLER = {
    "seker": (a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"),
    "aci": (a.cell_class == "gustatory") & (a.cell_sub_class == "bitter"),
    "su": (a.cell_class == "gustatory") & (a.cell_sub_class == "water"),
    "temizlenme": (a.cell_class == "mechanosensory") & (a.cell_sub_class == "grooming"),
    "ses": (a.cell_class == "mechanosensory") & (a.cell_sub_class == "auditory"),
    "ruzgar": (a.cell_class == "mechanosensory") & (a.cell_sub_class == "wind_gravity"),
}
if name == "rastgele":  # kontrol: rastgele 32 nöron (aynı sayıda), sabit tohum
    rng = np.random.default_rng(7)
    roots = [int(r) for r in rng.choice(a.root_id.values[a.root_id.isin(list(id2i.keys()))], 32, replace=False)]
else:
    roots = [int(r) for r in a.loc[SECIMLER[name], "root_id"] if int(r) in id2i]
exc = [id2i[r] for r in roots]
print(f"{name}: {len(exc)} nöron uyarılıyor, süre {t_ms} ms", flush=True)

params = dict(model.default_params)
params["t_run"] = t_ms * ms

t0 = time.time()
spk = model.run_trial(exc, [], [], PATH_COMP, PATH_CON, params)
print(f"bitti, {time.time() - t0:.0f} sn, ateşlenen nöron sayısı: {len(spk)}", flush=True)

neuron, tms = [], []
for k, v in spk.items():
    neuron.extend([int(k)] * len(v))
    tms.extend([float(x) * 1000.0 for x in v])
np.savez_compressed(
    BASE + rf"\sonuc\{name}_{int(t_ms)}ms{SUFFIX}.npz",
    neuron=np.array(neuron, dtype=np.int32),
    time_ms=np.array(tms, dtype=np.float32),
    stim=np.array(exc, dtype=np.int32),
)
print("kaydedildi", len(neuron), "ateş", flush=True)
