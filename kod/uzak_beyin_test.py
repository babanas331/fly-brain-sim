import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uzak_beyin import UzakBeyin, BASE
comp = pd.read_csv(os.path.join(BASE, "model", "Completeness_783.csv"), index_col=0)
a = pd.read_csv(os.path.join(BASE, "veri", "neuron_annotations.tsv"), sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}; a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
sel = lambda m: np.sort(a.loc[m, "bi"].values.astype(int))
foto = sel(a.cell_type == "R1-6"); sug = sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"))
feed = sel((a.super_class == "motor") & a.cell_sub_class.isin(["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]))
t = time.time(); br = UzakBeyin(2); print(f"bağlandı ({time.time()-t:.0f} sn), N={br.N}", flush=True)
gir = np.concatenate([foto, sug]); br.girdi_noronlari(gir)
r = np.zeros((len(gir), 2), np.float32); r[:len(foto)] = 10; r[len(foto):, 1] = 150     # sadece 2. sineğe şeker
tot = np.zeros((2, br.N)); t = time.time()
for k in range(50): tot += br.calis(r, 20)
d = time.time() - t
print(f"1 sn sinek zamanı {d:.1f} sn sürdü | yeme kası: sinek1 {tot[0, feed].mean():.1f} Hz, sinek2 (şekerde) {tot[1, feed].mean():.1f} Hz", flush=True)
br.kapat()
