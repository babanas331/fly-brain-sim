import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Hafıza çıkış nöronları (MBON) hareket nöronlarına ulaşabiliyor mu? Her MBON türünü doğrudan uyar (sadece sol taraftaki
kopyalar, 80 Hz Poisson), ileri/dönme/geri nöronlarındaki değişimi ölç. Gerçek sinekte MBON uyarımı yaklaşma/kaçınma yaptırır (Aso ve ark. 2014)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
import pandas as pd
a0 = pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"), sep="\t", low_memory=False)
comp = pd.read_csv(_os.path.join(_KOK, r"model\Completeness_783.csv"), index_col=0)
a0 = a0[a0.root_id.isin(set(comp.index))]
TUR = sorted(a0.loc[a0.cell_class == "MBON", "cell_type"].unique())
KOS = ["kontrol"] + TUR
br = Beyin(len(KOS), tohum=int(sys.argv[1]) if len(sys.argv) > 1 else 1); a = br.a; sel = br.sec
foto = sel(a.cell_type == "R1-6")
hedef = {t: sel((a.cell_type == t) & (a.side == "left")) for t in TUR}
gir = np.unique(np.concatenate([foto] + [v for v in hedef.values() if len(v)])); pos = {b: i for i, b in enumerate(gir)}
R = np.zeros((len(gir), len(KOS)), np.float32); R[[pos[b] for b in foto], :] = 10
for c, t in enumerate(KOS[1:], 1):
    R[[pos[b] for b in hedef[t]], c] = 80
br.girdi(gir, R)
O = {"ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"])), "sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
     "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")), "MDN": sel(a.cell_type == "MDN"), "kaçış": sel(a.cell_type == "DNp01")}
nt = a.set_index("cell_type").top_nt.groupby(level=0).agg(lambda x: x.mode().iat[0] if len(x.mode()) else "?")
c = br.calis(2000) / 2.0
k = {n: c[0, v].mean() for n, v in O.items()}
print(f"kontrol: ileri {k['ileri']:.1f} sol {k['sol']:.1f} sağ {k['sağ']:.1f} MDN {k['MDN']:.1f}", flush=True)
rows = []
for i, t in enumerate(KOS[1:], 1):
    r = {n: c[i, v].mean() for n, v in O.items()}
    rows.append((t, nt.get(t, "?"), len(hedef[t]), c[i, hedef[t]].mean() if len(hedef[t]) else 0, r["ileri"] - k["ileri"], (r["sol"] - r["sağ"]) - (k["sol"] - k["sağ"]), r["MDN"] - k["MDN"]))
df = pd.DataFrame(rows, columns=["MBON", "nt", "n_sol", "MBON_Hz", "d_ileri", "d_solsag", "d_MDN"]).round(1)
df["etki"] = df[["d_ileri", "d_solsag", "d_MDN"]].abs().max(1)
print(df.sort_values("etki", ascending=False).to_string(index=False), flush=True)
