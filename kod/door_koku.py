"""Gerçek koku verisinden (DoOR 2.0, Münch & Galizia 2016; veri/door/) bir kokunun koku yumaklarına göre ORN hızları.
DoOR değerleri 0-1 arası (alıcılar arası ortak ölçek); kendiliğinden ateşleme satırı (SFR) çıkarılır, eksiye düşen (baskılama)
sıfırlanır (modelde ORN'lerin dinlenme ateşlemesi yok). Hız = değer x TEPE_HZ (varsayım: modeldeki ORN tavanı 150 Hz).
Sadece yetişkin sinekte tek yumağa giden alıcılar kullanılır (larva alıcıları ve çoklu-yumak ac1/ac2 atlanır)."""
import os
import numpy as np, pandas as pd
from gpu_beyin import BASE
TEPE_HZ = 150.0
D = os.path.join(BASE, "veri", "door")


def koku_yumak(ad, esik=0.02):
    M = pd.read_csv(os.path.join(D, "door_response_matrix.csv"), sep=";")
    od = pd.read_csv(os.path.join(D, "odor.csv"), sep=";")
    mp = pd.read_csv(os.path.join(D, "door_mappings.csv"), sep=";")
    k = od.loc[od.Name.fillna("").str.lower() == ad.lower(), "InChIKey"]
    if len(k) == 0: raise KeyError(ad)
    s = (M.loc[k.values[0]] - M.loc["SFR"].fillna(0)).dropna()
    g = mp.set_index("receptor")
    out = {}
    for rc, v in s.items():
        if rc not in g.index or g.loc[rc, "adult"] is not True and str(g.loc[rc, "adult"]) != "True": continue
        gl = g.loc[rc, "code"] if isinstance(g.loc[rc, "code"], str) else g.loc[rc, "glomerulus"]
        if not isinstance(gl, str) or "+" in gl or v <= esik: continue
        out[gl] = max(out.get(gl, 0.0), float(v) * TEPE_HZ)
    return out
