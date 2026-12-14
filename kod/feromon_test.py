"""Feromon nöronlarına girdi verince beyin ne yapıyor? (ekran kartı beyni = Brian2 modeli; gürültü 1.75, ışık 10 Hz)
ORN_D (Or69a): dişi feromonu (Z)-4-undecenal (Lebreton ve ark. 2017).  ORN_DA1 (Or67d) + ORN_DL3 (Or65a): cVA (Kurtovic 2007; van der Goes van Naters & Carlson 2007)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
KOS = [("ışık", {}), ("Z4-11Al 30 Hz", {"D": 30}), ("Z4-11Al 60 Hz", {"D": 60}), ("Z4-11Al 100 Hz", {"D": 100}),
       ("Z4-11Al sadece sol 60", {"DL": 60}), ("cVA 30 Hz", {"cva": 30}), ("cVA 60 Hz", {"cva": 60}), ("cVA 100 Hz", {"cva": 100})]
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
for tohum in [1, 2, 3]:
    br = Beyin(len(KOS), tohum=tohum); a = br.a; sel = br.sec
    G = {"foto": sel(a.cell_type == "R1-6"), "D": sel(a.cell_type == "ORN_D"), "DL": sel((a.cell_type == "ORN_D") & (a.side == "left")),
         "cva": sel(a.cell_type.isin(["ORN_DA1", "ORN_DL3"]))}
    gir = np.unique(np.concatenate(list(G.values()))); pos = {b: i for i, b in enumerate(gir)}
    R = np.zeros((len(gir), len(KOS)), np.float32); R[[pos[b] for b in G["foto"]], :] = 10
    for c, (_, d) in enumerate(KOS):
        for k, hz in d.items(): R[[pos[b] for b in G[k]], c] = hz
    br.girdi(gir, R)
    O = {t: sel(a.cell_type == t) for t in ["DNg100", "DNg97", "DNb08", "DNp09", "MDN", "DNp01"]}
    O["sol"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")); O["sağ"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right"))
    O["yeme"] = sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED))
    c = br.calis(2000) / 2.0
    print(f"--- tohum {tohum}", flush=True)
    for i, (ad, _) in enumerate(KOS):
        r = {t: c[i, v].mean() for t, v in O.items()}
        ileri = max(r[t] for t in ["DNg100", "DNg97", "DNb08", "DNp09"])
        print(f"[{ad:22s}] ileri(maks) {ileri:5.1f} | DNb08 {r['DNb08']:4.1f} DNg100 {r['DNg100']:4.1f} DNg97 {r['DNg97']:4.1f} | sol {r['sol']:4.1f} sağ {r['sağ']:4.1f} | MDN {r['MDN']:.1f} kaçış {r['DNp01']:.1f} yeme {r['yeme']:.2f} | >200Hz {int((c[i] > 200).sum())}", flush=True)
    del br
