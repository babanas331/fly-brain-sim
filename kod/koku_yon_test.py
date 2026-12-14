"""Eski (3 yumak) ve yeni (sirke: 6 yumak, Semmelhack & Wang 2009) koku girdisiyle: sola koku -> dönme/ileri nöronları. 6 tekrar."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
Y = {"eski": {"DM1": 1, "DM4": 1, "VA2": 1}, "sirke": {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}}
br = Beyin(12, tohum=7); a = br.a; sel = br.sec
foto = sel(a.cell_type == "R1-6")
parca = [(g, k, sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g in set(Y["eski"]) | set(Y["sirke"]) for k in [0]]
orn = np.concatenate([p[2] for p in parca]); gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 12), np.float32); R[:len(foto)] = 10
o = len(foto)
for g, _, v in parca:
    R[o:o + len(v), :6] = 120 * Y["eski"].get(g, 0); R[o:o + len(v), 6:] = 120 * Y["sirke"].get(g, 0); o += len(v)
br.girdi(gir, R); c = br.calis(1500) / 1.5
O = {"ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"])), "sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
     "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")), "yeme": sel((a.super_class == "motor") & a.cell_sub_class.isin(["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"])), "kaçış": sel(a.cell_type == "DNp01")}
for ad, sl in [("eski (DM1/DM4/VA2)", slice(0, 6)), ("sirke (6 yumak)", slice(6, 12))]:
    r = {k: c[sl][:, v].mean(1) for k, v in O.items()}
    print(f"[{ad:20s}] ileri {r['ileri'].mean():5.1f} | sol-sağ dönme {np.mean(r['sol'] - r['sağ']):+5.1f} (tekrarlar {np.round(r['sol'] - r['sağ'], 1).tolist()}) | yeme {r['yeme'].mean():.2f} | kaçış {r['kaçış'].mean():.2f} | >200Hz {int((c[sl] > 200).sum(1).mean())}")
