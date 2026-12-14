"""Koku altında Kenyon hücresi türlerinin tepkisi (sol koku, 3 tohum). Gerçek sinekte γ, α'β' ve αβ KC'lerinin hepsi kokulara yanıt verir (Turner 2008; Lin 2014)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
apl_olcek = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
KOKU = sys.argv[2] if len(sys.argv) > 2 else "eski"
# sirke (Semmelhack & Wang 2009, 3 ppm): DM1, DM4, DP1m "oldukça güçlü"; DM2, VA2, VM2 "değişen derecelerde" (x0.5 varsayım)
YUMAK = {"eski": {"DM1": 1, "DM4": 1, "VA2": 1}, "sirke": {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}}[KOKU]
br = Beyin(3, tohum=4); a = br.a; sel = br.sec
if apl_olcek != 1.0:
    rows = torch.repeat_interleave(torch.arange(br.N, device="cuda"), br.crow[1:] - br.crow[:-1])
    apl = torch.zeros(br.N, dtype=torch.bool, device="cuda"); apl[torch.as_tensor(sel(a.cell_type == "APL"), device="cuda")] = True
    br.val[apl[rows]] *= apl_olcek
foto = sel(a.cell_type == "R1-6")
orn = np.concatenate([sel((a.cell_type == "ORN_" + g) & (a.side == "left")) for g in YUMAK]); oh = np.concatenate([[120 * k] * len(sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g, k in YUMAK.items()])
print("koku:", KOKU, {g: len(sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g in YUMAK})
gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 3), np.float32); R[:len(foto)] = 10; R[len(foto):] = oh[:, None]
br.girdi(gir, R); c = br.calis(2000) / 2.0
print(f"APL çıkışı x{apl_olcek}")
for t in ["KCg-m", "KCg-d", "KCapbp-m", "KCapbp-ap1", "KCapbp-ap2", "KCab", "KCab-p"]:
    v = sel((a.cell_type == t) & (a.side == "left"))
    print(f"  {t:11s} {len(v):5d} nöron | aktif %{100*(c[:, v] > 0).mean():5.1f} | ort {c[:, v].mean():5.2f} Hz | aktiflerde ort {c[:, v][c[:, v] > 0].mean() if (c[:, v] > 0).any() else 0:5.1f} Hz")
kcL = sel((a.cell_class == "Kenyon_Cell") & (a.side == "left")); print(f"  TÜM KC (sol) aktif %{100*(c[:, kcL] > 0).mean():.1f}")
for t in ["MBON12", "MBON27", "MBON03", "MBON14", "MBON11", "MBON01", "MBON04", "MBON13", "MBON18", "APL"]:
    v = sel((a.cell_type == t) & (a.side == "left")); print(f"  {t} {c[:, v].mean():.1f} Hz")
