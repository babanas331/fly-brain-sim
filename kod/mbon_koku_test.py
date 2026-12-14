"""Koku, hafıza çıkış nöronlarını (MBON) ne kadar ateşletiyor? Sola meyve kokusu 120 Hz, 3 tohum; tür ve taraf başına hız."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
br = Beyin(6, tohum=4); a = br.a; sel = br.sec
foto = sel(a.cell_type == "R1-6"); orn = sel(a.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"]) & (a.side == "left"))
gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 6), np.float32); R[:len(foto)] = 10; R[len(foto):, 3:] = 120   # 0-2 kokusuz, 3-5 sola koku
br.girdi(gir, R); c = br.calis(2000) / 2.0
TUR = ["MBON12", "MBON27", "MBON03", "MBON14", "MBON18", "MBON13", "MBON11", "MBON01", "MBON05", "MBON04", "MBON06", "MBON09", "MBON10"]
rows = []
for t in TUR:
    L = sel((a.cell_type == t) & (a.side == "left")); Rr = sel((a.cell_type == t) & (a.side == "right"))
    rows.append((t, c[:3][:, L].mean() if len(L) else np.nan, c[3:][:, L].mean() if len(L) else np.nan, c[:3][:, Rr].mean() if len(Rr) else np.nan, c[3:][:, Rr].mean() if len(Rr) else np.nan))
print(pd.DataFrame(rows, columns=["MBON", "sol kokusuz", "sol kokulu", "sağ kokusuz", "sağ kokulu"]).round(1).to_string(index=False))
kc = sel(a.cell_class == "Kenyon_Cell"); kcL = sel((a.cell_class == "Kenyon_Cell") & (a.side == "left"))
print(f"KC sol aktif kokusuz %{100*(c[:3][:, kcL]>0).mean():.1f}, kokulu %{100*(c[3:][:, kcL]>0).mean():.1f}")
