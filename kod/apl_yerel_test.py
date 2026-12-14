"""Yerel kademeli APL: kazanç taraması. Hedef: KC seyrekliği %5-10 (kokuda), MBON'ların kokuya yanıtı, dönme davranışı."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apl_yerel import BeyinYerelAPL
Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}
br = None
for G in [float(x) for x in sys.argv[1].split(",")]:
    if br is None: br = BeyinYerelAPL(6, tohum=4, kazanc=G)
    br.kazanc = G; br.sifirla(); br.graf = None
    a = br.a; sel = br.sec
    foto = sel(a.cell_type == "R1-6")
    orn = np.concatenate([sel((a.cell_type == "ORN_" + g) & (a.side == "left")) for g in Y]); oh = np.concatenate([[120 * k] * len(sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g, k in Y.items()])
    gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 6), np.float32); R[:len(foto)] = 10; R[len(foto):, 3:] = oh[:, None]   # 0-2 kokusuz, 3-5 sola koku
    br.girdi(gir, R); c = br.calis(2000) / 2.0
    kcL = sel((a.cell_class == "Kenyon_Cell") & (a.side == "left"))
    kt = lambda sl: " ".join(f"{t.replace('KC','')} %{100*(c[sl][:, sel((a.cell_type == t) & (a.side == 'left'))] > 0).mean():.0f}" for t in ["KCg-m", "KCapbp-m", "KCapbp-ap1", "KCab"])
    mb = lambda sl: " ".join(f"{t[4:]}:{c[sl][:, sel((a.cell_type == t) & (a.side == 'left'))].mean():.0f}" for t in ["MBON12", "MBON27", "MBON03", "MBON01", "MBON04", "MBON14", "MBON11", "MBON10"])
    O = {"sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")), "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right"))}
    d = (c[3:][:, O["sol"]].mean(1) - c[3:][:, O["sağ"]].mean(1))
    print(f"G={G:<5} kokusuz KC %{100*(c[:3][:, kcL] > 0).mean():4.1f} | kokulu KC %{100*(c[3:][:, kcL] > 0).mean():4.1f} ({kt(slice(3,6))}) | MBON kokusuz [{mb(slice(0,3))}] kokulu [{mb(slice(3,6))}] | dönme {d.mean():+.1f} | >200Hz {int((c > 200).sum(1).mean())}", flush=True)
