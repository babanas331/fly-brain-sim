"""APL'in etkisini ayır: APL->KC mi, APL->MBON mu, yoksa ikisi mi MBON'ları susturuyor? (sola sirke kokusu, 3 tohum)"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}
br = Beyin(3, tohum=4); a = br.a; sel = br.sec
foto = sel(a.cell_type == "R1-6")
orn = np.concatenate([sel((a.cell_type == "ORN_" + g) & (a.side == "left")) for g in Y]); oh = np.concatenate([[120 * k] * len(sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g, k in Y.items()])
gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 3), np.float32); R[:len(foto)] = 10; R[len(foto):] = oh[:, None]
rows = torch.repeat_interleave(torch.arange(br.N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
def maske(sec): m = torch.zeros(br.N, dtype=torch.bool, device="cuda"); m[torch.as_tensor(sec, device="cuda")] = True; return m
apl = maske(sel(a.cell_type == "APL")); kc = maske(sel(a.cell_class == "Kenyon_Cell")); mbon = maske(sel(a.cell_class == "MBON"))
val0 = br.val.clone()
print("APL çıkış bağlantıları: KC'ye", int((apl[rows] & kc[cols]).sum()), "MBON'a", int((apl[rows] & mbon[cols]).sum()), "diğer", int((apl[rows] & ~kc[cols] & ~mbon[cols]).sum()))
print("APL çıkış sinapsları (ağırlık): KC'ye", round(float(-val0[apl[rows] & kc[cols]].sum() / 0.275)), "MBON'a", round(float(-val0[apl[rows] & mbon[cols]].sum() / 0.275)))
for ad, m in [("normal", None), ("APL->MBON kapalı", apl[rows] & mbon[cols]), ("APL->KC kapalı", apl[rows] & kc[cols]), ("APL tamamen kapalı", apl[rows])]:
    br.val.copy_(val0)
    if m is not None: br.val[m] = 0.0
    br.sifirla(); br.graf = None; br.girdi(gir, R); c = br.calis(2000) / 2.0
    kcL = sel((a.cell_class == "Kenyon_Cell") & (a.side == "left"))
    s = " ".join(f"{t} {c[:, sel((a.cell_type == t) & (a.side == 'left'))].mean():.0f}" for t in ["MBON12", "MBON27", "MBON03", "MBON01", "MBON04", "MBON14", "MBON11"])
    kt = " ".join(f"{t} %{100*(c[:, sel((a.cell_type == t) & (a.side == 'left'))] > 0).mean():.0f}" for t in ["KCg-m", "KCapbp-m", "KCapbp-ap1", "KCab"])
    print(f"[{ad:20s}] KC aktif %{100*(c[:, kcL] > 0).mean():.1f} ({kt}) | {s}", flush=True)
