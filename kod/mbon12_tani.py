"""Teşhis (düzeltme değil): yerel APL + MBON kaydırma b=7 altında CB1079/CB2357/CB2860 çıkışları kapatılırsa MBON12 kokuya yanıt verir mi?"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM
from apl_yerel import BeyinYerelAPL
class C(BeyinYerelAPL):
    b = 7.0; mbon = None
    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.v.add_(torch.where(self.nr_once & self.mbon, self.b * (DT / TM), 0.0))
br = C(6, tohum=4, kazanc=0.08); a = br.a; sel = br.sec
m = torch.zeros(br.N, 1, dtype=torch.bool, device="cuda"); m[torch.as_tensor(sel(a.cell_class == "MBON"), device="cuda")] = True; br.mbon = m
Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}
foto = sel(a.cell_type == "R1-6")
orn = np.concatenate([sel((a.cell_type == "ORN_" + g) & (a.side == "left")) for g in Y]); oh = np.concatenate([[120 * k] * len(sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g, k in Y.items()])
gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 6), np.float32); R[:len(foto)] = 10; R[len(foto):, 3:] = oh[:, None]
rows = torch.repeat_interleave(torch.arange(br.N, device="cuda"), br.crow[1:] - br.crow[:-1]); val0 = br.val.clone()
O = {"sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")), "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")), "ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"]))}
TUR = ["MBON12", "MBON13", "MBON14", "MBON11", "MBON03", "MBON27", "MBON04", "MBON09", "MBON10"]
for ad, tl in [("normal", []), ("CB1079+CB2357+CB2860 kapalı", ["CB1079", "CB2357", "CB2860"])]:
    br.val.copy_(val0)
    if tl:
        k = torch.zeros(br.N, dtype=torch.bool, device="cuda"); k[torch.as_tensor(sel(a.cell_type.isin(tl)), device="cuda")] = True; br.val[k[rows]] = 0.0
    br.sifirla(); br.graf = None; br.girdi(gir, R); c = br.calis(2000) / 2.0
    hz = lambda sl, t: c[sl][:, sel((a.cell_type == t) & (a.side == "left"))].mean()
    d0 = c[:3][:, O["sol"]].mean(1) - c[:3][:, O["sağ"]].mean(1); d1 = c[3:][:, O["sol"]].mean(1) - c[3:][:, O["sağ"]].mean(1)
    print(f"[{ad}] dinlenme->koku: " + " ".join(f"{t[4:]}:{hz(slice(0,3),t):.0f}->{hz(slice(3,6),t):.0f}" for t in TUR) + f" | dönme dinlenme {d0.mean():+.1f}, koku {d1.mean():+.1f}", flush=True)
