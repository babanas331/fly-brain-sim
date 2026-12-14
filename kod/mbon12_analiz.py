"""Yerel APL + MBON dinlenme kaydırması (b=7) altında MBON12'yi kokuda ne susturuyor? Dinlenme vs koku: girdi kaynaklarının farkı."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM, BASE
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
br.girdi(gir, R); c = br.calis(2000) / 2.0
r0, r1 = c[:3].mean(0), c[3:].mean(0)
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = con["Excitatory x Connectivity"].values.astype(float)
ty = a.set_index("bi").cell_type.reindex(range(br.N)).fillna("?").values
nt = a.set_index("bi").top_nt.reindex(range(br.N)).fillna("?").values
for t in ["MBON12", "MBON11"]:
    tg = sel((a.cell_type == t) & (a.side == "left")); mk = np.isin(post, tg)
    df = pd.DataFrame({"tur": ty[pre[mk]], "nt": nt[pre[mk]], "w": w[mk], "r0": r0[pre[mk]], "r1": r1[pre[mk]]})
    df["dinlenme"] = df.w * df.r0 * 0.275 / len(tg); df["koku"] = df.w * df.r1 * 0.275 / len(tg); df["fark"] = df.koku - df.dinlenme
    g = df.groupby(["tur", "nt"]).agg(sinaps=("w", lambda x: int(np.abs(x).sum())), dinlenme=("dinlenme", "sum"), koku=("koku", "sum"), fark=("fark", "sum")).round(0)
    print(f"\n{t}: hız dinlenme {r0[tg].mean():.1f} -> koku {r1[tg].mean():.1f} Hz | toplam girdi dinlenme {df.dinlenme.sum():.0f} -> koku {df.koku.sum():.0f} mV/s (APL yerel, ayrı)")
    print("  kokuda en çok AZALAN (bastırıcı artan / uyarıcı azalan):"); print(g.sort_values("fark").head(6).to_string())
    print("  kokuda en çok ARTAN:"); print(g.sort_values("fark", ascending=False).head(4).to_string())
# yerel APL'in MBON'a etkisi (dinlenme/koku)
A0 = br.x  # son durum; ayrıca hesapla
