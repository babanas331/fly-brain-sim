"""Kenyon hücresi tür uyarılabilirliği + yerel APL taraması (çevrimdışı; canlı dünyada kullanılmıyor).
Ölçüm: uyarılabilirlik sırası α'β' > αβ > γ (Inada ve ark. 2017); koku başına yanıt oranı αβ ~%10, α'β' ~%30, γ ~%7
(Chan ve ark., arXiv 2611.14508 aktarımı). Her sütun bir kombinasyon: (b_apbp, b_ab, b_g mV dinlenme kaydırması, APL kazancı); koku sola.
Çıktı: tür başına yanıt oranı, MBON koku yanıtları (dinlenmeye göre), dönme, yeme, kilitlenme."""
import sys, os, itertools
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM
from apl_yerel import BeyinYerelAPL, TAU_APL
KOMB = [(bp, 0.0, -1.5, 0.06, bm) for bp in (4.0, 5.5) for bm in (0.0, 6.0, 7.5, 9.0)] if len(sys.argv) > 1 else list(itertools.product([0.0, 2.0, 4.0], [0.0], [0.0, -1.5], [0.06, 0.12]))      # b_apbp, b_ab, b_g, G, (b_mbon)
B = 2 * len(KOMB)                                                                      # her kombinasyon: dinlenme + koku
class C(BeyinYerelAPL):
    bias = None; Gv = None
    def _adim(self, sl, spk_out):
        super(BeyinYerelAPL, self)._adim(sl, spk_out)                                  # temel adım (APL yerel kısmı aşağıda)
        self.x.mul_(1.0 - DT / TAU_APL).add_(self.Win @ spk_out.float())
        A = torch.clamp(self.x, min=0.0) * (self.Gv / TAU_APL)
        self.g.add_(torch.where(self.nr_once, (self.Wout @ A) * DT, 0.0))
        self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
br = C(B, tohum=4, kazanc=0.0); a = br.a; sel = br.sec
def m(maske):
    t = torch.zeros(br.N, dtype=torch.bool, device="cuda"); t[torch.as_tensor(sel(maske), device="cuda")] = True; return t
apbp = m(a.cell_type.fillna("").str.startswith("KCapbp")); ab = m(a.cell_type.fillna("").str.startswith("KCab")); g_ = m(a.cell_type.fillna("").str.startswith("KCg"))
bias = torch.zeros(br.N, B, device="cuda"); Gv = torch.zeros(1, B, device="cuda")
mbm = m(a.cell_class == "MBON")
for i, kk in enumerate(KOMB):
    bp, bb, bg, G = kk[:4]; bm = kk[4] if len(kk) > 4 else 0.0
    for c in (2 * i, 2 * i + 1):
        bias[apbp, c] = bp; bias[ab, c] = bb; bias[g_, c] = bg; bias[mbm, c] = bm; Gv[0, c] = G
br.bias = bias; br.Gv = Gv
Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}
foto = sel(a.cell_type == "R1-6")
orn = np.concatenate([sel((a.cell_type == "ORN_" + g) & (a.side == "left")) for g in Y]); oh = np.concatenate([[120 * k] * len(sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g, k in Y.items()])
gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), B), np.float32); R[:len(foto)] = 10; R[len(foto):, 1::2] = oh[:, None]
br.girdi(gir, R); c = br.calis(2000) / 2.0
L = lambda mm: sel(mm & (a.side == "left"))
KT = {"ab": L(a.cell_type.fillna("").str.startswith("KCab")), "apbp": L(a.cell_type.fillna("").str.startswith("KCapbp")), "g": L(a.cell_type.fillna("").str.startswith("KCg"))}
MB = ["MBON12", "MBON13", "MBON03", "MBON04", "MBON01", "MBON15", "MBON16", "MBON17", "MBON18", "MBON14", "MBON11", "MBON10"]
sol = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")); sag = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right"))
yeme = sel((a.super_class == "motor") & a.cell_sub_class.isin(["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]))
print("hedef (koku): ab ~%10  apbp ~%30  g ~%7")
for i, k in enumerate(KOMB):
    r0, r1 = c[2 * i], c[2 * i + 1]
    kt = " ".join(f"{n} %{100*(r1[v] > 0).mean():.0f}" for n, v in KT.items())
    mb = " ".join(f"{t[4:]}:{r0[L(a.cell_type == t)].mean():.0f}>{r1[L(a.cell_type == t)].mean():.0f}" for t in MB)
    print(f"bapbp={k[0]:+.1f} bg={k[2]:+.1f} G={k[3]:.2f} bmbon={k[4] if len(k) > 4 else 0:+.1f} | dinlenme dönme {r0[sol].mean()-r0[sag].mean():+.0f} yeme {r0[yeme].mean():.2f} | KC {kt} | {mb} | dönme {r1[sol].mean()-r1[sag].mean():+.0f} yeme {r1[yeme].mean():.2f} >200 {int((r1 > 200).sum())}", flush=True)
