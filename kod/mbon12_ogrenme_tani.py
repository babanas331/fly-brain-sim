"""TANI (düzeltme değil, canlı dünyada KULLANILMIYOR): MBON12 (γ2α'1) gerçek sinekteki gibi kokuya yanıt verseydi
(Hige 2015: MBON'lar kokulara geniş tepkili), öğrenme davranışa ulaşır mıydı?
Kalibre model; KC->MBON12 ağırlıkları KAZANC kadar artırılır (sadece tanı), sonra bütün PPL1 ile bölmeli öğrenme (ETA 0.3).
Sütunlar: 0-5 sola sirke, 6-11 kokusuz (yan etki kontrolü)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM, BASE
from apl_yerel import BeyinYerelAPL
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 6; B = 2 * NS
KN = (sys.argv[1:] or ["sirke"])[0]
class C(BeyinYerelAPL):
    bias = None
    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
br = C(B, tohum=int(sys.argv[4]) if len(sys.argv) > 4 else 13, kazanc=0.06); a = br.a; sel = br.sec; N = br.N
def m(maske):
    t = torch.zeros(N, dtype=torch.bool, device="cuda"); t[torch.as_tensor(sel(maske), device="cuda")] = True; return t
bias = torch.zeros(N, 1, device="cuda")
bias[m(a.cell_type.fillna("").str.startswith("KCapbp"))] = 5.5; bias[m(a.cell_type.fillna("").str.startswith("KCg"))] = -1.5; bias[m(a.cell_class == "MBON")] = 7.5
br.bias = bias
Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5} if (sys.argv[1:] or ["sirke"])[0] == "sirke" else {"DL5": 1, "DM3": 1, "VM3": 1, "DA4l": 1, "VC3": 1}
foto = sel(a.cell_type == "R1-6"); ppl = sel(a.cell_type.fillna("").str.startswith("PPL1"))
orn = [(sel((a.cell_type == "ORN_" + g) & (a.side == "left")), k) for g, k in Y.items()]
gir = np.unique(np.concatenate([foto, ppl] + [v for v, _ in orn])); pos = {b: i for i, b in enumerate(gir)}
def R(dan=False, hepsi=False):
    r = np.zeros((len(gir), B), np.float32); r[[pos[b] for b in foto]] = 10
    kol = list(range(B)) if hepsi else list(range(NS))
    for v, k in orn: r[np.ix_([pos[b] for b in v], kol)] = 120 * k
    if dan: r[[pos[b] for b in ppl]] = 100
    return r
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = np.abs(con["Excitatory x Connectivity"].values); del con
mb = sel(a.cell_class == "MBON"); mk = np.isin(pre, ppl) & np.isin(post, mb)
s = pd.Series(w[mk], index=post[mk]).groupby(level=0).sum(); hedef = s[s >= 40].index.values
rows = torch.repeat_interleave(torch.arange(N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
kcm = m(a.cell_class == "Kenyon_Cell"); m12 = m(a.cell_type == "MBON12")
hm = torch.zeros(N, dtype=torch.bool, device="cuda"); hm[torch.as_tensor(hedef, device="cuda")] = True
e12 = kcm[rows] & m12[cols]; eL = kcm[rows] & hm[cols]
val0 = br.val.clone()
O = {"sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")), "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")),
     "ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"]))}
M12L = sel((a.cell_type == "MBON12") & (a.side == "left")); M12 = sel(a.cell_type == "MBON12")
def olc(ad):
    br.sifirla(); br.graf = None; br.girdi(gir, R()); c = br.calis(2000) / 2.0
    out = []
    for nm, sl in [(KN, slice(0, NS)), ("kokusuz", slice(NS, B))]:
        d = c[sl][:, O["sol"]].mean(1) - c[sl][:, O["sağ"]].mean(1)
        out.append(f"{nm}: MBON12 {c[sl][:, M12].mean():4.1f} Hz, dönüş {d.mean():+5.1f} (±{d.std()/np.sqrt(NS):.1f}), ileri {c[sl][:, O['ileri']].mean():4.1f} (±{c[sl][:, O['ileri']].mean(1).std()/np.sqrt(NS):.1f})")
    print(f"  [{ad}] " + " | ".join(out), flush=True)
for K in ([float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1, 3, 6]):
    br.val.copy_(val0); br.val[e12] *= K
    print(f"\n=== KC->MBON12 x{K} ===", flush=True)
    olc("önce")
    br.sifirla(); br.graf = None; br.girdi(gir, R(dan=True, hepsi=True)); ce = br.calis(1000)
    br.val[eL] *= torch.exp(-0.3 * torch.as_tensor(ce.mean(0), device="cuda", dtype=torch.float32)[rows[eL]])
    olc("sonra")
