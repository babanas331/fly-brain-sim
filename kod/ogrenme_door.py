"""TANI (canlı dünyada KULLANILMIYOR): gerçek eğitim kokularıyla öğrenme. Kokular DoOR'dan (kod/door_koku.py):
3-oktanol (OCT) ve 4-metilsiklohekzanol (MCH), klasik koku-şok deneyinin kokuları (Tully & Quinn 1985).
Kalibre model (kod/ogrenme_deneme2.py ayarı), değiştirilmemiş. Eşleştirme: bir koku + 12 PPL1 100 Hz 1 s; bölmeli zayıflama (ETA 0.3).
Kullanım: ogrenme_door.py <eşleştirilen: OCT|MCH> [tekrar] [tohum]
Ölçüm: koku sola; sütunlar OCT / MCH / kokusuz. Kokuya dönüş (sol-sağ DNa01/02), ileri (DNg100/97/p09), MBON'lar."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM, BASE
from apl_yerel import BeyinYerelAPL
from door_koku import koku_yumak
ESL = sys.argv[1] if len(sys.argv) > 1 else "OCT"
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
TOH = int(sys.argv[3]) if len(sys.argv) > 3 else 13
KOK = {"OCT": koku_yumak("3-octanol"), "MCH": koku_yumak("4-methylcyclohexanol")}
B = 3 * NS
class C(BeyinYerelAPL):
    bias = None
    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
br = C(B, tohum=TOH, kazanc=0.06); a = br.a; sel = br.sec; N = br.N
def m(maske):
    t = torch.zeros(N, dtype=torch.bool, device="cuda"); t[torch.as_tensor(sel(maske), device="cuda")] = True; return t
bias = torch.zeros(N, 1, device="cuda")
bias[m(a.cell_type.fillna("").str.startswith("KCapbp"))] = 5.5; bias[m(a.cell_type.fillna("").str.startswith("KCg"))] = -1.5; bias[m(a.cell_class == "MBON")] = 7.5
br.bias = bias
foto = sel(a.cell_type == "R1-6"); ppl = sel(a.cell_type.fillna("").str.startswith("PPL1"))
orn = {k: [(sel((a.cell_type == "ORN_" + g) & (a.side == "left")), hz) for g, hz in Y.items()] for k, Y in KOK.items()}
gir = np.unique(np.concatenate([foto, ppl] + [v for L in orn.values() for v, _ in L])); pos = {b: i for i, b in enumerate(gir)}
SUT = {"OCT": list(range(NS)), "MCH": list(range(NS, 2 * NS)), "kokusuz": list(range(2 * NS, B))}
def R(koku_sut, dan=False):
    r = np.zeros((len(gir), B), np.float32); r[[pos[b] for b in foto]] = 10
    for k, kol in koku_sut.items():
        for v, hz in orn[k]: r[np.ix_([pos[b] for b in v], kol)] = hz
    if dan: r[[pos[b] for b in ppl]] = 100
    return r
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = np.abs(con["Excitatory x Connectivity"].values); del con
mb = sel(a.cell_class == "MBON"); mk = np.isin(pre, ppl) & np.isin(post, mb)
s = pd.Series(w[mk], index=post[mk]).groupby(level=0).sum(); hedef = s[s >= 40].index.values
rows = torch.repeat_interleave(torch.arange(N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
hm = torch.zeros(N, dtype=torch.bool, device="cuda"); hm[torch.as_tensor(hedef, device="cuda")] = True
e = m(a.cell_class == "Kenyon_Cell")[rows] & hm[cols]
O = {"sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")), "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")),
     "ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"]))}
kcs = sel(a.cell_class == "Kenyon_Cell")
def olc(ad):
    br.sifirla(); br.graf = None; br.girdi(gir, R({"OCT": SUT["OCT"], "MCH": SUT["MCH"]})); c = br.calis(2000) / 2.0
    res = {}
    for nm, kol in SUT.items():
        x = c[kol]; d = x[:, O["sol"]].mean(1) - x[:, O["sağ"]].mean(1); f = x[:, O["ileri"]].mean(1)
        res[nm] = (d, f)
        print(f"  [{ad}] {nm:7s} KC %{(x[:, kcs] > 0).mean()*100:4.1f} | hedef MBON {x[:, hedef].mean():4.1f} Hz | dönüş {d.mean():+5.1f} (±{d.std()/np.sqrt(NS):.1f}) | ileri {f.mean():4.1f} (±{f.std()/np.sqrt(NS):.1f})", flush=True)
    return res
print(f"=== eşleştirilen {ESL} | {NS} tekrar | tohum {TOH} ===", flush=True)
r1 = olc("önce")
br.sifirla(); br.graf = None; br.girdi(gir, R({ESL: list(range(B))}, dan=True)); ce = br.calis(1000)
br.val[e] *= torch.exp(-0.3 * torch.as_tensor(ce.mean(0), device="cuda", dtype=torch.float32)[rows[e]])
r2 = olc("sonra")
print("  değişim (sonra - önce):", " | ".join(f"{k}: dönüş {r2[k][0].mean()-r1[k][0].mean():+.1f} ileri {r2[k][1].mean()-r1[k][1].mean():+.1f}" for k in SUT), flush=True)
