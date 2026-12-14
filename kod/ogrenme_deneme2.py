"""Çevrimdışı öğrenme denemesi 2: bütün ceza dopamin nöronları (12 PPL1) birlikte (Asis 2026; gerçek şok da çoklu PPL1'i ateşler,
Claridge-Chang 2009). Kural yine dopaminle tetiklenen zayıflama (Hige 2015), ama bölmeye göre: her PPL1 türü sadece bağlantı
haritasında sinaps yaptığı MBON'ların KC bağlantılarını zayıflatır (Asis bunu bölmesiz uygulamıştı; bölmeli hali daha gerçekçi).
Kullanım: ogrenme_deneme2.py <eşleştirilen koku: sirke|DC2> [ETA]
Ölçüm: eşleştirilen koku + kontrol koku sola; MBON'lar, kokuya dönüş, ileri, geri (MDN). Model ayarı kod/ogrenme_deneme.py ile aynı."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM, BASE
from apl_yerel import BeyinYerelAPL
KOKU = sys.argv[1] if len(sys.argv) > 1 else "sirke"; ETA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
NS = 6; B = 2 * NS
class C(BeyinYerelAPL):
    bias = None
    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
br = C(B, tohum=13, kazanc=0.06); a = br.a; sel = br.sec
def m(maske):
    t = torch.zeros(br.N, dtype=torch.bool, device="cuda"); t[torch.as_tensor(sel(maske), device="cuda")] = True; return t
bias = torch.zeros(br.N, 1, device="cuda")
bias[m(a.cell_type.fillna("").str.startswith("KCapbp"))] = 5.5; bias[m(a.cell_type.fillna("").str.startswith("KCg"))] = -1.5; bias[m(a.cell_class == "MBON")] = 7.5
br.bias = bias
KOKULAR = {"sirke": ({"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}, 120),
           "DC2": ({"DC2": 1}, 80),                                                  # Asis 2026: tek yumak 80 Hz
           "kontrol": ({"DL5": 1, "DM3": 1, "VM3": 1, "DA4l": 1, "VC3": 1}, 120)}
foto = sel(a.cell_type == "R1-6"); ppl = sel(a.cell_type.fillna("").str.startswith("PPL1"))
def yumak(k): Y, hz = KOKULAR[k]; return [(sel((a.cell_type == "ORN_" + g) & (a.side == "left")), w_ * hz) for g, w_ in Y.items()]
pA, pB = yumak(KOKU), yumak("kontrol")
gir = np.unique(np.concatenate([foto, ppl] + [v for v, _ in pA + pB])); pos = {b: i for i, b in enumerate(gir)}
def hizlar(A_sut, B_sut, dan=False):
    R = np.zeros((len(gir), B), np.float32); R[[pos[b] for b in foto], :] = 10
    for v, hz in pA: R[np.ix_([pos[b] for b in v], A_sut)] = hz
    for v, hz in pB: R[np.ix_([pos[b] for b in v], B_sut)] = hz
    if dan: R[[pos[b] for b in ppl], :] = 100
    return R
# PPL1 -> MBON bölme haritası (bağlantı haritasından, >= 40 sinaps)
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = np.abs(con["Excitatory x Connectivity"].values)
mbon_all = sel(a.cell_class == "MBON"); msk = np.isin(pre, ppl) & np.isin(post, mbon_all)
s = pd.Series(w[msk], index=post[msk]).groupby(level=0).sum()
hedef_mbon = s[s >= 40].index.values
ty = a.set_index("bi").cell_type.reindex(range(br.N)).fillna("?").values
print("PPL1 bölmesindeki MBON'lar:", sorted(set(ty[hedef_mbon])), flush=True)
L = lambda mm: sel(mm & (a.side == "left"))
TUR = ["MBON11", "MBON12", "MBON13", "MBON14", "MBON16", "MBON17", "MBON18", "MBON04", "MBON03", "MBON15", "MBON10"]
O = {"sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")), "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")),
     "ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"])), "MDN": sel(a.cell_type == "MDN")}
def olc(ad):
    br.sifirla(); br.graf = None; br.girdi(gir, hizlar(list(range(NS)), list(range(NS, B)))); c = br.calis(2000) / 2.0
    for nm, sl in [(f"{KOKU} (eşleştirilen)", slice(0, NS)), ("kontrol", slice(NS, B))]:
        r = {k: c[sl][:, v].mean(1) for k, v in O.items()}
        mb = " ".join(f"{t[4:]}:{c[sl][:, L(a.cell_type == t)].mean():.0f}" for t in TUR)
        print(f"  [{ad}] {nm:20s} | {mb} | dönüş {np.mean(r['sol']-r['sağ']):+5.1f} (±{np.std(r['sol']-r['sağ'])/np.sqrt(NS):.1f}) ileri {r['ileri'].mean():4.1f} MDN {r['MDN'].mean():.1f}", flush=True)
olc("önce")
br.sifirla(); br.graf = None; br.girdi(gir, hizlar(list(range(B)), [], dan=True)); ce = br.calis(1000)
nk = torch.as_tensor(ce.mean(0), device="cuda", dtype=torch.float32)
rows = torch.repeat_interleave(torch.arange(br.N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
hm = torch.zeros(br.N, dtype=torch.bool, device="cuda"); hm[torch.as_tensor(hedef_mbon, device="cuda")] = True
e = m(a.cell_class == "Kenyon_Cell")[rows] & hm[cols]
w0 = br.val[e].sum().item(); br.val[e] *= torch.exp(-ETA * nk[rows[e]])
print(f"eşleştirme: PPL1 {ce[:, ppl].mean():.0f} Hz | KC->PPL1-bölme MBON bağlantıları {int(e.sum())}, toplam ağırlık {w0:.0f} -> {br.val[e].sum().item():.0f}", flush=True)
olc("sonra")
