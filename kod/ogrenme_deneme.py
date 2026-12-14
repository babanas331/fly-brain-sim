"""Çevrimdışı öğrenme denemesi (canlı dünyada değil). Laboratuvar deneyinin karşılığı (Hige ve ark. 2015, Neuron 88:985):
koku A + PPL1-α3 dopamin nöronu (PPL106) eşleştirmesi -> eşleştirme sırasında ateşleyen KC'lerin MBON-α3'e (MBON14) bağlantıları
zayıflar (dopaminle tetiklenen uzun süreli zayıflama). Kural: w <- w * exp(-ETA * n_k), n_k = KC k'nın eşleştirmedeki ateşleme sayısı
(sütun ortalaması), sadece PPL106'nın bölmesindeki MBON'a giden KC bağlantılarında.
Model ayarı (kod/kc_uyar_tarama.py): yerel APL kazanç 0.06, KC dinlenme kaydırması α'β' +5.5, γ -1.5 mV, MBON +7.5 mV."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM
from apl_yerel import BeyinYerelAPL, TAU_APL
ETA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
NS = 6; B = 2 * NS                                     # 0..5: koku A, 6..11: koku B (farklı gürültü)
class C(BeyinYerelAPL):
    bias = None
    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
br = C(B, tohum=11, kazanc=0.06); a = br.a; sel = br.sec
def m(maske):
    t = torch.zeros(br.N, dtype=torch.bool, device="cuda"); t[torch.as_tensor(sel(maske), device="cuda")] = True; return t
bias = torch.zeros(br.N, 1, device="cuda")
bias[m(a.cell_type.fillna("").str.startswith("KCapbp"))] = 5.5; bias[m(a.cell_type.fillna("").str.startswith("KCg"))] = -1.5; bias[m(a.cell_class == "MBON")] = 7.5
br.bias = bias
A_Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}      # sirke (Semmelhack & Wang 2009)
B_Y = {"DL5": 1, "DM3": 1, "VM3": 1, "DA4l": 1, "VC3": 1}                       # başka bir koku (A ile ortak yumak yok)
foto = sel(a.cell_type == "R1-6"); ppl = sel(a.cell_type == "PPL106")
def yumak(Y): return [(sel((a.cell_type == "ORN_" + g) & (a.side == "left")), k) for g, k in Y.items()]
pa, pb = yumak(A_Y), yumak(B_Y)
gir = np.unique(np.concatenate([foto, ppl] + [v for v, _ in pa + pb])); pos = {b: i for i, b in enumerate(gir)}
def hizlar(koku_A_sut, koku_B_sut, dan=False):
    R = np.zeros((len(gir), B), np.float32); R[[pos[b] for b in foto], :] = 10
    for v, k in pa: R[np.ix_([pos[b] for b in v], koku_A_sut)] = 120 * k
    for v, k in pb: R[np.ix_([pos[b] for b in v], koku_B_sut)] = 120 * k
    if dan: R[[pos[b] for b in ppl], :] = 100
    return R
L = lambda mm: sel(mm & (a.side == "left"))
O = {"MBON14": L(a.cell_type == "MBON14"), "MBON03": L(a.cell_type == "MBON03"), "MBON15": L(a.cell_type == "MBON15"), "MBON10": L(a.cell_type == "MBON10"),
     "sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")), "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")),
     "ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"]))}
kc = sel(a.cell_class == "Kenyon_Cell")
def olc(ad):
    br.sifirla(); br.graf = None; br.girdi(gir, hizlar(list(range(NS)), list(range(NS, B)))); c = br.calis(2000) / 2.0
    for nm, sl in [("A (sirke, eşleştirilen)", slice(0, NS)), ("B (kontrol)", slice(NS, B))]:
        r = {k: c[sl][:, v].mean(1) for k, v in O.items()}
        print(f"  [{ad}] koku {nm:24s}: MBON14 {r['MBON14'].mean():5.1f} Hz | MBON03 {r['MBON03'].mean():5.1f} | MBON15 {r['MBON15'].mean():5.1f} | MBON10 {r['MBON10'].mean():5.1f} | "
              f"kokuya dönüş {np.mean(r['sol'] - r['sağ']):+5.1f} Hz | ileri {r['ileri'].mean():5.1f}", flush=True)
    return c
c0 = olc("önce")
# eşleştirme: koku A + PPL106 uyarımı, 1 sn
br.sifirla(); br.graf = None; br.girdi(gir, hizlar(list(range(B)), [], dan=True)); ce = br.calis(1000)
nk = ce.mean(0)                                                             # KC başına ortalama ateşleme sayısı
print(f"eşleştirme: aktif KC %{100*(nk[kc] > 0.5).mean():.1f}, PPL106 {ce[:, ppl].mean():.0f} Hz", flush=True)
rows = torch.repeat_interleave(torch.arange(br.N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
hedef = m(a.cell_type == "MBON14"); iskc = m(a.cell_class == "Kenyon_Cell")
e = iskc[rows] & hedef[cols]
n_e = torch.as_tensor(nk, device="cuda", dtype=torch.float32)[rows[e]]
w_once = br.val[e].sum().item()
br.val[e] *= torch.exp(-ETA * n_e)
print(f"KC->MBON14 bağlantıları: {int(e.sum())} | toplam ağırlık {w_once:.0f} -> {br.val[e].sum().item():.0f} mV (eşleştirmede ateşleyen KC'lerinkiler zayıfladı)", flush=True)
# A'ya ve B'ye yanıt veren KC örtüşmesi
kcA = (c0[:NS][:, kc] > 0).mean(0) > 0.5; kcB = (c0[NS:][:, kc] > 0).mean(0) > 0.5
print(f"A'ya yanıt veren KC {kcA.sum()}, B'ye {kcB.sum()}, ikisine birden {(kcA & kcB).sum()}", flush=True)
olc("sonra")
