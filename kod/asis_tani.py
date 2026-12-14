"""TANI AMAÇLI (canlı dünyada KULLANILMIYOR): Asis 2026 (arXiv 2611.09930) ayarlarıyla öğrenme davranışa ulaşıyor mu?
Asis'in kendi seçtiği (ölçüme dayanmayan) ayarlar, makalesindeki Tablo 1'den:
  - 5 sinapstan az bağlantılar atılır (taban 5)
  - koku merkezindeki uyarıcı (pozitif çıkışlı) yerel nöronların (ALLN) çıkış işareti ters çevrilir (bizde x0.15 yerine)
  - koku yansıtma nöronu (ALPN) -> hafıza hücresi (KC) ağırlıkları x8
  - zar gürültüsü yok (Shiu modeli), APL ateşlemeli (temel model)
  - koku: tek yumak 80 Hz 300 ms (DC2 eşleştirilen, D eşleştirilmeyen), iki yanda
  - ceza: 12 PPL1 dopamin nöronu 100 Hz, 300 ms; kural dw = -eta*e*d*w0 (eta 5e-6), alt sınır 0.1 w0, toparlanma 0.01; 30 deneme
Kollar: (1) PPL1 bölmesindeki MBON'lar (bağlantı haritası >= 40 sinaps), (2) üst sınır: bütün MBON'lar.
Ölçüm: hafıza hücresi katılımı, MBON'lar, inen nöronlar (ileri, dönüş, geri, her DN türü)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_beyin
from gpu_beyin import BASE

KAZANC = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
TABAN = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SIGMA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
ESLES = sys.argv[4] if len(sys.argv) > 4 else "DC2"     # DC2 | karisim (Asis arena kokusu: DC2 + D birlikte)
B = 10; ETA = 5e-6; LAM = 0.01; DENEME = 30


def yukle_asis(ln=0.15, gf=0.15):
    comp = pd.read_csv(os.path.join(BASE, "model", "Completeness_783.csv"), index_col=0)
    con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
    a = pd.read_csv(os.path.join(BASE, "veri", "neuron_annotations.tsv"), sep="\t", low_memory=False)
    id2i = {int(r): i for i, r in enumerate(comp.index.values)}
    a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i).astype(int)
    N = len(comp)
    pre = con["Presynaptic_Index"].values.astype(np.int64); post = con["Postsynaptic_Index"].values.astype(np.int64)
    w = con["Excitatory x Connectivity"].values.astype(np.float64)
    k = np.abs(w) >= TABAN; pre, post, w = pre[k], post[k], w[k]
    alln = np.zeros(N, bool); alln[a.loc[a.cell_class == "ALLN", "bi"].values] = True
    uy = alln[pre] & (w > 0)
    print(f"taban {TABAN}: {k.sum()} bağlantı kaldı | ters çevrilen uyarıcı ALLN: {len(np.unique(pre[uy]))} nöron", flush=True)
    w[uy] *= -1.0
    pn = np.zeros(N, bool); pn[a.loc[a.cell_class == "ALPN", "bi"].values] = True
    kc = np.zeros(N, bool); kc[a.loc[a.cell_class == "Kenyon_Cell", "bi"].values] = True
    w[pn[pre] & kc[post]] *= KAZANC
    w[np.isin(post, a.loc[a.cell_type == "DNp01", "bi"].values)] *= gf
    return N, pre, post, w * 0.275, a


gpu_beyin.yukle = yukle_asis
br = gpu_beyin.Beyin(B, sigma=SIGMA, tohum=21); a = br.a; sel = br.sec; N = br.N
ty = a.set_index("bi").cell_type.reindex(range(N)).fillna("?").values
cls = a.set_index("bi").cell_class.reindex(range(N)).fillna("?").values
ORN = lambda g: sel(a.cell_type == "ORN_" + g)
dc2, d_, da1 = ORN("DC2"), ORN("D"), ORN("DA1")
kar = np.concatenate([dc2, d_]); esl = dc2 if ESLES == "DC2" else kar
ppl = sel(a.cell_type.fillna("").str.startswith("PPL1")); foto = sel(a.cell_type == "R1-6")
kcs = sel(a.cell_class == "Kenyon_Cell"); mbon_all = sel(a.cell_class == "MBON")
print(f"ORN sayısı DC2 {len(dc2)}, D {len(d_)}, DA1 {len(da1)} | PPL1 {len(ppl)} | KC {len(kcs)} | MBON {len(mbon_all)}", flush=True)
gir = np.unique(np.concatenate([foto, ppl, dc2, d_, da1])); pos = {b: i for i, b in enumerate(gir)}


def hiz(koku, dan=False):
    R = np.zeros(len(gir), np.float32); R[[pos[b] for b in foto]] = 10
    if koku is not None: R[[pos[b] for b in koku]] = 80
    if dan: R[[pos[b] for b in ppl]] = 100
    return R


def kos(koku, dan=False, ms=300):
    br.sifirla(); br.graf = None; br.girdi(gir, hiz(koku, dan)); return br.calis(ms) / (ms / 1000.0)   # (B, N) Hz


# ölçülecek inen nöronlar
dn_mask = (a.cell_class.fillna("") == "descending") | a.cell_type.fillna("").str.match(r"^(DN|MDN)")
dn = sel(dn_mask)
OKU = {"ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"])), "solD": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
       "sağD": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")), "MDN": sel(a.cell_type == "MDN")}
# PPL1 bölmesi MBON'ları
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
p0 = con["Presynaptic_Index"].values; q0 = con["Postsynaptic_Index"].values; w0c = np.abs(con["Excitatory x Connectivity"].values)
msk = np.isin(p0, ppl) & np.isin(q0, mbon_all)
s = pd.Series(w0c[msk], index=q0[msk]).groupby(level=0).sum(); hedef = s[s >= 40].index.values; del con
print("PPL1 bölmesi MBON türleri:", sorted(set(ty[hedef])), flush=True)


def olc(ad, onceki=None):
    out = {}
    for kn, kk in [("DC2", dc2), ("D", d_), ("karışım", kar), ("kokusuz", None)]:
        c = kos(kk); out[kn] = c
        kc_akt = (c[:, kcs] > 0).mean() * 100
        r = {k: c[:, v].mean(1) for k, v in OKU.items()}
        print(f"  [{ad}] {kn:8s} KC katılımı %{kc_akt:4.1f} | hedef MBON {c[:, hedef].mean():5.1f} Hz, bütün MBON {c[:, mbon_all].mean():5.1f} | "
              f"ileri {r['ileri'].mean():5.2f} dönüş {np.mean(r['solD'] - r['sağD']):+5.2f} MDN {r['MDN'].mean():5.2f} | bütün DN ort {c[:, dn].mean():5.2f} Hz", flush=True)
    return out


rows = torch.repeat_interleave(torch.arange(N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
kcm = torch.zeros(N, dtype=torch.bool, device="cuda"); kcm[torch.as_tensor(kcs, device="cuda")] = True
val0 = br.val.clone()
print(f"\n=== Asis ayarı: eşleştirilen {ESLES}, PN->KC x{KAZANC}, taban {TABAN}, gürültü {SIGMA} mV, {B} tekrar ===", flush=True)
once = olc("önce")
for kol, hedef_mbon in [("PPL1 bölmesi MBON'ları", hedef), ("bütün MBON'lar (üst sınır)", mbon_all)]:
    br.val.copy_(val0)
    hm = torch.zeros(N, dtype=torch.bool, device="cuda"); hm[torch.as_tensor(hedef_mbon, device="cuda")] = True
    e = kcm[rows] & hm[cols]; w0 = val0[e].clone()
    for t in range(DENEME):
        c = kos(esl, dan=True)
        ek = torch.as_tensor(c.mean(0), device="cuda", dtype=torch.float32); d = float(c[:, ppl].mean())
        w = br.val[e]
        w = w - ETA * ek[rows[e]] * d * w0
        w = torch.where(w0 > 0, torch.maximum(w, 0.1 * w0), torch.minimum(w, 0.1 * w0))
        w = w + LAM * (w0 - w)
        br.val[e] = w
    print(f"\n--- kol: {kol} | {int(e.sum())} KC->MBON bağlantısı | PPL1 {d:.0f} Hz | ağırlık {w0.sum().item():.0f} -> {br.val[e].sum().item():.0f}", flush=True)
    sonra = olc("sonra")
    # her DN türünde DC2 değişimi (en büyük 8)
    KN = "DC2" if ESLES == "DC2" else "karışım"
    fark = sonra[KN][:, dn] - once[KN][:, dn]
    df = pd.DataFrame({"tür": ty[dn], "önce": once[KN][:, dn].mean(0), "fark": fark.mean(0)}).groupby("tür").mean()
    df = df.reindex(df.fark.abs().sort_values(ascending=False).index).head(8)
    print(f"  {KN}'da en çok değişen inen nöron türleri (Hz):", "; ".join(f"{i} {r.önce:.1f}->{r.önce + r.fark:.1f}" for i, r in df.iterrows()), flush=True)
