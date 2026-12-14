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


