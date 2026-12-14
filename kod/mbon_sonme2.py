"""TANI 2: öğrenme (bütün PPL1, bölmeli, ETA 0.3) sonrası sirkede her nöronun ateşleme VE ortalama zar gerilimi değişimi,
PPL1 bölmesi MBON'larından atlama sayısına göre (>=5 sinaps). Eşik altı değişim var mı, ateşlemeye dönüşüyor mu?"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open("mbon_sonme_analiz.py", encoding="utf-8").read().split("con = pd.read_parquet")[0].split('"""', 2)[2])
d = np.load(os.path.join(BASE, "sonuc", "mbon_sonme.npz")); hf, hb, src = d["hf"], d["hb"], d["src"]
c1, v1 = kos(True); c1b, v1b = kos(True)
ppl = sel(a.cell_type.fillna("").str.startswith("PPL1"))
r = np.zeros(len(gir), np.float32)
gir2 = np.unique(np.concatenate([gir, ppl])); pos2 = {b: i for i, b in enumerate(gir2)}
r2 = np.zeros(len(gir2), np.float32); r2[[pos2[b] for b in foto]] = 10; r2[[pos2[b] for b in ppl]] = 100
for v, k in orn: r2[[pos2[b] for b in v]] = 120 * k
br.sifirla(); br.graf = None; br.girdi(gir2, r2); ce = br.calis(1000)
rows = torch.repeat_interleave(torch.arange(N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
hm = torch.zeros(N, dtype=torch.bool, device="cuda"); hm[torch.as_tensor(src, device="cuda")] = True
e = m(a.cell_class == "Kenyon_Cell")[rows] & hm[cols]
br.val[e] *= torch.exp(-0.3 * torch.as_tensor(ce.mean(0), device="cuda", dtype=torch.float32)[rows[e]])
c2, v2 = kos(True)
dr = c2.mean(0) - c1.mean(0); dv = v2.mean(0) - v1.mean(0)
dr0 = c1b.mean(0) - c1.mean(0); dv0 = v1b.mean(0) - v1.mean(0)     # gürültü tabanı
sev = np.sqrt((v1.var(0) + v2.var(0)) / B) + 1e-3; ser = np.sqrt((c1.var(0) + c2.var(0)) / B) + 0.3
print(f"MBON (bölme): {c1.mean(0)[src].mean():.1f} -> {c2.mean(0)[src].mean():.1f} Hz")
for h in range(1, 5):
    ids = np.where(hf == h)[0]
    sv = np.abs(dv[ids] / sev[ids]) > 4; sr = np.abs(dr[ids] / ser[ids]) > 4
    print(f"atlama {h}: {len(ids):6d} nöron | gerilimi anlamlı değişen {sv.sum():5d} (ort |Δ| {np.abs(dv[ids][sv]).mean() if sv.any() else 0:.2f} mV) | "
          f"ateşlemesi anlamlı değişen {sr.sum():4d} | gerilimi değişenlerin ateşleyen oranı %{(c1.mean(0)[ids][sv] > 1).mean()*100 if sv.any() else 0:.0f}", flush=True)
    j = ids[sv][np.argsort(-np.abs(dv[ids][sv]))][:6]
    print("    en çok gerilim değişen: " + "; ".join(f"{ty[i]} {v1.mean(0)[i]:.1f}->{v2.mean(0)[i]:.1f} mV ({c1.mean(0)[i]:.0f}->{c2.mean(0)[i]:.0f} Hz)" for i in j), flush=True)
dn = sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09", "DNa01", "DNa02"]))
print("hedef DN'ler: " + "; ".join(f"{ty[i]}/{a.set_index('bi').side.get(i,'?')} {v1.mean(0)[i]:.1f}->{v2.mean(0)[i]:.1f} mV {c1.mean(0)[i]:.0f}->{c2.mean(0)[i]:.0f} Hz" for i in dn))
