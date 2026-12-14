"""Öğrenme davranışı değiştirebilir mi? Kenyon -> MBON bağlantılarını bölmeye göre zayıflat (öğrenmenin yaptığı şey:
Hige ve ark. 2015, dopamin + koku eşleşince KC->MBON zayıflar), sonra sola koku ver: yürüme/dönme nöronları değişiyor mu?
Bölme: MBON'a dopamin girdisinin çoğu PPL1'den (ceza bölmeleri) mi PAM'dan (ödül bölmeleri) mi geliyor (bağlantı haritası)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin, BASE
br = Beyin(6, tohum=1); a = br.a; sel = br.sec
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; syn = con["Connectivity"].values if "Connectivity" in con else np.abs(con["Excitatory x Connectivity"].values)
ty = a.set_index("bi").cell_type.reindex(range(br.N)).fillna("").values
cls = a.set_index("bi").cell_class.reindex(range(br.N)).fillna("").values
mb = np.where(cls == "MBON")[0]
pam_m = np.array([t.startswith("PAM") for t in ty]); ppl_m = np.array([t.startswith("PPL1") for t in ty])
grp = {}
for m in mb:
    inn = pre[post == m]; w = syn[post == m]
    p, q = w[pam_m[inn]].sum(), w[ppl_m[inn]].sum()
    grp[m] = "PPL1" if q > p and q > 0 else ("PAM" if p > 0 else "yok")
print("MBON bölmeleri:", pd.Series(grp).value_counts().to_dict(), flush=True)
# CSR girdisi başına gönderen/alan
rows = torch.repeat_interleave(torch.arange(br.N, device="cuda"), br.crow[1:] - br.crow[:-1]).cpu().numpy(); cols = br.col.cpu().numpy()
iskc = cls == "Kenyon_Cell"
val0 = br.val.clone()
kc_mbon = iskc[rows] & np.isin(cols, mb)
print("KC->MBON bağlantı sayısı:", int(kc_mbon.sum()), flush=True)
ornL = sel(a.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"]) & (a.side == "left")); foto = sel(a.cell_type == "R1-6")
gir = np.concatenate([foto, ornL]); R = np.zeros((len(gir), 6), np.float32); R[:len(foto)] = 10; R[len(foto):] = 120
O = {"ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"])), "solDN": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
     "sağDN": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")), "MDN": sel(a.cell_type == "MDN")}
ismb = np.zeros(br.N, bool); ismb[mb] = True
for ad, hedef in [("normal", None), ("MBON çıkışları x0 (sessiz)", "sus")] if len(sys.argv) > 1 else [("normal", None), ("ceza bölmeleri x0.2", "PPL1"), ("ödül bölmeleri x0.2", "PAM"), ("tüm KC->MBON x0.2", "hepsi")]:
    br.val.copy_(val0)
    if hedef == "sus":
        br.val[torch.as_tensor(ismb[rows], device="cuda")] = 0.0
    elif hedef:
        tgt = mb if hedef == "hepsi" else np.array([m for m in mb if grp[m] == hedef])
        msk = torch.as_tensor(iskc[rows] & np.isin(cols, tgt), device="cuda"); br.val[msk] *= 0.2
    br.sifirla(); br.graf = None; br.girdi(gir, R)
    c = br.calis(1500) / 1.5
    r = {k: c[:, v].mean(1) for k, v in O.items()}
    print(f"[{ad:22s}] sola koku -> ileri {r['ileri'].mean():5.1f} | sol DN {r['solDN'].mean():5.1f} sağ DN {r['sağDN'].mean():5.1f} (sol-sağ {np.mean(r['solDN']-r['sağDN']):+5.1f}, 6 tekrarda {np.round(r['solDN']-r['sağDN'],1).tolist()}) | MDN {r['MDN'].mean():.1f} | MBON ort {c[:, mb].mean():.1f}", flush=True)
