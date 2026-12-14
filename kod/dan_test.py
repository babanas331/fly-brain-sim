"""Tat, dopamin nöronlarını kendiliğinden doğru uyarıyor mu? (ekran kartı beyni = canlı dünyanın beyni)
Beklenen (literatür): şeker -> PAM (ödül) DAN'ları; acı -> PPL1 (ceza) DAN'ları. Koku -> Kenyon hücrelerinin küçük bir kısmı."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin
KOS = [("ışık", {}), ("şeker 150", {"seker": 150}), ("acı 150", {"aci": 150}), ("meyve kokusu 120", {"koku": 120}),
       ("koku + şeker", {"koku": 120, "seker": 150}), ("koku + acı", {"koku": 120, "aci": 150})]
for tohum in [1, 2]:
    br = Beyin(len(KOS), tohum=tohum); a = br.a; sel = br.sec
    G = {"foto": sel(a.cell_type == "R1-6"), "seker": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar")),
         "aci": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "bitter")), "koku": sel(a.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"]))}
    gir = np.unique(np.concatenate(list(G.values()))); pos = {b: i for i, b in enumerate(gir)}
    R = np.zeros((len(gir), len(KOS)), np.float32); R[[pos[b] for b in G["foto"]], :] = 10
    for c, (_, d) in enumerate(KOS):
        for k, hz in d.items(): R[[pos[b] for b in G[k]], c] = hz
    br.girdi(gir, R)
    kc = sel(a.cell_class == "Kenyon_Cell"); pam = sel(a.cell_type.fillna("").str.startswith("PAM")); ppl1 = sel(a.cell_type.fillna("").str.startswith("PPL1"))
    mbon = sel(a.cell_class == "MBON")
    c = br.calis(1000) / 1.0
    print(f"--- tohum {tohum}", flush=True)
    for i, (ad, _) in enumerate(KOS):
        top_pam = sorted(((float(c[i, sel(a.cell_type == t)].mean()), t) for t in sorted(a.loc[a.cell_type.fillna('').str.startswith('PAM'), 'cell_type'].unique())), reverse=True)[:3]
        top_ppl = sorted(((float(c[i, sel(a.cell_type == t)].mean()), t) for t in sorted(a.loc[a.cell_type.fillna('').str.startswith('PPL1'), 'cell_type'].unique())), reverse=True)[:3]
        print(f"[{ad:16s}] KC aktif %{100*(c[i,kc]>0).mean():4.1f} ort {c[i,kc].mean():5.2f} Hz | PAM ort {c[i,pam].mean():5.2f} en çok {[(t, round(r,1)) for r,t in top_pam]} | PPL1 ort {c[i,ppl1].mean():5.2f} en çok {[(t, round(r,1)) for r,t in top_ppl]} | MBON ort {c[i,mbon].mean():5.2f}", flush=True)
    del br
