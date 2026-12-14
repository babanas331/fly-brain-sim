import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Bağlantı işaretlerini (uyarıcı/engelleyici) yalnızca DENEYSEL kanıtla düzeltir.

Kaynak: FlyWire açıklamalarındaki `known_nt` sütunu (TAPIN-seq, RT-PCR, immün boyama, EASI-FISH vb.).
Kural: bir nöronun deneysel nörotransmitter(ler)i tek bir işarete karşılık geliyorsa ve modeldeki
işaretle çelişiyorsa, o nöronun TÜM çıkış bağlantılarının işareti deneysel işarete çevrilir.
  uyarıcı: asetilkolin, dopamin, serotonin, oktopamin, tiramin
  engelleyici: GABA, glutamat (modelin kendi kuralı), histamin (göz nöronları; HisCl kanalları)
Belirsiz/karışık kayıtlar (ör. "acetylcholine, glutamate") ve sadece "-negative" içerenler değiştirilmez.
Orijinal dosya korunur; çıktı: model/Connectivity_783_duzeltilmis.parquet
"""
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np

B = _KOK
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
con = pd.read_parquet(B + r"\model\Connectivity_783.parquet")
EXC = {"acetylcholine": 1, "dopamine": 1, "serotonin": 1, "octopamine": 1, "tyramine": 1,
       "histamine": -1, "gaba": -1, "glutamate": -1}

def exp_sign(s):
    parts = [p.strip() for p in str(s).replace(";", ",").split(",")]
    vals = {EXC[p] for p in parts if p in EXC}
    return vals.pop() if len(vals) == 1 else None

k = a[a.known_nt.notna()].copy()
k["s"] = k.known_nt.map(exp_sign)
k = k[k.s.notna()]
new_sign = dict(zip(k.root_id.astype(np.int64), k.s.astype(int)))
old = con.groupby("Presynaptic_ID").Excitatory.first()
changed = [r for r, s in new_sign.items() if r in old.index and old[r] != s]
print("deneysel işareti net nöron:", len(new_sign), "| modelde değişecek nöron:", len(changed))
ct = a.set_index("root_id").cell_type
summary = pd.Series([ct.get(r, "?") for r in changed]).value_counts()
print(summary.head(20).to_string())

m = con.Presynaptic_ID.isin(changed)
con.loc[m, "Excitatory"] = con.loc[m, "Presynaptic_ID"].map(new_sign).astype(con.Excitatory.dtype)
con["Excitatory x Connectivity"] = con["Excitatory"] * con["Connectivity"]
print("değişen bağlantı:", int(m.sum()), "/", len(con), f"({100*m.mean():.1f}%)")
con.to_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
json.dump({"degisen_noron": len(changed), "degisen_baglanti": int(m.sum()),
           "tur_ozeti": summary.head(40).to_dict()},
          open(B + r"\sonuc\kablo_duzeltme_rapor.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("kaydedildi")
