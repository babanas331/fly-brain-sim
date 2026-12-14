import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
a=pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"),sep="\t",low_memory=False)
for t in ["oDN1","DNg100","DNg97","DNg097","DNb08","DNp09","BDN2","DNa01","DNa02","MDN"]:
    m=a[(a.cell_type==t)|(a.hemibrain_type==t)|(a.synonyms.fillna("").str.contains(rf"(^|[ ,;]){t}($|[ ,;])",regex=True))]
    print(f"{t:7s} {len(m)} nöron  türleri={m.cell_type.unique().tolist()[:4]} eşanlam={m.synonyms.dropna().unique().tolist()[:2]}")
