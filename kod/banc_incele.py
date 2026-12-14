import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
pd.set_option("display.width",250); pd.set_option("display.max_colwidth",60)
B=_os.path.join(_KOK, r"veri\banc")
m=pd.read_feather(B+r"\banc_888_meta.feather")
print("META", m.shape); print(list(m.columns))
e=pd.read_feather(B+r"\banc_888_edgelist_simple_v3.feather")
print("EDGE", e.shape); print(list(e.columns)); print(e.head(3))
n=pd.read_csv(B+r"\banc_888_neurotransmitter_prediction_v2.csv", nrows=3); print("NT", list(n.columns)); print(n)
p=pd.read_parquet(B+r"\cell_representative_point.parquet"); print("POS", p.shape, list(p.columns)); print(p.head(2))
for c in ["super_class","cell_class","flow","region","side","top_nt","neurotransmitter_verified","status"]:
    if c in m.columns: print(c, m[c].value_counts(dropna=False).head(15).to_dict())
