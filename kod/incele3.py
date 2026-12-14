import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 200)
a = pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"), sep="\t", low_memory=False)
mn = a[a.super_class=="motor"]
print(mn[["root_id","cell_class","cell_sub_class","cell_type","hemibrain_type","nerve","synonyms","side"]].dropna(subset=["synonyms"]).head(60).to_string())
print(mn.nerve.value_counts(dropna=False).to_dict())
print(mn.cell_sub_class.value_counts(dropna=False).to_dict())
