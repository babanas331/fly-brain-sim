import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd
a=pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"),sep="\t",low_memory=False)
v=a[(a.super_class=="sensory")&(a.cell_class=="visual")]
print(v.cell_type.value_counts().head(20).to_dict())
print(v.cell_sub_class.value_counts(dropna=False).head(10).to_dict())
print(v.groupby(["cell_type","side"]).size().head(20).to_dict())
print(v[["pos_x","pos_y","pos_z"]].describe().loc[["min","max"]])
