import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd, numpy as np
a = pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"), sep="\t", low_memory=False)
print(a[["pos_x","pos_y","pos_z"]].isna().sum().to_dict())
print(a[["pos_x","pos_y","pos_z"]].describe().loc[["min","max"]])
print(a.super_class.isna().sum(), a.cell_type.isna().sum(), a.cell_type.nunique(), a.top_nt.isna().sum())
mn = a[a.super_class=="motor"]
print(mn.cell_type.dropna().unique()[:60])
print(a.root_id.dtype)
