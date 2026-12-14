import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd
pd.set_option("display.width", 200)
a = pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"), sep="\t", low_memory=False)
print(a.loc[a.super_class=="sensory","cell_class"].value_counts().to_dict())
g = a[a.cell_class=="gustatory"]
print("gustatory", len(g)); print(g.cell_sub_class.value_counts(dropna=False).to_dict()); print(g.cell_type.value_counts(dropna=False).head(15).to_dict())
m = a[a.super_class=="motor"]
print("motor", len(m)); print(m.cell_class.value_counts(dropna=False).to_dict()); print(m.cell_type.value_counts(dropna=False).head(40).to_dict())
mech = a[a.cell_class=="mechanosensory"]
print("mech", mech.cell_sub_class.value_counts(dropna=False).to_dict())
print(a.top_nt.value_counts(dropna=False).to_dict())
comp = pd.read_csv(_os.path.join(_KOK, r"model\Completeness_783.csv"), index_col=0)
print(comp.shape, comp.columns.tolist(), comp.index[:3].tolist())
con = pd.read_parquet(_os.path.join(_KOK, r"model\Connectivity_783.parquet"))
print(con.shape, con.columns.tolist()); print(con.head(3))
print("annot ids in comp:", a.root_id.isin(comp.index).sum())
