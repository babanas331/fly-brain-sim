import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
B=_os.path.join(_KOK, r"veri\banc")
m=pd.read_feather(B+r"\banc_888_meta.feather")
print("tekrarlı root_id:", m.root_id.duplicated().sum(), "| root_888 tekrarlı:", m.root_888.duplicated().sum())
e=pd.read_feather(B+r"\banc_888_edgelist_simple_v3.feather", columns=["pre","post","count"])
ids=set(e.pre)|set(e.post)
print("kenar nöronları:", len(ids), "| meta.root_id içinde:", len(ids & set(m.root_id)), "| meta.root_888 içinde:", len(ids & set(m.root_888.dropna().astype("int64"))))
mm=m.drop_duplicates("root_id").set_index("root_id")
print("min count:", e["count"].min(), "sinaps:", int(e["count"].sum()))
nt=mm.neurotransmitter_predicted; sc=mm.super_class
pn=e.pre.map(nt); ps=e.pre.map(sc)
print("kimyasalı bilinmeyen öncül sinaps %", round(100*e.loc[pn.isna(),"count"].sum()/e["count"].sum(),1))
print("öncülü glia/not_a_neuron/trachea sinaps %", round(100*e.loc[ps.isin(["glia","not_a_neuron","trachea"]),"count"].sum()/e["count"].sum(),2))
fw=pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"),sep="\t",low_memory=False)
print("FlyWire sugar/low_salt tipleri:", sorted(set(fw.loc[(fw.cell_class=="gustatory")&(fw.cell_sub_class=="sugar/low_salt"),"cell_type"].dropna())))
dup=m[m.root_id.duplicated(keep=False)]; print("tekrar örneği:", dup[["root_id","super_class","cell_type","status"]].head(4).to_string())
