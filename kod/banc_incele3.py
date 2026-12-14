import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
B=_os.path.join(_KOK, r"veri\banc")
m=pd.read_feather(B+r"\banc_888_meta.feather")
fw=pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"),sep="\t",low_memory=False)
lab=m[m.cell_sub_class.fillna("").str.startswith("labellum")]
print("labellum GRN cell_types:", lab.cell_type.value_counts().head(15).to_dict())
print("labellum fafb_cell_type:", lab.fafb_cell_type.value_counts().head(15).to_dict())
for mod in ["sugar","bitter","water"]:
    t=set(fw.loc[(fw.cell_class=="gustatory")&(fw.cell_sub_class==mod),"cell_type"].dropna())
    hit=m[m.fafb_cell_type.isin(t)|m.cell_type.isin(t)]
    print(mod, "FlyWire tipleri:", sorted(t)[:8], "-> BANC eşleşen:", len(hit), hit.side.value_counts().to_dict())
print("cell_function örnek (GRN):", lab.cell_function.value_counts().head(10).to_dict())
e=pd.read_feather(B+r"\banc_888_edgelist_simple_v3.feather", columns=["pre","count"])
nt=m.set_index("root_id").neurotransmitter_predicted
pre_nt=e.pre.map(nt)
print("bağlantı:", len(e), "sinaps:", int(e["count"].sum()))
print("kimyasalı bilinmeyen öncül: bağlantı %", round(100*pre_nt.isna().mean(),1), "sinaps %", round(100*e.loc[pre_nt.isna(),"count"].sum()/e["count"].sum(),1))
sc=m.set_index("root_id").super_class
print("öncül sınıfı bilinmeyen (None) sinaps %", round(100*e.loc[e.pre.map(sc).isna(),"count"].sum()/e["count"].sum(),1))
