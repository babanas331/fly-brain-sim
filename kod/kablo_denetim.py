import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd, numpy as np
B=_KOK
a=pd.read_csv(B+r"\veri\neuron_annotations.tsv",sep="\t",low_memory=False)
con=pd.read_parquet(B+r"\model\Connectivity_783.parquet",columns=["Presynaptic_ID","Excitatory","Connectivity"])
# 1) Dale kuralı: bir nöronun tüm çıkışları aynı işarette mi?
g=con.groupby("Presynaptic_ID").Excitatory.agg(["min","max","count"])
print("çıkışları karışık işaretli nöron:", int((g["min"]!=g["max"]).sum()), "/", len(g))
sign=con.groupby("Presynaptic_ID").Excitatory.first()
# 2) Deneysel (known_nt) bilgiyle karşılaştır
k=a[a.known_nt.notna()][["root_id","cell_type","known_nt","known_nt_source","top_nt","top_nt_conf"]].copy()
print("deneysel nörotransmitteri bilinen nöron:", len(k)); print(k.known_nt.value_counts().to_dict())
EXC={"acetylcholine":1,"dopamine":1,"serotonin":1,"octopamine":1,"tyramine":1,"histamine":-1,"gaba":-1,"glutamate":-1}
def exp_sign(s):
    parts=[p.strip() for p in str(s).replace(";",",").split(",")]
    vals={EXC.get(p) for p in parts if p in EXC}
    return vals.pop() if len(vals)==1 else None
k["deney_isaret"]=k.known_nt.map(exp_sign)
k["model_isaret"]=k.root_id.map(sign)
k=k[k.model_isaret.notna()&k.deney_isaret.notna()]
bad=k[k.deney_isaret!=k.model_isaret]
print("modelde olup deneysel işareti net olan:", len(k), " çelişen:", len(bad))
print(bad.groupby(["cell_type","known_nt","top_nt"]).size().sort_values(ascending=False).head(25).to_string())
print(bad.known_nt_source.value_counts().head(8).to_dict())
