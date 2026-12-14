import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd, numpy as np
B=_KOK
a=pd.read_csv(B+r"\veri\neuron_annotations.tsv",sep="\t",low_memory=False)
con=pd.read_parquet(B+r"\model\Connectivity_783.parquet")
for t in ["DNa01","DNa02","DNp09","MDN"]:
    for sd in ["left","right"]:
        ids=a.loc[(a.cell_type==t)&(a.side==sd),"root_id"].values
        c=con[con.Postsynaptic_ID.isin(ids)]
        exc=c.loc[c.Excitatory>0,"Connectivity"].sum(); inh=c.loc[c.Excitatory<0,"Connectivity"].sum()
        print(f"{t:6s} {sd:5s} nöron={len(ids)}  gelen uyarıcı sinaps={exc:5d}  engelleyici={inh:5d}  net={exc-inh:5d}  girdi veren nöron={c.Presynaptic_ID.nunique()}")
