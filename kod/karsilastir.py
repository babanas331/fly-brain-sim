import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
B=_KOK
a=pd.read_csv(B+r"\veri\neuron_annotations.tsv",sep="\t",low_memory=False)
comp=pd.read_csv(B+r"\model\Completeness_783.csv",index_col=0); ids=comp.index.values
info=a.set_index("root_id")
for f in ["seker_1000ms.npz","seker_1000ms_duz.npz"]:
    z=np.load(B+"\sonuc\\"+f); r=pd.Series(ids[z["neuron"]]).value_counts()
    d=info.reindex(r.index)
    mot=d[d.super_class=="motor"]
    print(f, "| ateşleyen:", len(r), "| motor:", len(mot), mot.cell_sub_class.value_counts().to_dict())
o=np.load(B+r"\sonuc\seker_1000ms.npz"); n=np.load(B+r"\sonuc\seker_1000ms_duz.npz")
so=set(ids[o["neuron"]]); sn=set(ids[n["neuron"]])
print("ortak ateşleyen:", len(so&sn), "sadece eski:", len(so-sn), "sadece yeni:", len(sn-so))
