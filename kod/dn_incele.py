import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import numpy as np, pandas as pd
B=_KOK
a=pd.read_csv(B+r"\veri\neuron_annotations.tsv",sep="\t",low_memory=False)
comp=pd.read_csv(B+r"\model\Completeness_783.csv",index_col=0)
ids=comp.index.values
info=a.set_index("root_id")
for t in ["MDN","P9","oDN1","DNa01","DNa02","DNp09","DNg11","DNg12","DNp01","DNa03"]:
    m=a[(a.cell_type==t)|(a.hemibrain_type==t)|(a.synonyms.fillna("").str.contains(rf"\b{t}\b",regex=True))]
    print(t, len(m), m.cell_type.unique()[:5].tolist(), m.side.tolist())
for e in ["seker","aci","su","temizlenme","ses","ruzgar","rastgele"]:
    try: z=np.load(B+rf"\sonuc\{e}_1000ms.npz")
    except FileNotFoundError: print(e,"yok"); continue
    r=pd.Series(ids[z["neuron"]]).value_counts()
    d=info.reindex(r.index)
    dn=d[d.super_class=="descending"]
    s=pd.DataFrame({"type":dn.cell_type,"side":dn.side,"hz":r[dn.index]}).sort_values("hz",ascending=False)
    print(f"== {e}: DN firing {len(s)}"); print(s.head(12).to_string(index=False))
