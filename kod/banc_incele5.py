import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
B=_os.path.join(_KOK, r"veri\banc")
m=pd.read_feather(B+r"\banc_888_meta.feather")
print(m[["root_id","root_888","root_890"]].dtypes.to_dict()); print(m[["root_id","root_888"]].head(3))
e=pd.read_feather(B+r"\banc_888_edgelist_simple_v3.feather", columns=["pre","post"])
ids=pd.Index(pd.unique(np.concatenate([e.pre.values,e.post.values]))).astype("int64"); print("edge dtype", e.pre.dtype)
for c in ["root_id","root_888","root_890","root_850"]:
    s=pd.to_numeric(m[c],errors="coerce").dropna().astype("int64")
    print(c, "eşleşen:", ids.isin(s).sum(), "/", len(ids))
n=pd.read_csv(B+r"\banc_888_neurotransmitter_prediction_v2.csv", usecols=["root_id","neurotransmitter_predicted"])
print("nt csv eşleşen:", ids.isin(pd.to_numeric(n.root_id,errors="coerce")).sum(), "| nt csv satır:", len(n))
p=pd.read_parquet(B+r"\cell_representative_point.parquet", columns=["pt_root_id","pt_position"])
print("konum eşleşen:", ids.isin(pd.to_numeric(p.pt_root_id,errors="coerce")).sum())
