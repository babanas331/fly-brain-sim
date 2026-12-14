import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
B=_KOK
a=pd.read_csv(B+r"\veri\neuron_annotations.tsv",sep="\t",low_memory=False)
con=pd.read_parquet(B+r"\model\Connectivity_783_duzeltilmis.parquet",columns=["Presynaptic_ID","Postsynaptic_ID","Excitatory","Connectivity"])
sign=con.groupby("Presynaptic_ID").Excitatory.first()
for t in ["lLN1_bc","lLN2X12","lLN2P_a","lLN2P_b","lLN2P_c","lLN2X03"]:
    m=a[a.cell_type==t]
    s=m.root_id.map(sign)
    print(f"{t:9s} n={len(m):3d} model işareti={s.value_counts().to_dict()} top_nt={m.top_nt.value_counts().to_dict()} known={m.known_nt.fillna('-').value_counts().to_dict()}")
ids=set(a.loc[a.cell_type.isin(["lLN1_bc","lLN2X12","lLN2P_a","lLN2P_b","lLN2P_c","lLN2X03"]),"root_id"])
c=con[con.Presynaptic_ID.isin(ids)&con.Postsynaptic_ID.isin(ids)]
print("bu grubun kendi içindeki bağlantıları: uyarıcı sinaps", c.loc[c.Excitatory>0,"Connectivity"].sum(), "engelleyici", c.loc[c.Excitatory<0,"Connectivity"].sum())
