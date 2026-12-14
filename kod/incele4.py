import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd
a = pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"), sep="\t", low_memory=False)
con = pd.read_parquet(_os.path.join(_KOK, r"model\Connectivity_783.parquet"), columns=["Presynaptic_ID","Excitatory","Connectivity"])
m = con.merge(a[["root_id","top_nt"]], left_on="Presynaptic_ID", right_on="root_id", how="left")
print(m.groupby(m.top_nt.fillna("bilinmiyor")).Excitatory.agg(["mean","count"]))
print(con.Connectivity.describe())
