import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
pd.set_option("display.width",250)
B=_os.path.join(_KOK, r"veri\banc")
m=pd.read_feather(B+r"\banc_888_meta.feather")
mo=m[m.super_class=="motor"]
print("MOTOR body_part_effector:", mo.body_part_effector.value_counts(dropna=False).head(25).to_dict())
print("MOTOR neuromere:", mo.neuromere.value_counts(dropna=False).to_dict())
print("MOTOR cell_class:", mo.cell_class.value_counts(dropna=False).head(15).to_dict())
leg=mo[mo.body_part_effector.fillna("").str.contains("leg",case=False)]
print("leg MN by neuromere/side:", leg.groupby(["neuromere","side"]).size().to_dict())
print("leg MN sub classes:", leg.cell_sub_class.value_counts().head(20).to_dict())
se=m[m.super_class.isin(["sensory","sensory_ascending"])]
print("SENSORY cell_class:", se.cell_class.value_counts().head(25).to_dict())
g=se[se.cell_class.fillna("").str.contains("gustat",case=False)]
print("GUST sub:", g.cell_sub_class.value_counts().head(20).to_dict())
print("GUST body part:", g.body_part_sensory.value_counts().head(10).to_dict())
o=se[se.cell_class=="olfactory_receptor_neuron"]; print("ORN types sample:", o.cell_type.value_counts().head(8).to_dict())
for t in ["ORN_DM1","ORN_DM4","ORN_VA2"]: print(t, (o.cell_type==t).sum(), o[o.cell_type==t].side.value_counts().to_dict())
jo=se[se.cell_class.fillna("").str.contains("johnston|chordotonal",case=False)]
print("JO/chordo sub:", jo.cell_sub_class.value_counts().head(15).to_dict())
print("JO/chordo body part:", jo.body_part_sensory.value_counts().head(10).to_dict())
ph=se[se.cell_class=="photoreceptor_neuron"]; print("photo types:", ph.cell_type.value_counts().head(8).to_dict(), ph.side.value_counts().to_dict())
for t in ["DNa01","DNa02","DNp09","MDN","DNp01","DNg100","DNg97","DNb08","LC4","LPLC2"]:
    x=m[(m.cell_type==t)|(m.fafb_cell_type==t)]; print(t, len(x), x.side.value_counts().to_dict())
print("nt predicted:", m.neurotransmitter_predicted.value_counts(dropna=False).head(10).to_dict())
