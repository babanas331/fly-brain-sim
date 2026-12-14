import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd
a=pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"),sep="\t",low_memory=False)
for nm,m in [("ORN (ön, anten lobu)",a.cell_class=="olfactory"),("Kenyon (arka, kaliks)",a.cell_class=="Kenyon_Cell"),("ocellar(üst)",a.cell_sub_class=="ocellar"),("gustatory(alt)",a.cell_class=="gustatory")]:
    print(nm, a.loc[m,["pos_x","pos_y","pos_z"]].mean().round(0).to_dict())
for sd in ["left","right"]:
    r=a[(a.cell_type=="R1-6")&(a.side==sd)]
    print("R1-6",sd, r[["pos_x","pos_y","pos_z"]].describe().loc[["min","mean","max"]].round(0).to_dict())
