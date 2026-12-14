import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
m=pd.read_feather(_os.path.join(_KOK, r"veri\banc\banc_888_meta.feather")).drop_duplicates("root_888")
se=m[m.super_class.isin(["sensory","sensory_ascending"])]
g=se.groupby("cell_sub_class").size()
print("duyu alt sınıfı:", len(g), "grup; 5+ nöronlu:", int((g>=5).sum()))
orn=se[se.cell_class=="olfactory_receptor_neuron"].cell_type.nunique(); print("koku tipi (glomerül):", orn)
vp=m[m.super_class=="visual_projection"].cell_type.value_counts(); print("görsel projeksiyon tipi:", len(vp), "| 5+:", int((vp>=5).sum()))
an=m[m.super_class=="ascending"].cell_type.value_counts(); print("çıkan nöron tipi:", len(an))
print(g.sort_values(ascending=False).head(40).to_dict())
