import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
m=pd.read_feather(_os.path.join(_KOK, r"veri\banc\banc_888_meta.feather")).drop_duplicates("root_888")
for t in ["R1-6","R7","R8","L1","L2","L3","L4","L5","Mi1","Tm3","T4a","T5a","LC4","LPLC2"]:
    x=m[m.cell_type==t]; print(f"{t:6s} toplam {len(x):5d}  sol {int((x.side=='left').sum()):5d}  sağ {int((x.side=='right').sum()):5d}")
lm=m[m.cell_class=="lamina_monopolar"]; print("lamina_monopolar tipleri:", lm.cell_type.value_counts().head(8).to_dict())
