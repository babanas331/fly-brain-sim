import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import pandas as pd
a=pd.read_csv(_os.path.join(_KOK, r"veri\neuron_annotations.tsv"),sep="\t",low_memory=False)
o=a[a.cell_class=="olfactory"]
print(o.cell_type.value_counts().head(60).to_dict())
for t in ["ORN_DM1","ORN_DM4","ORN_DM2","ORN_VA2","ORN_DA2","ORN_V","ORN_DL5","ORN_VM7d"]:
    m=o[o.cell_type==t]; print(t,len(m),m.side.value_counts().to_dict())
