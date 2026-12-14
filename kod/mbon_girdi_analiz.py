"""MBON'lar kokuda neden sessiz? Sola koku altında her MBON'a gelen girdi: gönderen sınıfına göre (hız x ağırlık), uyarıcı/bastırıcı."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin, BASE
br = Beyin(3, tohum=4); a = br.a; sel = br.sec
foto = sel(a.cell_type == "R1-6"); orn = sel(a.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"]) & (a.side == "left"))
gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 3), np.float32); R[:len(foto)] = 10; R[len(foto):] = 0 if (len(sys.argv) > 1 and sys.argv[1] == "dinlenme") else 120
br.girdi(gir, R); rate = (br.calis(2000) / 2.0).mean(0)
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = con["Excitatory x Connectivity"].values.astype(float)
cls = a.set_index("bi").cell_class.reindex(range(br.N)).fillna("?").values
ty = a.set_index("bi").cell_type.reindex(range(br.N)).fillna("?").values
print("durum:", sys.argv[1] if len(sys.argv) > 1 else "koku")
for t in ["MBON12", "MBON14", "MBON11", "MBON03", "MBON27", "MBON01"]:
    tg = sel((a.cell_type == t) & (a.side == "left"))
    m = np.isin(post, tg)
    df = pd.DataFrame({"sinif": cls[pre[m]], "tur": ty[pre[m]], "w": w[m], "hiz": rate[pre[m]]})
    df["etki"] = df.w * df.hiz * 0.275 / len(tg)               # mV/s, nöron başına
    s = df.groupby("sinif").agg(sinaps=("w", lambda x: int(np.abs(x).sum())), etki=("etki", "sum")).sort_values("etki")
    kc = df[df.sinif == "Kenyon_Cell"]
    print(f"\n{t} (sol, {len(tg)} nöron, hız {rate[tg].mean():.1f} Hz): uyarıcı toplam {df.etki[df.etki>0].sum():.0f}, bastırıcı {df.etki[df.etki<0].sum():.0f} mV/s | KC sinaps {int(kc.w.abs().sum())}, aktif KC'den gelen {kc.etki.sum():.0f}")
    print("  en büyük bastırıcılar:", df.groupby("tur").etki.sum().sort_values().head(4).round(0).to_dict())
    print("  en büyük uyarıcılar:", df.groupby("tur").etki.sum().sort_values(ascending=False).head(4).round(0).to_dict())
