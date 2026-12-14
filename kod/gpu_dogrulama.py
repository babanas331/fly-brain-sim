"""Ekran kartı beyni, Brian2 beyniyle aynı tepkileri veriyor mu? Her sütun ayrı bir koşul (aynı anda).
Karşılaştırma (Brian2, aynı model): kod/yeme_esik_test.py, kod/kacis_duzelt_test.py (k=0.15), kod/dokunma_simetri_test.py."""
import sys, os, time, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin, BASE

KOS = ["ışık", "şeker 30", "şeker 60", "şeker 150", "yaklaşan 30", "yaklaşan 60", "ses 100", "karın dokunuşu"]
t0 = time.time()
br = Beyin(n_sinek=len(KOS), tohum=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
print(f"beyin kuruldu ({time.time()-t0:.0f} sn), GPU bellek {torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)
a = br.a; sel = br.sec
foto = sel(a.cell_type == "R1-6"); sug = sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"))
loom = sel(a.cell_type.isin(["LC4", "LPLC2"])); jo = sel(a.cell_type.fillna("").str.match(r"JO-[AB]"))
asc = a[a.super_class == "ascending"]
kop = json.load(open(os.path.join(BASE, "sonuc", "dokunma_kopru.json"), encoding="utf-8"))["karin"]["hiz"]
tb = {}
for t in sorted(set(k.split("|")[0] for k in kop)):
    m = (kop.get(t + "|left", 0.0) + kop.get(t + "|right", 0.0)) / 2
    for b in asc[asc.cell_type == t].bi.astype(int): tb[b] = max(tb.get(b, 0.0), m)
gir = np.unique(np.concatenate([foto, sug, loom, jo, np.array(sorted(tb), dtype=int)]))
pos = {b: i for i, b in enumerate(gir)}
R = np.zeros((len(gir), len(KOS)), np.float32)
R[[pos[b] for b in foto], :] = 10
for c, hz in [(1, 30), (2, 60), (3, 150)]: R[[pos[b] for b in sug], c] = hz
for c, hz in [(4, 30), (5, 60)]: R[[pos[b] for b in loom], c] = hz
R[[pos[b] for b in jo], 6] = 100
for b, hz in tb.items(): R[pos[b], 7] = hz
br.girdi(gir, R)
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
O = {t: sel(a.cell_type == t) for t in ["DNg100", "DNg97", "DNb08", "DNp09", "MDN", "DNp01"]}
O["donL"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left"))
O["donR"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right"))
O["yeme"] = sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED))
torch.cuda.synchronize(); t1 = time.time()
c1 = br.calis(500)                      # ilk 500 ms (kaçış testleri bu pencerede)
c2 = br.calis(1500)
torch.cuda.synchronize(); sure = time.time() - t1
tot = c1 + c2
print(f"2 sn sinek zamanı, {len(KOS)} sinek: {sure:.1f} sn sürdü", flush=True)
for c, k in enumerate(KOS):
    r5 = {t: c1[c, v].mean() / 0.5 for t, v in O.items()}
    r2 = {t: tot[c, v].mean() / 2.0 for t, v in O.items()}
    act = (tot[c] > 0).mean() * 100; hi = int((tot[c] / 2.0 > 200).sum())
    print(f"[{k:15s}] ilk 0.5 sn: dev lif {r5['DNp01']:.1f} Hz, DNg100 {r5['DNg100']:.1f}, DNg97 {r5['DNg97']:.1f}, yeme {r5['yeme']:.1f} | "
          f"2 sn: yeme {r2['yeme']:.2f}, dev lif {r2['DNp01']:.2f}, sol {r2['donL']:.1f} sağ {r2['donR']:.1f}, MDN {r2['MDN']:.1f} | aktif %{act:.1f}, >200Hz {hi}", flush=True)
