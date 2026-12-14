import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Duyu taraması: her duyu grubunu uyar (duyu alt sınıfı / koku glomerülü / görsel projeksiyon tipi),
DN taramasında bacakları en çok çalıştıran inen nöronların ve bacak kas havuzlarının tepkisini ölç.
Sonuç: sonuc/duyu_tarama.csv"""
import sys, time, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import PoissonGroup, Synapses, SpikeMonitor, Network, ms, Hz, mV
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import banc_ag

OUT = _os.path.join(_KOK, r"sonuc\duyu_tarama.csv")
T_MS = 500
t0 = time.time()
d = banc_ag.yukle(); mv = d["meta"]; N = len(d["ids"])
neu, syn = banc_ag.ag(d)
pos = lambda mask: np.where(mask.fillna(False).values)[0]

dn = pd.read_csv(_os.path.join(_KOK, r"sonuc\dn_tarama.csv"))
dn = dn.sort_values("aktif_bacak_mn", ascending=False)
WALK = dn[dn.aktif_bacak_mn >= 20].dn_type.head(15).tolist()
for k in ["DNg100", "DNg97", "DNb08"]:
    if k not in WALK: WALK.append(k)
print("izlenen yürütücü DN'ler:", WALK, flush=True)
WIDX = {t: pos(mv.cell_type == t) for t in WALK}
TURN = {s: pos(mv.cell_type.isin(["DNa01", "DNa02"]) & (mv.side == s)) for s in ["left", "right"]}
POOLS = {f"{n}{s[0].upper()}": pos((mv.cell_class == "leg_motor_neuron") & (mv.neuromere == n) & (mv.side == s))
         for n in ["T1", "T2", "T3"] for s in ["left", "right"]}
legmn = np.concatenate(list(POOLS.values()))
FEED = pos(mv.cell_class.isin(["proboscis_motor_neuron", "pharynx_motor_neuron"]))
ESC = pos(mv.cell_type == "DNp01")

groups = []
se = mv[mv.super_class.isin(["sensory", "sensory_ascending"])]
for sc, n in se.cell_sub_class.value_counts().items():
    if n >= 5: groups.append(("duyu", sc, pos(mv.cell_sub_class == sc), 100))
orn = mv[mv.cell_class == "olfactory_receptor_neuron"]
for ct, n in orn.cell_type.value_counts().items():
    if n >= 5: groups.append(("koku", ct, pos(mv.cell_type == ct), 100))
vp = mv[mv.super_class == "visual_projection"]
for ct, n in vp.cell_type.value_counts().items():
    if n >= 5: groups.append(("gorsel", ct, pos(mv.cell_type == ct), 60))
done = set(pd.read_csv(OUT).grup) if os.path.exists(OUT) else set()
print(f"{len(groups)} grup (bitmiş {len(done)}), kurulum {time.time()-t0:.0f} sn", flush=True)

mon = SpikeMonitor(neu); net = Network(neu, syn, mon); net.store("bos")
for k, (tur, ad, tgt, hz) in enumerate(groups):
    if ad in done: continue
    tt = time.time()
    net.restore("bos")
    g = PoissonGroup(len(tgt), rates=hz * Hz)
    s = Synapses(g, neu, on_pre="v += 68.75*mV"); s.connect(i=np.arange(len(tgt)), j=tgt)
    net.add(g, s); net.run(T_MS * ms); net.remove(g, s)
    i = np.asarray(mon.i[:]); rate = np.bincount(i, minlength=N) / (T_MS / 1000)
    row = {"tur": tur, "grup": ad, "n": len(tgt)}
    for t, v in WIDX.items(): row[t] = round(float(rate[v].mean()), 1)
    row["yurutucu_ort"] = round(float(np.mean([rate[v].mean() for v in WIDX.values()])), 2)
    row["donL"] = round(float(rate[TURN["left"]].mean()), 1); row["donR"] = round(float(rate[TURN["right"]].mean()), 1)
    row["bacak_ort"] = round(float(rate[legmn].mean()), 2); row["aktif_bacak_mn"] = int((rate[legmn] > 0).sum())
    row["yeme_mn"] = int((rate[FEED] > 0).sum()); row["kacis"] = round(float(rate[ESC].mean()), 1)
    row["toplam_ort_hz"] = round(float(rate.mean()), 3); row[">200hz"] = int((rate > 200).sum())
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    if k % 20 == 0 or row["aktif_bacak_mn"] >= 10 or row["yurutucu_ort"] > 2:
        print(f"[{k+1}/{len(groups)}] {tur:6s} {ad[:40]:40s} yürütücü {row['yurutucu_ort']:5.2f} Hz | aktif bacak MN {row['aktif_bacak_mn']:3d} | "
              f"dön L/R {row['donL']}/{row['donR']} | {time.time()-tt:.0f} sn", flush=True)
print(f"bitti, toplam {time.time()-t0:.0f} sn", flush=True)
