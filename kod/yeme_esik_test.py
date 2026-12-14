import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Yemeksiz 'yiyor' testi: canlı dünyanın okuduğu gibi 100 ms pencerelerde yeme kası ortalaması.
Yemek yokken (ışık / koku / rüzgâr) ve şekerdeyken eşik aşılma oranlarını karşılaştırır."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import seed, NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs, BrianLogger
BrianLogger.log_level_error(); prefs.codegen.target = "cython"
B = _KOK
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
sel = lambda m: np.array(sorted(int(x) for x in a.loc[m, "bi"]))
alln = np.zeros(len(comp), bool); alln[sel(a.cell_class == "ALLN")] = True
w = con["Excitatory x Connectivity"].values.astype(float); pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values
w[alln[pre] & (w > 0)] *= 0.15
w[np.isin(post, sel(a.cell_type == "DNp01"))] *= 0.15
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = 1.75 * mV
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=pre, j=post); syn.w = w * 0.275 * mV
del con
def pois(ix, r=0):
    g = PoissonGroup(len(ix), rates=r * Hz); s = Synapses(g, neu, on_pre="v += 68.75*mV"); s.connect(i=np.arange(len(ix)), j=ix); return g, s
FRUIT = ["ORN_DM1", "ORN_DM4", "ORN_VA2"]
G = {"seker": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar")),
     "kokuL": sel(a.cell_type.isin(FRUIT) & (a.side == "left")), "kokuR": sel(a.cell_type.isin(FRUIT) & (a.side == "right")),
     "ruzL": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "wind_gravity") & (a.side == "left")),
     "ruzR": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "wind_gravity") & (a.side == "right")),
     "isik": sel(a.cell_type == "R1-6")}
PG = {k: pois(v) for k, v in G.items()}
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
feed = sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED))
fty = a.set_index("bi").cell_type
print("yeme kası sayısı:", len(feed), flush=True)
mon = SpikeMonitor(neu)
net = Network(neu, syn, mon, *[x for p in PG.values() for x in p]); net.store("bos")
KOND = [("ışık", {}), ("ışık+koku", {"kokuL": 120, "kokuR": 120}), ("ışık+koku+rüzgâr", {"kokuL": 120, "kokuR": 120, "ruzL": 70, "ruzR": 120}),
        ("şeker 30", {"seker": 30}), ("şeker 60", {"seker": 60}), ("şeker 110", {"seker": 110}), ("şeker 150", {"seker": 150})]
for ad, kr in KOND:
    out = []
    for sd in [1, 2]:
        net.restore("bos"); seed(sd)
        for k, (g, s) in PG.items(): g.rates = (10 if k == "isik" else kr.get(k, 0)) * Hz
        n0 = mon.num_spikes; net.run(2000 * ms)
        ii = np.asarray(mon.i[n0:]); tt = np.asarray(mon.t[n0:] / ms) - float(net.t / ms) + 2000
        m = np.isin(ii, feed)
        wins = np.array([np.sum(m & (tt >= q) & (tt < q + 100)) / len(feed) / 0.1 for q in range(0, 2000, 100)])
        top = pd.Series(fty.reindex(ii[m]).values).value_counts().head(4).to_dict()
        out.append(f"ort {wins.mean():.2f} | >2: {np.mean(wins>2):.0%} >4: {np.mean(wins>4):.0%} >6: {np.mean(wins>6):.0%} | max {wins.max():.1f} | {top}")
    print(f"[{ad}]\n   " + "\n   ".join(out), flush=True)
