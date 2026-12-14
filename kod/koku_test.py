import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Kendiliğinden aktivite için gürültü seviyesi denemesi."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import NeuronGroup, Synapses, SpikeMonitor, Network, mV, ms, prefs
prefs.codegen.target = "cython"
B = _KOK
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV",
                  refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
syn.w = con["Excitatory x Connectivity"].values * 0.275 * mV
mon = SpikeMonitor(neu)
net = Network(neu, syn, mon)
from brian2 import PoissonGroup, Hz
dn = a[a.super_class == "descending"].set_index("bi")
def grp(types, side): return sorted(int(x) for x in a.loc[a.cell_type.isin(types) & (a.side == side), "bi"])
COND = {"yok": [], "meyve kokusu SOL": grp(["ORN_DM1","ORN_DM4","ORN_VA2"], "left"),
        "meyve kokusu SAG": grp(["ORN_DM1","ORN_DM4","ORN_VA2"], "right"),
        "CO2 SOL": grp(["ORN_V"], "left"), "seker tadi": sorted(int(x) for x in a.loc[(a.cell_class=="gustatory")&(a.cell_sub_class=="sugar"),"bi"])}
allt = sorted(set(sum(COND.values(), [])))
pg = PoissonGroup(len(allt), rates=0*Hz); ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(allt)), j=np.array(allt))
net.add(pg, ps)
pos = {b: k for k, b in enumerate(allt)}
neu.sigma = float(sys.argv[1]) * mV
net.run(200*ms)
T = ["DNp09", "DNa01", "DNa02", "MDN", "DNp01"]
for name, tg in COND.items():
    r = np.zeros(len(allt)); r[[pos[b] for b in tg]] = 120; pg.rates = r * Hz
    n0 = mon.num_spikes; net.run(500*ms); i = np.asarray(mon.i[n0:])
    out = {}
    for t in T:
        for sd in ["left","right"]:
            ids = dn.index[(dn.cell_type==t)&(dn.side==sd)].values
            out[f"{t}{sd[0].upper()}"] = int(np.isin(i, ids).sum())
    dni = pd.Series(i[np.isin(i, dn.index.values)]).map(dn.cell_type).value_counts()
    print(f"{name:18s} yürüme DN: {out} | en çok ateşleyen DN: {dni.head(5).to_dict()}", flush=True)
