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
dn = a[a.super_class == "descending"].set_index("bi")
WALK = ["DNp09", "DNa01", "DNa02", "MDN", "DNp01"]
for s in [float(x) for x in sys.argv[1:]]:
    neu.sigma = s * mV
    n0 = mon.num_spikes; t0 = time.time(); tstart = float(net.t / ms)
    net.run(300 * ms)
    i = np.asarray(mon.i[n0:]); el = time.time() - t0
    rate = len(i) / len(comp) / 0.3
    dni = pd.Series(i[np.isin(i, dn.index.values)]).value_counts()
    walk = {t: int(dni.reindex(dn.index[dn.cell_type == t]).fillna(0).sum()) for t in WALK}
    print(f"sigma={s} mV: ortalama {rate:.2f} Hz, aktif nöron {len(np.unique(i))}, ateşleyen DN {len(dni)}, yürüme DN ateşleri(300ms) {walk}, süre {el:.0f} sn", flush=True)
