import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import NeuronGroup, Synapses, SpikeMonitor, SpikeGeneratorGroup, Network, mV, ms, prefs, BrianLogger, defaultclock
BrianLogger.log_level_error(); prefs.codegen.target = "cython"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esitlik_ortak import girdi_ates
B = _KOK
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
sel = lambda m: np.array(sorted(int(x) for x in a.loc[m, "bi"]))
alln = np.zeros(len(comp), bool); alln[sel(a.cell_class == "ALLN")] = True
w = con["Excitatory x Connectivity"].values.astype(float); pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values
w[alln[pre] & (w > 0)] *= 0.15; w[np.isin(post, sel(a.cell_type == "DNp01"))] *= 0.15
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = 0 * mV
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=pre, j=post); syn.w = w * 0.275 * mV
sug = sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"))
st, ix = girdi_ates(len(sug))
gen = SpikeGeneratorGroup(len(sug), ix, st * 0.1 * ms)
gs = Synapses(gen, neu, on_pre="v += 68.75*mV"); gs.connect(i=np.arange(len(sug)), j=sug)
mon = SpikeMonitor(neu); net = Network(neu, syn, gen, gs, mon); net.run(500 * ms)
c = np.bincount(np.asarray(mon.i[:]), minlength=len(comp))
np.save(B + r"\sonuc\esitlik_brian.npy", c)
np.save(B + r"\sonuc\esitlik_brian_ilk.npy", np.stack([np.asarray(mon.i[:]), np.round(np.asarray(mon.t[:] / ms) * 10).astype(int)]))
print("brian toplam ateşleme", c.sum(), "dt", defaultclock.dt)
