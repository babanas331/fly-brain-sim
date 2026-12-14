import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import seed, NeuronGroup, Synapses, PoissonGroup, Network, SpikeMonitor, mV, ms, Hz, prefs, BrianLogger
BrianLogger.log_level_error(); prefs.codegen.target = "cython"
B = _KOK
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = 1.75 * mV
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values); syn.w = con["Excitatory x Connectivity"].values * 0.275 * mV
foto = np.array(sorted(a.loc[a.cell_type == "R1-6", "bi"].astype(int)))
pg = PoissonGroup(len(foto), rates=10 * Hz); ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(foto)), j=foto)
mon = SpikeMonitor(neu); net = Network(neu, syn, pg, ps, mon); net.run(20 * ms)
t = time.time(); net.run(200 * ms); print(f"Brian2 (şu anki beyin): 1 sinek-saniyesi = {(time.time()-t)/0.2:.1f} sn", flush=True)
