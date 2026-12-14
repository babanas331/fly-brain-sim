import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Uyum (spike-frequency adaptation) + -70 mV taban testi.
Kullanım: saglik2.py <b_mV> <pencereler>   örn: saglik2.py 0.5 0,0,0,0,seker,0
b=0 -> uyum yok. Her pencere 500 ms. 'seker' = şeker tadı nöronları 150 Hz."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import seed, NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs
prefs.codegen.target = "cython"
B = _KOK
B_ADAPT = float(sys.argv[1]); SEQ = sys.argv[2].split(",")
SIGMA = float(sys.argv[3]) if len(sys.argv) > 3 else 1.8
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
info = a.set_index("bi")
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms, tau_a=200 * ms, b_a=B_ADAPT * mV)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g - wa) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
dwa/dt = -wa / tau_a : volt
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV; wa += b_a",
                  refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = SIGMA * mV
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
syn.w = con["Excitatory x Connectivity"].values * 0.275 * mV
sug = sorted(int(x) for x in a.loc[(a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"), "bi"])
pg = PoissonGroup(len(sug), rates=0 * Hz)
ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(sug)), j=np.array(sug))
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
feed = sorted(int(x) for x in a.loc[(a.super_class == "motor") & a.cell_sub_class.isin(FEED), "bi"])
walk = {t: sorted(int(x) for x in a.loc[a.cell_type == t, "bi"]) for t in ["DNp09", "DNa01", "DNa02", "MDN", "DNp01"]}
photo = sorted(int(x) for x in a.loc[a.cell_type == "R1-6", "bi"])
pg2 = PoissonGroup(len(photo), rates=0 * Hz)
ps2 = Synapses(pg2, neu, on_pre="v += 68.75*mV"); ps2.connect(i=np.arange(len(photo)), j=np.array(photo))
mon = SpikeMonitor(neu)
net = Network(neu, syn, pg, ps, pg2, ps2, mon)
seed(3)
print(f"uyum b={B_ADAPT} mV, gürültü {SIGMA} mV, taban -70 mV")
for k, w in enumerate(SEQ):
    pg.rates = (150 if "seker" in w else 0) * Hz
    pg2.rates = (10 if "isik" in w else 0) * Hz
    n0 = mon.num_spikes; net.run(500 * ms)
    i = np.asarray(mon.i[n0:]); r = np.bincount(i, minlength=len(comp)) / 0.5
    fe = int((r[feed] > 0).sum())
    wk = {t: round(float(r[v].mean()), 1) for t, v in walk.items()}
    print(f"pencere {k+1} [{w:11s}] ort {r.mean():.2f} Hz | aktif %{100*(r>0).mean():.1f} | >200Hz: {(r>200).sum()} | "
          f"ateşleyen yeme kas nöronu: {fe}/{len(feed)} | yürüme DN (Hz): {wk}", flush=True)
