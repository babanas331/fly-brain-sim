import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Açlık testi: açlık, tat nöronlarının hassasiyetini değiştirir (aç sinekte şeker nöronları daha güçlü,
acı nöronları daha zayıf ateşler: Inagaki ve ark. 2012/2014, LeDue ve ark. 2016).
Burada farklı şeker / acı ateşleme hızlarında beynin yeme kaslarının ne yaptığını ölçüyoruz (canlı dünyanın beyni)."""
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
w = con["Excitatory x Connectivity"].values.astype(float); pre = con["Presynaptic_Index"].values
w[alln[pre] & (w > 0)] *= 0.15
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = 1.75 * mV
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=pre, j=con["Postsynaptic_Index"].values); syn.w = w * 0.275 * mV
del con
sug = sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"))
bit = sel((a.cell_class == "gustatory") & (a.cell_sub_class == "bitter"))
photo = sel(a.cell_type == "R1-6")
def pois(ix, r=0):
    g = PoissonGroup(len(ix), rates=r * Hz); s = Synapses(g, neu, on_pre="v += 68.75*mV"); s.connect(i=np.arange(len(ix)), j=ix); return g, s
gs, ss = pois(sug); gb, sb = pois(bit); gp, sp = pois(photo, 10)
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
feed = sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED))
mon = SpikeMonitor(neu); net = Network(neu, syn, gs, ss, gb, sb, gp, sp, mon); net.store("bos")
for sr, br in [(0, 0), (20, 0), (40, 0), (60, 0), (90, 0), (120, 0), (150, 0), (150, 150), (150, 75), (90, 75), (90, 150)]:
    res = []
    for sd in [1, 2]:
        net.restore("bos"); seed(sd); gs.rates = sr * Hz; gb.rates = br * Hz
        n0 = mon.num_spikes; net.run(500 * ms)
        r = np.bincount(np.asarray(mon.i[n0:]), minlength=len(comp)) / 0.5
        res.append((int((r[feed] > 0).sum()), float(r[feed].mean())))
    print(f"şeker {sr:3d} Hz, acı {br:3d} Hz -> yeme kasları: " + " | ".join(f"{n}/{len(feed)} ort {m:.1f} Hz" for n, m in res), flush=True)
