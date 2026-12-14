import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Sol/sağ dönme nöronu asimetrisi: farklı rastgele tohumlarla gürültülü beyin."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import seed, NeuronGroup, Synapses, SpikeMonitor, Network, mV, ms, prefs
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
neu.rfc = 2.2 * ms
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
syn.w = con["Excitatory x Connectivity"].values * 0.275 * mV
mon = SpikeMonitor(neu)
net = Network(neu, syn, mon)
tg = {f"{t}{sd[0].upper()}": int(a.loc[(a.cell_type == t) & (a.side == sd), "bi"].iloc[0])
      for t in ["DNa02", "DNa01"] for sd in ["left", "right"]}
L, Rr = a[a.side == "left"].bi.values, a[a.side == "right"].bi.values
for sd_ in [int(x) for x in sys.argv[2:]]:
    seed(sd_); neu.v = P["v_0"]; neu.g = 0 * mV; neu.sigma = float(sys.argv[1]) * mV
    n0 = mon.num_spikes; net.run(500 * ms); i = np.asarray(mon.i[n0:])
    cnt = np.bincount(i, minlength=len(comp))
    out = []
    for k, b in tg.items():
        c = con[con.Postsynaptic_Index == b]
        drive = (c["Excitatory x Connectivity"].values * cnt[c.Presynaptic_Index.values]).sum()
        top = c.assign(d=c["Excitatory x Connectivity"].values * cnt[c.Presynaptic_Index.values]).nlargest(3, "d")
        names = [f"{a.set_index('bi').cell_type.get(p, '?')}({a.set_index('bi').side.get(p, '?')[0]})" for p in top.Presynaptic_Index]
        out.append(f"{k}: ateş={cnt[b]} net_girdi={drive:.0f} başlıca={names}")
    print(f"tohum {sd_}: sol yarı ateş={cnt[L].sum()} sağ yarı={cnt[Rr].sum()}\n   " + "\n   ".join(out), flush=True)
