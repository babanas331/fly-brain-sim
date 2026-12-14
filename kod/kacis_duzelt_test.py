import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Dev lif (DNp01) girdi ölçeği testi. Dev lif çok büyük bir nöron -> uyarılması zor (düşük giriş direnci).
k = dev life gelen tüm sinapsların çarpanı. İstenen: gürültüyle kendiliğinden kaçış ~0, ama
yaklaşan nesne (LC4 + LPLC2, 60 Hz) ve ses (JO-A/B) hâlâ kaçış yaptırsın."""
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
GF = sel(a.cell_type == "DNp01"); isgf = np.isin(post, GF)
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
gp, sp = pois(sel(a.cell_type == "R1-6"), 10)
gl, sl = pois(sel(a.cell_type.isin(["LC4", "LPLC2"])))
gj, sj = pois(sel(a.cell_type.fillna("").str.match(r"JO-[AB]")))
FWD = sel(a.cell_type.isin(["DNg100", "DNg97", "DNb08", "DNp09"]))
mon = SpikeMonitor(neu); net = Network(neu, syn, gp, sp, gl, sl, gj, sj, mon); net.store("bos")
w0 = np.asarray(syn.w[:] / mV).copy()
KS = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1.0, 0.1, 0.07, 0.05, 0.03]
for k in KS:
    out = []
    for ad, lr, jr, T in [("gürültü (uyaransız)", 0, 0, 4000), ("yaklaşan nesne 30 Hz", 30, 0, 500),
                          ("yaklaşan nesne 60 Hz", 60, 0, 500), ("ses JO-A/B 100 Hz", 0, 100, 500)]:
        res = []
        for sd in [5, 11]:
            net.restore("bos"); ww = w0.copy(); ww[isgf] *= k; syn.w[:] = ww * mV
            seed(sd); gl.rates = lr * Hz; gj.rates = jr * Hz
            net.run(T * ms)
            I = np.asarray(mon.i[:]); Tm = np.asarray(mon.t[:] / ms)
            gt = Tm[np.isin(I, GF)]
            h = np.histogram(gt, bins=np.arange(0, T + 1, 100))[0] / len(GF) / 0.1
            res.append(f"{len(gt) / len(GF) / (T / 1000):.1f} Hz ({(h >= 10).sum()}/{len(h)})")
        out.append(f"{ad}: " + ", ".join(res))
    print(f"k={k}: " + " | ".join(out), flush=True)
