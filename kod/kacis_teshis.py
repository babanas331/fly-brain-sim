import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Kaçış nöronu (DNp01, dev lif) teşhisi: canlı dünyanın beyni (ALLN düzeltmesi + 1.75 mV gürültü).
Her koşulda 3 sn: kaç tane 100 ms'lik pencerede DNp01 >= 10 Hz (canlı dünyadaki 'kaçış' eşiği)?
Ve DNp01 ateşlemeden hemen önce (1.8-8 ms) ateşleyen girdileri, bağlantı ağırlığıyla toplayıp sırala."""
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
GF = sel(a.cell_type == "DNp01")
m_in = np.isin(post, GF)
inp = pd.DataFrame({"pre": pre[m_in], "post": post[m_in], "w": w[m_in]})
typ = a.set_index("bi").cell_type.reindex(range(len(comp))).fillna("?").values
print("DNp01:", len(GF), "nöron; girdi bağlantısı", len(inp), "; toplam uyarıcı ağırlık", inp.w[inp.w > 0].sum(), "baskılayıcı", inp.w[inp.w < 0].sum())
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
photo = sel(a.cell_type == "R1-6")
gp = PoissonGroup(len(photo), rates=10 * Hz); sp = Synapses(gp, neu, on_pre="v += 68.75*mV"); sp.connect(i=np.arange(len(photo)), j=photo)
mon = SpikeMonitor(neu); net = Network(neu, syn, gp, sp, mon); net.store("bos")
pre_set = np.unique(inp.pre.values)
for ad, sg, vr in [("gürültü 1.75 + göz sabit 10 Hz", 1.75, 10), ("gürültü 1.75, göz kapalı", 1.75, 0), ("gürültü yok, göz sabit 10 Hz", 0.0, 10)]:
    net.restore("bos"); seed(5); neu.sigma = sg * mV; gp.rates = vr * Hz
    net.run(3000 * ms)
    I = np.asarray(mon.i[:]); Tm = np.asarray(mon.t[:] / ms)
    gt = Tm[np.isin(I, GF)]
    h = np.histogram(gt, bins=np.arange(0, 3001, 100))[0] / len(GF) / 0.1
    print(f"\n--- {ad}: DNp01 toplam {len(gt)} ateşleme / 3 sn; 100 ms pencerelerden >=10 Hz olan: {(h >= 10).sum()}/30", flush=True)
    if len(gt) == 0: continue
    mp = np.isin(I, pre_set); pI, pT = I[mp], Tm[mp]
    cnt = {}
    for t in gt:
        k = (pT > t - 8) & (pT <= t - 1.8)
        for j in pI[k]:
            ww = inp.w[inp.pre == j].sum(); cnt[typ[j]] = cnt.get(typ[j], 0) + ww
    s = sorted(cnt.items(), key=lambda x: -x[1])
    print("  ateşlemeden hemen önce gelen en güçlü uyarıcı girdiler (tür: toplam ağırlık):", s[:10])
    print("  en güçlü baskılayıcılar:", sorted(cnt.items(), key=lambda x: x[1])[:4])
