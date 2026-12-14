import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Yayınlarda yürüme komutu olarak gösterilen inen nöronlar gerçek uyaranlarla ateşliyor mu?
Beyin: düzeltilmiş kablolama, gürültüsüz, -70 mV taban (canlı dünyadaki ile aynı)."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import seed, NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs
prefs.codegen.target = "cython"
B = _KOK
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second""", method="linear", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.g = 0 * mV; neu.rfc = 2.2 * ms
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
syn.w = con["Excitatory x Connectivity"].values * 0.275 * mV
sel = lambda m: sorted(int(x) for x in a.loc[m, "bi"])
GR = {
    "isik": sel(a.cell_type == "R1-6"),
    "koku": sel(a.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"])),
    "kokuSOL": sel(a.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"]) & (a.side == "left")),
    "seker": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar")),
    "ruzgar": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "wind_gravity")),
    "LC": sel(a.cell_type.isin(["LC4", "LPLC2"])),     # yaklaşan nesne (looming) dedektörleri
}
allt = sorted(set(sum(GR.values(), []))); slot = {b: k for k, b in enumerate(allt)}
pg = PoissonGroup(len(allt), rates=0 * Hz)
ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(allt)), j=np.array(allt))
WALK = ["DNg100", "DNg97", "DNb08", "DNp09", "MDN", "DNa01", "DNa02", "DNp01"]
wk = {t: sel(a.cell_type == t) for t in WALK}
mon = SpikeMonitor(neu); net = Network(neu, syn, pg, ps, mon)
seed(3)
CONDS = ["isik", "isik+koku", "isik+kokuSOL", "isik+seker", "isik+ruzgar", "isik+LC"]
for cnd in CONDS:
    r = np.zeros(len(allt))
    for g in cnd.split("+"):
        r[[slot[b] for b in GR[g]]] = 10 if g == "isik" else (60 if g == "LC" else 100)
    pg.rates = r * Hz
    neu.v = P["v_0"]; neu.g = 0 * mV
    n0 = mon.num_spikes; net.run(500 * ms)
    i = np.asarray(mon.i[n0:]); rate = np.bincount(i, minlength=len(comp)) / 0.5
    out = {t: round(float(rate[v].mean()), 1) for t, v in wk.items()}
    print(f"{cnd:14s} {out}", flush=True)
    pg.rates = 0 * Hz; net.run(200 * ms)
