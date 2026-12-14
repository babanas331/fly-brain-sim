import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Köprü testi: BANC'ta ölçülen 'beyne çıkan' hızları FlyWire beynine ver, yürüme/kaçış nöronları
BANC'taki gibi tepki veriyor mu? (canlı dünyadaki beynin aynısı: düzeltilmiş kablolama, gürültüsüz, -70 mV taban)"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs, BrianLogger
BrianLogger.log_level_error(); prefs.codegen.target = "cython"
BASE = _KOK
comp = pd.read_csv(os.path.join(BASE, "model", "Completeness_783.csv"), index_col=0)
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
a = pd.read_csv(os.path.join(BASE, "veri", "neuron_annotations.tsv"), sep="\t", low_memory=False)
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
mon = SpikeMonitor(neu); net = Network(neu, syn, mon); net.store("bos")
kop = json.load(open(os.path.join(BASE, "sonuc", "dokunma_kopru.json"), encoding="utf-8"))
sel = lambda m: np.array(sorted(a.loc[m, "bi"].astype(int)))
OUT = {"DNg100": sel(a.cell_type == "DNg100"), "DNg97": sel(a.cell_type == "DNg97"), "DNb08": sel(a.cell_type == "DNb08"),
       "DNg16": sel(a.cell_type == "DNg16"), "DNp09": sel(a.cell_type == "DNp09"), "MDN": sel(a.cell_type == "MDN"),
       "DNp01": sel(a.cell_type == "DNp01"),
       "donL": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
       "donR": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right"))}
asc = a[a.super_class.isin(["ascending", "sensory"])]
for key, k in kop.items():
    tg, rt = [], []
    for ts, hz in k["hiz"].items():
        t, sd = ts.split("|")
        b = asc[(asc.cell_type == t) & (asc.side == sd)].bi.astype(int).tolist()
        if not b: b = asc[asc.cell_type == t].bi.astype(int).tolist()  # taraf etiketi farklıysa
        tg += b; rt += [hz] * len(b)
    if not tg: continue
    tg = np.array(tg); rt = np.array(rt)
    u, ix = np.unique(tg, return_index=True); tg, rt = u, rt[ix]
    net.restore("bos")
    g = PoissonGroup(len(tg), rates=rt * Hz)
    s = Synapses(g, neu, on_pre="v += 68.75*mV"); s.connect(i=np.arange(len(tg)), j=tg)
    net.add(g, s); net.run(500 * ms); net.remove(g, s)
    r = np.bincount(np.asarray(mon.i[:]), minlength=len(comp)) / 0.5
    res = {t: round(float(r[v].mean()), 1) for t, v in OUT.items() if len(v)}
    print(f"{key:15s} {len(tg):3d} nöron | FlyWire: {res} | >200Hz {int((r > 200).sum())}", flush=True)
    print(f"{'':15s} BANC'ta: {k['banc_dn']}", flush=True)
