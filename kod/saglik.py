import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Beyin sağlık kontrolü: düzeltilmiş kablolama + gürültü (1.8 mV), girdisiz ve görme benzeri girdiyle."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import (seed, NeuronGroup, Synapses, SpikeMonitor, StateMonitor, PoissonGroup, Network, mV, ms, Hz, prefs)
prefs.codegen.target = "cython"
B = _KOK
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
info = a.set_index("bi")
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV",
                  refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = 1.8 * mV
FLOOR = len(sys.argv) > 1 and sys.argv[1] == "taban"
if FLOOR:
    neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
    print("TABAN: -70 mV (inhibisyon tersine dönme potansiyeli)")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
syn.w = con["Excitatory x Connectivity"].values * 0.275 * mV
photo = sorted(int(x) for x in a.loc[a.cell_type == "R1-6", "bi"])
pg = PoissonGroup(len(photo), rates=0 * Hz)
ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(photo)), j=np.array(photo))
WATCH = {t: sorted(int(x) for x in a.loc[a.cell_type == t, "bi"]) for t in ["DNp09", "DNa02", "MDN", "DNp01"]}
watch_idx = sum(WATCH.values(), [])
mon = SpikeMonitor(neu); vm = StateMonitor(neu, ["v", "g"], record=watch_idx)
net = Network(neu, syn, pg, ps, mon, vm)
seed(3)
net.run(100 * ms)
SEQ = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,10").split(",")]
for k_, rate in enumerate(SEQ):
    name = f"pencere {k_+1}: ışık nöronları {rate:.0f} Hz"
    pg.rates = rate * Hz
    n0 = mon.num_spikes; t_start = float(net.t / ms)
    net.run(500 * ms)
    i = np.asarray(mon.i[n0:]); r = np.bincount(i, minlength=len(comp)) / 0.5
    active = r > 0
    print(f"\n== {name}")
    print(f"ortalama {r.mean():.2f} Hz | aktif nöron %{100*active.mean():.1f} | aktiflerin medyanı {np.median(r[active]):.0f} Hz")
    print(f">100 Hz: {(r>100).sum()} nöron | >200 Hz (kilitlenme sınırı): {(r>200).sum()} nöron | max {r.max():.0f} Hz")
    sat = pd.Series(r)[r > 200]
    print("200 Hz üstü türler:", info.reindex(sat.index).cell_type.fillna("?").value_counts().head(10).to_dict())
    top = pd.Series(r).nlargest(300)
    tt = info.reindex(top.index).cell_type.fillna("?").value_counts().head(8)
    print("en hızlı 300 nöronun türleri:", tt.to_dict())
    sup = pd.Series(r).groupby(info.reindex(range(len(comp))).super_class.fillna("?").values).mean().round(2)
    print("gruplara göre ort. Hz:", sup.to_dict())
    tsel = vm.t / ms >= t_start
    for t, ids in WATCH.items():
        for b in ids:
            k = watch_idx.index(b)
            v = vm.v[k][tsel] / mV
            print(f"  {t:6s} {info.side.get(b,'?')[:1]}: ateş {r[b]:.0f} Hz | zar ort {v.mean():.1f} mV (eşik -45, dinlenme -52) | max {v.max():.1f} mV")
