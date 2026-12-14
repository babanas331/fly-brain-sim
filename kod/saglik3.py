import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Kendiliğinden hareket testi: koku merkezi düzeltmesi (uyarıcı ALLN çıkışı x LN) + gürültü.
Kullanım: saglik3.py <ln_olcek> <sigma1,sigma2,...>
Her sigma için: 5 x 500 ms sadece ışık (gözler 10 Hz taban), sonra 500 ms ışık + şeker.
Sağlıklı = kilitlenme (>200 Hz) yok, yemeksiz yeme kası yok, şekerde yeme var."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import seed, NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs, BrianLogger
BrianLogger.log_level_error(); prefs.codegen.target = "cython"
B = _KOK
LN = float(sys.argv[1]); SIGMAS = [float(x) for x in sys.argv[2].split(",")]
comp = pd.read_csv(B + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(B + r"\model\Connectivity_783_duzeltilmis.parquet")
a = pd.read_csv(B + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
sel = lambda m: np.array(sorted(int(x) for x in a.loc[m, "bi"]))
alln = np.zeros(len(comp), bool); alln[sel(a.cell_class == "ALLN")] = True
w = con["Excitatory x Connectivity"].values.astype(float)
pre = con["Presynaptic_Index"].values
fix = alln[pre] & (w > 0); w[fix] *= LN
print(f"ALLN düzeltmesi x{LN}: {fix.sum()} uyarıcı bağlantı ölçeklendi", flush=True)
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV",
                  refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = 0 * mV
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=pre, j=con["Postsynaptic_Index"].values); syn.w = w * 0.275 * mV
del con
sug = sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar"))
pg = PoissonGroup(len(sug), rates=0 * Hz); ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(sug)), j=sug)
photo = sel(a.cell_type == "R1-6")
pg2 = PoissonGroup(len(photo), rates=10 * Hz); ps2 = Synapses(pg2, neu, on_pre="v += 68.75*mV"); ps2.connect(i=np.arange(len(photo)), j=photo)
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
feed = sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED))
OUT = {t: sel(a.cell_type == t) for t in ["DNp09", "DNg100", "DNg97", "DNb08", "MDN", "DNp01"]}
OUT["donL"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left"))
OUT["donR"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right"))
mon = SpikeMonitor(neu)
net = Network(neu, syn, pg, ps, pg2, ps2, mon); net.store("bos")
for sg in SIGMAS:
    net.restore("bos"); seed(3); neu.sigma = sg * mV
    print(f"--- gürültü {sg} mV", flush=True)
    for k, wnd in enumerate(["ışık"] * 8 + ["ışık+şeker"]):
        pg.rates = (150 if "şeker" in wnd else 0) * Hz
        n0 = mon.num_spikes; net.run(500 * ms)
        r = np.bincount(np.asarray(mon.i[n0:]), minlength=len(comp)) / 0.5
        hi = np.where(r > 200)[0]
        top = a.set_index("bi").reindex(hi).cell_type.value_counts().head(3).to_dict() if len(hi) else {}
        o = {t: round(float(r[v].mean()), 1) for t, v in OUT.items()}
        print(f" {k+1} [{wnd:10s}] aktif %{100*(r>0).mean():4.1f} | >200Hz {len(hi):4d} {top} | yeme {int((r[feed]>0).sum())}/{len(feed)} ort {r[feed].mean():.1f}Hz | {o}", flush=True)
