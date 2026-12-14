import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Karın dokunuşu neden sola döndürüyor? Canlı dünyanın beyniyle (ALLN + dev lif düzeltmesi, gürültü 1.75, ışık 10 Hz)
üç girdi: orijinal köprü, sağ-sol ters çevrilmiş köprü, simetrik köprü (her tür için sol/sağ ortalaması iki tarafa)."""
import sys, os, json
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
w[np.isin(post, sel(a.cell_type == "DNp01"))] *= 0.15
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
# sadece kordondan beyne çıkan nöronlar: "sensory" eklenince BANC'taki tek bir nöron FlyWire'da hortum
# tat kıllarının dokunma nöronlarıyla (BM_Taste, 72 nöron) eşleşiyor ve karna dokunmak yeme kaslarını çalıştırıyordu
asc = a[a.super_class == "ascending"]
kop = json.load(open(B + r"\sonuc\dokunma_kopru.json", encoding="utf-8"))["karin"]["hiz"]
def girdi(h):
    tb = {}
    for ts, hz in h.items():
        t_, sd_ = ts.split("|")
        b_ = asc[(asc.cell_type == t_) & (asc.side == sd_)].bi.astype(int).tolist() or asc[asc.cell_type == t_].bi.astype(int).tolist()
        for x_ in b_: tb[x_] = max(tb.get(x_, 0.0), float(hz))
    return tb
ters = {k.split("|")[0] + "|" + ("right" if k.endswith("|left") else "left"): v for k, v in kop.items()}
types = sorted(set(k.split("|")[0] for k in kop))
sim = {}
for t in types:
    m = (kop.get(t + "|left", 0.0) + kop.get(t + "|right", 0.0)) / 2
    sim[t + "|left"] = m; sim[t + "|right"] = m
V = {"dokunmasız": {}, "simetrik": girdi(sim)}
for k, v in V.items():
    L = sum(h for b, h in v.items() if a.set_index("bi").side.get(b) == "left"); R = sum(h for b, h in v.items() if a.set_index("bi").side.get(b) == "right")
    print(f"{k}: {len(v)} nöron, sol toplam {L:.0f} Hz, sağ toplam {R:.0f} Hz", flush=True)
allb = sorted(set().union(*[set(v) for v in V.values()]))
slot = {b: i for i, b in enumerate(allb)}
pg = PoissonGroup(len(allb), rates=0 * Hz); ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(allb)), j=np.array(allb))
photo = sel(a.cell_type == "R1-6")
pp = PoissonGroup(len(photo), rates=10 * Hz); pps = Synapses(pp, neu, on_pre="v += 68.75*mV"); pps.connect(i=np.arange(len(photo)), j=photo)
OUT = {t: sel(a.cell_type == t) for t in ["DNp09", "DNg100", "DNg97", "DNb08", "MDN", "DNp01"]}
OUT["donL"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left"))
OUT["donR"] = sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right"))
OUT["yeme"] = sel((a.super_class == "motor") & a.cell_sub_class.isin(["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]))
mon = SpikeMonitor(neu); net = Network(neu, syn, mon, pg, ps, pp, pps); net.store("bos")
for k, v in V.items():
    rr = np.zeros(len(allb))
    for b, h in v.items(): rr[slot[b]] = h
    acc = []
    for sd in [1, 2, 3, 4, 5, 6]:
        net.restore("bos"); seed(sd); pg.rates = 0 * Hz; net.run(200 * ms)
        pg.rates = rr * Hz; n0 = mon.num_spikes; net.run(500 * ms)
        r = np.bincount(np.asarray(mon.i[n0:]), minlength=len(comp)) / 0.5
        acc.append({t: float(r[x].mean()) for t, x in OUT.items()})
    df = pd.DataFrame(acc)
    dl = (df.donL - df.donR).round(1).tolist()
    print(f"[{k}] ort: " + ", ".join(f"{c} {df[c].mean():.1f}" for c in df.columns) + f" | sol-sağ farkı (tohum başı) {dl}", flush=True)
