import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""BANC (beyin + sinir kordonu) LIF testi. Parametreler Shiu ve ark. 2024 ile aynı, gürültü yok, -70 mV taban.
İşaret: deneysel (neurotransmitter_verified) tek anlamlıysa o, değilse tahmin; o da yoksa hücre tipinin tahmini; o da yoksa 0 (bağlantı kullanılmaz)."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import seed, NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs
prefs.codegen.target = "cython"
B = _os.path.join(_KOK, r"veri\banc")
t0 = time.time()
m = pd.read_feather(B + r"\banc_888_meta.feather")
m["rid"] = pd.to_numeric(m.root_888, errors="coerce").astype("int64")
m = m.drop_duplicates("rid").set_index("rid")
e = pd.read_feather(B + r"\banc_888_edgelist_simple_v3.feather", columns=["pre", "post", "count"])
e["pre"] = e.pre.astype("int64"); e["post"] = e.post.astype("int64")
DROP = m.index[m.super_class.isin(["glia", "not_a_neuron", "trachea"])]
e = e[~e.pre.isin(DROP) & ~e.post.isin(DROP)]
ids = pd.Index(pd.unique(np.concatenate([e.pre.values, e.post.values])))
idx = pd.Series(np.arange(len(ids)), index=ids)
SIGN = {"acetylcholine": 1, "dopamine": 1, "serotonin": 1, "octopamine": 1, "tyramine": 1,
        "gaba": -1, "glutamate": -1, "histamine": -1}
def sgn(s):
    if not isinstance(s, str): return None
    v = {SIGN[p.strip()] for p in s.replace(";", ",").split(",") if p.strip() in SIGN}
    return v.pop() if len(v) == 1 else None
mv = m.reindex(ids)
s_ver = mv.neurotransmitter_verified.map(sgn)
s_pre = mv.neurotransmitter_predicted.map(sgn)
# hücre tipi düzeyinde tahmin (aynı tipteki diğer nöronların çoğunluğu)
ct_nt = m.dropna(subset=["cell_type", "neurotransmitter_predicted"]).groupby("cell_type").neurotransmitter_predicted.agg(lambda x: x.value_counts().index[0])
s_ct = mv.cell_type.map(ct_nt).map(sgn)
sign = s_ver.fillna(s_pre).fillna(s_ct).fillna(0).astype(float)
pre_s = e.pre.map(sign).values
# UCSC (Minnick ve ark. 2026) düzeltmesi: koku merkezindeki uyarıcı (asetilkolin) yerel nöronların çıkışı x0.15
LN_SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
ln_mask = (mv.cell_type.fillna("").str.startswith(("lLN", "il2LN", "v2LN", "ilLN", "LN")) | mv.cell_class.fillna("").str.contains("local", case=False)) & (sign > 0)
ln_ids = set(mv.index[ln_mask.values])
scale = np.where(e.pre.isin(ln_ids).values & (pre_s > 0), LN_SCALE, 1.0)
print(f"uyarıcı koku-merkezi yerel nöron: {len(ln_ids)}, ölçek {LN_SCALE}, etkilenen bağlantı {int((scale<1).sum())}")
tot = e["count"].sum()
print(f"nöron {len(ids)}, bağlantı {len(e)}, sinaps {tot}")
print(f"işaret kaynağı (sinaps %): deneysel {100*e['count'][e.pre.map(s_ver).notna().values].sum()/tot:.1f}, "
      f"tahmin {100*e['count'][(e.pre.map(s_ver).isna() & e.pre.map(s_pre).notna()).values].sum()/tot:.1f}, "
      f"bilinmiyor->0 {100*e['count'][pre_s == 0].sum()/tot:.1f}")
N = len(ids)
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(N, model="""dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second""", method="linear", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.g = 0 * mV; neu.rfc = 2.2 * ms
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
keep = pre_s != 0
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=idx[e.pre.values[keep]].values, j=idx[e.post.values[keep]].values)
syn.w = (e["count"].values[keep] * pre_s[keep] * scale[keep]) * 0.275 * mV
print(f"kurulum {time.time()-t0:.0f} sn", flush=True)

mvf = mv
def sel(mask): return [int(idx[r]) for r in mvf.index[mask.fillna(False).values]]
FWsugar, FWbitter, FWwater = ["LB3c", "LB3b"], ["LB1a", "LB1b", "LB1c", "LB1d"], ["LB3a"]
lab = mvf.cell_sub_class.fillna("").str.startswith("labellum")
GR = {
    "koku": sel(mvf.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"])),
    "kokuSOL": sel(mvf.cell_type.isin(["ORN_DM1", "ORN_DM4", "ORN_VA2"]) & (mvf.side == "left")),
    "seker": sel(lab & mvf.fafb_cell_type.isin(FWsugar)),
    "aci": sel(lab & mvf.fafb_cell_type.isin(FWbitter)),
    "ruzgar": sel(mvf.cell_sub_class.isin(["johnstons_organ_C_neuron", "johnstons_organ_E_neuron"])),
    "LC": sel(mvf.cell_type.isin(["LC4", "LPLC2"])),
}
print({k: len(v) for k, v in GR.items()})
allt = sorted(set(sum(GR.values(), []))); slot = {b: k for k, b in enumerate(allt)}
pg = PoissonGroup(len(allt), rates=0 * Hz)
ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(allt)), j=np.array(allt))
POOLS = {f"{n}{s[0].upper()}": sel((mvf.cell_class == "leg_motor_neuron") & (mvf.neuromere == n) & (mvf.side == s))
         for n in ["T1", "T2", "T3"] for s in ["left", "right"]}
DN = {t: sel(mvf.cell_type == t) for t in ["DNg100", "DNg97", "DNb08", "DNp09", "MDN", "DNa01", "DNa02", "DNp01"]}
FEED = sel(mvf.cell_class.isin(["proboscis_motor_neuron", "pharynx_motor_neuron"]))
mon = SpikeMonitor(neu); net = Network(neu, syn, pg, ps, mon)
seed(3)
for cnd in ["yok", "koku", "kokuSOL", "seker", "aci", "ruzgar", "LC"]:
    r = np.zeros(len(allt))
    if cnd != "yok":
        r[[slot[b] for b in GR[cnd]]] = 60 if cnd == "LC" else 100
    pg.rates = r * Hz
    neu.v = P["v_0"]; neu.g = 0 * mV
    n0 = mon.num_spikes; tt = time.time(); net.run(500 * ms); dt = time.time() - tt
    i = np.asarray(mon.i[n0:]); rate = np.bincount(i, minlength=N) / 0.5
    pools = {k: round(float(rate[v].mean()), 1) for k, v in POOLS.items()}
    dns = {k: round(float(rate[v].mean()), 1) for k, v in DN.items() if rate[v].mean() > 0}
    hot = pd.Series(rate)[rate > 200]
    hot_t = mvf.cell_type.iloc[hot.index].fillna("?").value_counts().head(5).to_dict() if len(hot) else {}
    print(f"[{cnd:8s}] sıcak türler {hot_t}")
    print(f"[{cnd:8s}] {dt:4.0f} sn/0.5s | ort {rate.mean():.2f} Hz | >200Hz {(rate>200).sum()} | bacak havuzları {pools} | "
          f"yeme MN {int((rate[FEED]>0).sum())}/{len(FEED)} | DN {dns}", flush=True)
    pg.rates = 0 * Hz; net.run(200 * ms)
