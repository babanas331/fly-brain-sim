import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""BANC (beyin + sinir kordonu) ağını kuran ortak modül.
Model: Shiu ve ark. 2024 LIF parametreleri, gürültü yok, -70 mV taban.
İşaret: deneysel (verified, tek anlamlı) > tahmin > hücre tipi tahmini > 0.
Koku merkezi uyarıcı yerel nöron çıkışı x0.15 (Minnick ve ark. 2026 ile aynı düzeltme; yoksa kilitlenme)."""
import numpy as np, pandas as pd
from brian2 import NeuronGroup, Synapses, mV, ms, prefs

prefs.codegen.target = "cython"
B = _os.path.join(_KOK, r"veri\banc")
SIGN = {"acetylcholine": 1, "dopamine": 1, "serotonin": 1, "octopamine": 1, "tyramine": 1,
        "gaba": -1, "glutamate": -1, "histamine": -1}


def _sgn(s):
    if not isinstance(s, str): return None
    v = {SIGN[p.strip()] for p in s.replace(";", ",").split(",") if p.strip() in SIGN}
    return v.pop() if len(v) == 1 else None


def yukle(ln_scale=0.15):
    m = pd.read_feather(B + r"\banc_888_meta.feather")
    m["rid"] = pd.to_numeric(m.root_888, errors="coerce").astype("int64")
    m = m.drop_duplicates("rid").set_index("rid")
    e = pd.read_feather(B + r"\banc_888_edgelist_simple_v3.feather", columns=["pre", "post", "count"])
    e["pre"] = e.pre.astype("int64"); e["post"] = e.post.astype("int64")
    drop = m.index[m.super_class.isin(["glia", "not_a_neuron", "trachea"])]
    e = e[~e.pre.isin(drop) & ~e.post.isin(drop)].reset_index(drop=True)
    ids = pd.Index(pd.unique(np.concatenate([e.pre.values, e.post.values])))
    mv = m.reindex(ids)
    ct_nt = m.dropna(subset=["cell_type", "neurotransmitter_predicted"]).groupby("cell_type") \
        .neurotransmitter_predicted.agg(lambda x: x.value_counts().index[0])
    sign = mv.neurotransmitter_verified.map(_sgn).fillna(mv.neurotransmitter_predicted.map(_sgn)) \
        .fillna(mv.cell_type.map(ct_nt).map(_sgn)).fillna(0).astype(float)
    ln = (mv.cell_type.fillna("").str.startswith(("lLN", "il2LN", "v2LN", "ilLN", "LN")) |
          mv.cell_class.fillna("").str.contains("local", case=False)) & (sign > 0)
    pre_i = ids.get_indexer(e.pre.values); post_i = ids.get_indexer(e.post.values)
    s = sign.values[pre_i]
    scale = np.where(ln.values[pre_i] & (s > 0), ln_scale, 1.0)
    w = e["count"].values * s * scale
    keep = w != 0
    return dict(meta=mv, ids=ids, pre=pre_i[keep], post=post_i[keep], w=w[keep])


def ag(d):
    P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
    neu = NeuronGroup(len(d["ids"]), model="""dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second""", method="linear", threshold="v > v_th", reset="v = v_rst; g = 0 * mV",
                      refractory="rfc", namespace=P)
    neu.v = P["v_0"]; neu.g = 0 * mV; neu.rfc = 2.2 * ms
    neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")
    syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
    syn.connect(i=d["pre"], j=d["post"])
    syn.w = d["w"] * 0.275 * mV
    return neu, syn
