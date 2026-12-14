import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Dokunma köprüsü: BANC'ta (beyin + sinir kordonu) karın / bacak dokunuşunu uyar,
sinir kordonundan beyne çıkan (ascending) nöronların ateşleme hızını ölç.
FlyWire'da aynı tür + aynı taraf eşlenir -> canlı dünyada bu nöronlar o hızla uyarılır.
Sonuç: sonuc/dokunma_kopru.json"""
import sys, os, json, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import PoissonGroup, Synapses, SpikeMonitor, Network, ms, Hz, mV, BrianLogger
BrianLogger.log_level_error()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import banc_ag
BASE = _KOK
d = banc_ag.yukle(); mv = d["meta"]; N = len(d["ids"])
neu, syn = banc_ag.ag(d)
mon = SpikeMonitor(neu); net = Network(neu, syn, mon); net.store("bos")
pos = lambda mask: np.where(mask.fillna(False).values)[0]
fw = pd.read_csv(os.path.join(BASE, "veri", "neuron_annotations.tsv"), sep="\t", low_memory=False)
fw_types = set(fw[fw.super_class.isin(["ascending", "sensory"])].cell_type.dropna())
up = pos(mv.super_class.isin(["ascending", "sensory_ascending"]))
WALK = ["DNg100", "DNg97", "DNb08", "DNg16", "DNp09", "MDN", "DNp01"]
STIM = {
    "karin": ("abdomen_bristle_neuron", None),
    "bacak_sol": ("middle_leg_bristle_neuron", "left"),
    "bacak_sag": ("middle_leg_bristle_neuron", "right"),
    "on_bacak_sol": ("front_leg_bristle_neuron", "left"),
    "on_bacak_sag": ("front_leg_bristle_neuron", "right"),
    "arka_bacak_sol": ("hind_leg_bristle_neuron", "left"),
    "arka_bacak_sag": ("hind_leg_bristle_neuron", "right"),
}
out = {}
for key, (sc, side) in STIM.items():
    m = (mv.cell_sub_class == sc) if side is None else ((mv.cell_sub_class == sc) & (mv.side == side))
    tgt = pos(m)
    if len(tgt) == 0: print(key, "yok"); continue
    net.restore("bos")
    g = PoissonGroup(len(tgt), rates=100 * Hz)
    s = Synapses(g, neu, on_pre="v += 68.75*mV"); s.connect(i=np.arange(len(tgt)), j=tgt)
    net.add(g, s); net.run(500 * ms); net.remove(g, s)
    r = np.bincount(np.asarray(mon.i[:]), minlength=N) / 0.5
    sub = mv.iloc[up].assign(hz=r[up])
    sub = sub[sub.hz > 0]
    sub["fw"] = sub.fafb_cell_type.where(sub.fafb_cell_type.isin(fw_types))
    grp = sub.dropna(subset=["fw"]).groupby(["fw", "side"]).hz.mean().round(1)
    eslesen = sub.fw.notna().sum()
    out[key] = {"uyarilan": int(len(tgt)), "yukari_aktif": int(len(sub)), "eslesen": int(eslesen),
                "hiz": {f"{t}|{sd}": float(h) for (t, sd), h in grp.items()},
                "banc_dn": {t: round(float(r[pos(mv.cell_type == t)].mean()), 1) for t in WALK}}
    print(f"{key}: uyarılan {len(tgt)}, beyne çıkan aktif {len(sub)} (FlyWire'da eşi olan {eslesen}), "
          f"tür {len(grp)} | BANC DN {out[key]['banc_dn']}", flush=True)
json.dump(out, open(os.path.join(BASE, "sonuc", "dokunma_kopru.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("kaydedildi")
