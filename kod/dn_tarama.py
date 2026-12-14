import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""İnen nöron (DN) taraması: her DN türünü (iki taraf birlikte) 150 Hz uyar, 500 ms boyunca
bacak kas nöronlarının (6 bacak havuzu) tepkisine bak. Sonuçlar: sonuc/dn_tarama.csv
Ölçüler: havuz başına ort. ateş (Hz), aktif bacak MN sayısı, ritim indeksi (otokorelasyonda 40-200 ms
gecikmedeki tepe = 5-25 Hz adım ritmi), sol-sağ fark, ön-arka dağılım."""
import sys, time, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from brian2 import PoissonGroup, Synapses, SpikeMonitor, Network, ms, Hz, mV, seed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import banc_ag

OUT = _os.path.join(_KOK, r"sonuc\dn_tarama.csv")
T_MS = 500
t0 = time.time()
d = banc_ag.yukle(); mv = d["meta"]; N = len(d["ids"])
neu, syn = banc_ag.ag(d)
print(f"ağ: {N} nöron, {len(d['w'])} bağlantı, kurulum {time.time()-t0:.0f} sn", flush=True)

pos = lambda mask: np.where(mask.fillna(False).values)[0]
POOLS = {f"{n}{s[0].upper()}": pos((mv.cell_class == "leg_motor_neuron") & (mv.neuromere == n) & (mv.side == s))
         for n in ["T1", "T2", "T3"] for s in ["left", "right"]}
legmn = np.concatenate(list(POOLS.values()))
dn = mv[mv.super_class == "descending"]
types = dn.cell_type.dropna().value_counts()
types = [t for t in types.index if types[t] <= 12]          # makul grup büyüklüğü
# önce bilinen kontrol nöronları
KNOWN = ["DNg100", "MDN", "DNa02", "DNa01", "DNp09", "DNg97", "DNb08", "DNp01"]
types = [t for t in KNOWN if t in types] + [t for t in types if t not in KNOWN]
done = set()
if os.path.exists(OUT):
    done = set(pd.read_csv(OUT).dn_type)
print(f"taranacak DN türü: {len(types)} (bitmiş {len(done)})", flush=True)

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
if LIMIT: types = types[:LIMIT]
mon = SpikeMonitor(neu)
net = Network(neu, syn, mon)
net.store("bos")

def rhythm(times_ms, bins=5):
    if len(times_ms) < 10: return 0.0
    h, _ = np.histogram(times_ms, bins=np.arange(0, T_MS + bins, bins))
    h = h - h.mean()
    if h.std() == 0: return 0.0
    ac = np.correlate(h, h, "full")[len(h) - 1:] / (h.var() * len(h))
    lo, hi = 40 // bins, 200 // bins
    return float(ac[lo:hi].max())

rows = []
for k, t in enumerate(types):
    if t in done: continue
    tgt = np.where((mv.cell_type == t).values)[0]
    tt = time.time()
    net.restore("bos")
    g = PoissonGroup(len(tgt), rates=150 * Hz)
    s = Synapses(g, neu, on_pre="v += 68.75*mV"); s.connect(i=np.arange(len(tgt)), j=tgt)
    net.add(g, s)
    n0 = mon.num_spikes
    net.run(T_MS * ms)
    i = np.asarray(mon.i[n0:]); tms = np.asarray(mon.t[n0:] / ms) - float(net.t / ms) + T_MS
    net.remove(g, s)
    rate = np.bincount(i, minlength=N) / (T_MS / 1000)
    row = {"dn_type": t, "n": len(tgt)}
    for p, v in POOLS.items():
        row[p] = round(float(rate[v].mean()), 2)
        row["ritim_" + p] = round(rhythm(tms[np.isin(i, v)]), 2)
    row["aktif_bacak_mn"] = int((rate[legmn] > 0).sum())
    row["bacak_ort"] = round(float(rate[legmn].mean()), 2)
    L = np.mean([row["T1L"], row["T2L"], row["T3L"]]); R = np.mean([row["T1R"], row["T2R"], row["T3R"]])
    row["sol_sag"] = round((L - R) / (L + R + 1e-9), 2)
    row["ritim_ort"] = round(float(np.mean([row["ritim_" + p] for p in POOLS])), 2)
    row["toplam_ort_hz"] = round(float(rate.mean()), 3)
    row["sure_sn"] = round(time.time() - tt, 1)
    rows.append(row)
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    if k < len(KNOWN) or k % 25 == 0 or row["bacak_ort"] > 2:
        print(f"[{k+1}/{len(types)}] {t:10s} bacak ort {row['bacak_ort']:6.2f} Hz | aktif MN {row['aktif_bacak_mn']:3d} | "
              f"ritim {row['ritim_ort']:.2f} | sol-sağ {row['sol_sag']:+.2f} | {row['sure_sn']} sn", flush=True)
print(f"bitti, toplam {time.time()-t0:.0f} sn", flush=True)
