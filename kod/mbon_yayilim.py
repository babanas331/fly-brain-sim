"""Öğrenilmiş MBON14 değişikliği beyinde ne kadar yayılıyor? Kalibre model (kod/ogrenme_deneme.py ayarı), sola koku A.
Üç koşu (aynı tohum dizisi): önce-1, önce-2 (gürültü tabanı), sonra (KC->MBON14 öğrenilmiş). Her nöronun hız farkı;
MBON14'ten yönlü bağlantı mesafesine (atlama) göre: kaç nöron anlamlı değişti, hareket nöronlarına giden en kısa yollar ve bunların hızları."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
from collections import deque
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM, BASE
from apl_yerel import BeyinYerelAPL
NS = 12
class C(BeyinYerelAPL):
    bias = None
    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
br = C(NS, tohum=21, kazanc=0.06); a = br.a; sel = br.sec
def m(maske):
    t = torch.zeros(br.N, dtype=torch.bool, device="cuda"); t[torch.as_tensor(sel(maske), device="cuda")] = True; return t
bias = torch.zeros(br.N, 1, device="cuda")
bias[m(a.cell_type.fillna("").str.startswith("KCapbp"))] = 5.5; bias[m(a.cell_type.fillna("").str.startswith("KCg"))] = -1.5; bias[m(a.cell_class == "MBON")] = 7.5
br.bias = bias
A_Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}
foto = sel(a.cell_type == "R1-6"); ppl = sel(a.cell_type == "PPL106")
orn = [(sel((a.cell_type == "ORN_" + g) & (a.side == "left")), k) for g, k in A_Y.items()]
gir = np.unique(np.concatenate([foto, ppl] + [v for v, _ in orn])); pos = {b: i for i, b in enumerate(gir)}
def R(dan=False):
    r = np.zeros((len(gir), NS), np.float32); r[[pos[b] for b in foto]] = 10
    for v, k in orn: r[[pos[b] for b in v]] = 120 * k
    if dan: r[[pos[b] for b in ppl]] = 100
    return r
def kos(dan=False, ms=2000):
    br.sifirla(); br.graf = None; br.girdi(gir, R(dan)); return br.calis(ms) / (ms / 1000)
c1 = kos(); c2 = kos()
ce = kos(dan=True, ms=1000)
rows = torch.repeat_interleave(torch.arange(br.N, device="cuda"), br.crow[1:] - br.crow[:-1]); cols = br.col
e = m(a.cell_class == "Kenyon_Cell")[rows] & m(a.cell_type == "MBON14")[cols]
br.val[e] *= torch.exp(-0.3 * torch.as_tensor(ce.mean(0), device="cuda", dtype=torch.float32)[rows[e]])   # ölçüme yakın (~%80)
c3 = kos()
r1, r2, r3 = c1.mean(0), c2.mean(0), c3.mean(0)
se = np.sqrt((c1.var(0) + c3.var(0)) / NS) + 0.5
z = (r3 - r1) / se; zn = (r2 - r1) / (np.sqrt((c1.var(0) + c2.var(0)) / NS) + 0.5)
# MBON14'ten atlama mesafesi (yönlü, sinaps >= 5)
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = con["Excitatory x Connectivity"].values
ok = np.abs(w) >= 5
adj = pd.Series(post[ok]).groupby(pre[ok]).apply(list).to_dict()
src = sel((a.cell_type == "MBON14") & (a.side == "left"))
hop = np.full(br.N, -1); dq = deque()
for s_ in src: hop[s_] = 0; dq.append(s_)
while dq:
    u = dq.popleft()
    if hop[u] >= 4: continue
    for v_ in adj.get(u, []):
        if hop[v_] < 0: hop[v_] = hop[u] + 1; dq.append(v_)
ty = a.set_index("bi").cell_type.reindex(range(br.N)).fillna("?").values
print(f"MBON14 (sol): {r1[src].mean():.1f} -> {r3[src].mean():.1f} Hz (öğrenme sonrası A kokusunda)")
for h in range(1, 5):
    ids = np.where(hop == h)[0]
    act = ids[(r1[ids] > 0.5) | (r3[ids] > 0.5)]
    sig = ids[np.abs(z[ids]) > 4]; noise = ids[np.abs(zn[ids]) > 4]
    print(f"atlama {h}: {len(ids)} nöron, {len(act)} tanesi aktif (>0,5 Hz), anlamlı değişen {len(sig)} (gürültü tabanı {len(noise)}) | en çok değişen: " +
          ", ".join(f"{ty[i]} {r1[i]:.0f}->{r3[i]:.0f}" for i in sig[np.argsort(-np.abs(z[sig]))][:5]))
dn = {"DNa01/02 sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")), "DNa01/02 sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")), "ileri (DNg100/97/p09)": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"]))}
for k, v in dn.items():
    print(f"{k}: atlama {sorted(set(hop[v]))} | {r1[v].mean():.1f} -> {r3[v].mean():.1f} Hz")
# MBON14'ün doğrudan hedefleri: kimler, aktif mi, MBON14 onların girdisinin ne kadarı
d1 = np.where(hop == 1)[0]
wsum = pd.Series(np.abs(w[np.isin(pre, src)]), index=post[np.isin(pre, src)]).groupby(level=0).sum()
top = wsum.sort_values(ascending=False).head(10)
print("MBON14'ün en büyük doğrudan hedefleri (sinaps, hız önce->sonra):", ", ".join(f"{ty[i]}({int(s)}) {r1[i]:.0f}->{r3[i]:.0f}" for i, s in top.items()))
