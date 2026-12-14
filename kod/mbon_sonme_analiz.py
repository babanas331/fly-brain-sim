"""TANI: hafıza çıkışının (MBON) sinyali hareket nöronlarına giderken nerede sönüyor? (canlı dünyada KULLANILMIYOR)
Kalibre model (kod/ogrenme_deneme2.py ayarı), sola sirke kokusu, 1 s, 8 tekrar.
1) Bağlantı haritası (>= 5 sinaps): PPL1 bölmesi MBON'larından ileri/dönüş inen nöronlarına en kısa yollar; yol üstündeki nöronlar katman katman.
2) Her katmanda: ateşleyen oranı, ortalama zar gerilimi (eşik -45 mV, dinlenme -52 mV), MBON'lardan gelen ortalama itme (mV).
   LIF'te bir girdinin ortalama itmesi = hız (1/ms) x ağırlık (mV) x tau (5 ms)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
from collections import deque
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import DT, TM, TAU, BASE
from apl_yerel import BeyinYerelAPL
B = 8
class C(BeyinYerelAPL):
    bias = None
    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
        self.vsum.add_(self.v)
br = C(B, tohum=31, kazanc=0.06); a = br.a; sel = br.sec; N = br.N
br.vsum = torch.zeros(N, B, device="cuda")
def m(maske):
    t = torch.zeros(N, dtype=torch.bool, device="cuda"); t[torch.as_tensor(sel(maske), device="cuda")] = True; return t
bias = torch.zeros(N, 1, device="cuda")
bias[m(a.cell_type.fillna("").str.startswith("KCapbp"))] = 5.5; bias[m(a.cell_type.fillna("").str.startswith("KCg"))] = -1.5; bias[m(a.cell_class == "MBON")] = 7.5
br.bias = bias
ty = a.set_index("bi").cell_type.reindex(range(N)).fillna("?").values
cl = a.set_index("bi").cell_class.reindex(range(N)).fillna("?").values
foto = sel(a.cell_type == "R1-6")
Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}
orn = [(sel((a.cell_type == "ORN_" + g) & (a.side == "left")), k) for g, k in Y.items()]
gir = np.unique(np.concatenate([foto] + [v for v, _ in orn])); pos = {b: i for i, b in enumerate(gir)}
def kos(koku=True, ms=1000):
    r = np.zeros(len(gir), np.float32); r[[pos[b] for b in foto]] = 10
    if koku:
        for v, k in orn: r[[pos[b] for b in v]] = 120 * k
    br.sifirla(); br.graf = None; br.vsum.zero_(); br.girdi(gir, r)
    c = br.calis(ms) / (ms / 1000.0)
    return c, (br.vsum / (ms / DT)).T.cpu().numpy()
c_dn, v_dn = kos(False); c_k, v_k = kos(True)
r0, rk, vk = c_dn.mean(0), c_k.mean(0), v_k.mean(0)

con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = con["Excitatory x Connectivity"].values.astype(float)
del con
ppl = sel(a.cell_type.fillna("").str.startswith("PPL1")); mb = sel(a.cell_class == "MBON")
mk = np.isin(pre, ppl) & np.isin(post, mb)
s = pd.Series(np.abs(w[mk]), index=post[mk]).groupby(level=0).sum(); src = s[s >= 40].index.values
hedefDN = sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09", "DNa01", "DNa02"]))
ok = np.abs(w) >= 5
def bfs(bas, ileri=True, mx=6):
    P, Q = (pre[ok], post[ok]) if ileri else (post[ok], pre[ok])
    adj = pd.Series(Q).groupby(P).apply(np.array).to_dict()
    h = np.full(N, 99); dq = deque()
    for x in bas: h[x] = 0; dq.append(x)
    while dq:
        u = dq.popleft()
        if h[u] >= mx: continue
        for v_ in adj.get(u, []):
            if h[v_] == 99: h[v_] = h[u] + 1; dq.append(v_)
    return h
hf = bfs(src, True); hb = bfs(hedefDN, False)
L = (hf + hb)[hedefDN].min() if False else int((hf[hedefDN]).min())
print(f"PPL1 bölmesi MBON'larından ({len(src)} nöron) ileri/dönüş DN'lerine en kısa yol: {L} atlama", flush=True)
print(f"MBON'lar: dinlenme {r0[src].mean():.1f} Hz, sirkede {rk[src].mean():.1f} Hz", flush=True)
# MBON'lardan her nörona ortalama itme (mV), sirkedeki MBON hızlarıyla
mm = np.isin(pre, src)
itme = np.bincount(post[mm], weights=(rk[pre[mm]] / 1000.0) * w[mm] * 0.275 * TAU, minlength=N)
toplam_uyarici = np.zeros(N)
for kat in range(1, L + 1):
    yol = np.where((hf == kat) & (hf + hb == L))[0]
    if len(yol) == 0: continue
    akt = (rk[yol] > 1).mean() * 100
    print(f"\nkatman {kat} (yol üstünde {len(yol)} nöron): sirkede ateşleyen %{akt:.0f} | ort. zar {vk[yol].mean():.1f} mV (eşik -45) | "
          f"eşiğe uzaklık medyan {np.median(-45 - vk[yol]):.1f} mV | MBON'lardan doğrudan itme medyan {np.median(itme[yol]):+.2f} mV", flush=True)
    sira = yol[np.argsort(-np.abs(itme[yol]))][:8]
    print("   en çok MBON girdisi alanlar: " + "; ".join(f"{ty[i]} {rk[i]:.0f}Hz zar {vk[i]:.1f} itme {itme[i]:+.2f}" for i in sira), flush=True)
dnv = hedefDN
print(f"\nhedef DN'ler: sirkede {rk[dnv].mean():.1f} Hz, ort. zar {vk[dnv].mean():.1f} mV", flush=True)
# genel: merkezi beyinde dinlenmede ateşleyen nöron oranı
merkez = ~np.isin(cl, ["Kenyon_Cell", "ALPN", "ALLN", "?"]) & ~pd.Series(ty).str.startswith(("ORN", "R1", "R7", "R8", "Mi", "Tm", "T4", "T5", "L1", "L2", "L3", "L4", "L5", "C2", "C3", "Dm", "Pm", "TmY", "Lawf")).values
print(f"\nkokusuz dinlenmede ateşleyen (>0,5 Hz) nöron oranı: bütün beyin %{(r0 > 0.5).mean()*100:.1f}, merkez beyin %{(r0[merkez] > 0.5).mean()*100:.1f} | "
      f"merkez beyin ort. zar {v_dn.mean(0)[merkez].mean():.1f} mV", flush=True)
np.savez(os.path.join(BASE, "sonuc", "mbon_sonme.npz"), r0=r0, rk=rk, vk=vk, hf=hf, hb=hb, itme=itme, src=src)
