"""TANI: aktif hafıza hücrelerinin (KC) ateşleme hızı - Asis ayarı (taban 1, PN->KC x8, ALLN ters) vs bizim kalibre model."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
mod = sys.argv[1]
if mod == "asis":
    sys.argv = ["x", "8", "1", "0", "karisim"]
    import gpu_beyin, asis_tani_yukle as Y
    gpu_beyin.yukle = Y.yukle_asis; br = gpu_beyin.Beyin(10, sigma=0.0, tohum=21)
else:
    from gpu_beyin import DT, TM
    from apl_yerel import BeyinYerelAPL
    class C(BeyinYerelAPL):
        def _adim(self, sl, spk_out):
            super()._adim(sl, spk_out); self.v.add_(torch.where(self.nr_once, self.bias * (DT / TM), 0.0))
    br = C(10, tohum=21, kazanc=0.06); a = br.a
    bias = torch.zeros(br.N, 1, device="cuda")
    for mk, b in [(a.cell_type.fillna("").str.startswith("KCapbp"), 5.5), (a.cell_type.fillna("").str.startswith("KCg"), -1.5), (a.cell_class == "MBON", 7.5)]:
        bias[torch.as_tensor(br.sec(mk), device="cuda")] = b
    br.bias = bias
a = br.a; sel = br.sec; kcs = sel(a.cell_class == "Kenyon_Cell")
for ad, Y, hz in [("DC2+D 80 Hz", ["DC2", "D"], 80), ("sirke", ["DM1", "DM4", "DP1m"], 120)]:
    n = np.concatenate([sel(a.cell_type == "ORN_" + g) for g in Y])
    br.sifirla(); br.graf = None; br.girdi(n, np.full(len(n), hz)); c = br.calis(300)   # sayım, 300 ms
    k = c[:, kcs]; akt = k > 0
    print(f"{mod:6s} {ad:12s}: KC katılımı %{akt.mean()*100:4.1f} | aktif KC başına {k[akt].mean():.1f} ateşleme / 300 ms ({k[akt].mean()/0.3:.0f} Hz), en çok {k.max()}", flush=True)
