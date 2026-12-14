"""MBON dinlenme uyarılabilirliği: MBON'ların dinlenme gerilimini b mV yükselt (sadece MBON'lar), MBON-α3 (MBON14) dinlenirken
~12 Hz olsun (ölçüm: 12,1 Hz, PMC10069864). Sonra: dinlenme/koku hızları, KC seyrekliği, davranış nöronları.
APL: 'ates' = modeldeki ateşleyen APL, 'yerel' = kod/apl_yerel.py (kazanç 0.08)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_beyin import Beyin, DT, TM
from apl_yerel import BeyinYerelAPL
def sinif(taban):
    class C(taban):
        b = 0.0; mbon = None
        def _adim(self, sl, spk_out):
            super()._adim(sl, spk_out)
            if self.b: self.v.add_(torch.where(self.nr_once & self.mbon, self.b * (DT / TM), 0.0))
    return C
APL = sys.argv[1]; BS = [float(x) for x in sys.argv[2].split(",")]
br = sinif(BeyinYerelAPL)(6, tohum=4, kazanc=0.08) if APL == "yerel" else sinif(Beyin)(6, tohum=4)
a = br.a; sel = br.sec
m = torch.zeros(br.N, 1, dtype=torch.bool, device="cuda"); m[torch.as_tensor(sel(a.cell_class == "MBON"), device="cuda")] = True; br.mbon = m
Y = {"DM1": 1, "DM4": 1, "DP1m": 1, "DM2": 0.5, "VA2": 0.5, "VM2": 0.5}
foto = sel(a.cell_type == "R1-6")
orn = np.concatenate([sel((a.cell_type == "ORN_" + g) & (a.side == "left")) for g in Y]); oh = np.concatenate([[120 * k] * len(sel((a.cell_type == "ORN_" + g) & (a.side == "left"))) for g, k in Y.items()])
gir = np.concatenate([foto, orn]); R = np.zeros((len(gir), 6), np.float32); R[:len(foto)] = 10; R[len(foto):, 3:] = oh[:, None]
kcL = sel((a.cell_class == "Kenyon_Cell") & (a.side == "left"))
O = {"ileri": sel(a.cell_type.isin(["DNg100", "DNg97", "DNp09"])), "sol": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
     "sağ": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")), "MDN": sel(a.cell_type == "MDN"), "kaçış": sel(a.cell_type == "DNp01"),
     "yeme": sel((a.super_class == "motor") & a.cell_sub_class.isin(["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]))}
TUR = ["MBON14", "MBON12", "MBON27", "MBON03", "MBON01", "MBON04", "MBON11", "MBON10"]
for b in BS:
    br.b = b; br.sifirla(); br.graf = None; br.girdi(gir, R); c = br.calis(2000) / 2.0
    hz = lambda sl, t: c[sl][:, sel((a.cell_type == t) & (a.side == "left"))].mean()
    dn = lambda sl: {k: c[sl][:, v].mean(1) for k, v in O.items()}
    d0, d1 = dn(slice(0, 3)), dn(slice(3, 6))
    print(f"APL {APL} b={b:+.1f} mV | KC kokulu %{100*(c[3:][:, kcL] > 0).mean():.1f} | dinlenme [" + " ".join(f"{t[4:]}:{hz(slice(0,3), t):.0f}" for t in TUR) + "] koku [" + " ".join(f"{t[4:]}:{hz(slice(3,6), t):.0f}" for t in TUR) + "]", flush=True)
    print(f"      dinlenme: ileri {d0['ileri'].mean():.1f} dönme {np.mean(d0['sol']-d0['sağ']):+.1f} MDN {d0['MDN'].mean():.1f} kaçış {d0['kaçış'].mean():.1f} yeme {d0['yeme'].mean():.2f} | koku: ileri {d1['ileri'].mean():.1f} dönme {np.mean(d1['sol']-d1['sağ']):+.1f} MDN {d1['MDN'].mean():.1f} kaçış {d1['kaçış'].mean():.1f} yeme {d1['yeme'].mean():.2f} | >200Hz {int((c > 200).sum(1).mean())}", flush=True)
