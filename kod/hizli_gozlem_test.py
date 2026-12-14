import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Hızlı gözlem birebir aynı mı? 3 sinek, rastgele komut dizisi: flygym gözlemi vs hızlı gözlem -> eklemler/konum/göz bit bit."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, _os.path.join(_KOK, r"kod"))
from flygym_gymnasium import Simulation
from flygym_gymnasium.arena import FlatTerrain
import mahalle_fizik as mf
mf._Onbellek.ILERI_HESAP = True   # gözlem kodunun eşitliğini sına (fazladan hesap ikisinde de var)
rng = np.random.default_rng(5)
SEC = [[rng.choice([0, 1, 2, 3, 4]) for _ in range(3)] for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 30)]
ACT = [np.array([1.0, 1.0]), np.array([1.2, 0.3]), np.array([-0.5, 0.5]), np.zeros(2), np.array([1.5, 1.5])]
res = {}
for hizli in ([False, False] if len(sys.argv) > 1 else [False, True]):
    mf._Onbellek.HIZLI_GOZLEM = hizli
    fl = mf.sinekler_kur([(-1.5, -2), (1.5, 2.5), (0.0, -0.5)], [30, 210, 90])     # yakın: çarpışsınlar
    sim = Simulation(flies=fl, cameras=[], arena=FlatTerrain(), timestep=1e-4); obs, _ = sim.reset(seed=0)
    t = time.time(); qs = []
    for sec in SEC:
        a = {f.name: ACT[sec[k]] for k, f in enumerate(fl)}
        for _ in range(200): obs, *_ = sim.step(a)
        qs.append(sim.physics.data.qpos.copy())
    d = time.time() - t
    res[len(res)] = (np.array(qs), {n: obs[n]["vision"].copy() for n in obs}, {n: obs[n]["contact_forces"].copy() for n in obs})
    print(f"{'hızlı' if hizli else 'flygym'}: {len(SEC)*0.02:.1f} sn sinek zamanı {d:.1f} sn -> 1 sinek-saniyesi {d/(len(SEC)*0.02):.1f} sn", flush=True)
a, b = res[0], res[1]
for n in a[1]: print(n, 'göz en büyük fark', float(np.abs(a[1][n] - b[1][n]).max()))
print("konum/eklemler birebir aynı:", np.array_equal(a[0], b[0]), "| gözler aynı:", all(np.array_equal(a[1][n], b[1][n]) for n in a[1]),
      "| temas kuvvetleri aynı:", all(np.array_equal(a[2][n], b[2][n]) for n in a[2]))
