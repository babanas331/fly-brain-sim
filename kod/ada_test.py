import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""MuJoCo 'ada' (island) çözücüsü: 3 sinek -> hız, yürüme hızı, kararlılık; adasız ile karşılaştır."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, mujoco
sys.path.insert(0, _os.path.join(_KOK, r"kod"))
from flygym_gymnasium import Simulation
from flygym_gymnasium.arena import FlatTerrain
from dm_control.rl.control import PhysicsError
import mahalle_fizik as mf
rng = np.random.default_rng(9)
SEC = [[rng.choice([0, 0, 1, 2, 3, 4]) for _ in range(3)] for _ in range(int(sys.argv[1]))]
ACT = [np.array([1.0, 1.0]), np.array([1.2, 0.3]), np.array([-0.5, 0.5]), np.zeros(2), np.array([1.5, 1.5])]
for ada in [False, True]:
    fl = mf.sinekler_kur([(-1.5, -2), (1.5, 2.5), (2.5, -5.5)], [30, 210, 120])
    sim = Simulation(flies=fl, cameras=[], arena=FlatTerrain(), timestep=1e-4); obs, _ = sim.reset(seed=0)
    if ada: sim.physics.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ISLAND
    t = time.time(); yol = 0.0; tw = 0.0; hata = 0
    for sec in SEC:
        a = {f.name: ACT[sec[k]] for k, f in enumerate(fl)}
        p0 = {n: obs[n]["fly"][0][:2].copy() for n in obs}
        ok = (sim.physics.data.qpos.copy(), sim.physics.data.qvel.copy(), sim.physics.data.act.copy())
        try:
            for _ in range(200): obs, *_ = sim.step(a)
        except PhysicsError:
            hata += 1; sim.physics.data.qpos[:], sim.physics.data.qvel[:], sim.physics.data.act[:] = ok; sim.physics.forward(); continue
        for k, f in enumerate(fl):
            if sec[k] == 0: yol += float(np.hypot(*(obs[f.name]["fly"][0][:2] - p0[f.name]))); tw += 0.02
    d = time.time() - t
    print(f"{'ada açık' if ada else 'ada kapalı'}: 1 sinek-saniyesi {d/(len(SEC)*0.02):.1f} sn | düz yürürken hız {yol/max(tw,1e-9):.1f} mm/s | fizik hatası {hata}", flush=True)
