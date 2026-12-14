import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from flygym_gymnasium import Fly
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController
sys.path.insert(0, _os.path.join(_KOK, r"kod"))
from hizli_kontrol import HizliKontrolcu
legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
rng = np.random.default_rng(3); seq = []
for c in range(25):
    m = rng.integers(5); seq.append([np.array([1.0, 1.0]), np.array([1.2, 0.3]), np.array([-0.5, 0.5]), np.zeros(2), np.array([1.5, 1.5])][m])
res = {}
for ad, K in [("eski", HybridTurningController), ("hızlı", HizliKontrolcu)]:
    fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, enable_vision=True, vision_refresh_rate=50)
    sim = K(fly=fly, cameras=[], arena=FlatTerrain(), timestep=1e-4); obs, _ = sim.reset(seed=0)
    t = time.time(); qs = []
    for act in seq:
        for _ in range(200): obs, *_ = sim.step(act)
        qs.append(sim.physics.data.qpos.copy())
    res[ad] = (np.array(qs), obs["vision"].copy(), time.time() - t)
    print(f"{ad}: {len(seq)*0.02:.1f} sn sinek zamanı {res[ad][2]:.1f} sn sürdü -> 1 sinek-saniyesi {res[ad][2]/(len(seq)*0.02):.1f} sn", flush=True)
print("eklem/konum birebir aynı mı:", np.array_equal(res["eski"][0], res["hızlı"][0]), "| göz görüntüsü aynı mı:", np.array_equal(res["eski"][1], res["hızlı"][1]))
