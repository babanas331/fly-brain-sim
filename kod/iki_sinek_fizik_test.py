"""İki sinek aynı dünyada: (1) birbirini görüyor mu, (2) birbirinin içinden geçiyor mu, (3) hız."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from flygym_gymnasium import Simulation
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion.turning_fly import HybridTurningFly
legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
def kur(p2, o2=(0, 0, 0)):
    f1 = HybridTurningFly(name="sinek1", spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, enable_vision=True, vision_refresh_rate=50, seed=0)
    f2 = HybridTurningFly(name="sinek2", spawn_pos=p2, spawn_orientation=o2, contact_sensor_placements=csp, enable_adhesion=True, enable_vision=True, vision_refresh_rate=50, seed=1)
    sim = Simulation(flies=[f1, f2], cameras=[], arena=FlatTerrain(), timestep=1e-4)
    obs, _ = sim.reset(seed=0); return sim, obs
# (1) görme: sinek2 önünde (3 mm) vs uzakta (60 mm)
vis = {}
for ad, p2 in [("önünde", (3.0, 0, 0.2)), ("uzakta", (60.0, 0, 0.2))]:
    sim, obs = kur(p2)
    for _ in range(300): obs, *_ = sim.step({"sinek1": np.zeros(2), "sinek2": np.zeros(2)})
    vis[ad] = obs["sinek1"]["vision"].mean(-1)
d = np.abs(vis["önünde"] - vis["uzakta"])
print(f"görme: sinek2 önündeyken sinek1'in gözünde değişen göz birimi {int((d > 0.02).sum())} / {d.size} (en büyük fark {d.max():.2f})", flush=True)
# (2) çarpışma + (3) hız: sinek1 ileri yürüsün, sinek2 3 mm önünde dursun
sim, obs = kur((3.0, 0, 0.2))
t = time.time(); xs = []
for c in range(40):
    for _ in range(200): obs, *_ = sim.step({"sinek1": np.array([1.0, 1.0]), "sinek2": np.zeros(2)})
    xs.append((obs["sinek1"]["fly"][0][0], obs["sinek2"]["fly"][0][0]))
d = time.time() - t
print(f"çarpışma: sinek1 x {xs[0][0]:.2f} -> {xs[-1][0]:.2f} mm, sinek2 x {xs[0][1]:.2f} -> {xs[-1][1]:.2f} mm (sinek2 itildiyse ya da sinek1 durduysa çarpışıyorlar)", flush=True)
print(f"hız: 2 sinek tek işlemde, 1 sinek-saniyesi = {d/0.8:.1f} sn", flush=True)
g = sim.physics.model
import collections
print("sinek geometri çarpışma bayrakları:", collections.Counter((int(g.geom_contype[i]), int(g.geom_conaffinity[i])) for i in range(g.ngeom)))
