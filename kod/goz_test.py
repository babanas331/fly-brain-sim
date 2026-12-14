import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Göz yönü testi: sineğin önüne-soluna ve üstüne nesne koyup hangi göz birimlerinin gördüğüne bak."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from flygym_gymnasium import Fly
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController

idmap = np.load(_os.path.join(_KOK, r"venv3d\Lib\site-packages\flygym_gymnasium\data\vision\ommatidia_id_map.npy"))
rows, cols = np.indices(idmap.shape)
n = idmap.max()
rc = np.array([[rows[idmap == k].mean(), cols[idmap == k].mean()] for k in range(1, n + 1)])
print("raster", idmap.shape, "ommatidia", n, "satır aralığı", rc[:, 0].min(), rc[:, 0].max(), "sütun", rc[:, 1].min(), rc[:, 1].max())

def run(obj_pos):
    arena = FlatTerrain()
    if obj_pos is not None:
        arena.root_element.worldbody.add("geom", type="sphere", size=(1.5,), pos=obj_pos, rgba=(0, 0, 0, 1), contype=0, conaffinity=0)
    legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
    csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
    fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, enable_vision=True, vision_refresh_rate=100)
    sim = HybridTurningController(fly=fly, arena=arena, timestep=1e-4)
    obs, _ = sim.reset(seed=0)
    for _ in range(200):
        obs, *_ = sim.step(np.zeros(2))
    return obs["vision"].mean(-1)   # (2, 721)

base = run(None)
for name, p in [("ön-sol-alçak (x=5,y=+4)", (5, 4, 1.0)), ("arka-sol (x=-5,y=+4)", (-5, 4, 1.0)), ("sol-yüksek (x=0,y=4,z=6)", (0, 4, 6.0)), ("ön-sağ (x=5,y=-4)", (5, -4, 1.0))]:
    v = run(p)
    for e, eye in enumerate(["SOL göz", "SAĞ göz"]):
        d = base[e] - v[e]
        hit = d > 0.15
        if hit.sum():
            print(f"{name:28s} {eye}: {hit.sum():3d} birim, ort. satır {rc[hit,0].mean():.0f}, ort. sütun {rc[hit,1].mean():.0f}")
        else:
            print(f"{name:28s} {eye}: görmedi")
