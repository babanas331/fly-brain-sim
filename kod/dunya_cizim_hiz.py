import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Yeni arenanın fizik + çizim hızı (beyin yok), eski düz zeminle karşılaştırma; bir de görüntü kaydet."""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, _os.path.join(_KOK, r"kod"))
from flygym_gymnasium import Simulation
from flygym_gymnasium.arena import FlatTerrain
from mahalle_fizik import sinekler_kur
import mahalle_fizik as mf
for ad in ["duz", "arena"]:
    ar = FlatTerrain(); wb = ar.root_element.worldbody
    if ad == "arena":
        for k in range(36):
            a_ = 2 * math.pi * k / 36
            wb.add("geom", name=f"sensor_duvar_{k}", type="box", pos=(20.3 * math.cos(a_), 20.3 * math.sin(a_), 1.25), size=(0.3, math.pi * 20 / 36 + 0.15, 1.25), euler=(0, 0, a_), contype=0, conaffinity=(1 << 4) | (1 << 5) | (1 << 6))
        for k in range(26):
            wb.add("geom", name=f"sensor_dek_{k}", type="ellipsoid", size=(1.5, 0.7, 0.01), pos=(k - 13, (k % 5) - 2, 0.004), contype=0, conaffinity=0)
        ar.root_element.asset.add("texture", type="skybox", builtin="gradient", rgb1=(0.55, 0.72, 0.92), rgb2=(0.93, 0.96, 1.0), width=256, height=256)
    fl = sinekler_kur([(-1.5, -2), (1.5, 2.5), (2.5, -5.5)], [30, 210, 120])
    sim = Simulation(flies=fl, cameras=[], arena=ar, timestep=1e-4); sim.reset(seed=0)
    a = {f.name: np.ones(2) for f in fl}
    for _ in range(200): sim.step(a)
    t = time.time()
    for _ in range(2000): sim.step(a)
    print(ad, "1 sinek-saniyesi", round((time.time() - t) / 0.2, 1), "sn", flush=True)
