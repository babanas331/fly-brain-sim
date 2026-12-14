import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Arena duvarı sınır testi: sinekler duvara doğru 1,5 sn ileri yürüsün; merkeze uzaklık 20 mm'yi geçiyor mu? (beyin yok, sadece fizik)"""
import sys, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, _os.path.join(_KOK, r"kod"))
from flygym_gymnasium import Simulation
from flygym_gymnasium.arena import FlatTerrain
from dm_control.rl.control import PhysicsError
from mahalle_fizik import sinekler_kur
R = 20.0; bits = sum(1 << (4 + i) for i in range(3))
ar = FlatTerrain(); wb = ar.root_element.worldbody
for k in range(36):
    a_ = 2 * math.pi * k / 36
    wb.add("geom", name=f"sensor_duvar_{k}", type="box", pos=((R + 0.3) * math.cos(a_), (R + 0.3) * math.sin(a_), 1.25), size=(0.3, math.pi * R / 36 + 0.15, 1.25), euler=(0, 0, a_), contype=0, conaffinity=bits)
fl = sinekler_kur([(16, 0), (0, -16), (-11, 11)], [0, 270, 135], goz=False)        # üçü de duvara dönük
sim = Simulation(flies=fl, cameras=[], arena=ar, timestep=1e-4); obs, _ = sim.reset(seed=0)
hata = 0; enuzak = {f.name: 0.0 for f in fl}
for c in range(75):
    ok = (sim.physics.data.qpos.copy(), sim.physics.data.qvel.copy(), sim.physics.data.act.copy())
    try:
        for _ in range(200): obs, *_ = sim.step({f.name: np.array([1.0, 1.0]) for f in fl})
    except PhysicsError:
        hata += 1; sim.physics.data.qpos[:], sim.physics.data.qvel[:], sim.physics.data.act[:] = ok; sim.physics.forward()
    for f in fl: enuzak[f.name] = max(enuzak[f.name], float(np.hypot(*obs[f.name]["fly"][0][:2])))
print("merkeze en uzak (mm):", {k: round(v, 2) for k, v in enuzak.items()}, "| duvar iç yüzü 20.0 mm | fizik hatası", hata)
print("son konumlar:", {f.name: np.round(obs[f.name]["fly"][0][:3], 2).tolist() for f in fl})
