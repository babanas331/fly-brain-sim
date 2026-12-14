import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Canlı dünyadaki hareket komutlarını (sonuc/hareket_kaydi.txt) beyin olmadan aynen tekrar oynat; fizik nerede çöküyor?
Kullanım: fizik_tekrar.py <tarsus_damping> [adhesion=1]"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from flygym_gymnasium import Fly
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController
from dm_control.rl.control import PhysicsError
TD = float(sys.argv[1]); ADH = (sys.argv[2] != "0") if len(sys.argv) > 2 else True; EV = len(sys.argv) > 3 and sys.argv[3] == "ev"
rows = [l.split() for l in open(_os.path.join(_KOK, r"sonuc\hareket_kaydi.txt"), encoding="utf-8") if l.strip()]
legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=ADH, tarsus_damping=TD, enable_vision=True, vision_refresh_rate=50)
arena = FlatTerrain()
if EV:   # canlı dünyadaki ev duvarları (dunya3.py ile aynı)
    hx, hy, hw, hh, th, H, door = -7.0, 3.0, 6.0, 6.0, 0.3, 2.0, 2.6
    seg = (hh - door) / 2; wb = arena.root_element.worldbody
    for p, sz in [((hx - hw / 2, hy, H / 2), (th / 2, hh / 2, H / 2)), ((hx, hy + hh / 2, H / 2), (hw / 2, th / 2, H / 2)),
                  ((hx, hy - hh / 2, H / 2), (hw / 2, th / 2, H / 2)), ((hx + hw / 2, hy + door / 2 + seg / 2, H / 2), (th / 2, seg / 2, H / 2)),
                  ((hx + hw / 2, hy - door / 2 - seg / 2, H / 2), (th / 2, seg / 2, H / 2))]:
        wb.add("geom", type="box", pos=p, size=sz)
sim = HybridTurningController(fly=fly, cameras=[], arena=arena, timestep=1e-4)
obs, _ = sim.reset(seed=0); phys = sim.physics
err = []; dist = 0.0; tw = 0.0
for T, mode, a0, a1 in rows:
    act = np.array([float(a0), float(a1)]); p0 = obs["fly"][0][:2].copy()
    saglam = (phys.data.qpos.copy(), phys.data.qvel.copy(), phys.data.act.copy())
    try:
        for j in range(200): obs, *_ = sim.step(act)
        if mode == "yuru": dist += float(np.hypot(*(obs["fly"][0][:2] - p0))); tw += 0.02
    except PhysicsError:
        err.append(T)
        phys.data.qpos[:], phys.data.qvel[:], phys.data.act[:] = saglam
        phys.data.qacc_warmstart[:] = 0; phys.forward()
print(f"tarsus sönüm {TD}, yapışma {ADH}, ev {EV}: {len(rows)*0.02:.2f} sn tekrar, çökme {len(err)} {err} | yürürken hız {dist/max(tw,1e-9):.1f} mm/s | son konum {obs['fly'][0][:2].round(2).tolist()}", flush=True)
