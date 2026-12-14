import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from flygym_gymnasium import Fly
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController
legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
def olc(ad, vis=False, ts=1e-4, csp_=csp, sec=0.3, **opt):
    fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp_, enable_adhesion=True, enable_vision=vis, vision_refresh_rate=50)
    sim = HybridTurningController(fly=fly, cameras=[], arena=FlatTerrain(), timestep=ts)
    obs, _ = sim.reset(seed=0); m = sim.physics.model
    for k, v in opt.items(): setattr(m.opt, k, v)
    for _ in range(int(0.05 / ts)): obs, *_ = sim.step(np.array([1.0, 1.0]))
    p0 = obs["fly"][0][:2].copy(); t = time.time()
    for _ in range(int(sec / ts)): obs, *_ = sim.step(np.array([1.0, 1.0]))
    d = time.time() - t
    print(f"{ad}: 1 sinek-saniyesi = {d/sec:.1f} sn | hız {np.hypot(*(obs['fly'][0][:2]-p0))/sec:.1f} mm/s | iter {m.opt.iterations} tol {m.opt.tolerance} solver {m.opt.solver} cone {m.opt.cone}", flush=True)
olc("şu anki (göz kapalı)")
olc("göz açık", vis=True)
