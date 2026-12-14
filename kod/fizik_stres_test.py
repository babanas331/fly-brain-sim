"""Fizik kararlılık testi (beyin yok): canlı dünyadaki gibi her 20 ms'de bir değişen komutlar
(yürü/dön/dur/geri/kaçış, ani geçişler) ile sineği uzun süre zorla; çökme sayısını ve yürüme hızını say.
Kullanım: fizik_stres_test.py <tarsus_damping> <saniye> <tohumlar>"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from flygym_gymnasium import Fly
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController
from dm_control.rl.control import PhysicsError
TD = float(sys.argv[1]); SEC = float(sys.argv[2]); SEEDS = [int(x) for x in sys.argv[3].split(",")]; PSW = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25; VIS = len(sys.argv) > 5 and sys.argv[5] == "goz"; DISK = len(sys.argv) > 6 and sys.argv[6] == "disk"
legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
def act_for(mode, rng):
    if mode == "yuru":
        f = rng.uniform(0.3, 1.3); m = rng.uniform(0, 0.8)
        return f * (np.array([1 - m, 1.0]) if rng.random() < 0.5 else np.array([1.0, 1 - m]))
    if mode == "don":
        k = rng.uniform(0.1, 0.8); return np.array([-k, k]) if rng.random() < 0.5 else np.array([k, -k])
    if mode == "geri": return -np.ones(2) * rng.uniform(0.7, 1.2)
    if mode == "kacis": return np.array([1.5, 1.5])
    return np.zeros(2)
tot_err, tot_dist, tot_t = 0, 0.0, 0.0
for sd in SEEDS:
    rng = np.random.default_rng(sd)
    fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, tarsus_damping=TD, enable_vision=VIS, vision_refresh_rate=50)
    ar = FlatTerrain()
    if DISK:   # canlı dünyadaki şeker diskleri (dunya3.py ile aynı): sineğin yürüdüğü yerlere
        for k, (x, y) in enumerate([(0, 0), (2.5, 0), (-2.5, 0), (0, 2.5), (0, -2.5), (2.5, 2.5)]):
            ar.root_element.worldbody.add("geom", name=f"seker_{k}", type="cylinder", size=(1.2, 0.01), pos=(x, y, 0.01), contype=0, conaffinity=0)
    sim = HybridTurningController(fly=fly, cameras=[], arena=ar, timestep=1e-4)
    obs, _ = sim.reset(seed=sd); phys = sim.physics
    steps = 200; mode = "dur"; err = 0; dist = 0.0; t0 = time.time()
    for c in range(int(SEC * 50)):
        if rng.random() < PSW: mode = rng.choice(["yuru", "yuru", "don", "dur", "ye", "geri", "kacis"], p=[.3, .2, .15, .15, .1, .05, .05])
        act = act_for(mode, rng)
        p0 = obs["fly"][0][:2].copy()
        saglam = (phys.data.qpos.copy(), phys.data.qvel.copy(), phys.data.act.copy())
        try:
            for j in range(steps): obs, *_ = sim.step(act)
            if mode == "yuru": dist += float(np.hypot(*(obs["fly"][0][:2] - p0))); tot_t += 0.02
        except PhysicsError:
            err += 1
            phys.data.qpos[:], phys.data.qvel[:], phys.data.act[:] = saglam
            phys.data.qacc_warmstart[:] = 0; phys.forward()
    tot_err += err; tot_dist += dist
    print(f"  tarsus sönüm {TD}, tohum {sd}: {SEC:.0f} sn, çökme {err}, ({time.time()-t0:.0f} sn sürdü)", flush=True)
print(f"tarsus sönüm {TD}: toplam çökme {tot_err} / {SEC*len(SEEDS):.0f} sn | yürürken ort hız {tot_dist/max(tot_t,1e-9):.1f} mm/s", flush=True)
