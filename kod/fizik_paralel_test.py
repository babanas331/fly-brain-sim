import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Her sineğin vücudu ayrı bir işlemde (çekirdekte) aynı anda: N sinek, 1 sinekle aynı sürede mi?"""
import sys, time
import multiprocessing as mp
import numpy as np

def isci(baglanti, tohum):
    import warnings; warnings.filterwarnings("ignore")
    sys.path.insert(0, _os.path.join(_KOK, r"kod"))
    from flygym_gymnasium import Fly
    from flygym_gymnasium.arena import FlatTerrain
    from hizli_kontrol import HizliKontrolcu
    legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
    csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
    fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, enable_vision=True, vision_refresh_rate=50)
    sim = HizliKontrolcu(fly=fly, cameras=[], arena=FlatTerrain(), timestep=1e-4); obs, _ = sim.reset(seed=tohum)
    baglanti.send("hazir")
    while True:
        act = baglanti.recv()
        if act is None: break
        for _ in range(200): obs, *_ = sim.step(act)
        baglanti.send(obs["fly"][0][:2].copy())

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for N in [int(x) for x in sys.argv[1].split(",")]:
        uc = []; ps = []
        for i in range(N):
            a, b = mp.Pipe(); p = mp.Process(target=isci, args=(b, i)); p.start(); uc.append(a); ps.append(p)
        for a in uc: a.recv()
        t = time.time(); K = 10
        for c in range(K):
            for a in uc: a.send(np.array([1.0, 1.0]))
            for a in uc: a.recv()
        d = (time.time() - t) / (K * 0.02)
        print(f"{N} sinek aynı anda: 1 sinek-saniyesi = {d:.1f} sn", flush=True)
        for a in uc: a.send(None)
        for p in ps: p.join()
