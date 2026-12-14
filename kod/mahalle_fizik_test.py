import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from flygym_gymnasium import Simulation
from flygym_gymnasium.arena import FlatTerrain
sys.path.insert(0, _os.path.join(_KOK, r"kod"))
from mahalle_fizik import sinekler_kur
# karşı karşıya, 6 mm arayla, ikisi de ileri yürüsün
fl = sinekler_kur([(-3, 0), (3, 0)], [0, 180])
sim = Simulation(flies=fl, cameras=[], arena=FlatTerrain(), timestep=1e-4); obs, _ = sim.reset(seed=0)
t = time.time(); iz = []; hata = 0
from dm_control.rl.control import PhysicsError
for c in range(50):
    try:
        for _ in range(200): obs, *_ = sim.step({"sinek1": np.array([1.0, 1.0]), "sinek2": np.array([1.0, 1.0])})
    except PhysicsError:
        hata += 1; break
    iz.append((obs["sinek1"]["fly"][0][:2].copy(), obs["sinek2"]["fly"][0][:2].copy()))
d = time.time() - t
for k in [0, 10, 20, 30, 40, len(iz) - 1]:
    a, b = iz[k]; print(f"  {0.02*(k+1):.2f} sn: sinek1 ({a[0]:.2f},{a[1]:.2f})  sinek2 ({b[0]:.2f},{b[1]:.2f})  ara {np.hypot(*(a-b)):.2f} mm", flush=True)
print(f"en yakın ara {min(np.hypot(*(a-b)) for a,b in iz):.2f} mm (gövde boyu ~2.5 mm; içinden geçselerdi ~0 olurdu) | fizik hatası {hata}", flush=True)
print(f"hız: 2 sinek, 1 sinek-saniyesi = {d/(len(iz)*0.02):.1f} sn", flush=True)
