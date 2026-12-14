import time, numpy as np
from flygym_gymnasium import Fly, Camera
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController

legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
arena = FlatTerrain()
fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, draw_adhesion=False)
cam = Camera(attachment_point=arena.root_element.worldbody, camera_name="ust", timestamp_text=False,
             camera_parameters={"mode": "fixed", "pos": (0, 0, 30), "euler": (0, 0, 0), "fovy": 45},
             window_size=(640, 480), play_speed=0.5, fps=30)
sim = HybridTurningController(fly=fly, cameras=[cam], arena=arena, timestep=1e-4)
obs, _ = sim.reset(seed=0)
t0 = time.time(); n = 0; frames = 0
for i in range(5000):
    obs, *_ = sim.step(np.array([1.0, 1.0]))
    if sim.render()[0] is not None: frames += 1
print("0.5 s sim:", round(time.time() - t0, 1), "sn gerçek, kare:", frames, "konum:", obs["fly"][0][:2], "yön:", obs["fly_orientation"][:2])
