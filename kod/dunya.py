import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Kapalı döngü: 3D fizik sineği (NeuroMechFly) + tüm beyin modeli (Shiu ve ark. 2024, Brian2).

Dünya -> duyu nöronları (Poisson) -> canlı beyin simülasyonu -> inen/motor nöronlar -> vücut hareketi.
Çıktı: ekranı ikiye bölünmüş video (solda dünya, sağda beyin).

Kural katmanı (benim yazdıklarım, yayınlardan):
  - Gezinme (sıradaki noktaya yürümek): hazır kural. Beyin modelinde yürümeyi üreten sinir kordonu yok
    ve model kendiliğinden aktivite üretmiyor.
  - Hangi nöron hangi hareket: yeme motor nöronları -> dur/ye, anten motor nöronları -> dur/temizlen,
    DNp01 (dev lif) -> kaçış, MDN -> geri yürü, DNa01/DNa02 sağ-sol farkı -> dönme.
  - Duyu alışması: aynı tadı sürekli alınca sinyal ~2.5 sn'de söner (gerçek sineklerde de olur).
Beyin kararı ise tamamen bağlantı haritasından hesaplanır.
"""
import sys, time, json, math
sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

from brian2 import (NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs)
from flygym_gymnasium import Fly, Camera
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController
from dm_control.rl.control import PhysicsError

prefs.codegen.target = "cython"
BASE = _KOK
RUN_S = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
CHUNK_MS = 20
OUT = BASE + r"\sinek_dunya.mp4"
FONT = r"C:\Windows\Fonts\segoeui.ttf"; FONTB = r"C:\Windows\Fonts\segoeuib.ttf"

# ------------------------------------------------------------------ beyin
print("beyin kuruluyor...", flush=True)
comp = pd.read_csv(BASE + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(BASE + r"\model\Connectivity_783.parquet")
a = pd.read_csv(BASE + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
ids = comp.index.values
id2i = {int(r): i for i, r in enumerate(ids)}
a = a[a.root_id.isin(id2i.keys())].copy()
a["bi"] = a.root_id.map(id2i)

def sel(mask):
    return sorted(int(x) for x in a.loc[mask, "bi"])

SENS = {
    "seker": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar")),
    "aci": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "bitter")),
    "su": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "water")),
    "toz": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "grooming")),
    "ses": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "auditory")),
}
FEED_SUB = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
OUTS = {
    "yeme": sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED_SUB)),
    "anten": sel((a.super_class == "motor") & (a.cell_sub_class == "antennal_motor_neuron")),
    "kacis": sel(a.cell_type == "DNp01"),
    "geri": sel(a.cell_type == "MDN"),
    "ileri": sel(a.cell_type == "DNp09"),
    "donL": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
    "donR": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")),
}
print({k: len(v) for k, v in SENS.items()}, {k: len(v) for k, v in OUTS.items()}, flush=True)

P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
W_SYN = 0.275 * mV
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second""", method="linear", threshold="v > v_th", reset="v = v_rst; g = 0 * mV",
                  refractory="rfc", namespace=P, name="neu")
neu.v = P["v_0"]; neu.g = 0; neu.rfc = 2.2 * ms
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms, name="syn")
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
syn.w = con["Excitatory x Connectivity"].values * W_SYN
del con
pgs, pss = {}, {}
for k, tg in SENS.items():
    pg = PoissonGroup(len(tg), rates=0 * Hz, name=f"pg_{k}")
    ps = Synapses(pg, neu, on_pre="v += 68.75*mV", name=f"ps_{k}")
    ps.connect(i=np.arange(len(tg)), j=np.array(tg))
    pgs[k], pss[k] = pg, ps
mon = SpikeMonitor(neu)
net = Network(neu, syn, mon, *pgs.values(), *pss.values())
print("beyin hazır", flush=True)

# ------------------------------------------------------------------ dünya
PATCH = [  # ad, x, y, yarıçap, renk, duyu kanalı
    ("Şeker", 9.0, 0.0, 2.2, (0.75, 0.3, 0.0, 1), "seker"),
    ("Acı", 9.0, -9.0, 2.2, (0.35, 0.05, 0.5, 1), "aci"),
    ("Toz", -1.0, -9.0, 2.2, (0.22, 0.2, 0.18, 1), "toz"),
    ("Su", -6.0, 2.0, 2.2, (0.0, 0.18, 0.65, 1), "su"),
]
arena = FlatTerrain(ground_alpha=1)
for nm, x, y, r, rgba, _ in PATCH:
    arena.root_element.worldbody.add("geom", type="cylinder", size=(r, 0.002), pos=(x, y, 0.002),
                                     rgba=rgba, contype=0, conaffinity=0)
legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
fly = Fly(spawn_pos=(-1, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, draw_adhesion=False)
cam = Camera(attachment_point=arena.root_element.worldbody, camera_name="ust", timestamp_text=False, play_speed_text=False,
             camera_parameters={"mode": "fixed", "pos": (1.5, -3.5, 24), "euler": (0, 0, 0), "fovy": 45},
             window_size=(720, 560), play_speed=0.5, fps=30)
sim = HybridTurningController(fly=fly, cameras=[cam], arena=arena, timestep=1e-4)
obs, _ = sim.reset(seed=0)

# ------------------------------------------------------------------ beyin paneli
xyz = np.zeros((len(comp), 2))
pos = a.set_index("bi")[["pos_x", "pos_y"]].reindex(range(len(comp)))
px, py = pos.pos_x.fillna(pos.pos_x.median()).values * 0.004, pos.pos_y.fillna(pos.pos_y.median()).values * 0.004
BW, BH = 720, 560
sx = ((px - px.min()) / (px.max() - px.min()) * (BW - 60) + 30).astype(int)
sy = ((py - py.min()) / (py.max() - py.min()) * 330 + 95).astype(int)
base = np.zeros((BH, BW), np.float32)
np.add.at(base, (sy, sx), 1.0)
base = np.clip(base * 18, 0, 70)
base_rgb = np.stack([base * 0.55, base * 0.7, base], -1) + np.array([8, 11, 18])
SET = {k: np.array(v) for k, v in OUTS.items()}
motor_all = set(sel(a.super_class == "motor"))
LEG_COL = [(255, 150, 40), (190, 110, 255), (170, 165, 160), (80, 160, 255)]
f_reg, f_b, f_s = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONTB, 19), ImageFont.truetype(FONT, 14)

def dot(img, i, col, s):
    x, y = sx[i], sy[i]
    img[max(0, y - s):y + s + 1, max(0, x - s):x + s + 1] = col

# ------------------------------------------------------------------ döngü
adapt = {k: 1.0 for k in SENS}
target = 0
sound_t = None; sound_done = False; leave_t = None
mode, mode_until = "gez", 0.0
spk_i = np.zeros(0, np.int64); spk_t = np.zeros(0)
n_seen = 0
log = []
writer = imageio_ffmpeg.write_frames(OUT, (BW * 2, BH + 70), fps=30, quality=8, macro_block_size=8)
writer.send(None)
rates_hist = []
t0 = time.time()
steps_per_chunk = int(CHUNK_MS / 1000 / sim.timestep)
n_chunks = int(RUN_S * 1000 / CHUNK_MS)
status_txt = "Başlıyor"
active_in = set()
crashed = False

for c in range(n_chunks):
    T = c * CHUNK_MS / 1000.0
    fx, fy = obs["fly"][0][:2]
    # 1) dünyadan duyu girdisi
    active_in = set()
    for nm, x, y, r, _, ch in PATCH:
        if (fx - x) ** 2 + (fy - y) ** 2 < r ** 2:
            active_in.add(ch)
    if target >= 3 and not sound_done and leave_t is not None and T > leave_t + 0.6:
        sound_t, sound_done = T, True
    if sound_t is not None and T < sound_t + 0.3:
        active_in.add("ses")
    dt = CHUNK_MS / 1000
    for k in SENS:
        if k in active_in:
            adapt[k] = max(0.0, adapt[k] - dt / 2.5)
        else:
            adapt[k] = min(1.0, adapt[k] + dt / 6.0)
        rate = 150.0 * adapt[k] if k in active_in else 0.0
        if k == "ses" and k in active_in:
            rate = 150.0
        pgs[k].rates = rate * Hz
    # 2) beyin 20 ms
    net.run(CHUNK_MS * ms)
    n_now = mon.num_spikes
    if n_now > n_seen:
        spk_i = np.concatenate([spk_i, np.asarray(mon.i[n_seen:n_now])])
        spk_t = np.concatenate([spk_t, np.asarray(mon.t[n_seen:n_now] / ms)])
        n_seen = n_now
    # 3) çıkış nöronlarının son 100 ms ortalama ateşleme hızı (Hz)
    tnow = (c + 1) * CHUNK_MS
    w = spk_t > tnow - 100
    recent = spk_i[w]
    R = {k: (np.isin(recent, v).sum() / max(1, len(v)) / 0.1) for k, v in SET.items()}
    rates_hist.append({"t": round(T, 2), **{k: round(float(v), 1) for k, v in R.items()}, "in": sorted(active_in)})
    # 4) beynin kararı -> davranış
    if mode == "kacis" and T < mode_until:
        pass
    elif R["kacis"] > 10:
        mode, mode_until = "kacis", T + 0.6
    elif R["geri"] > 10:
        mode = "geri"
    elif R["yeme"] > 2:
        mode = "ye"
    elif R["anten"] > 2:
        mode = "temizlen"
    else:
        mode = "gez"
    # gezinme hedefi
    if target < len(PATCH):
        tx, ty = PATCH[target][1], PATCH[target][2]
        if (fx - tx) ** 2 + (fy - ty) ** 2 < 0.8 ** 2 and mode == "gez":
            target += 1; leave_t = T
    o = obs["fly_orientation"]
    heading = math.atan2(o[1], o[0])
    if target < len(PATCH):
        tx, ty = PATCH[target][1], PATCH[target][2]
        err = (math.atan2(ty - fy, tx - fx) - heading + math.pi) % (2 * math.pi) - math.pi
    else:
        err = 0.3 * math.sin(T * 0.7)
    err += 0.15 * (R["donL"] - R["donR"]) / 50.0
    m = min(0.8, abs(err) * 0.9)
    if mode == "gez":
        act = np.array([1.0 - m, 1.0]) if err > 0 else np.array([1.0, 1.0 - m])
    elif mode == "kacis":
        act = np.array([1.5, 1.5])
    elif mode == "geri":
        act = np.array([-1.0, -1.0])
    else:
        act = np.array([0.0, 0.0])
    labels = {"gez": "Geziniyor (hazır kural)", "ye": "DURDU · yiyor/içiyor (beyin kararı)",
              "temizlen": "DURDU · anteni temizleniyor (beyin kararı)", "kacis": "KAÇIYOR! (beyin: dev lif ateşledi)",
              "geri": "Geri geri yürüyor (beyin: MDN)"}
    where = ", ".join(nm for nm, *_r, ch in PATCH if ch in active_in) or "boş zemin"
    if "ses" in active_in: where += " + yüksek ses"
    status_txt = f"Bastığı yer: {where}  →  {labels[mode]}"
    if not log or log[-1]["mod"] != mode:
        log.append({"t": round(T, 2), "mod": mode, "yer": where})
        print(f"{T:5.2f}s  {status_txt}   {json.dumps({k: round(float(v),1) for k,v in R.items()})}", flush=True)
    # 5) fizik 20 ms + görüntü
    try:
        for j in range(steps_per_chunk):
            obs, *_ = sim.step(act)
            frame = sim.render()[0]
            if frame is None:
                continue
            tf = T * 1000 + (j + 1) * 0.1
            img = base_rgb.copy()
            win = (spk_t > tf - 40) & (spk_t <= tf)
            for i in np.unique(spk_i[win]):
                dot(img, i, (255, 120, 255) if i in motor_all else (255, 215, 80), 2 if i in motor_all else 1)
            for k in active_in:
                for i in SENS[k]:
                    dot(img, i, (255, 255, 255), 1)
            brain = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
            d = ImageDraw.Draw(brain)
            d.text((16, 10), "Canlı beyin (139 bin nöron)", font=f_b, fill=(230, 235, 245))
            d.text((16, 36), "beyaz = uyarılan duyu nöronları · sarı = ateşleyen · pembe = kas komutu", font=f_s, fill=(160, 170, 190))
            y0 = 440
            for n_, (k, lab) in enumerate([("yeme", "Yeme kasları"), ("anten", "Anten kasları"), ("kacis", "Kaçış (dev lif)"),
                                            ("geri", "Geri yürü (MDN)"), ("ileri", "İleri (DNp09)")]):
                yy = y0 + n_ * 22
                d.text((16, yy), lab, font=f_s, fill=(200, 205, 220))
                v = R[k]; L = int(min(1.0, v / 60.0) * 420)
                d.rectangle((170, yy + 4, 590, yy + 16), fill=(30, 38, 56))
                if L > 0: d.rectangle((170, yy + 4, 170 + L, yy + 16), fill=(255, 93, 115) if k != "ileri" else (90, 200, 250))
                d.text((600, yy), f"{v:5.1f} Hz", font=f_s, fill=(160, 170, 190))
            world = Image.fromarray(frame).resize((BW, BH))
            dw = ImageDraw.Draw(world)
            dw.rectangle((0, 0, 232, 36), fill=(11, 15, 23))
            dw.text((14, 7), "Yapay dünya (3D fizik)", font=f_b, fill=(230, 235, 245))
            canvas = Image.new("RGB", (BW * 2, BH + 70), (11, 15, 23))
            canvas.paste(world, (0, 0)); canvas.paste(brain, (BW, 0))
            dc = ImageDraw.Draw(canvas)
            dc.text((16, BH + 10), f"t = {tf/1000:5.2f} sn   (0,5x yavaş)", font=f_reg, fill=(160, 170, 190))
            for n_, (nm, *_r) in enumerate(PATCH):
                dc.text((300 + n_ * 90, BH + 10), "● " + nm, font=f_reg, fill=LEG_COL[n_])
            dc.text((16, BH + 36), status_txt, font=f_b, fill=(255, 225, 120) if mode != "gez" else (230, 235, 245))
            writer.send(np.asarray(canvas).tobytes())
    except PhysicsError:
        print("fizik hatası, durduruldu", flush=True); crashed = True; break
    if c % 50 == 0:
        print(f"... {T:.1f}s / {RUN_S}s  ({time.time()-t0:.0f} sn geçti)", flush=True)

writer.close()
json.dump({"olaylar": log, "hizlar": rates_hist}, open(BASE + r"\sonuc\dunya_log.json", "w", encoding="utf-8"), ensure_ascii=False)
print("bitti", round(time.time() - t0), "sn", "video:", OUT, flush=True)
