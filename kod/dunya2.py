import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Kurallı gezinme YOK: sinek sadece nöronlarının dediğini yapar.

Dünya -> gerçek duyu nöronları (koku: anten ORN'leri sol/sağ, tat: temas, toz: anten mekanik)
      -> tüm beyin (Brian2, 138 bin nöron, 15 milyon bağlantı, + kendiliğinden gürültü)
      -> inen nöronlar -> vücut.
Hareket eşleştirmesi (yayınlardaki bilinen nöronlar):
  DNp09 -> ileri yürü (hız), DNa01/DNa02 sol-sağ farkı -> dön, MDN -> geri yürü, DNp01 -> kaçış,
  yeme motor nöronları -> dur (hortum kullanılırken yürünmez). Anten kasları sadece gösterilir.
  Hiçbiri ateşlemezse sinek durur.
Canlı izleme: sonuc/canli/durum.json + dunya.jpg her 20 ms beyin zamanında güncellenir (canli.html).
"""
import sys, os, time, json, math
sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from brian2 import NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs
from flygym_gymnasium import Fly, Camera
from flygym_gymnasium.arena import OdorArena
from flygym_gymnasium.examples.locomotion import HybridTurningController
from dm_control.rl.control import PhysicsError

prefs.codegen.target = "cython"
BASE = _KOK
RUN_S = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
SIGMA = float(sys.argv[2]) if len(sys.argv) > 2 else 1.8
VISION = int(sys.argv[3]) if len(sys.argv) > 3 else 0
CHUNK = 20
LIVE = BASE + r"\canli"
os.makedirs(LIVE, exist_ok=True)
FONT, FONTB = r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"

# ---------------------------------------------------------------- beyin
print("beyin kuruluyor...", flush=True)
comp = pd.read_csv(BASE + r"\model\Completeness_783.csv", index_col=0)
con = pd.read_parquet(BASE + r"\model\Connectivity_783_duzeltilmis.parquet")  # deneysel kanıtla düzeltilmiş işaretler
afull = pd.read_csv(BASE + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
row_of = {int(r): k for k, r in enumerate(afull.root_id.values)}
b2row = np.array([row_of.get(int(r), -1) for r in comp.index.values])
a = afull[afull.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)

def sel(mask):
    return sorted(int(x) for x in a.loc[mask, "bi"])

FRUIT = ["ORN_DM1", "ORN_DM4", "ORN_VA2"]
SENS = {
    "meyveL": sel(a.cell_type.isin(FRUIT) & (a.side == "left")),
    "meyveR": sel(a.cell_type.isin(FRUIT) & (a.side == "right")),
    "co2L": sel((a.cell_type == "ORN_V") & (a.side == "left")),
    "co2R": sel((a.cell_type == "ORN_V") & (a.side == "right")),
    "seker": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar")),
    "aci": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "bitter")),
    "su": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "water")),
    "toz": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "grooming")),
}
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
OUTS = {
    "ileri": sel(a.cell_type == "DNp09"),
    "donL": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
    "donR": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")),
    "geri": sel(a.cell_type == "MDN"),
    "kacis": sel(a.cell_type == "DNp01"),
    "yeme": sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED)),
    "anten": sel((a.super_class == "motor") & (a.cell_sub_class == "antennal_motor_neuron")),
}
motor_all = np.array(sel(a.super_class == "motor"))
# --- görme: R1-6 ışık nöronlarını göz birimlerine (ommatidia) geometriyle eşle
VIS_B, VIS_EYE, VIS_OMM = np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
if VISION:
    idmap = np.load(os.path.join(BASE, "venv3d", "Lib", "site-packages", "flygym_gymnasium", "data", "vision", "ommatidia_id_map.npy"))
    rr, cc = np.indices(idmap.shape); nO = idmap.max()
    rc = np.array([[rr[idmap == k].mean(), cc[idmap == k].mean()] for k in range(1, nO + 1)])
    rank = lambda v: (np.argsort(np.argsort(v)) + 0.5) / len(v)
    bl, el, ol = [], [], []
    for e, sd in enumerate(["left", "right"]):
        ph = a[(a.cell_type == "R1-6") & (a.side == sd)]
        # göz birimi: yukarı = satır küçük; ön = sol gözde sütun büyük, sağ gözde sütun küçük (test ile doğrulandı)
        o_ant = rank(rc[:, 1] if e == 0 else -rc[:, 1]); o_dor = rank(-rc[:, 0])
        # lamina (çaprazlanma yok): ön = z küçük, yukarı = y küçük
        n_ant = rank(-ph.pos_z.values); n_dor = rank(-ph.pos_y.values)
        d2 = (n_ant[:, None] - o_ant[None, :]) ** 2 + (n_dor[:, None] - o_dor[None, :]) ** 2
        bl += ph.bi.tolist(); el += [e] * len(ph); ol += d2.argmin(1).tolist()
    VIS_B, VIS_EYE, VIS_OMM = np.array(bl), np.array(el), np.array(ol)
    print("görme: R1-6 nöronu", len(VIS_B), "göz birimine eşlendi", flush=True)
SENS["goz"] = VIS_B.tolist()
P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV",
                  refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.rfc = 2.2 * ms; neu.sigma = SIGMA * mV
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
syn.w = con["Excitatory x Connectivity"].values * 0.275 * mV
del con
allt = sorted(set(sum(SENS.values(), [])))
slot = {b: k for k, b in enumerate(allt)}
pg = PoissonGroup(len(allt), rates=0 * Hz)
ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(allt)), j=np.array(allt))
mon = SpikeMonitor(neu)
net = Network(neu, syn, mon, pg, ps)
net.run(100 * ms)  # ısınma
print("beyin hazır", flush=True)

# ---------------------------------------------------------------- dünya
PATCH = [  # ad, x, y, r, renk, kanal
    ("Şeker", 5.0, 0.0, 2.0, (0.75, 0.3, 0.0, 1), "seker"),
    ("Acı", -2.0, -6.0, 2.0, (0.35, 0.05, 0.5, 1), "aci"),
    ("Toz", -2.0, 6.0, 2.0, (0.22, 0.2, 0.18, 1), "toz"),
    ("Su", 9.0, 6.0, 2.0, (0.0, 0.18, 0.65, 1), "su"),
]
LEG_COL = [(255, 150, 40), (190, 110, 255), (170, 165, 160), (80, 160, 255), (120, 220, 120)]
odor_src = np.array([[5.0, 0.0, 0.6], [-7.0, 0.0, 0.6]])   # meyve kokusu (şekerde), CO2 (solda)
odor_peak = np.array([[1.0, 0.0], [0.0, 1.0]])
arena = OdorArena(odor_source=odor_src, peak_odor_intensity=odor_peak, diffuse_func=lambda x: x ** -2,
                  marker_colors=np.array([[1, 0.6, 0.1, 1], [0.3, 0.8, 0.3, 1]]), marker_size=0.25)
for nm, x, y, r, rgba, _ in PATCH:
    arena.root_element.worldbody.add("geom", type="cylinder", size=(r, 0.002), pos=(x, y, 0.002),
                                     rgba=rgba, contype=0, conaffinity=0)
legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, draw_adhesion=False,
          enable_olfaction=True, enable_vision=bool(VISION), vision_refresh_rate=50)
cam = Camera(attachment_point=arena.root_element.worldbody, camera_name="ust", timestamp_text=False,
             play_speed_text=False, camera_parameters={"mode": "fixed", "pos": (1.0, 0.0, 24), "euler": (0, 0, 0), "fovy": 45},
             window_size=(720, 560), play_speed=0.5, fps=30)
sim = HybridTurningController(fly=fly, cameras=[cam], arena=arena, timestep=1e-4)
obs, _ = sim.reset(seed=0)

# ---------------------------------------------------------------- video beyin paneli
BW, BH = 720, 560
pos = a.set_index("bi")[["pos_x", "pos_y"]].reindex(range(len(comp)))
px = pos.pos_x.fillna(pos.pos_x.median()).values; py = pos.pos_y.fillna(pos.pos_y.median()).values
sx = ((px - px.min()) / (px.max() - px.min()) * (BW - 60) + 30).astype(int)
sy = ((py - py.min()) / (py.max() - py.min()) * 330 + 95).astype(int)
base = np.zeros((BH, BW), np.float32); np.add.at(base, (sy, sx), 1.0)
base = np.clip(base * 18, 0, 70)
base_rgb = np.stack([base * 0.55, base * 0.7, base], -1) + np.array([8, 11, 18])
f_reg, f_b, f_s = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONTB, 19), ImageFont.truetype(FONT, 14)
motor_set = set(motor_all.tolist()); vis_set = set(VIS_B.tolist())
VIS_SLOT = np.array([slot[b] for b in VIS_B], dtype=int)

def dot(img, i, col, s):
    x, y = sx[i], sy[i]; img[max(0, y - s):y + s + 1, max(0, x - s):x + s + 1] = col

def atomic_write(path, data_bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f: f.write(data_bytes)
    for _ in range(20):
        try: os.replace(tmp, path); return
        except PermissionError: time.sleep(0.02)

# ---------------------------------------------------------------- döngü (canlı, sürekli)
KONTROL = LIVE + r"\kontrol.json"
def kontrol_oku():
    try: return json.load(open(KONTROL, encoding="utf-8"))
    except Exception: return {}
adapt = {k: 1.0 for k in ["seker", "aci", "su", "toz"]}
spk_i = np.zeros(0, np.int64); spk_t = np.zeros(0); n_seen = 0
writer, rec_path = None, None
LAB = {"dur": "Duruyor (hiçbir hareket nöronu ateşlemiyor)", "yuru": "Yürüyor (ileri nöronu DNp09)",
       "don": "Dönüyor (dönme nöronları DNa01/DNa02)", "ye": "Durdu · yiyor/içiyor (yeme kas nöronları)",
       "kacis": "KAÇIYOR (dev lif DNp01)", "geri": "Geri yürüyor (MDN)"}
log, t0 = [], time.time()
steps = int(CHUNK / 1000 / sim.timestep)
last_mode = None
n_total = int(RUN_S * 1000 / CHUNK) if RUN_S > 0 else None
Lbase = None
c = 0
import io
while n_total is None or c < n_total:
    T = c * CHUNK / 1000
    fx, fy = obs["fly"][0][:2]
    kont = kontrol_oku()
    if kont.get("dur"):
        print("durdurma isteği", flush=True); break
    # kayıt aç/kapat (kullanıcının butonu)
    if kont.get("kayit") and writer is None:
        rec_path = BASE + time.strftime(r"\kayit_%Y%m%d_%H%M%S.mp4")
        writer = imageio_ffmpeg.write_frames(rec_path, (BW * 2, BH + 70), fps=30, quality=8, macro_block_size=8); writer.send(None)
        print("kayıt başladı:", rec_path, flush=True)
    elif not kont.get("kayit") and writer is not None:
        writer.close(); writer = None; print("kayıt bitti:", rec_path, flush=True)
    # 1) duyular
    inr = np.zeros(len(allt))
    odor = obs["odor_intensity"]            # (2 koku, 4 sensör): [palp sol, palp sağ, anten sol, anten sağ]
    def put(key, hz):
        for b in SENS[key]: inr[slot[b]] = hz
    sat = lambda I: 150.0 * I / (I + 0.08)
    put("meyveL", sat(odor[0, 2])); put("meyveR", sat(odor[0, 3]))
    put("co2L", sat(odor[1, 2])); put("co2R", sat(odor[1, 3]))
    touching = []
    for nm, x, y, r, _, ch in PATCH:
        inside = (fx - x) ** 2 + (fy - y) ** 2 < r ** 2
        adapt[ch] = max(0.0, adapt[ch] - 0.02 / 2.5) if inside else min(1.0, adapt[ch] + 0.02 / 6)
        if inside:
            touching.append(nm); put(ch, 150.0 * adapt[ch])
    if VISION:
        lum = obs["vision"].mean(-1)                    # (2 göz, 721) parlaklık
        if Lbase is None: Lbase = lum.copy()
        Lbase += (lum - Lbase) * (CHUNK / 100.0)        # ışık alıcılarının uyumu (~100 ms)
        vr = np.clip(10.0 + 400.0 * (lum - Lbase), 0, 200)
        inr[VIS_SLOT] = vr[VIS_EYE, VIS_OMM]
    pg.rates = inr * Hz
    # 2) beyin
    net.run(CHUNK * ms)
    n_now = mon.num_spikes
    if n_now > n_seen:
        spk_i = np.concatenate([spk_i, np.asarray(mon.i[n_seen:n_now])])
        spk_t = np.concatenate([spk_t, np.asarray(mon.t[n_seen:n_now] / ms)]); n_seen = n_now
    tnow = float(net.t / ms)
    keep = spk_t > tnow - 200
    spk_i, spk_t = spk_i[keep], spk_t[keep]
    rec = spk_i[spk_t > tnow - 100]
    R = {k: float(np.isin(rec, v).sum() / max(1, len(v)) / 0.1) for k, v in OUTS.items()}
    # 3) nöronların söylediği hareket
    fwd = min(1.3, R["ileri"] / 15.0)
    turn = (R["donL"] - R["donR"]) / 40.0          # + = sola
    if R["kacis"] > 10: mode, act = "kacis", np.array([1.5, 1.5])
    elif R["geri"] > 10: mode, act = "geri", -np.ones(2) * min(1.2, R["geri"] / 15)
    elif R["yeme"] > 2: mode, act = "ye", np.zeros(2)
    elif fwd > 0.05:
        m = min(0.8, abs(turn)); mode = "yuru"
        act = fwd * (np.array([1 - m, 1.0]) if turn > 0 else np.array([1.0, 1 - m]))
    elif abs(turn) > 0.05:
        k = min(0.8, abs(turn)); mode = "don"
        act = np.array([-k, k]) if turn > 0 else np.array([k, -k])
    else:
        mode, act = "dur", np.zeros(2)
    where = ", ".join(touching) or "boş zemin"
    smell = []
    if odor[0, 2:].mean() > 0.02: smell.append("meyve kokusu")
    if odor[1, 2:].mean() > 0.02: smell.append("CO2")
    status = f"Bastığı yer: {where}" + (f" · kokladığı: {', '.join(smell)}" if smell else "") + f"  →  {LAB[mode]}"
    if mode != last_mode:
        log.append({"t": round(T, 2), "mod": mode, "yer": where}); last_mode = mode
        print(f"{T:6.2f}s {status}  {json.dumps({k: round(v, 1) for k, v in R.items()})}", flush=True)
    # 4) fizik (+ kayıt açıksa video karesi)
    world_last = None
    try:
        for j in range(steps):
            obs, *_ = sim.step(act)
            frame = sim.render()[0]
            if frame is None: continue
            world = Image.fromarray(frame).resize((BW, BH))
            world_last = world
            if writer is None: continue
            tf = T * 1000 + (j + 1) * 0.1
            bt = 100 + tf
            img = base_rgb.copy()
            for i in np.unique(spk_i[(spk_t > bt - 40) & (spk_t <= bt)]):
                dot(img, i, (255, 120, 255) if i in motor_set else (255, 215, 80), 2 if i in motor_set else 1)
            for i in allt:
                if inr[slot[i]] > (40 if i in vis_set else 1): dot(img, i, (255, 255, 255), 1)
            brain = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(brain)
            d.text((16, 10), ("Canlı beyin · gözler açık" if VISION else "Canlı beyin"), font=f_b, fill=(230, 235, 245))
            d.text((16, 36), "beyaz = uyarılan duyu nöronu · sarı = ateşleyen · pembe = kas komutu", font=f_s, fill=(160, 170, 190))
            for n_, (k, lab) in enumerate([("ileri", "İleri (DNp09)"), ("donL", "Sola dön"), ("donR", "Sağa dön"),
                                            ("geri", "Geri (MDN)"), ("kacis", "Kaçış (DNp01)"), ("yeme", "Yeme kasları")]):
                yy = 428 + n_ * 21
                d.text((16, yy), lab, font=f_s, fill=(200, 205, 220))
                bl = int(min(1.0, R[k] / 60.0) * 420)
                d.rectangle((170, yy + 4, 590, yy + 15), fill=(30, 38, 56))
                if bl > 0: d.rectangle((170, yy + 4, 170 + bl, yy + 15), fill=(90, 200, 250) if k in ("ileri", "donL", "donR") else (255, 93, 115))
                d.text((600, yy), f"{R[k]:5.1f} Hz", font=f_s, fill=(160, 170, 190))
            wv = world.copy(); dw = ImageDraw.Draw(wv)
            dw.rectangle((0, 0, 232, 36), fill=(11, 15, 23)); dw.text((14, 7), "Yapay dünya (3D fizik)", font=f_b, fill=(230, 235, 245))
            canvas = Image.new("RGB", (BW * 2, BH + 70), (11, 15, 23)); canvas.paste(wv, (0, 0)); canvas.paste(brain, (BW, 0))
            dc = ImageDraw.Draw(canvas)
            dc.text((16, BH + 10), f"t = {tf/1000:6.2f} sn", font=f_reg, fill=(160, 170, 190))
            for n_, nm in enumerate([p[0] for p in PATCH] + ["Koku kaynağı (CO2 yeşil)"]):
                dc.text((280 + n_ * 85, BH + 10), "● " + nm, font=f_reg, fill=LEG_COL[n_])
            dc.text((16, BH + 36), status, font=f_b, fill=(230, 235, 245) if mode == "dur" else (255, 225, 120))
            writer.send(np.asarray(canvas).tobytes())
    except PhysicsError:
        print("fizik hatası", flush=True); break
    # 5) canlı izleme dosyaları
    win = (spk_t > tnow - 40)
    fired = np.unique(spk_i[win]); fired_rows = b2row[fired]; fired_rows = fired_rows[fired_rows >= 0]
    stim_b = [b for b in allt if inr[slot[b]] > (40 if b in vis_set else 1)]
    stim_rows = b2row[stim_b] if stim_b else np.zeros(0, int)
    state = {"t": round(T + CHUNK / 1000, 3), "run_s": RUN_S, "mode": mode, "status": status,
             "R": {k: round(v, 1) for k, v in R.items()}, "fired": fired_rows.tolist(),
             "motor": [int(r) for r in b2row[np.intersect1d(fired, motor_all)] if r >= 0],
             "stim": [int(r) for r in stim_rows if r >= 0], "fly": [round(float(fx), 2), round(float(fy), 2)],
             "touch": touching, "smell": smell, "nfired": int(len(fired)), "done": False,
             "vision": bool(VISION), "kayit": writer is not None,
             "kayit_dosya": os.path.basename(rec_path) if rec_path else None,
             "elapsed": round(time.time() - t0)}
    if world_last is not None:
        b = io.BytesIO(); world_last.save(b, "JPEG", quality=80); atomic_write(LIVE + r"\dunya.jpg", b.getvalue())
    atomic_write(LIVE + r"\durum.json", json.dumps(state, ensure_ascii=False).encode("utf-8"))
    if c % 50 == 0:
        print(f"... {T:.1f}s ({time.time()-t0:.0f} sn)", flush=True)
    c += 1

if writer is not None:
    writer.close(); print("kayıt bitti:", rec_path, flush=True)
state["done"] = True; state["kayit"] = False
atomic_write(LIVE + r"\durum.json", json.dumps(state, ensure_ascii=False).encode("utf-8"))
json.dump({"olaylar": log}, open(BASE + r"\sonuc\dunya2_log.json", "w", encoding="utf-8"), ensure_ascii=False)
print("bitti", round(time.time() - t0), "sn", flush=True)
