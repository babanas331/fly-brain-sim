import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Canlı dünya v3: sağlıklı beyin + dışarıdan yönetilen ortam. Sinek SADECE nöronlarının dediğini yapar.

Beyin (Shiu ve ark. 2024 modeli, FlyWire 783):
  - Kablolama: deneysel kanıtla düzeltilmiş işaretler (Connectivity_783_duzeltilmis.parquet).
  - Koku merkezi düzeltmesi: uyarıcı yerel nöron (ALLN) çıkışı x0.15 (Minnick ve ark. 2026 ile aynı).
    Eskiden gürültü bu devrede kilitlenme yapıyordu; düzeltmeyle kilitlenme yok (kod/saglik3.py).
  - Küçük zar gürültüsü (GURULTU_MV): gerçek nöronlar gibi kendiliğinden ateşleme -> sinek kendi kendine hareket eder.
  - Zar voltajı tabanı -70 mV (susturucu sinyalin fiziksel sınırı).
Duyular (dünyadan gerçek nöronlara):
  - Gözler: 7.932 R1-6 ışık nöronu <- iki bileşik göz (721 birim).
  - Koku: meyve kokusu -> ORN_DM1/DM4/VA2 (sol/sağ anten ayrı). Rüzgâr kokuyu iz halinde taşır.
  - Tat: üstüne basınca şeker/acı/su tat nöronları.
  - Rüzgâr: antendeki rüzgâr/yerçekimi nöronları (sol/sağ, rüzgârın geldiği yöne göre). Ev rüzgârı keser.
  - Dokunma: kullanıcı "Karnına dokun" der -> BANC'ta (beyin + sinir kordonu) ölçülen, kordondan beyne
    çıkan nöron hızları FlyWire'daki eşlerine verilir (kod/dokunma_kopru.py, test: kod/dokunma_fw_test.py).
  - Dev lif (DNp01, kaçış) girdileri x DEVLIF_OLCEK: modelde DNp70'in (322 sinaps) tek ateşlemesi dev lifi
    ateşletip sebepsiz kaçış yapıyordu. Değer gerçek dev lifin ölçülmüş davranışına göre ayarlandı
    (dinlenirken sessiz, yaklaşan nesnede ateşler, sese eşik altı tepki: kod/kacis_duzelt_test.py).
Açlık (iç durum, 0 = tok, 1 = çok aç): davranışı değil DUYU HASSASİYETİNİ değiştirir (gerçek sinekte olduğu gibi):
    şeker nöronları x(0.1 + 0.9·açlık), acı nöronları x(1 - 0.6·açlık)  (Inagaki ve ark. 2014; LeDue ve ark. 2016)
    meyve kokusu nöronları x(0.6 + 0.6·açlık)                            (Root ve ark. 2011)
    Şeker yerken açlık azalır. Kullanıcı sayfadan ayarlar (kod/aclik_test.py: şeker hızı -> yeme kademeli).
Hareket (bilinen nöronlar): ileri = DNp09 (Bidaye 2020) / DNg100 / DNg97 (optogenetikle ileri yürütür; Pugliese ve ark. 2025, Bidaye lab.).
  DNb08 çıkarıldı (2026-12-05): uyarılınca ileri yürüme değil ritmik "el sallama" benzeri bacak hareketi yaptırıyor (Pugliese ve ark. 2025).
   DNa01/DNa02 sol-sağ dön, MDN geri, DNp01 kaçış, yeme kasları -> dur.
Ortamı kullanıcı yönetir: canli/kontrol.json -> "ortam" (sayfadaki panel).
"""
import sys, os, time, json, math, io
sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from brian2 import NeuronGroup, Synapses, SpikeMonitor, PoissonGroup, Network, mV, ms, Hz, prefs
from flygym_gymnasium import Fly, Camera
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController
from dm_control.rl.control import PhysicsError

prefs.codegen.target = "cython"
BASE = _KOK
CHUNK = 20
LIVE = os.path.join(BASE, "canli"); os.makedirs(LIVE, exist_ok=True)
KONTROL = os.path.join(LIVE, "kontrol.json")
GURULTU_MV = 1.75     # kod/saglik3.py ile seçildi (1.65 = sessiz, 1.75 = kendiliğinden aralıklı yürüme, 2.0 = yemeksiz yeme)
LN_OLCEK = 0.15
DEVLIF_OLCEK = 0.15   # kod/kacis_duzelt_test.py: 0.1-0.2 arası üç ölçütü sağlıyor; 0.15 = dinlenirken ~0 Hz, yaklaşan nesne 21-43 Hz, ses eşik altı
ACLIK_BASLANGIC = 0.7
TOKLASMA_HIZI = 0.15   # şeker yerken saniyede (sinek zamanı) azalan açlık
FONT, FONTB = r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"

# ================================================================ beyin
print("beyin kuruluyor...", flush=True)
comp = pd.read_csv(os.path.join(BASE, "model", "Completeness_783.csv"), index_col=0)
con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
afull = pd.read_csv(os.path.join(BASE, "veri", "neuron_annotations.tsv"), sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
row_of = {int(r): k for k, r in enumerate(afull.root_id.values)}
b2row = np.array([row_of.get(int(r), -1) for r in comp.index.values])
a = afull[afull.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)

def sel(mask):
    return sorted(int(x) for x in a.loc[mask, "bi"])

# meyve/sirke kokusu: elma sirkesi 3 ppm'de 6 yumak (Semmelhack & Wang 2009): DM1, DM4, DP1m "oldukça güçlü",
# DM2, VA2, VM2 "değişen derecelerde" (x0.5 varsayım; kesin ΔF/F sadece grafikte). kod/koku_yon_test.py: kokuya dönüş +9 -> +32 Hz.
KOKU_YUMAK = {"ORN_DM1": 1.0, "ORN_DM4": 1.0, "ORN_DP1m": 1.0, "ORN_DM2": 0.5, "ORN_VA2": 0.5, "ORN_VM2": 0.5}
FRUIT = list(KOKU_YUMAK)
SENS = {
    "kokuL": sel(a.cell_type.isin(FRUIT) & (a.side == "left")),
    "kokuR": sel(a.cell_type.isin(FRUIT) & (a.side == "right")),
    "ruzgarL": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "wind_gravity") & (a.side == "left")),
    "ruzgarR": sel((a.cell_class == "mechanosensory") & (a.cell_sub_class == "wind_gravity") & (a.side == "right")),
    "seker": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "sugar")),
    "aci": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "bitter")),
    "su": sel((a.cell_class == "gustatory") & (a.cell_sub_class == "water")),
}
# dokunma köprüsü: karın kıllarına dokunulunca sinir kordonundan beyne çıkan nöronlar (BANC ölçümü)
kop = json.load(open(os.path.join(BASE, "sonuc", "dokunma_kopru.json"), encoding="utf-8"))["karin"]["hiz"]
# karın kılları iki yanda eşit (BANC: sol 353, sağ 339) ama tek koşuda tür başına sağ/sol hızı dengesiz çıktı
# (FlyWire'a sağ 8604 Hz, sol 3994 Hz). Orta hat uyaranı -> her tür için sol/sağ ortalaması iki tarafa (kod/dokunma_simetri_test.py)
_ty = sorted(set(k.split("|")[0] for k in kop))
kop = {f"{t}|{sd}": (kop.get(t + "|left", 0.0) + kop.get(t + "|right", 0.0)) / 2 for t in _ty for sd in ("left", "right")}
# sadece kordondan beyne çıkan nöronlar: "sensory" eklenince BANC'taki tek bir nöron FlyWire'da hortum
# tat kıllarının dokunma nöronlarıyla (BM_Taste, 72 nöron) eşleşiyor ve karna dokunmak yeme kaslarını çalıştırıyordu
asc = a[a.super_class == "ascending"]
_tb = {}
for ts, hz in kop.items():
    t_, sd_ = ts.split("|")
    b_ = asc[(asc.cell_type == t_) & (asc.side == sd_)].bi.astype(int).tolist() or asc[asc.cell_type == t_].bi.astype(int).tolist()
    for x_ in b_: _tb[x_] = max(_tb.get(x_, 0.0), float(hz))
SENS["dokun"] = sorted(_tb)
DOKUN_HZ = np.array([_tb[b] for b in SENS["dokun"]])
DOKUN_CHUNK = 25                                   # bir dokunuş = 0,5 sn sinek zamanı
FEED = ["ingestion_motor_neuron", "proboscis_motor_neuron", "haustellum_motor_neuron", "salivary_motor_neuron"]
OUTS = {
    "ileri": sel(a.cell_type.isin(["DNp09", "DNg100", "DNg97"])),
    "donL": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "left")),
    "donR": sel(a.cell_type.isin(["DNa01", "DNa02"]) & (a.side == "right")),
    "geri": sel(a.cell_type == "MDN"),
    "kacis": sel(a.cell_type == "DNp01"),
    "yeme": sel((a.super_class == "motor") & a.cell_sub_class.isin(FEED)),
    "anten": sel((a.super_class == "motor") & (a.cell_sub_class == "antennal_motor_neuron")),
}
motor_all = np.array(sel(a.super_class == "motor"))
FWD_T = {t: sel(a.cell_type == t) for t in ["DNp09", "DNg100", "DNg97"]}
TYPE_OF = dict(zip(a.bi.astype(int), a.cell_type.astype(str)))

# görme: R1-6 ışık nöronlarını göz birimlerine geometriyle eşle (yön testiyle doğrulandı)
idmap = np.load(os.path.join(BASE, "venv3d", "Lib", "site-packages", "flygym_gymnasium", "data", "vision", "ommatidia_id_map.npy"))
rr, cc = np.indices(idmap.shape); nO = idmap.max()
rc = np.array([[rr[idmap == k].mean(), cc[idmap == k].mean()] for k in range(1, nO + 1)])
rank = lambda v: (np.argsort(np.argsort(v)) + 0.5) / len(v)
bl, el, ol = [], [], []
for e, sd in enumerate(["left", "right"]):
    ph = a[(a.cell_type == "R1-6") & (a.side == sd)]
    o_ant = rank(rc[:, 1] if e == 0 else -rc[:, 1]); o_dor = rank(-rc[:, 0])
    n_ant = rank(-ph.pos_z.values); n_dor = rank(-ph.pos_y.values)
    d2 = (n_ant[:, None] - o_ant[None, :]) ** 2 + (n_dor[:, None] - o_dor[None, :]) ** 2
    bl += ph.bi.tolist(); el += [e] * len(ph); ol += d2.argmin(1).tolist()
VIS_B, VIS_EYE, VIS_OMM = np.array(bl), np.array(el), np.array(ol)
SENS["goz"] = VIS_B.tolist()

P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
neu = NeuronGroup(len(comp), model="""dv/dt = (v_0 - v + g) / t_mbr + sigma*sqrt(2/t_mbr)*xi : volt (unless refractory)
dg/dt = -g / tau : volt (unless refractory)
rfc : second
sigma : volt (shared)""", method="euler", threshold="v > v_th", reset="v = v_rst; g = 0 * mV",
                  refractory="rfc", namespace=P)
neu.v = P["v_0"]; neu.g = 0 * mV; neu.rfc = 2.2 * ms; neu.sigma = GURULTU_MV * mV
neu.run_regularly("v = clip(v, -70*mV, 1*volt)", when="after_groups")   # fizyolojik taban
syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
_w = con["Excitatory x Connectivity"].values.astype(float)
_alln = np.zeros(len(comp), bool); _alln[sel(a.cell_class == "ALLN")] = True
_w[_alln[con["Presynaptic_Index"].values] & (_w > 0)] *= LN_OLCEK
_w[np.isin(con["Postsynaptic_Index"].values, sel(a.cell_type == "DNp01"))] *= DEVLIF_OLCEK
syn.w = _w * 0.275 * mV
del con
allt = sorted(set(sum(SENS.values(), [])))
slot = {b: k for k, b in enumerate(allt)}
SLOTS = {k: np.array([slot[b] for b in v], dtype=int) for k, v in SENS.items()}
_tip = dict(zip(a.bi.astype(int), a.cell_type.astype(str)))
KOKU_W = {k: np.array([KOKU_YUMAK[_tip[b]] for b in SENS[k]], dtype=np.float32) for k in ("kokuL", "kokuR")}
pg = PoissonGroup(len(allt), rates=0 * Hz)
ps = Synapses(pg, neu, on_pre="v += 68.75*mV"); ps.connect(i=np.arange(len(allt)), j=np.array(allt))
mon = SpikeMonitor(neu)
net = Network(neu, syn, mon, pg, ps)
print("beyin hazır", flush=True)

# ================================================================ dünya
NSLOT = 6
TYPES = {"seker": ("Şeker (meyve kokulu)", (0.75, 0.3, 0.0, 1)), "aci": ("Acı", (0.35, 0.05, 0.5, 1)),
         "su": ("Su", (0.0, 0.18, 0.65, 1))}
R_ITEM = 1.2
HOUSE = dict(x=-7.0, y=3.0, w=6.0, h=6.0, wall=0.3, H=2.0, door=2.6)   # kapı +x tarafında
DEFAULT_ENV = {"items": [{"t": "seker", "x": 5.0, "y": 0.0}], "ruzgar": {"acik": False, "yon": 180, "guc": 0.6}, "ev": True}

arena = FlatTerrain()
wb = arena.root_element.worldbody
for t, (_, rgba) in TYPES.items():
    for k in range(NSLOT):
        wb.add("geom", name=f"{t}_{k}", type="cylinder", size=(R_ITEM, 0.01), pos=(0, 0, -5), rgba=rgba,
               contype=0, conaffinity=0)
hx, hy, hw, hh, th, H, door = (HOUSE[k] for k in ["x", "y", "w", "h", "wall", "H", "door"])
seg = (hh - door) / 2
HOUSE_GEOMS = {
    "ev_arka": ((hx - hw / 2, hy, H / 2), (th / 2, hh / 2, H / 2)),
    "ev_sol": ((hx, hy + hh / 2, H / 2), (hw / 2, th / 2, H / 2)),
    "ev_sag": ((hx, hy - hh / 2, H / 2), (hw / 2, th / 2, H / 2)),
    "ev_on1": ((hx + hw / 2, hy + door / 2 + seg / 2, H / 2), (th / 2, seg / 2, H / 2)),
    "ev_on2": ((hx + hw / 2, hy - door / 2 - seg / 2, H / 2), (th / 2, seg / 2, H / 2)),
}
for nm, (p, s) in HOUSE_GEOMS.items():
    wb.add("geom", name=nm, type="box", pos=p, size=s, rgba=(0.85, 0.78, 0.65, 1))
wb.add("geom", name="ev_cati", type="box", pos=(hx, hy, H + 0.05), size=(hw / 2, hh / 2, 0.05),
       rgba=(0.7, 0.35, 0.25, 0.35), contype=0, conaffinity=0)
HOUSE_ALL = list(HOUSE_GEOMS) + ["ev_cati"]

legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
csp = [f"{l}{s}" for l in legs for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
fly = Fly(spawn_pos=(0, 0, 0.2), contact_sensor_placements=csp, enable_adhesion=True, draw_adhesion=False,
          enable_vision=True, vision_refresh_rate=50)
CAM = dict(x=-1.0, y=0.0, z=26.0, fovy=45.0, W=720, H=560)
cam = Camera(attachment_point=arena.root_element.worldbody, camera_name="ust", timestamp_text=False, play_speed_text=False,
             camera_parameters={"mode": "fixed", "pos": (CAM["x"], CAM["y"], CAM["z"]), "euler": (0, 0, 0), "fovy": CAM["fovy"]},
             window_size=(CAM["W"], CAM["H"]), play_speed=0.5, fps=30)
sim = HybridTurningController(fly=fly, cameras=[cam], arena=arena, timestep=1e-4)
obs, _ = sim.reset(seed=0)
phys = sim.physics
gid = {nm: phys.model.name2id(nm, "geom") for nm in [f"{t}_{k}" for t in TYPES for k in range(NSLOT)] + HOUSE_ALL}
house_pos0 = {nm: phys.model.geom_pos[gid[nm]].copy() for nm in HOUSE_ALL}
cam_b = phys.bind(cam._cam)
CAMC = np.array([CAM["x"], CAM["y"]])        # kamera merkezi: sinek kenara yaklaşınca onu takip eder
PX_PER_MM = (CAM["H"] / 2) / (CAM["z"] * math.tan(math.radians(CAM["fovy"] / 2)))

def in_house(x, y, env):
    return env.get("ev") and abs(x - hx) < hw / 2 and abs(y - hy) < hh / 2

def clean_env(raw):
    env = json.loads(json.dumps(DEFAULT_ENV))
    if not isinstance(raw, dict): return env
    items = []
    for it in (raw.get("items") or [])[: NSLOT * len(TYPES)]:
        try:
            t = str(it["t"]); x = float(it["x"]); y = float(it["y"])
        except Exception:
            continue
        if t in TYPES and sum(1 for j in items if j["t"] == t) < NSLOT:
            items.append({"t": t, "x": max(-200, min(200, x)), "y": max(-200, min(200, y))})
    env["items"] = items if "items" in raw else env["items"]
    rz = raw.get("ruzgar") or {}
    env["ruzgar"] = {"acik": bool(rz.get("acik", False)), "yon": float(rz.get("yon", 180)) % 360,
                     "guc": max(0.0, min(1.0, float(rz.get("guc", 0.6))))}
    env["ev"] = bool(raw.get("ev", True))
    return env

def apply_env(env):
    used = {t: 0 for t in TYPES}
    for it in env["items"]:
        k = used[it["t"]]; used[it["t"]] += 1
        phys.model.geom_pos[gid[f"{it['t']}_{k}"]] = [it["x"], it["y"], 0.01]
    for t in TYPES:
        for k in range(used[t], NSLOT):
            phys.model.geom_pos[gid[f"{t}_{k}"]] = [0, 0, -5]
    for nm in HOUSE_ALL:
        p = house_pos0[nm].copy()
        if not env["ev"]: p[2] -= 30
        phys.model.geom_pos[gid[nm]] = p

def odor_at(p, env, wvec, fly_inside):
    """Meyve kokusu yoğunluğu (birimsiz). Rüzgârsız: yayılma ~ 1/(d²+1). Rüzgârlı: rüzgâr yönünde koku izi."""
    total = 0.0
    for it in env["items"]:
        if it["t"] != "seker": continue
        d = np.array([p[0] - it["x"], p[1] - it["y"]])
        r2 = float(d @ d)
        I = 1.0 / (r2 + 1.0)
        sp = float(np.hypot(*wvec))
        if sp > 1e-6:
            u = wvec / sp
            along = float(d @ u); cross = float(np.linalg.norm(d - along * u))
            I *= (1 - 0.7 * sp)                                   # rüzgâr durgun bulutu dağıtır
            if along > 0:
                sig = 0.4 + 0.3 * along
                I += 2.0 * sp * math.exp(-cross ** 2 / (2 * sig ** 2)) / (1 + 0.15 * along)
        src_inside = in_house(it["x"], it["y"], env)
        if fly_inside != src_inside: I *= 0.25                    # duvarlar kokuyu azaltır
        total += I
    return total

# ================================================================ video (sadece kayıt açıkken)
BW, BH = 720, 560
posb = a.set_index("bi")[["pos_x", "pos_y"]].reindex(range(len(comp)))
px_ = posb.pos_x.fillna(posb.pos_x.median()).values; py_ = posb.pos_y.fillna(posb.pos_y.median()).values
sx = ((px_ - px_.min()) / (px_.max() - px_.min()) * (BW - 60) + 30).astype(int)
sy = ((py_ - py_.min()) / (py_.max() - py_.min()) * 330 + 95).astype(int)
base = np.zeros((BH, BW), np.float32); np.add.at(base, (sy, sx), 1.0)
base = np.clip(base * 18, 0, 70)
base_rgb = np.stack([base * 0.55, base * 0.7, base], -1) + np.array([8, 11, 18])
f_reg, f_b, f_s = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONTB, 19), ImageFont.truetype(FONT, 14)
motor_set = set(motor_all.tolist()); vis_set = set(VIS_B.tolist())

def dot(img, i, col, s):
    x, y = sx[i], sy[i]; img[max(0, y - s):y + s + 1, max(0, x - s):x + s + 1] = col

def atomic_write(path, data_bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f: f.write(data_bytes)
    for _ in range(20):
        try: os.replace(tmp, path); return
        except PermissionError: time.sleep(0.02)

def kontrol_oku():
    try: return json.load(open(KONTROL, encoding="utf-8"))
    except Exception: return {}

# ================================================================ döngü (sürekli)
LAB = {"dur": "Duruyor (hiçbir hareket nöronu ateşlemiyor)", "yuru": "Yürüyor (ileri nöronları DNp09/DNg100/DNg97)",
       "don": "Dönüyor (dönme nöronları DNa01/DNa02)", "ye": "Durdu · yiyor/içiyor (yeme kas nöronları)",
       "kacis": "KAÇIYOR (dev lif DNp01)", "geri": "Geri yürüyor (MDN)"}
adapt = {}                                   # tat alışması (öğe başına)
spk_i = np.zeros(0, np.int64); spk_t = np.zeros(0); n_seen = 0
writer, rec_path = None, None
env_raw_last, env = None, clean_env(None); apply_env(env)
steps = int(CHUNK / 1000 / sim.timestep)
t0 = time.time(); last_mode = None; Lbase = None; c = 0; fizik_hata = 0
dokun_son = kontrol_oku().get("dokun", 0); dokun_kalan = 0
_ac0 = kontrol_oku().get("aclik") or {}
aclik = float(_ac0.get("v", ACLIK_BASLANGIC)); aclik_son = _ac0.get("n", 0)
fname = fly.name
while True:
    T = c * CHUNK / 1000
    fx, fy = obs["fly"][0][:2]
    kont = kontrol_oku()
    if kont.get("dur"):
        print("durdurma isteği", flush=True); break
    raw = kont.get("ortam")
    if json.dumps(raw, sort_keys=True) != env_raw_last:
        env_raw_last = json.dumps(raw, sort_keys=True); env = clean_env(raw); apply_env(env)
        print(f"{T:6.2f}s ortam: {json.dumps(env, ensure_ascii=False)}", flush=True)
    if kont.get("kayit") and writer is None:
        rec_path = os.path.join(BASE, time.strftime("kayit_%Y%m%d_%H%M%S.mp4"))
        writer = imageio_ffmpeg.write_frames(rec_path, (BW * 2, BH + 70), fps=30, quality=8, macro_block_size=8); writer.send(None)
        print("kayıt başladı:", rec_path, flush=True)
    elif not kont.get("kayit") and writer is not None:
        writer.close(); writer = None; print("kayıt bitti:", rec_path, flush=True)
    if kont.get("dokun", 0) != dokun_son:
        dokun_son = kont.get("dokun", 0); dokun_kalan = DOKUN_CHUNK
        print(f"{T:6.2f}s karnına dokunuldu", flush=True)
    _ac = kont.get("aclik") or {}
    if _ac.get("n", 0) != aclik_son:
        aclik_son = _ac.get("n", 0); aclik = max(0.0, min(1.0, float(_ac.get("v", aclik))))
        print(f"{T:6.2f}s açlık ayarlandı: %{aclik*100:.0f}", flush=True)
    g_seker, g_aci, g_koku = 0.1 + 0.9 * aclik, 1.0 - 0.6 * aclik, 0.6 + 0.6 * aclik

    # ---- 1) duyular
    inr = np.zeros(len(allt))
    inside = bool(in_house(fx, fy, env))
    rz = env["ruzgar"]
    wvec = np.zeros(2)
    if rz["acik"]:
        ang = math.radians(rz["yon"]); wvec = rz["guc"] * np.array([math.cos(ang), math.sin(ang)])  # rüzgârın estiği yön
    wfelt = np.zeros(2) if inside else wvec
    o = obs["fly_orientation"]; head = math.atan2(o[1], o[0])
    leftdir = np.array([math.cos(head + math.pi / 2), math.sin(head + math.pi / 2)])
    sp = float(np.hypot(*wfelt))
    wind_rates = [0.0, 0.0]
    if sp > 1e-6:
        frm = -wfelt / sp                                   # rüzgârın geldiği yön
        for k_, side in enumerate([leftdir, -leftdir]):
            wind_rates[k_] = 120.0 * sp * (0.4 + 0.6 * max(0.0, float(frm @ side)))
        inr[SLOTS["ruzgarL"]] = wind_rates[0]; inr[SLOTS["ruzgarR"]] = wind_rates[1]
    antL = phys.named.data.xpos[f"{fname}/LFuniculus"][:2]; antR = phys.named.data.xpos[f"{fname}/RFuniculus"][:2]
    smell = [odor_at(antL, env, wvec, inside), odor_at(antR, env, wvec, inside)]
    sat = lambda I: 150.0 * I / (I + 0.08) if I > 0.005 else 0.0
    inr[SLOTS["kokuL"]] = sat(smell[0]) * g_koku * KOKU_W["kokuL"]; inr[SLOTS["kokuR"]] = sat(smell[1]) * g_koku * KOKU_W["kokuR"]
    touching = []
    for k_, it in enumerate(env["items"]):
        key = (it["t"], round(it["x"], 2), round(it["y"], 2))
        on = (fx - it["x"]) ** 2 + (fy - it["y"]) ** 2 < R_ITEM ** 2
        ad = adapt.get(key, 1.0)
        ad = max(0.0, ad - 0.02 / 2.5) if on else min(1.0, ad + 0.02 / 6)
        adapt[key] = ad
        if on:
            touching.append(TYPES[it["t"]][0].split(" ")[0])
            gk = {"seker": g_seker, "aci": g_aci}.get(it["t"], 1.0)
            inr[SLOTS[it["t"]]] = np.maximum(inr[SLOTS[it["t"]]], 150.0 * ad * gk)
    lum = obs["vision"].mean(-1)
    if Lbase is None: Lbase = lum.copy()
    Lbase += (lum - Lbase) * (CHUNK / 100.0)
    inr[SLOTS["goz"]] = np.clip(10.0 + 400.0 * (lum - Lbase), 0, 200)[VIS_EYE, VIS_OMM]
    if dokun_kalan > 0:
        inr[SLOTS["dokun"]] = np.maximum(inr[SLOTS["dokun"]], DOKUN_HZ); dokun_kalan -= 1
    pg.rates = inr * Hz

    # ---- 2) beyin
    net.run(CHUNK * ms)
    n_now = mon.num_spikes
    if n_now > n_seen:
        spk_i = np.concatenate([spk_i, np.asarray(mon.i[n_seen:n_now])])
        spk_t = np.concatenate([spk_t, np.asarray(mon.t[n_seen:n_now] / ms)]); n_seen = n_now
    tnow = float(net.t / ms)
    keep = spk_t > tnow - 200; spk_i, spk_t = spk_i[keep], spk_t[keep]
    rec = spk_i[spk_t > tnow - 100]
    R = {k: float(np.isin(rec, v).sum() / max(1, len(v)) / 0.1) for k, v in OUTS.items()}
    R_fwd = {t: float(np.isin(rec, v).sum() / max(1, len(v)) / 0.1) for t, v in FWD_T.items()}
    R["ileri"] = max(R_fwd.values())                 # en güçlü ileri komutu (tür ortalaması)

    # ---- 3) nöronların dediği hareket
    fwd = min(1.3, R["ileri"] / 15.0)
    turn = (R["donL"] - R["donR"]) / 40.0
    if R["kacis"] > 10: mode, act = "kacis", np.array([1.5, 1.5])
    elif R["geri"] > 10: mode, act = "geri", -np.ones(2) * min(1.2, R["geri"] / 15)
    elif R["yeme"] > 3: mode, act = "ye", np.zeros(2)   # eşik: yemeksiz en yüksek 2,6 Hz (canlı), şekerde 10-22 Hz (kod/yeme_esik_test.py)
    elif fwd > 0.05:
        m = min(0.8, abs(turn)); mode = "yuru"
        act = fwd * (np.array([1 - m, 1.0]) if turn > 0 else np.array([1.0, 1 - m]))
    elif abs(turn) > 0.05:
        k = min(0.8, abs(turn)); mode = "don"
        act = np.array([-k, k]) if turn > 0 else np.array([k, -k])
    else:
        mode, act = "dur", np.zeros(2)
    if mode == "ye" and not any(t.startswith("Şeker") for t in touching):   # kayıt: yemeksiz yeme (teşhis için)
        _fi = rec[np.isin(rec, OUTS["yeme"])]
        _ty = pd.Series([TYPE_OF.get(int(x), "?") for x in _fi]).value_counts().head(5).to_dict()
        _ins = {k: round(float(inr[v].mean()), 1) for k, v in SLOTS.items() if inr[v].max() > 0}
        print(f"{T:6.2f}s yeme_teshis {R['yeme']:.1f} Hz yemeksiz | kaslar {_ty} | girdi ort {_ins} | göz max {inr[SLOTS['goz']].max():.0f} | R {json.dumps({k: round(v, 1) for k, v in R.items()})}", flush=True)
    if mode == "ye" and any(t.startswith("Şeker") for t in touching):
        aclik = max(0.0, aclik - TOKLASMA_HIZI * CHUNK / 1000)
    senses = []
    if dokun_kalan > 0: senses.append("karnına dokunuluyor")
    if touching: senses.append("bastığı: " + ", ".join(touching))
    if max(smell) > 0.02: senses.append("meyve kokusu")
    if sp > 1e-6: senses.append("rüzgâr")
    if inside: senses.append("evin içinde")
    status = ("Hissettiği: " + ", ".join(senses) if senses else "Hissettiği: sadece görüntü") + f" (açlık %{aclik*100:.0f})  →  {LAB[mode]}"
    if mode != last_mode:
        last_mode = mode
        print(f"{T:6.2f}s {status}  {json.dumps({k: round(v, 1) for k, v in R.items()})}", flush=True)

    # ---- 4) fizik (+ kayıt açıksa video)
    dfc = np.array([fx, fy]) - CAMC
    if np.hypot(*dfc) > 3.0:                      # sinek merkezden 3 mm uzaklaşınca kamera yavaşça peşinden gider
        CAMC = CAMC + dfc * 0.15
        cam_b.pos = [CAMC[0], CAMC[1], CAM["z"]]
    world_last = None
    saglam = (phys.data.qpos.copy(), phys.data.qvel.copy(), phys.data.act.copy())   # fizik çökerse dönülecek an
    try:
        for j in range(steps):
            obs, *_ = sim.step(act)
            frame = sim.render()[0]
            if frame is None: continue
            world_last = Image.fromarray(frame)
            if writer is None: continue
            tf = T * 1000 + (j + 1) * 0.1
            img = base_rgb.copy()
            for i in np.unique(spk_i[(spk_t > tf - 40) & (spk_t <= tf)]):
                dot(img, i, (255, 120, 255) if i in motor_set else (255, 215, 80), 2 if i in motor_set else 1)
            brain = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(brain)
            d.text((16, 10), "Canlı beyin", font=f_b, fill=(230, 235, 245))
            d.text((16, 36), "sarı = ateşleyen nöron · pembe = kas komutu", font=f_s, fill=(160, 170, 190))
            for n_, (k, lab) in enumerate([("ileri", "İleri (DNg100/97, b08, p09)"), ("donL", "Sola dön"), ("donR", "Sağa dön"),
                                            ("geri", "Geri (MDN)"), ("kacis", "Kaçış (DNp01)"), ("yeme", "Yeme kasları")]):
                yy = 428 + n_ * 21
                d.text((16, yy), lab, font=f_s, fill=(200, 205, 220))
                bl_ = int(min(1.0, R[k] / 60.0) * 420)
                d.rectangle((170, yy + 4, 590, yy + 15), fill=(30, 38, 56))
                if bl_ > 0: d.rectangle((170, yy + 4, 170 + bl_, yy + 15), fill=(90, 200, 250) if k in ("ileri", "donL", "donR") else (255, 93, 115))
                d.text((600, yy), f"{R[k]:5.1f} Hz", font=f_s, fill=(160, 170, 190))
            canvas = Image.new("RGB", (BW * 2, BH + 70), (11, 15, 23)); canvas.paste(world_last.resize((BW, BH)), (0, 0)); canvas.paste(brain, (BW, 0))
            dc = ImageDraw.Draw(canvas)
            dc.text((16, BH + 10), f"t = {tf/1000:6.2f} sn", font=f_reg, fill=(160, 170, 190))
            dc.text((16, BH + 36), status, font=f_b, fill=(230, 235, 245) if mode == "dur" else (255, 225, 120))
            writer.send(np.asarray(canvas).tobytes())
        fizik_hata = 0
    except PhysicsError:
        # fizik motoru bir an kararsız oldu (beyinle ilgisi yok): son sağlam ana dön, devam et
        fizik_hata += 1
        print(f"{T:6.2f}s fizik kararsızlığı -> son sağlam ana dönüldü ({fizik_hata})", flush=True)
        phys.data.qpos[:], phys.data.qvel[:], phys.data.act[:] = saglam
        phys.data.qacc_warmstart[:] = 0
        phys.forward()
        if fizik_hata >= 5:
            print("fizik hatası (5 kez üst üste)", flush=True); break

    # ---- 5) canlı izleme
    fired = np.unique(spk_i[spk_t > tnow - 40]); fr = b2row[fired]; fr = fr[fr >= 0]
    stim_b = [b for b in allt if inr[slot[b]] > (40 if b in vis_set else 1)]
    state = {"t": round(T + CHUNK / 1000, 3), "run_s": 0, "mode": mode, "status": status,
             "R": {k: round(v, 1) for k, v in R.items()}, "fired": fr.tolist(),
             "motor": [int(r) for r in b2row[np.intersect1d(fired, motor_all)] if r >= 0],
             "stim": [int(r) for r in b2row[stim_b] if r >= 0] if stim_b else [],
             "fly": [round(float(fx), 2), round(float(fy), 2)], "nfired": int(len(fired)), "done": False,
             "kayit": writer is not None, "kayit_dosya": os.path.basename(rec_path) if rec_path else None,
             "elapsed": round(time.time() - t0), "ortam": env, "evde": inside,
             "koku": [round(smell[0], 3), round(smell[1], 3)], "ruzgar_his": [round(wind_rates[0]), round(wind_rates[1])],
             "cam": {"x": round(float(CAMC[0]), 3), "y": round(float(CAMC[1]), 3), "pxmm": PX_PER_MM, "W": CAM["W"], "H": CAM["H"]},
             "ev_kutu": {"x": hx, "y": hy, "w": hw, "h": hh}, "surum": 3,
             "dokunma": dokun_kalan > 0, "aclik": round(aclik, 3), "ileri_turler": {k: round(v, 1) for k, v in R_fwd.items()}}
    if world_last is not None:
        b = io.BytesIO(); world_last.save(b, "JPEG", quality=80); atomic_write(os.path.join(LIVE, "dunya.jpg"), b.getvalue())
    atomic_write(os.path.join(LIVE, "durum.json"), json.dumps(state, ensure_ascii=False).encode("utf-8"))
    if c % 50 == 0:
        print(f"... {T:.1f}s ({time.time()-t0:.0f} sn)", flush=True)
    c += 1

if writer is not None:
    writer.close(); print("kayıt bitti:", rec_path, flush=True)
state["done"] = True; state["kayit"] = False
atomic_write(os.path.join(LIVE, "durum.json"), json.dumps(state, ensure_ascii=False).encode("utf-8"))
print("bitti", round(time.time() - t0), "sn", flush=True)
