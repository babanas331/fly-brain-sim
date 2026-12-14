import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Sinek mahallesi: birden çok sinek, her biri KENDİ beyniyle (139 bin nöron), aynı dünyada.
Her sinek SADECE kendi nöronlarının dediğini yapar; tek sinekli dünyadaki (kod/dunya3.py) kuralların aynısı:
  - Beyin: ekran kartında (kod/gpu_beyin.py), Brian2 modeliyle birebir aynı (kod/esitlik_*.py). Bütün sinekler aynı
    bağlantı haritası, ama her birinin kendi zar gürültüsü -> her biri kendi kararını verir.
  - Duyular (sinek başına): gözler, meyve kokusu, tat, rüzgâr, açlık (hassasiyet), kullanıcı dokunuşu.
  - Birbirini görme: her sineğin gözü dünyayı (öteki sinek dahil) kendi konumundan görür.
  - Birbirine çarpma: gövdeler çarpışır (kod/mahalle_fizik.py). Bir sineğin karnına öteki sinek değerse,
    karın dokunuşu köprüsü (BANC ölçümü, kod/dokunma_kopru.py) temas sürerken o sineğin beynine verilir.
  - Feromon (kod/feromon_test.py): her dişi (Z)-4-undecenal yayar -> öteki sineğin ORN_D (Or69a) nöronları
    (Lebreton ve ark. 2017). "Çiftleşmiş" işaretli sinek cVA da taşır -> ORN_DA1 (Or67d) + ORN_DL3 (Or65a)
    (Kurtovic ve ark. 2007). Koku sol/sağ antende ayrı, rüzgârla taşınır, ev duvarı azaltır (meyve kokusuyla aynı model).
    Kaynak gücü ölçümlerden: bir dişi 2,4 ng/saat Z4-11Al yayar; rüzgâr tünelinde 10 ng/dk Z4-11Al sirke kokusu kadar
    çeker (Lebreton ve ark. 2017) -> tek sinek, şeker yemi (=1, sirke benzeri) yanında ~1/250 = 0.004.
    cVA: sineklerden ~8 pg/dk salınır (çiftleşirken ~43) -> Z4-11Al'in ~1/5'i; etkinliği Z4-11Al ile aynı varsayıldı (ölçüm yok).
    Koku nöronu tepkisi meyve kokusuyla aynı eğri (tavan 150 Hz). Sineğin kendi feromonu sayılmaz (alışma varsayımı).
Hareket: ileri = DNp09 / DNg100 / DNg97 (DNb08 ileri yürüme değil ritmik bacak hareketi yaptırıyor: Pugliese ve ark. 2025),
  DNa01/DNa02 aynı yana dönüş (Rayshubskiy ve ark.), MDN geri, DNp01 kaçış, yeme kasları -> dur.
Vücut fiziği: flygym, aynı yürüme kontrolcüsü (sineğe gömülü hali), sinekler aynı fizik dünyasında.
Ortamı kullanıcı yönetir: canli/mahalle_kontrol.json (sayfa: mahalle.html)."""
import sys, os, time, json, math, io
from collections import deque
sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from flygym_gymnasium import Simulation, Camera
from flygym_gymnasium.arena import FlatTerrain
from dm_control.rl.control import PhysicsError
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mahalle_fizik import sinekler_kur, CARPISAN
from uzak_beyin import UzakBeyin

BASE = _KOK
CHUNK = 20
LIVE = os.path.join(BASE, "canli"); os.makedirs(LIVE, exist_ok=True)
KONTROL = os.path.join(LIVE, "mahalle_kontrol.json")
DURUM = os.path.join(LIVE, "mahalle_durum.json")
RESIM = os.path.join(LIVE, "mahalle_dunya.jpg")
GURULTU_MV = 1.75
ACLIK_BASLANGIC = 0.7
TOKLASMA_HIZI = 0.15
YEME_ESIK = 3.0          # kod/yeme_esik_test.py
DOKUN_CHUNK = 25
FONT, FONTB = r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"
BASLANGIC = [((-1.5, -2.0), 30.0), ((1.5, 2.5), 210.0), ((2.5, -5.5), 120.0)]   # (x, y) mm, yön derece
NS = len(BASLANGIC)
KAYIT_EK = -(-(40 + 26 * NS) // 8) * 8          # kayıtta alt yazı alanı (her sinek bir satır)
TOHUM = int(time.time()) % 100000      # her başlatışta farklı gürültü -> sinekler her seferinde başka kararlar verir
RENK = [(90, 200, 250), (255, 150, 60), (120, 220, 120)]  # sayfada ve kayıtta sinek renkleri

# ================================================================ nöron grupları (dunya3.py ile aynı)
print("nöron grupları...", flush=True)
comp = pd.read_csv(os.path.join(BASE, "model", "Completeness_783.csv"), index_col=0)
afull = pd.read_csv(os.path.join(BASE, "veri", "neuron_annotations.tsv"), sep="\t", low_memory=False)
id2i = {int(r): i for i, r in enumerate(comp.index.values)}
row_of = {int(r): k for k, r in enumerate(afull.root_id.values)}
b2row = np.array([row_of.get(int(r), -1) for r in comp.index.values])
a = afull[afull.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i)
N = len(comp)
sel = lambda m: sorted(int(x) for x in a.loc[m, "bi"])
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
kop = json.load(open(os.path.join(BASE, "sonuc", "dokunma_kopru.json"), encoding="utf-8"))["karin"]["hiz"]
_ty = sorted(set(k.split("|")[0] for k in kop))
kop = {f"{t}|{sd}": (kop.get(t + "|left", 0.0) + kop.get(t + "|right", 0.0)) / 2 for t in _ty for sd in ("left", "right")}
asc = a[a.super_class == "ascending"]
_tb = {}
for ts, hz in kop.items():
    t_, sd_ = ts.split("|")
    b_ = asc[(asc.cell_type == t_) & (asc.side == sd_)].bi.astype(int).tolist() or asc[asc.cell_type == t_].bi.astype(int).tolist()
    for x_ in b_: _tb[x_] = max(_tb.get(x_, 0.0), float(hz))
SENS["dokun"] = sorted(_tb)
DOKUN_HZ = np.array([_tb[b] for b in SENS["dokun"]])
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
OUTS = {k: np.array(v) for k, v in OUTS.items()}
FWD_T = {t: np.array(sel(a.cell_type == t)) for t in ["DNp09", "DNg100", "DNg97"]}
motor_all = np.array(sel(a.super_class == "motor"))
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
SENS["feromonL"] = sel((a.cell_type == "ORN_D") & (a.side == "left")); SENS["feromonR"] = sel((a.cell_type == "ORN_D") & (a.side == "right"))
SENS["cvaL"] = sel(a.cell_type.isin(["ORN_DA1", "ORN_DL3"]) & (a.side == "left")); SENS["cvaR"] = sel(a.cell_type.isin(["ORN_DA1", "ORN_DL3"]) & (a.side == "right"))
FEROMON_GUC = 0.004    # tek dişinin Z4-11Al kaynağı (şeker yemi = 1): 2,4 ng/saat vs 10 ng/dk ≈ sirke (Lebreton 2017)
CVA_GUC = 0.0008       # ~8 pg/dk cVA, Z4-11Al ile aynı etkinlik varsayımı
FEROMON_TAVAN = 150.0  # Hz, meyve kokusuyla aynı eğri
allt = sorted(set(sum(SENS.values(), [])))
slot = {b: k for k, b in enumerate(allt)}
SLOTS = {k: np.array([slot[b] for b in v], dtype=int) for k, v in SENS.items()}
_tip = dict(zip(a.bi.astype(int), a.cell_type.astype(str)))
KOKU_W = {k: np.array([KOKU_YUMAK[_tip[b]] for b in SENS[k]], dtype=np.float32) for k in ("kokuL", "kokuR")}
vis_set = set(VIS_B.tolist())

# ================================================================ beyinler (ekran kartı)
print("beyin sunucusu başlatılıyor...", flush=True)
beyin_log = open(os.path.join(BASE, "sonuc", "beyin_sunucu_log.txt"), "w", encoding="utf-8")
beyin = UzakBeyin(NS, GURULTU_MV, log=beyin_log, tohum=TOHUM)
beyin.girdi_noronlari(allt)
print(f"beyinler hazır: {NS} sinek x {beyin.N} nöron (tohum {TOHUM})", flush=True)

# ================================================================ dünya (dunya3.py ile aynı; nesneler sadece görsel)
NSLOT = 6
TYPES = {"seker": ("Şeker (meyve kokulu)", (0.75, 0.3, 0.0, 1)), "aci": ("Acı", (0.35, 0.05, 0.5, 1)),
         "su": ("Su", (0.0, 0.18, 0.65, 1))}
R_ITEM = 1.2
HOUSE = dict(x=-7.0, y=3.0, w=6.0, h=6.0, wall=0.3, H=2.0, door=2.6)
DEFAULT_ENV = {"items": [{"t": "seker", "x": 5.0, "y": 0.0}], "ruzgar": {"acik": False, "yon": 180, "guc": 0.6}, "ev": True}
ARENA_R = 24.0          # mm (20 mm'den %20 büyütüldü, 2026-12-05): yuvarlak arena (laboratuvar sinek arenaları gibi); duvar sadece ortam, karar sineğin
FLY_BITS = sum(1 << (4 + i) for i in range(NS))       # kod/mahalle_fizik.py: sinek gövdelerinin çarpışma bitleri
arena = FlatTerrain()
wb = arena.root_element.worldbody
# görünüm (fizik yükü yok): toprak zemin, gökyüzü, güneş ışığı
_tex = arena.root_element.asset.find_all("texture")[0]
_tex.builtin = "flat"; _tex.rgb1 = (0.36, 0.27, 0.18); _tex.rgb2 = (0.36, 0.27, 0.18)
_tex.mark = "random"; _tex.random = 0.35; _tex.markrgb = (0.24, 0.17, 0.11); _tex.width = 512; _tex.height = 512
MAT = arena.root_element.asset.add("material", name="mat_doga", specular=0.0, shininess=0.0, reflectance=0.0)   # parlamayan doğal yüzey
arena.root_element.asset.add("texture", type="skybox", builtin="gradient", rgb1=(0.55, 0.72, 0.92), rgb2=(0.93, 0.96, 1.0), width=256, height=256)
wb.add("light", name="gunes", directional=True, pos=(0, 0, 80), dir=(0.25, 0.35, -1), diffuse=(0.35, 0.34, 0.31), specular=(0.05, 0.05, 0.05))
arena.root_element.visual.headlight.diffuse = (0.35, 0.35, 0.35); arena.root_element.visual.headlight.ambient = (0.25, 0.25, 0.25)
# arena duvarı: 36 parça; sinek gövdesi ve bacakların kalın kısımları geçemez ("sensor" adı: flygym bacak-zemin çiftleri kurmaz)
for k in range(36):
    a_ = 2 * math.pi * k / 36; rr_ = ARENA_R + 0.3
    wb.add("geom", name=f"sensor_duvar_{k}", type="box", pos=(rr_ * math.cos(a_), rr_ * math.sin(a_), 1.25),
           size=(0.3, math.pi * ARENA_R / 36 + 0.15, 1.25), euler=(0, 0, a_), rgba=(0.45, 0.36, 0.26, 1), material=MAT,
           contype=0, conaffinity=FLY_BITS)
# yere dağılmış yapraklar ve çakıllar (sadece görsel, her seferinde aynı yerde)
_rng = np.random.default_rng(42)
for k in range(16):
    r_, a_ = ARENA_R * 0.92 * math.sqrt(_rng.random()), 2 * math.pi * _rng.random()
    yesil = _rng.random() < 0.5
    wb.add("geom", name=f"sensor_yaprak_{k}", type="ellipsoid", size=(1.2 + 1.6 * _rng.random(), 0.5 + 0.5 * _rng.random(), 0.01),
           pos=(r_ * math.cos(a_), r_ * math.sin(a_), 0.004), euler=(0, 0, 2 * math.pi * _rng.random()),
           rgba=(0.22, 0.34, 0.12, 1) if yesil else (0.42, 0.27, 0.1, 1), material=MAT, contype=0, conaffinity=0)
for k in range(10):
    r_, a_ = ARENA_R * 0.95 * math.sqrt(_rng.random()), 2 * math.pi * _rng.random()
    g_ = 0.45 + 0.2 * _rng.random()
    wb.add("geom", name=f"sensor_cakil_{k}", type="ellipsoid", size=(0.25 + 0.3 * _rng.random(), 0.2 + 0.2 * _rng.random(), 0.01),
           pos=(r_ * math.cos(a_), r_ * math.sin(a_), 0.005), rgba=(g_ * 0.75, g_ * 0.72, g_ * 0.68, 1), material=MAT, contype=0, conaffinity=0)
# yiyecekler meyve dilimi gibi: kabuk + iç (sadece görsel; adında "sensor" geçen geometrileri flygym zemin saymaz)
GORUNUM = {"seker": ((0.7, 0.32, 0.06, 1), (0.9, 0.62, 0.18, 1)), "aci": ((0.25, 0.04, 0.32, 1), (0.48, 0.18, 0.56, 1)),
           "su": ((0.12, 0.32, 0.7, 0.9), (0.35, 0.6, 0.88, 0.8))}
for t in TYPES:
    for k in range(NSLOT):
        wb.add("geom", name=f"sensor_{t}_{k}_kabuk", type="cylinder", size=(R_ITEM, 0.01), pos=(0, 0, -5), rgba=GORUNUM[t][0], material=MAT, contype=0, conaffinity=0)
        wb.add("geom", name=f"sensor_{t}_{k}", type="cylinder", size=(R_ITEM * 0.84, 0.012), pos=(0, 0, -5), rgba=GORUNUM[t][1], material=MAT, contype=0, conaffinity=0)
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
    wb.add("geom", name=nm, type="box", pos=p, size=s, rgba=(0.6, 0.48, 0.34, 1), material=MAT, conaffinity=1 | FLY_BITS)   # gövdeler de geçemez
wb.add("geom", name="sensor_ev_cati", type="box", pos=(hx, hy, H + 0.05), size=(hw / 2, hh / 2, 0.05),
       rgba=(0.7, 0.35, 0.25, 0.35), contype=0, conaffinity=0)
HOUSE_ALL = list(HOUSE_GEOMS) + ["sensor_ev_cati"]
flies = sinekler_kur([p for p, _ in BASLANGIC], [y for _, y in BASLANGIC])
ADLAR = [f.name for f in flies]
CAM = dict(x=0.0, y=0.0, z=66.0, fovy=45.0, W=720, H=560)   # sabit: bütün arenayı görür
cam = Camera(attachment_point=arena.root_element.worldbody, camera_name="ust", timestamp_text=False, play_speed_text=False,
             camera_parameters={"mode": "fixed", "pos": (CAM["x"], CAM["y"], CAM["z"]), "euler": (0, 0, 0), "fovy": CAM["fovy"]},
             window_size=(CAM["W"], CAM["H"]), play_speed=0.5, fps=30)
sim = Simulation(flies=flies, cameras=[cam], arena=arena, timestep=1e-4)
obs, _ = sim.reset(seed=TOHUM)
phys = sim.physics
gid = {nm: phys.model.name2id(nm, "geom") for nm in [f"sensor_{t}_{k}{e}" for t in TYPES for k in range(NSLOT) for e in ("", "_kabuk")] + HOUSE_ALL}
house_pos0 = {nm: phys.model.geom_pos[gid[nm]].copy() for nm in HOUSE_ALL}
cam_b = phys.bind(cam._cam)
CAM_ID = phys.model.name2id(cam._cam.full_identifier, "camera")
CAMC = np.array([CAM["x"], CAM["y"]]); CAMZ = CAM["z"]
pxmm = lambda z: (CAM["H"] / 2) / (z * math.tan(math.radians(CAM["fovy"] / 2)))
# karın geometrileri (temas = dokunma) ve her sineğin çarpışan geometrileri
KARIN = ["A1A2", "A3", "A4", "A5", "A6"]
karin_id = [np.array([phys.model.name2id(f"{n}/{g}", "geom") for g in KARIN]) for n in ADLAR]
govde_id = [np.array([phys.model.name2id(f"{n}/{g}", "geom") for g in CARPISAN]) for n in ADLAR]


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
            rmax = ARENA_R - R_ITEM - 0.3; d_ = math.hypot(x, y)
            if d_ > rmax: x, y = x * rmax / d_, y * rmax / d_          # arenanın içinde kalsın
            items.append({"t": t, "x": round(x, 2), "y": round(y, 2)})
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
        phys.model.geom_pos[gid[f"sensor_{it['t']}_{k}"]] = [it["x"], it["y"], 0.012]
        phys.model.geom_pos[gid[f"sensor_{it['t']}_{k}_kabuk"]] = [it["x"], it["y"], 0.008]
    for t in TYPES:
        for k in range(used[t], NSLOT):
            phys.model.geom_pos[gid[f"sensor_{t}_{k}"]] = [0, 0, -5]; phys.model.geom_pos[gid[f"sensor_{t}_{k}_kabuk"]] = [0, 0, -5]
    for nm in HOUSE_ALL:
        p = house_pos0[nm].copy()
        if not env["ev"]: p[2] -= 30
        phys.model.geom_pos[gid[nm]] = p


def odor_at(p, env, wvec, fly_inside, kaynaklar=None):
    """Koku yoğunluğu. kaynaklar verilmezse şeker yemleri (güç 1), verilirse [(x, y, güç), ...]."""
    total = 0.0
    if kaynaklar is None:
        kaynaklar = [(it["x"], it["y"], 1.0) for it in env["items"] if it["t"] == "seker"]
    for kx, ky, guc in kaynaklar:
        it = {"x": kx, "y": ky}
        d = np.array([p[0] - it["x"], p[1] - it["y"]])
        I = guc / (float(d @ d) + 1.0)
        sp = float(np.hypot(*wvec))
        if sp > 1e-6:
            u = wvec / sp
            along = float(d @ u); cross = float(np.linalg.norm(d - along * u))
            I *= (1 - 0.7 * sp)
            if along > 0:
                sig = 0.4 + 0.3 * along
                I += guc * 2.0 * sp * math.exp(-cross ** 2 / (2 * sig ** 2)) / (1 + 0.15 * along)
        if fly_inside != in_house(it["x"], it["y"], env): I *= 0.25
        total += I
    return total


def atomic_write(path, data_bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f: f.write(data_bytes)
    for _ in range(20):
        try: os.replace(tmp, path); return
        except PermissionError: time.sleep(0.02)


def kontrol_oku():
    try: return json.load(open(KONTROL, encoding="utf-8"))
    except Exception: return {}


f_reg, f_b = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONTB, 18)
LAB = {"dur": "Duruyor", "yuru": "Yürüyor (ileri nöronları)", "don": "Dönüyor (DNa01/DNa02)", "ye": "Durdu · yiyor/içiyor",
       "kacis": "KAÇIYOR (dev lif DNp01)", "geri": "Geri yürüyor (MDN)"}


class Sinek:
    def __init__(self, i, kont):
        self.i, self.ad = i, ADLAR[i]
        ac = (kont.get("aclik") or {}).get(self.ad) or {}
        self.aclik = float(ac.get("v", ACLIK_BASLANGIC)); self.aclik_son = ac.get("n", 0)
        self.dokun_son = (kont.get("dokun") or {}).get(self.ad, 0); self.dokun_kalan = 0
        self.adapt = {}; self.Lbase = None; self.mode = "dur"; self.last_mode = None
        self.pencere = deque(maxlen=5); self.temas = False; self.status = ""
        self.R = {k: 0.0 for k in OUTS}; self.R_fwd = {}; self.smell = [0.0, 0.0]; self.wind = [0.0, 0.0]
        self.inside = False; self.touching = []; self.act = np.zeros(2)
        self.cva = bool((kont.get("cva") or {}).get(self.ad, False)); self.feromon = [0.0, 0.0]; self.cva_his = [0.0, 0.0]


# ================================================================ döngü
kont0 = kontrol_oku()
S = [Sinek(i, kont0) for i in range(NS)]
env_raw_last, env = None, clean_env(None); apply_env(env)
steps = int(CHUNK / 1000 / sim.timestep)
writer, rec_path = None, None
t0 = time.time(); c = 0; fizik_hata = 0; state = {}
while True:
    T = c * CHUNK / 1000
    kont = kontrol_oku()
    if kont.get("dur"):
        print("durdurma isteği", flush=True); break
    raw = kont.get("ortam")
    if json.dumps(raw, sort_keys=True) != env_raw_last:
        env_raw_last = json.dumps(raw, sort_keys=True); env = clean_env(raw); apply_env(env)
        print(f"{T:6.2f}s ortam: {json.dumps(env, ensure_ascii=False)}", flush=True)
    if kont.get("kayit") and writer is None:
        rec_path = os.path.join(BASE, time.strftime("mahalle_kayit_%Y%m%d_%H%M%S.mp4"))
        writer = imageio_ffmpeg.write_frames(rec_path, (CAM["W"], CAM["H"] + KAYIT_EK), fps=30, quality=8, macro_block_size=8); writer.send(None)
        print("kayıt başladı:", rec_path, flush=True)
    elif not kont.get("kayit") and writer is not None:
        writer.close(); writer = None; print("kayıt bitti:", rec_path, flush=True)
    rz = env["ruzgar"]
    wvec = np.zeros(2)
    if rz["acik"]:
        ang = math.radians(rz["yon"]); wvec = rz["guc"] * np.array([math.cos(ang), math.sin(ang)])

    # ---- 1) her sineğin duyuları
    inr = np.zeros((len(allt), NS), np.float32)
    kpos = {s.ad: obs[s.ad]["fly"][0][:2].copy() for s in S}
    for s in S:
        cv_ = bool((kont.get("cva") or {}).get(s.ad, False))
        if cv_ != s.cva: s.cva = cv_; print(f"{T:6.2f}s {s.ad}: cVA {'taşıyor' if cv_ else 'taşımıyor'}", flush=True)
    for s in S:
        o = obs[s.ad]
        if (kont.get("dokun") or {}).get(s.ad, 0) != s.dokun_son:
            s.dokun_son = (kont.get("dokun") or {}).get(s.ad, 0); s.dokun_kalan = DOKUN_CHUNK
            print(f"{T:6.2f}s {s.ad}: karnına dokunuldu", flush=True)
        ac = (kont.get("aclik") or {}).get(s.ad) or {}
        if ac.get("n", 0) != s.aclik_son:
            s.aclik_son = ac.get("n", 0); s.aclik = max(0.0, min(1.0, float(ac.get("v", s.aclik))))
            print(f"{T:6.2f}s {s.ad}: açlık %{s.aclik*100:.0f}", flush=True)
        g_seker, g_aci, g_koku = 0.1 + 0.9 * s.aclik, 1.0 - 0.6 * s.aclik, 0.6 + 0.6 * s.aclik
        fx, fy = o["fly"][0][:2]
        s.inside = bool(in_house(fx, fy, env))
        wfelt = np.zeros(2) if s.inside else wvec
        ov = o["fly_orientation"]; head = math.atan2(ov[1], ov[0])
        leftdir = np.array([math.cos(head + math.pi / 2), math.sin(head + math.pi / 2)])
        sp = float(np.hypot(*wfelt)); s.wind = [0.0, 0.0]
        if sp > 1e-6:
            frm = -wfelt / sp
            for k_, side in enumerate([leftdir, -leftdir]):
                s.wind[k_] = 120.0 * sp * (0.4 + 0.6 * max(0.0, float(frm @ side)))
            inr[SLOTS["ruzgarL"], s.i] = s.wind[0]; inr[SLOTS["ruzgarR"], s.i] = s.wind[1]
        antL = phys.named.data.xpos[f"{s.ad}/LFuniculus"][:2]; antR = phys.named.data.xpos[f"{s.ad}/RFuniculus"][:2]
        s.smell = [odor_at(antL, env, wvec, s.inside), odor_at(antR, env, wvec, s.inside)]
        sat = lambda I: 150.0 * I / (I + 0.08) if I > 0.005 else 0.0
        inr[SLOTS["kokuL"], s.i] = sat(s.smell[0]) * g_koku * KOKU_W["kokuL"]; inr[SLOTS["kokuR"], s.i] = sat(s.smell[1]) * g_koku * KOKU_W["kokuR"]
        # öteki sineklerin feromonları (kendi kokusu sayılmaz)
        z_src = [(*kpos[x.ad], FEROMON_GUC) for x in S if x is not s]
        c_src = [(*kpos[x.ad], CVA_GUC) for x in S if x is not s and x.cva]
        fsat = lambda I: FEROMON_TAVAN * I / (I + 0.08) if I > 0.005 else 0.0
        s.feromon = [odor_at(antL, env, wvec, s.inside, z_src), odor_at(antR, env, wvec, s.inside, z_src)]
        s.cva_his = [odor_at(antL, env, wvec, s.inside, c_src), odor_at(antR, env, wvec, s.inside, c_src)] if c_src else [0.0, 0.0]
        inr[SLOTS["feromonL"], s.i] = fsat(s.feromon[0]); inr[SLOTS["feromonR"], s.i] = fsat(s.feromon[1])
        inr[SLOTS["cvaL"], s.i] = fsat(s.cva_his[0]); inr[SLOTS["cvaR"], s.i] = fsat(s.cva_his[1])
        s.touching = []
        for it in env["items"]:
            key = (it["t"], round(it["x"], 2), round(it["y"], 2))
            on = (fx - it["x"]) ** 2 + (fy - it["y"]) ** 2 < R_ITEM ** 2
            ad = s.adapt.get(key, 1.0)
            ad = max(0.0, ad - 0.02 / 2.5) if on else min(1.0, ad + 0.02 / 6)
            s.adapt[key] = ad
            if on:
                s.touching.append(TYPES[it["t"]][0].split(" ")[0])
                gk = {"seker": g_seker, "aci": g_aci}.get(it["t"], 1.0)
                inr[SLOTS[it["t"]], s.i] = np.maximum(inr[SLOTS[it["t"]], s.i], 150.0 * ad * gk)
        lum = o["vision"].mean(-1)
        if s.Lbase is None: s.Lbase = lum.copy()
        s.Lbase += (lum - s.Lbase) * (CHUNK / 100.0)
        inr[SLOTS["goz"], s.i] = np.clip(10.0 + 400.0 * (lum - s.Lbase), 0, 200)[VIS_EYE, VIS_OMM]
        if s.dokun_kalan > 0 or s.temas:
            inr[SLOTS["dokun"], s.i] = np.maximum(inr[SLOTS["dokun"], s.i], DOKUN_HZ)
            if s.dokun_kalan > 0: s.dokun_kalan -= 1
        s.g = (g_seker, g_aci, g_koku)

    # ---- 2) beyinler (hepsi aynı anda, ekran kartında)
    cnt = beyin.calis(inr, CHUNK)

    # ---- 3) her sinek kendi nöronlarının dediğini yapar
    acts = {}
    for s in S:
        s.pencere.append(cnt[s.i].copy())
        win = np.sum(np.stack(s.pencere), 0)
        s.R = {k: float(win[v].sum() / max(1, len(v)) / 0.1) for k, v in OUTS.items()}
        s.R_fwd = {t: float(win[v].sum() / max(1, len(v)) / 0.1) for t, v in FWD_T.items()}
        s.R["ileri"] = max(s.R_fwd.values())
        R = s.R
        fwd = min(1.3, R["ileri"] / 15.0); turn = (R["donL"] - R["donR"]) / 40.0
        if R["kacis"] > 10: mode, act = "kacis", np.array([1.5, 1.5])
        elif R["geri"] > 10: mode, act = "geri", -np.ones(2) * min(1.2, R["geri"] / 15)
        elif R["yeme"] > YEME_ESIK: mode, act = "ye", np.zeros(2)
        elif fwd > 0.05:
            m = min(0.8, abs(turn)); mode = "yuru"
            act = fwd * (np.array([1 - m, 1.0]) if turn > 0 else np.array([1.0, 1 - m]))
        elif abs(turn) > 0.05:
            k = min(0.8, abs(turn)); mode = "don"
            act = np.array([-k, k]) if turn > 0 else np.array([k, -k])
        else:
            mode, act = "dur", np.zeros(2)
        if mode == "ye" and any(t.startswith("Şeker") for t in s.touching):
            s.aclik = max(0.0, s.aclik - TOKLASMA_HIZI * CHUNK / 1000)
        s.mode, s.act = mode, act; acts[s.ad] = act
        senses = []
        if s.dokun_kalan > 0: senses.append("karnına dokunuluyor")
        if s.temas: senses.append("öteki sinek karnına değiyor")
        if s.touching: senses.append("bastığı: " + ", ".join(s.touching))
        if max(s.smell) > 0.02: senses.append("meyve kokusu")
        if max(s.feromon) > 0.005: senses.append(f"öteki sineğin feromonu ({fsat(max(s.feromon)):.0f} Hz)")
        if max(s.cva_his) > 0.005: senses.append(f"cVA ({fsat(max(s.cva_his)):.0f} Hz)")
        if max(s.wind) > 0: senses.append("rüzgâr")
        if s.inside: senses.append("evin içinde")
        s.status = ("Hissettiği: " + ", ".join(senses) if senses else "Hissettiği: sadece görüntü") + f" (açlık %{s.aclik*100:.0f})  →  {LAB[mode]}"
        if mode != s.last_mode:
            s.last_mode = mode
            print(f"{T:6.2f}s {s.ad}: {s.status}  {json.dumps({k: round(v, 1) for k, v in R.items()})}", flush=True)

    # ---- 4) fizik (+ kamera ikisini de görsün)
    # kamera sabit: bütün arena görünüyor
    world_last = None
    temas = [False] * NS
    saglam = (phys.data.qpos.copy(), phys.data.qvel.copy(), phys.data.act.copy())
    try:
        for j in range(steps):
            obs, *_ = sim.step(acts)
            if j % 10 == 0 and NS > 1:                    # karına öteki sinek değiyor mu?
                ncon = phys.data.ncon
                if ncon:
                    g1 = phys.data.contact.geom1[:ncon]; g2 = phys.data.contact.geom2[:ncon]
                    for s in S:
                        dig = np.concatenate([govde_id[k] for k in range(NS) if k != s.i])
                        if (np.isin(g1, karin_id[s.i]) & np.isin(g2, dig)).any() or (np.isin(g2, karin_id[s.i]) & np.isin(g1, dig)).any():
                            temas[s.i] = True
            if writer is None: continue                   # kayıt yoksa üst kamera parça başına bir kez çizilir (aşağıda)
            frame = sim.render()[0]
            if frame is None: continue
            world_last = Image.fromarray(frame)
            tf = T * 1000 + (j + 1) * 0.1
            canvas = Image.new("RGB", (CAM["W"], CAM["H"] + KAYIT_EK), (11, 15, 23)); canvas.paste(world_last.resize((CAM["W"], CAM["H"])), (0, 0))
            dc = ImageDraw.Draw(canvas)
            dc.text((12, CAM["H"] + 6), f"t = {tf/1000:6.2f} sn", font=f_reg, fill=(160, 170, 190))
            for s in S:
                dc.text((12, CAM["H"] + 30 + 26 * s.i), f"Sinek {s.i+1}: {LAB[s.mode]}", font=f_b, fill=RENK[s.i])
            writer.send(np.asarray(canvas).tobytes())
        if world_last is None:
            world_last = Image.fromarray(phys.render(CAM["H"], CAM["W"], camera_id=CAM_ID))
        fizik_hata = 0
    except PhysicsError:
        fizik_hata += 1
        print(f"{T:6.2f}s fizik kararsızlığı -> son sağlam ana dönüldü ({fizik_hata})", flush=True)
        phys.data.qpos[:], phys.data.qvel[:], phys.data.act[:] = saglam
        phys.data.qacc_warmstart[:] = 0
        phys.forward()
        if fizik_hata >= 5:
            print("fizik hatası (5 kez üst üste)", flush=True); break
    for s in S:
        if temas[s.i] and not s.temas: print(f"{T:6.2f}s {s.ad}: öteki sinek karnına değdi", flush=True)
        s.temas = temas[s.i]

    # ---- 5) canlı izleme
    sinek_st = []
    for s in S:
        fired = np.nonzero(np.sum(np.stack(list(s.pencere)[-2:]), 0))[0]; fr = b2row[fired]; fr = fr[fr >= 0]
        col = inr[:, s.i]
        stim_b = [b for b in allt if col[slot[b]] > (40 if b in vis_set else 1)]
        fx, fy = obs[s.ad]["fly"][0][:2]; ov = obs[s.ad]["fly_orientation"]
        sinek_st.append({"ad": s.ad, "mode": s.mode, "status": s.status, "R": {k: round(v, 1) for k, v in s.R.items()},
                         "fired": fr.tolist(), "motor": [int(r) for r in b2row[np.intersect1d(fired, motor_all)] if r >= 0],
                         "stim": [int(r) for r in b2row[stim_b] if r >= 0], "nfired": int(len(fired)),
                         "fly": [round(float(fx), 2), round(float(fy), 2)], "yon": round(math.degrees(math.atan2(ov[1], ov[0])), 1),
                         "aclik": round(s.aclik, 3), "dokunma": s.dokun_kalan > 0, "temas": s.temas, "evde": s.inside,
                         "koku": [round(x, 3) for x in s.smell], "ruzgar_his": [round(x) for x in s.wind],
                         "feromon_hz": [round(fsat(x)) for x in s.feromon], "cva_hz": [round(fsat(x)) for x in s.cva_his], "cva": s.cva,
                         "ileri_turler": {k: round(v, 1) for k, v in s.R_fwd.items()}})
    state = {"t": round(T + CHUNK / 1000, 3), "sinekler": sinek_st, "done": False, "elapsed": round(time.time() - t0),
             "kayit": writer is not None, "kayit_dosya": os.path.basename(rec_path) if rec_path else None, "ortam": env,
             "cam": {"x": round(float(CAMC[0]), 3), "y": round(float(CAMC[1]), 3), "pxmm": pxmm(CAMZ), "W": CAM["W"], "H": CAM["H"]},
             "ev_kutu": {"x": hx, "y": hy, "w": hw, "h": hh}, "renk": RENK}
    if world_last is not None:
        b = io.BytesIO(); world_last.save(b, "JPEG", quality=80); atomic_write(RESIM, b.getvalue())
    atomic_write(DURUM, json.dumps(state, ensure_ascii=False).encode("utf-8"))
    if c % 50 == 0:
        print(f"... {T:.1f}s ({time.time()-t0:.0f} sn)", flush=True)
    c += 1

if writer is not None:
    writer.close(); print("kayıt bitti:", rec_path, flush=True)
beyin.kapat()
state["done"] = True; state["kayit"] = False
atomic_write(DURUM, json.dumps(state, ensure_ascii=False).encode("utf-8"))
print("bitti", round(time.time() - t0), "sn", flush=True)
