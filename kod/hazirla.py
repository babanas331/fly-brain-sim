import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Harita + simülasyon sonuçlarını tek bir HTML dosyasına gömer."""
import base64, json, os
import numpy as np
import pandas as pd

BASE = _KOK
TMS = 1000

def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

a = pd.read_csv(BASE + r"\veri\neuron_annotations.tsv", sep="\t", low_memory=False)
comp = pd.read_csv(BASE + r"\model\Completeness_783.csv", index_col=0)
con_n = len(pd.read_parquet(BASE + r"\model\Connectivity_783.parquet", columns=["Connectivity"]))
N = len(a)
row_of = {int(r): i for i, r in enumerate(a.root_id.values)}
brian2row = np.array([row_of.get(int(r), -1) for r in comp.index.values], dtype=np.int64)

# konumlar: mikrometre, merkezlenmiş, 0.05 µm birimli Int16
xyz = np.stack([a.pos_x * 0.004, a.pos_y * 0.004, a.pos_z * 0.04], axis=1)
xyz = xyz - (xyz.min(0) + xyz.max(0)) / 2
pos = np.round(xyz * 20).astype(np.int16)

GROUPS = [
    ("Optik lob (görme işleme)", "#4f7cff", "Gözlerin hemen arkasında, gelen görüntüyü işleyen kısım. Sineğin nöronlarının yarıdan fazlası burada."),
    ("Merkez beyin", "#b388ff", "Karar verme, hafıza, koku öğrenme ve yön bulma gibi işlerin yapıldığı kısım."),
    ("Duyu nöronları", "#3ddc97", "Dış dünyadan gelen ilk sinyalleri toplar: ışık, koku, tat, dokunma, rüzgâr, ses."),
    ("Görüntü taşıyan hatlar", "#5ad1e6", "Optik lobda işlenen görüntü bilgisini merkez beyne taşıyan (ve geri getiren) nöronlar."),
    ("Beyin ↔ vücut hatları", "#ffb454", "Beyin ile vücuttaki sinir kordonu arasında mesaj taşır. İnenler vücuda komut götürür, çıkanlar vücuttan haber getirir."),
    ("Motor nöronlar", "#ff5d73", "Beyinden doğrudan kasa giden komutlar: hortum, yutma, boyun, anten hareketleri."),
    ("Hormon nöronları", "#f0e68c", "Kana hormon salgılayarak vücudu yavaş ve uzun süreli etkileyen nöronlar."),
]
gmap = {"optic": 0, "central": 1, "sensory": 2, "sensory_ascending": 2, "visual_projection": 3,
        "visual_centrifugal": 3, "ascending": 4, "descending": 4, "motor": 5, "endocrine": 6}
grp = a.super_class.map(gmap).fillna(1).astype(np.uint8).values

def fact(series):
    codes, uniq = pd.factorize(series.fillna(""), sort=False)
    return codes, list(uniq)

ctype, types = fact(a.cell_type)
ccls_s = a.cell_class.fillna("") + np.where(a.cell_sub_class.notna(), " · " + a.cell_sub_class.fillna(""), "")
ccls, cls = fact(pd.Series(ccls_s).str.strip(" ·"))
nt, nts = fact(a.top_nt)
side, sides = fact(a.side)

MOTOR_TR = {
    "ingestion_motor_neuron": "Yutma", "proboscis_motor_neuron": "Hortum hareketi",
    "haustellum_motor_neuron": "Hortum ucu", "crop_motor_neuron": "Besin deposu (kursak)",
    "salivary_motor_neuron": "Tükürük", "neck_motor_neuron": "Boyun",
    "antennal_motor_neuron": "Anten", "eye_motor_neuron": "Göz", "": "Diğer",
}
mlabels = list(dict.fromkeys(MOTOR_TR.values()))
motor = [[int(i), mlabels.index(MOTOR_TR.get(s if isinstance(s, str) else "", "Diğer"))]
         for i, s in zip(np.where(a.super_class == "motor")[0], a.cell_sub_class[a.super_class == "motor"])]

EXP = [
    ("seker", "Şeker", "Ağızdaki şeker tadı alan {n} duyu nöronunu saniyede ortalama 150 kez ateşlemeye zorluyoruz. Sinek şekerli bir şeye dokunmuş gibi."),
    ("aci", "Acı", "Acı (zehirli olabilecek) tadı algılayan {n} duyu nöronu uyarılıyor."),
    ("su", "Su", "Su algılayan {n} tat nöronu uyarılıyor. Susamış sinek suya dokunmuş gibi."),
    ("temizlenme", "Antene dokunma", "Antendeki, dokunmayı hissedip temizlenme davranışıyla ilişkili {n} mekanik duyu nöronu uyarılıyor."),
    ("ses", "Ses", "Antenle ses ve titreşim algılayan {n} nöron uyarılıyor."),
    ("ruzgar", "Rüzgâr", "Antenle rüzgâr ve yerçekimi yönünü algılayan {n} nöron uyarılıyor."),
    ("rastgele", "Kontrol: rastgele", "Kontrol deneyi: beyinden rastgele seçilmiş {n} nöron. Şeker deneyiyle aynı sayıda. Amaç: 'şeker sonucu özel mi, yoksa herhangi 32 nöron uyarılınca da benzer şey mi olur?' sorusunu cevaplamak."),
]
sims = []
for sid, title, desc in EXP:
    f = BASE + rf"\sonuc\{sid}_{TMS}ms.npz"
    if not os.path.exists(f):
        print("yok, atlandı:", sid); continue
    z = np.load(f)
    rows = brian2row[z["neuron"]]; t = z["time_ms"]
    ok = rows >= 0
    rows, t = rows[ok], t[ok]
    o = np.argsort(t, kind="stable")
    stim = [int(x) for x in brian2row[z["stim"]] if x >= 0]
    sims.append({"id": sid, "title": title, "desc": desc.format(n=len(stim)), "stim": stim,
                 "sn": b64(rows[o].astype(np.uint32)),
                 "st": b64(np.clip(np.round(t[o] * 10), 0, 65535).astype(np.uint16))})
    print(sid, "ateş:", len(rows), "nöron:", len(np.unique(rows)))

DATA = {
    "n": N, "nconn": con_n, "tms": TMS, "groups": [{"name": n, "color": c, "desc": d} for n, c, d in GROUPS],
    "pos": b64(pos), "grp": b64(grp), "ctype": b64(ctype.astype(np.uint16)), "types": types,
    "ccls": b64(ccls.astype(np.uint16)), "cls": cls, "nt": b64(nt.astype(np.uint8)), "nts": nts,
    "side": b64(side.astype(np.uint8)), "sides": sides, "rid": b64(a.root_id.values.astype(np.uint64)),
    "motor": motor, "motorLabels": mlabels, "sims": sims,
}
tpl = open(BASE + r"\kod\sablon.html", encoding="utf-8").read()
out = tpl.replace("/*__DATA__*/null", json.dumps(DATA, ensure_ascii=False, separators=(",", ":")))
open(BASE + r"\sinek_beyin.html", "w", encoding="utf-8").write(out)
print("yazıldı:", round(len(out.encode()) / 1e6, 2), "MB")

# canlı izleme sayfası için hafif veri
canli = {k: DATA[k] for k in ["n", "pos", "grp", "groups"]}
open(BASE + r"\beyin_veri.json", "w", encoding="utf-8").write(json.dumps(canli, ensure_ascii=False, separators=(",", ":")))
print("beyin_veri.json yazıldı")
