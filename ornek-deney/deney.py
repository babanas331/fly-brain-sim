"""Sinek Beyni Deney Programı (BANC: beyin + sinir kordonu, 162.733 nöron, 13,4 milyon bağlantı)

Ne yapar: Seçtiğin nöron grubunu uyarır (sanki o duyu gelmiş ya da o nöron kendiliğinden ateşlemiş gibi),
beynin ve sinir kordonunun tepkisini hesaplar ve sonucu Türkçe açıklar.
Model: Shiu ve ark. 2024 LIF modeli, gürültü yok, -70 mV taban, koku merkezi düzeltmesi (x0.15).
Çalıştırmak için: BASLAT.bat dosyasına çift tıkla.
"""
import sys, os, time, difflib
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kod"))
import numpy as np
from brian2 import PoissonGroup, Synapses, SpikeMonitor, Network, ms, Hz, mV, seed, BrianLogger
BrianLogger.log_level_error()   # teknik uyarıları gizle
import banc_ag

KAYIT = os.path.join(HERE, "sonuclar.txt")


def yaz(s=""):
    print(s, flush=True)
    with open(KAYIT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def sor(soru, varsayilan=None):
    ek = f" [Enter = {varsayilan}]" if varsayilan is not None else ""
    cevap = input(f"{soru}{ek}: ").strip()
    if not sys.stdin.isatty():      # girdiler dosyadan geliyorsa (örnek kayıt) cevabı ekranda da göster
        print(cevap)
    with open(KAYIT, "a", encoding="utf-8") as f:
        f.write(f"{soru}{ek}: {cevap}\n")
    return cevap if cevap else (str(varsayilan) if varsayilan is not None else "")


yaz("=" * 70)
yaz(f"SİNEK BEYNİ DENEY PROGRAMI  ·  {time.strftime('%Y-%m-%d %H:%M')}")
yaz("Beyin + sinir kordonu (BANC) kuruluyor, yaklaşık 20-40 saniye sürer...")
t0 = time.time()
d = banc_ag.yukle(); mv = d["meta"]; N = len(d["ids"])
neu, syn = banc_ag.ag(d)
mon = SpikeMonitor(neu); net = Network(neu, syn, mon); net.store("bos")
yaz(f"Hazır: {N:,} nöron · {len(d['w']):,} bağlantı ({time.time()-t0:.0f} sn)".replace(",", "."))

pos = lambda mask: np.where(mask.fillna(False).values)[0]
POOLS = {(n, s): pos((mv.cell_class == "leg_motor_neuron") & (mv.neuromere == n) & (mv.side == s))
         for n in ["T1", "T2", "T3"] for s in ["left", "right"]}
BACAK_AD = {"T1": "ön", "T2": "orta", "T3": "arka"}
legmn = np.concatenate(list(POOLS.values()))
WALK = ["DNg100", "DNg97", "DNb08", "DNbe003", "DNg16", "DNpe027", "DNg13", "DNp09", "MDN"]
WIDX = {t: pos(mv.cell_type == t) for t in WALK}
TURN = {s: pos(mv.cell_type.isin(["DNa01", "DNa02"]) & (mv.side == s)) for s in ["left", "right"]}
ESC = pos(mv.cell_type == "DNp01")
FEED = pos(mv.cell_class.isin(["proboscis_motor_neuron", "pharynx_motor_neuron"]))
lab = mv.cell_sub_class.fillna("").str.startswith("labellum")
FRUIT = ["ORN_DM1", "ORN_DM4", "ORN_VA2"]
MENU = [
    ("Şeker tadı (ağızdaki şeker nöronları)", pos(lab & mv.fafb_cell_type.isin(["LB3c", "LB3b"])), 150),
    ("Acı tadı (ağızdaki acı nöronları)", pos(lab & mv.fafb_cell_type.isin(["LB1a", "LB1b", "LB1c", "LB1d"])), 150),
    ("Meyve kokusu (iki anten)", pos(mv.cell_type.isin(FRUIT)), 100),
    ("Meyve kokusu (sadece SOL anten)", pos(mv.cell_type.isin(FRUIT) & (mv.side == "left")), 100),
    ("Rüzgâr (anten rüzgâr nöronları JO-C/E)", pos(mv.cell_sub_class.isin(["johnstons_organ_C_neuron", "johnstons_organ_E_neuron"])), 100),
    ("Yaklaşan nesne (göz: LC4 + LPLC2)", pos(mv.cell_type.isin(["LC4", "LPLC2"])), 60),
    ("Yürüme komut nöronu DNg100", pos(mv.cell_type == "DNg100"), 150),
    ("Temizlenme nöronu DNge025", pos(mv.cell_type == "DNge025"), 150),
    ("Karına dokunma (karın kıl nöronları)", pos(mv.cell_sub_class == "abdomen_bristle_neuron"), 100),
    ("Orta bacaklara dokunma (bacak kıl nöronları)", pos(mv.cell_sub_class == "middle_leg_bristle_neuron"), 100),
    ("Feromon kokusu (ORN_DA1, cVA)", pos(mv.cell_type == "ORN_DA1"), 100),
]
TYPES = sorted(set(mv.cell_type.dropna()))


def deney(ad, tgt, hz, sure):
    net.restore("bos")
    g = PoissonGroup(len(tgt), rates=hz * Hz)
    s = Synapses(g, neu, on_pre="v += 68.75*mV"); s.connect(i=np.arange(len(tgt)), j=tgt)
    net.add(g, s)
    tt = time.time(); net.run(sure * ms); net.remove(g, s)
    i = np.asarray(mon.i[:]); r = np.bincount(i, minlength=N) / (sure / 1000)
    yaz("")
    yaz(f"SONUÇ: {ad}  ·  {len(tgt)} nöron, {hz} Hz, {sure} ms  ·  hesaplama {time.time()-tt:.0f} sn")
    yaz("-" * 70)
    yaz(f"Ateşleyen nöron sayısı: {int((r > 0).sum()):,}  (toplam {N:,})".replace(",", "."))
    yaz("Bacak kas nöronları (ortalama ateşleme, aktif nöron):")
    act_legs = 0
    for n in ["T1", "T2", "T3"]:
        parts = []
        for s, sa in [("left", "sol"), ("right", "sağ")]:
            v = POOLS[(n, s)]; a = int((r[v] > 0).sum()); act_legs += a
            parts.append(f"{sa}: {r[v].mean():5.2f} Hz ({a}/{len(v)})")
        yaz(f"   {BACAK_AD[n]:5s} bacaklar  " + "   ".join(parts))
    w = {t: r[v].mean() for t, v in WIDX.items() if len(v)}
    on = {t: round(float(x), 1) for t, x in w.items() if x > 0}
    yaz("Yürüme nöronları: " + (", ".join(f"{k} {v} Hz" for k, v in on.items()) if on else "hiçbiri ateşlemedi"))
    tl, tr = r[TURN['left']].mean(), r[TURN['right']].mean()
    yaz(f"Dönme nöronları (DNa01/DNa02): sol {tl:.1f} Hz, sağ {tr:.1f} Hz")
    yaz(f"Kaçış nöronu (DNp01, dev lif): {r[ESC].mean():.1f} Hz")
    fe = int((r[FEED] > 0).sum())
    yaz(f"Yeme kasları (hortum + yutak): {fe}/{len(FEED)} nöron ateşledi")
    yaz(f"Kilitlenen (200 Hz üstü) nöron: {int((r > 200).sum())}")
    yorum = []
    if act_legs >= 20: yorum.append("bacaklar çalıştı (yürüme/bacak hareketi başladı)")
    if r[POOLS[('T1','left')]].mean() + r[POOLS[('T1','right')]].mean() > 3 and \
       r[np.concatenate([POOLS[('T2','left')], POOLS[('T3','left')], POOLS[('T2','right')], POOLS[('T3','right')]])].mean() < 0.3:
        yorum.append("sadece ön bacaklar → temizlenme hareketine benziyor")
    if r[ESC].mean() > 10: yorum.append("kaçış nöronu ateşledi → sinek kaçar/zıplar")
    if fe >= 3: yorum.append("yeme kasları çalıştı → hortumu uzatıp yemeye yöneliyor")
    if abs(tl - tr) > 5: yorum.append(f"{'sola' if tl > tr else 'sağa'} dönme eğilimi")
    if not yorum: yorum.append("belirgin bir hareket kararı çıkmadı")
    yaz("YORUM: " + "; ".join(yorum))
    yaz("-" * 70)


while True:
    yaz("")
    yaz("Neyi uyaralım?")
    for k, (ad, tgt, _) in enumerate(MENU, 1):
        yaz(f"  {k}) {ad}  ({len(tgt)} nöron)")
    yaz(f"  {len(MENU)+1}) Kendi yazacağım nöron türü (ör. DNg97, MDN, DNp01, LC4)")
    c = sor(f"Seçimin (1-{len(MENU)+1})")
    if not c.isdigit() or not (1 <= int(c) <= len(MENU) + 1):
        yaz("Geçersiz seçim, tekrar dene."); continue
    c = int(c)
    if c <= len(MENU):
        ad, tgt, hz0 = MENU[c - 1]
    else:
        t = sor("Nöron türünün adı")
        if t not in TYPES:
            yakin = difflib.get_close_matches(t, TYPES, n=6, cutoff=0.5)
            yaz(f"'{t}' bulunamadı. Benzer adlar: {', '.join(yakin) if yakin else 'yok'}"); continue
        ad, tgt, hz0 = f"Nöron türü {t}", pos(mv.cell_type == t), 150
    hz = sor("Kaç Hz ile uyaralım (saniyede ateşleme)", hz0)
    sure = sor("Kaç milisaniye sürsün", 500)
    try:
        hz = float(hz); sure = int(float(sure))
        assert 1 <= hz <= 400 and 50 <= sure <= 3000
    except Exception:
        yaz("Hz 1-400, süre 50-3000 ms arasında olmalı."); continue
    deney(ad, tgt, hz, sure)
    if sor("Başka deney yapalım mı? (e/h)", "e").lower() not in ("e", "evet", "y"):
        yaz("Görüşmek üzere. Sonuçlar 'sonuclar.txt' dosyasına kaydedildi.")
        break
