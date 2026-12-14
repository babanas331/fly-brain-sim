# Sinek Beyni: bütün bir meyve sineği beyni sanal bir bedeni yönetiyor

[English](README.md) | **Türkçe**

<p align="center"><img src="docs/fly-walking.gif" width="720" alt="Sanal sinek dünyasında, sağda beyin aktivitesi"></p>

<p align="center"><b>139.000 gerçek nöron. Tek bir sanal sinek. Ezber davranış yok: sadece bağlantı haritasının dediğini yapar.</b></p>

## Neden bakmaya değer?

- 🧠 **Oyuncak ağ değil, bütün bir beyin.** FlyWire'ın tam yetişkin sinek bağlantı haritası (~15 milyon sinaps) ve yayımlanmış bir ateşlemeli model kullanılıyor.
- 🪰 **Kapalı döngü.** Beyin gerçek fotoreseptör eşlemesiyle görür, koklar, tadar; inen nöronları fizik bedeni hareket ettirir, bu da sonraki duyuyu değiştirir.
- 🔬 **Ölçülerek, kaynakla yapılan düzeltmeler.** Modele yapılan her değişiklik (uyarıcı döngü ölçeği, gürültü, dev lif kazancı, açlık) taramalarla desteklendi ve literatürle karşılaştırıldı.
- 🖥️ **Tarayıcıda canlı izle.** Şeker, acı yem, su, rüzgâr koy, açlığı değiştir, sineğe dokun, nöronların ateşlemesini izle.
- ⚡ **Ekran kartında beyin.** PyTorch sürümü birden çok beyni aynı anda çalıştırır, Brian2 ile ateşlemesi ateşlemesine aynı.

| Canlı dünya + canlı beyin | 3D beyin haritası |
|---|---|
| ![canlı](docs/fly-world.png) | ![harita](docs/brain-map.png) |

Bu proje yetişkin *Drosophila* beyninin **tamamını** simüle ediyor: FlyWire bağlantı haritasından yaklaşık 139.000 nöron ve 15 milyon bağlantı. Beyin, küçük bir 3D dünyada fizikle simüle edilen bir sinek bedenini yönetir. Hiçbir şey ezber değil: sinek ancak kendi nöronları "yürü", "dön", "ye" ya da "kaç" derse bunu yapar. Şeker, acı yem, su ve rüzgâr koyarsın ya da sineğe dokunursun; beynin tepkisini tarayıcıda canlı izlersin. Ayrıca her biri kendi beyniyle, ekran kartında çalışan birden çok sinekli bir "mahalle" modu var.

## İçindekiler

| Dosya | Ne işe yarar |
|---|---|
| `sinek_beyin.html` | Tek başına açılan sayfa: açıklamalı 3D beyin haritası + kaydedilmiş 7 deney |
| `canli.html` + `canli_sunucu.py` | **Canlı dünya** sayfası ve yerel sunucusu (127.0.0.1:8765): başlat/durdur, eşya koy, rüzgâr, açlık ayarı, "karnına dokun" |
| `mahalle.html` | Çok sinekli mahalle görünümü |
| `kod/dunya3.py` | Güncel tek sinekli canlı dünya (beyin + beden + duyular) |
| `kod/mahalle.py`, `kod/gpu_beyin.py` | Çok sinekli dünya. Beyin ekran kartında **PyTorch** ile yeniden yazıldı, gürültüsüzken Brian2 ile ateşlemesi ateşlemesine aynı (`kod/esitlik_*.py`) |
| `kod/simule.py`, `kod/hazirla.py` | Çevrimdışı deneyler ve harita verisi hazırlama |
| `kod/kablo_duzelt.py` | Bağlantı işaretlerini (uyarıcı/engelleyici) sadece deneysel kanıt kesinse düzeltir |
| `kod/*_test.py`, `kod/saglik*.py` | Sağlık kontrolleri, ayar taramaları, teşhisler |
| `ornek-deney/` | BANC haritasında menülü deneyler, rehber ve örnek oturum |
| `sonuc/` | Tarama ve testlerin yazı/CSV sonuçları |
| `sinek_dunya*.mp4` | Dünyadaki sineğin kısa kayıtları |

## Nasıl çalışıyor

- **Beyin modeli:** [Shiu ve ark. 2024](https://github.com/philshiu/Drosophila_brain_model) sızdıran-topla-ateşle (LIF) modeli (FlyWire v783), **Brian2** ile. Eşik −45 mV, sıfırlama −52 mV, 2,2 ms kırılma süresi, 1,8 ms sinaps gecikmesi, ağırlık = sinaps sayısı × 0,275 mV.
- **Beden ve fizik:** **MuJoCo** üzerinde **flygym** ile **NeuroMechFly**. Gözler gerçek: 7.932 R1–6 fotoreseptör flygym'in ommatidyumlarına bağlandı.
- **Duyular → nöronlar:** meyve kokusu → taraflara göre anten ORN'leri (DM1/DM4/VA2), rüzgârla taşınır; CO₂ → ORN_V; tat temasla; rüzgâr → Johnston organı nöronları; dokunma → BANC'ta ölçülen yükselen nöronlar; yaklaşan cisim → LC4/LPLC2.
- **Nöronlar → beden:** inen nöronlar okunur. DNp09/DNg100/DNg97/DNb08 ileri yürüme, DNa01/02 dönme, MDN geri, DNp01 (dev lif) kaçma, beslenme motor nöronları yeme.
- **Ölçümle yapılan düzeltmeler:**
  - Koku merkezindeki uyarıcı yerel nöronlar ×0,15 (kontrolden çıkan döngüyü durdurur; Minnick ve ark. 2026 ile aynı).
  - 1,75 mV zar gürültüsü (sinek kendiliğinden hareket eder, sahte yeme olmaz).
  - Dev lif girdileri ×0,15 (ses artık kaçırtmıyor, Lehnert 2013 ile uyumlu).
  - Tat/koku hassasiyetini ayarlayan açlık durumu (Inagaki 2014, LeDue 2016, Root 2011).
- **Yol boyunca bulunanlar:** bu sineğin kablolamasında sola dönme eğilimi var (sol yarıküre yaklaşık %13 daha aktif). Yürümeyi en çok dokunma tetikliyor; koku ve şeker tek başına yürütmüyor.

## Kurulum

Paketler çakıştığı için Python 3.11 ile üç ayrı sanal ortam kullanılıyor:
- `venv`: `brian2`, `numpy<2`, `pandas`, `pyarrow` (çevrimdışı deneyler)
- `venv3d`: `flygym` (gymnasium sürümü), `numpy 2.0.x`, `brian2` (canlı dünya)
- `venvgpu`: CUDA'lı `torch` (çok sinekli beyin)

Veriler boyutları yüzünden repoda **yok**. İndirilecekler:
- `model/`: Shiu ve ark. reposundan `Connectivity_783.parquet` ve `Completeness_783.csv`. Sonra `kod/kablo_duzelt.py` ile `Connectivity_783_duzeltilmis.parquet` üretilir.
- `veri/neuron_annotations.tsv`: FlyWire v783 nöron açıklamaları (flyconnectome/flywire_annotations).
- `veri/banc/`: BANC v888 açık sürümü (dosya listesi `veri/banc/dosyalar.txt`).
- `veri/door/`: DoOR koku yanıt veritabanı.

Canlı dünya: `python canli_sunucu.py`, sonra http://127.0.0.1:8765/canli.html. Simülasyonları aynı anda değil sırayla çalıştır (paralel Brian2, Cython önbellek kilidinde takılıyor).

## Emeği geçenler

FlyWire (Dorkenwald ve ark. 2024, Schlegel ve ark. 2024), Shiu ve ark. 2024, BANC, NeuroMechFly/flygym, DoOR. Bilimsel emek tamamen onlara ait; bu repo bir hobi birleştirmesi.

## Lisans

MIT, bkz. [LICENSE](LICENSE). `model/model.py` ve `model/utils.py` Shiu ve ark.'na ait, MIT lisanslı (`model/LICENSE`).
