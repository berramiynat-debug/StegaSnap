# BLACKGLASS presentation slides: Oğuz (data, setup, E4)

Slide material for Berra to merge into `presentation.pdf`. Bullets go on the slide, the Turkish
speaker notes do not. Sources: `docs/oguz/E4_METHOD.md`, `docs/oguz/e4_results/metrics_test.json`,
`manifests/split_v1.json`. Speaking time is about two minutes in total.

---

## Slide 1: Dataset

- 48 fictional templates: 3 screen layouts and 3 paper documents, 8 variants each
- **172 photos** taken with our own phones, plus **24 screenshots**
- All personal data is invented; no photo contains GPS data
- One template = one group; a group is never shared between splits

| Split | Photos | Screenshots |
|---|---:|---:|
| Train | 124 | 18 |
| Validation | 24 | 3 |
| Test | 24 | 3 |

- **Limitation:** only 16 photos show printed paper, and none of them is in the test set

> **Konuşma notu (~35 sn):**
> "Gerçek kişisel veri kullanmamak için 48 hayali şablon ürettik ve bunları kendi telefonlarımızla fotoğrafladık. Toplam 172 fotoğraf ve 24 ekran görüntüsü var. Aynı şablonun bütün fotoğraflarını tek bir grupta tuttuk. Böylece model, eğitimde gördüğü bir belgeyle test edilmiyor. Bir sınırlamamız var: kâğıt şablonların çoğu ekrandan çekildi. Gerçek kâğıt yalnızca 16 fotoğrafta var ve testte hiç yok."

---

## Slide 2: Setup and evaluation rules

- Python 3.11 with pinned package versions, Tesseract 5.4 (`tur+eng`), evaluation on CPU
- Settings are chosen on **validation** and then frozen
- The official **test** run is done **once** per experiment
- Data and settings are locked with SHA-256; a changed input stops the run

> **Konuşma notu (~25 sn):**
> "Herkes aynı paket sürümleriyle çalıştı. Bütün ayarları doğrulama verisinde seçip dondurduk. Resmî test her deney için bir kez yapılıyor, sonuca bakıp ayar değiştirmiyoruz. Veri veya ayar dosyalarından biri değişirse program özet değerinden bunu fark edip duruyor."

---

## Slide 3: E4, how we test for hidden data

- LSB replacement hides bits in the last bit of each colour value; the eye cannot see it
- From each photo we make three PNGs: **clean**, **10 %** and **50 %** of colour values used
- Score: how different the counts of neighbouring values (0/1, 2/3, …) are
- Embedding evens out these pairs, so a **low score** is suspicious
- Threshold 0.0287, chosen on validation

> **Konuşma notu (~30 sn):**
> "Bir PNG'nin renk değerlerinin son bitine gözle görülmeyen veri gizlenebilir. Bunu sınamak için her fotoğraftan üç sürüm ürettik: temiz, yüzde 10 ve yüzde 50 gömülü. Veri gizlenince komşu renk değerlerinin sayıları birbirine yaklaşıyor ve skor düşüyor. Skor, doğrulama verisinde seçtiğimiz eşiğin altındaysa görüntüyü işaretliyoruz."

---

## Slide 4: E4 results

**Visual:** `docs/oguz/e4_results/paired_scores.png`

| Test comparison | Flagged embedded | False alarms on clean | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| 10 % | 4 / 24 | 0 / 24 | 0.583 | 0.597 |
| 50 % | 14 / 24 | 0 / 24 | 0.792 | 0.837 |
| Both | 18 / 48 | 0 / 24 | 0.688 | 0.717 |

- The score fell for **every** photo after embedding
- Photos differ a lot from each other, so one threshold misses many cases
- "Not flagged" does **not** mean "no hidden data"; only this LSB method was tested

> **Konuşma notu (~40 sn):**
> "Grafikte her çizgi bir fotoğraf. Veri gizlenince skor bütün fotoğraflarda düşüyor, yani yöntem etkiyi görüyor. Ama fotoğrafların başlangıç skorları çok farklı olduğu için tek bir eşik hepsini yakalayamıyor. 24 temiz görüntünün hiçbirinde yanlış alarm yok. Yüzde 50 gömmede 24'te 14, yüzde 10'da yalnızca 24'te 4 görüntüyü yakaladık. Bu yüzden uygulama 'gizli veri yok' demiyor, sadece bu yönteme ait bir iz bulunup bulunmadığını söylüyor."

---

## Likely questions

- **Why balanced accuracy?** There are twice as many embedded images as clean ones, so plain accuracy
  would mislead.
- **Why not lower the number of misses by moving the threshold?** That would be tuning on the test set.
- **Does it work on JPEG?** No. The score needs an 8-bit RGB PNG; JPEG input is reported as unsupported.
