# BLACKGLASS Presentation Slides — Deniz (Classical DIP & Live Demo)

Slide material for Berra to merge into `presentation.pdf` (COMP 4360 Image Processing).
Keep slide bullets short and visual; speaker notes below each slide are for Deniz's presentation.

---

## Slide 1 — Classical DIP Detector (Baseline)

**Visual:** `docs/deniz/figures/classical_stages.png`

- **Rule-based, CPU-only baseline** (no training, no neural network)
- **Step-by-step pipeline:**
  1. Convert to grayscale & Gaussian blur (reduce noise)
  2. Canny edge detection + morphological closing (connect broken edges)
  3. Find convex 4-corner shapes (screens / pages)
  4. Classify via HSV color stats → `screen` vs `paper_document`

> **Konuşma notu (~30 sn):**
> "Ben projenin klasik görüntü işleme dedektörünü ve yerel kullanıcı arayüzünü geliştirdim. İlk olarak yapay zekâ kullanmadan klasik bir baseline kurduk. Görüntüyü griye çeviriyoruz, bulanıklaştırıp gürültüyü azaltıyoruz, Canny ile kenarları bulup morfolojik kapatma ile birleştiriyoruz. Ardından dört köşeli şekilleri yakalayıp renk yoğunluğuna göre ekran mı kâğıt mı olduğuna karar veriyoruz. Şekilde gerçek bir doğrulama fotoğrafında bu adımları görebilirsiniz."

---

## Slide 2 — Classical DIP vs. YOLO11n (E1 Results)

**Data:** `docs/cemre/e1-test/metrics.json` (24 test photos)

| Method | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Classical DIP (frozen) | 0.60 | 0.38 | 0.46 | 0.79 |
| **YOLO11n (`conf=0.70`)** | **1.00** | **1.00** | **1.00** | **0.97** |

- **Strength:** Tight boxes (`IoU = 0.79`) when all 4 corners are clearly visible
- **Limitation:** Glare, steep angles, and cropped edges break the 4-corner assumption → **YOLO11n selected as main detector**

> **Konuşma notu (~30 sn):**
> "Test setindeki 24 fotoğrafta klasik yöntemi YOLO11n ile karşılaştırdık. Klasik yöntem dört köşenin net göründüğü çekimlerde kutuyu oldukça iyi çiziyor — ortalama IoU 0.79. Ancak eğik açılar, parlama ve kenardan kesilen çekimlerde dörtgen bozulduğu için recall 0.38'de kaldı. YOLO11n ise 24'te 24 tespit yaptı; bu yüzden sistemde ana dedektör olarak YOLO11n'i seçtik."

---

## Slide 3 — Local Privacy-First Gradio App

- **100% local (`127.0.0.1`)** — no cloud upload, no telemetry
- **Simple 4-step workflow:**
  1. **Upload** → original PNG bytes scored for LSB signal (E4) *before* any edit
  2. **Detect** → `photo` mode (YOLO / Classical) or `screenshot` mode (full screen)
  3. **OCR & Select** → pick sensitive lines/regions (or draw a manual box)
  4. **Redact & Verify** → opaque mask → clean PNG export → re-OCR check

> **Konuşma notu (~30 sn):**
> "Tüm modülleri tek bir yerel Gradio arayüzünde birleştirdik. Uygulama sadece bilgisayar içinde çalışıyor, dışarıya veri göndermiyor. Kullanıcı görüntüyü yüklediğinde önce ham dosya üzerinden PNG steganografi kontrolü yapılıyor. Sonra tespit ve OCR çalışıyor; kullanıcı gizlemek istediği satırları seçip karartıyor. Son adımda metadata'sız temiz bir PNG indiriliyor ve tekrar OCR çalıştırılarak yazının gerçekten okunmadığı doğrulanıyor."

---

## Slide 4 — Live Demo (Photo & Screenshot)

**Visuals:**
- `docs/deniz/demo/demo_val_screenshot_chain.png` (PNG screenshot + E4 score `No LSB signal flagged`)
- `docs/deniz/demo/demo_val_photo_yolo_chain.png` (Real photo → YOLO11n `conf=0.70` → OCR → 3 sensitive rows masked, 0 readable on re-OCR)

- **Screenshot:** Three masked lines. The verification engine completed, but token matches
  triggered a review warning. The archived run selected l000/l035/l036 out of 50 lines.
  The later 33-line run selected l000/l001/l002. These are different selections.
- **Real photo (YOLO11n):** Screen detected → HR table rows read → 3 sensitive rows masked → re-OCR verified (`ok`, 0 targets readable)

> **Konuşma notu (~45 sn):**
> "Burada sistemin hem gerçek bir fotoğraf hem de bir ekran görüntüsü üzerindeki uçtan uca çıktısını görüyorsunuz. Solda ekran tespiti, ortada OCR'ın çıkardığı satırlar, sağda ise seçilen hassas bilgilerin karartılıp yeniden OCR ile doğrulandığı son hali var. Ekran görüntüsü PNG olduğu için üstte E4 steganografi kontrolünün de 'No LSB signal flagged' sonucunu verdiğini görebiliyoruz. Teşekkürler."
