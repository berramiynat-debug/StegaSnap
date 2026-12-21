# E1 • YOLO11n doğrulama ve entegrasyon notu

**Cemre Karabulut · Doğrulama · 21 Aralık 2026**

[Resmî test sonuçları](../e1-test/README.md) ayrı raporda yer alıyor. Aşağıdaki ölçümler doğrulama kümesine ait.

## Python 3.11 ile tekrar kontrolü

Oğuz’un `6592c60` kilit dosyasındaki 87 sürüm ayrı ortamda doğrulandı. Python 3.11.9, torch 2.16.0+cpu ve torchvision 0.29.2+cpu ile aynı model yeniden eğitilmeden yüklendi. Eşikler değiştirilmeden her iki yöntem 24 doğrulama fotoğrafında tekrar çalıştırıldı. Python 3.13.5 ve torch 2.15.0+cpu ile elde edilen 48 fotoğraf-yöntem satırı, 52 eşleşme ve hata satırı, 4 sınıf satırı ve 6 kişi satırı birebir aynı çıktı. Bu kontrol sırasında test kümesi tekrar çalıştırılmadı. [Sürüm ve karşılaştırma kaydı](cpu_311.json)

YOLO11n doğrulamada 24 nesnenin tamamını buldu. Deniz’in 28 seçenek arasından seçtiği klasik ayarlar aynı görüntülerde 8 nesneyi doğru buldu. Her iki yöntemin ayarları bu 24 görüntüyle seçildiği için sonuçlar bağımsız test performansını göstermez.

## Veri ve yöntem

| Bölüm | Ekran | Basılı belge | Toplam |
|---|---:|---:|---:|
| Eğitim | 112 | 12 | 124 |
| Doğrulama | 20 | 4 | 24 |
| Test | 24 | 0 | 24 |

172 fotoğrafın etiket kontrolü geçti. Codex, kutular çizilmiş küçük önizlemelerin tamamını taradı. Belirgin bir sınıf hatası görmedi. [20 örneğin tamamı](QA.csv) ikinci bir ekip üyesi tarafından uygun bulundu. Oğuz Çetin 16 örneği, Cemre Karabulut ise Oğuz’un etiketlediği dört örneği onayladı. Oğuz, Berra’nın `email_view_002__berra__03` çekiminde alt kenarın menteşeye biraz indiğini not etti.

[Deniz’in ek kontrolünde](QA_deniz.csv) aynı 20 örneğin tamamı uygun bulundu. Deniz’in kendi dört çekimini Oğuz da kontrol etti. Üç kontrol listesi aynı 20 örneği kapsıyor. Deniz ayrıca `deniz03.jpg` içindeki dokuz karede kapalı TV’lerin etiketlenmediğini doğruladı. Bu kontrolün sonucu CSV’de `invoice_003__deniz__03.jpg` satırında kayıtlı.

[Çağlar’ın ek kontrolünde](QA_caglar.csv) diğer dört üyeye ait 16 örnek kabul edildi. Kendi dört örneğini boş bıraktı. Bu dört örnek Oğuz ve Deniz tarafından onaylanmıştı. Çağlar, dokuz karede kapalı TV’nin etiketlenmediğini ve laptop ekranının etiketlendiğini doğruladı. Berra’nın menteşe notu için düzeltme gerekmediğini belirtti. Etiketler ve deney sonuçları değişmedi.

Ekranda gösterilen belge ekran sınıfında. Kapalı TV kapsam dışında. 76 HEIC görüntüsü yön bilgisi uygulandıktan sonra PNG olarak hazırlandı.

Eğitimde COCO ön eğitimli YOLO11n, 640 piksel, 16 örneklik gruplar, tohum 42 ve 20 turluk erken durdurma sınırı kullanıldı. RTX 3060 üzerinde 100 tur 319 saniye sürdü. Python 3.13.5 kullanıldı, proje hedefi 3.11. PyTorch 2.14.1+cu130 ve ultralytics-opencv-headless 8.4.240 ile AMP kapalı, veri yükleyici işçi sayısı 0 idi. RAM önbelleği aynı tohumla bile tekrar eğitimde farklılıklara yol açabilir.

![Eğitim ve doğrulama kutu kaybı ile mAP eğrileri](training.png)

[100 turun ölçümleri](training.csv) · [Sınıf tablosu](per_class.csv) · [Kişi tablosu](per_owner.csv)

Oğuz veri dondurmasını teyit etti. Beş dalda manifest ve bölünme dosyaları birebir aynı (Git nesneleri `95c1328` ve `0ff62af`). Split v1, tohum 42 ile 43 çekim grubunu ayırıyor. Oğuz’un 40 etiketi eğitim kopyasıyla aynı kutuları içeriyor.

**Test kapsamı** — `employee_badge_008`, `invoice_006` ve `student_form_002` gruplarının her birinde dört fotoğraf var. Bu 12 fotoğrafın şablonu kâğıt için tasarlanmış olsa da fiziksel çekim yüzeyi laptop ekranı. D-G2-3 uyarınca hepsi `screen` olarak etiketlendi. Testteki 24 görüntünün tamamı ekran olduğu için basılı belge duyarlılığı ölçülemez.

## CPU üzerinde doğrulama karşılaştırması

Cemre’nin `dff75e5` tabanlı yerel E1 düzeltmeleriyle Deniz’in `81735d5` sürümündeki klasik dedektör, görüntü yükleyici ve doğrulama ayarları kullanıldı. İki yöntem de aynı 24 görüntüyü hatasız işledi. Aynı sınıftaki kutular IoU ≥ 0,50 ile eşleştirildi. YOLO güven eşiği 0,15–0,70 aralığında 0,05 adımla seçildi. Makro F1 eşitliğinde önce genel kesinlik, ardından daha yüksek eşik tercih edildi. Seçilen eşik 0,70 oldu.

| Yöntem | TP | FP | FN | Kesinlik | Duyarlılık | Makro F1 | Eşleşenlerde ort. IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 24 | 0 | 0 | 1,00 | 1,00 | 1,00 | 0,9580 |
| Klasik, doğrulamada seçilen | 8 | 4 | 16 | 0,6667 | 0,3333 | 0,2581 | 0,7878 |

Klasik yöntemde ekran F1’i 0,5161 oldu. İlk denemede varsayılan ayarlarla 6 doğru tespit ve 0,20 makro F1 elde edilmişti. Dört kâğıt da kaçırıldığı için kâğıt F1’i sıfır oldu. CSV dosyalarındaki `f1_supplementary` ilgili satırın sayımlarından hesaplanır. Yukarıdaki makro F1 iki sınıfın F1 ortalamasıdır.

| Fotoğraf sahibi | YOLO doğru / gerçek | Klasik doğru / gerçek | Klasik yanlış pozitif | YOLO ort. IoU |
|---|---:|---:|---:|---:|
| Çağlar | 4/4 | 0/4 | 0 | 0,9753 |
| Cemre | 4/4 | 4/4 | 0 | 0,9542 |
| Oğuz | 16/16 | 4/16 | 4 | 0,9546 |

Berra ve Deniz’in doğrulama örneği yok. Çağlar’ın dört örneği de kâğıt. Diğerleri ekran. Kişi ve sınıf etkileri bu dağılımla ayrılamaz. Aynı cihaz ve benzer arka planlar farklı ortamlara genelleme konusunda belirsizlik yaratır. Bu doğrulama koşusuna test görüntüleri dahil edilmedi.

## Modelin teslimi

Modeli Git dışında sürümlü dosya olarak saklayın. Paket içindeki `weights/yolo11n_blackglass.pt` ve `configs/validation-selected/yolo_threshold.json` birlikte kullanılmalı. Yenilenen eşik komutuyla aynı doğrulama taraması tekrarlandı. Ölçümler ve eşik değişmedi. Yeni kayıtta bölünme özeti de var.

| Dosya | SHA-256 |
|---|---|
| Model | `1bcfb826171a2085e5bd81af9052b932dda2ef12f259beb84a7d0ded84743e33` |
| Eşik | `9dd7cd0e2af5d134dde833c159a0614a856c4da76621018b2526acce3a6ccf7c` |
| Manifest | `284e7cdaaf0de6bbb8f1074d41d8a679030a8871b534cc21fb5d0fe141c3f8d2` |
| Bölünme | `d9879d248cc5d40c7f362b0343735088224bc1bc93f83ea42c4700d1811af0f6` |

## İlk birleştirme denemesi

Oğuz daha sonra `6592c60` sürümünde ortak paket listesini yayımladı. Aşağıdaki tarihsel çakışma listesi ilk denemeye aittir. Git üzerinde `dff75e5` ile her dal ayrı ayrı karşılaştırıldı. Beş dalın birlikte birleşmesi ayrıca sınanmalı.

| Dal | Çakışma ve öneri |
|---|---|
| Oğuz `00a7085` | Metin çakışması çıkmadı. |
| Çağlar `5b9f364` | `docs/decisions.md` ve `requirements.txt` içindeki onayları ve OCR paketlerini koruyun. |
| Deniz `f478a57` | Aynı iki dosyaya ek olarak `README.md` çakışıyor. Gradio ve OCR bağımlılıklarını koruyun. OpenCV headless sürümünü tek kez tanımlayın. |
| Berra `b4a105f` | Bu üç dosyaya ek olarak `.gitattributes`, `detection/{dataset,labels,train_yolo,yolo}.py`, `eval/e1.py` ve `tests/test_e1.py` çakışıyor. Berra’nın LF kuralını, E3 ile aynı ayarların kullanıldığını denetleyen kontrolleri ve Cemre’nin HEIC, QA, kişi kırılımı, eşik ve ortak çıktı düzenini birlikte koruyun. |

Berra’nın kodunun geçici kopyasında Cemre’nin güncel algılama modülleri, E1 ve E1 testleri denendi. 114 test geçti. Tesseract 5 Türkçe ve İngilizce gerektiren bir test atlandı. İki E3 testi eski `results/e1/test/run_manifest.json` yolunu bekliyor. Berra’nın `test_yolo_cache_and_e1_e3_parity` ve `test_classical_and_e2_e3_use_same_validation_records` testlerinde geçici kökteki `outputs/e1/test/*/run_manifest.json` dosyasını tekil olarak bulması gerekiyor.

Yeni kayıtta YOLO için `config.yolo_conf` ve `inputs.weights.sha256`, klasik yöntem için `config.classical_params` ve `inputs.classical_config.sha256` okunmalı. Oluşan iki örnek kayıttaki değerler E3 kayıtlarıyla ayrıca karşılaştırıldı ve eşleşti. Bu kontrol testlerin geri kalan adımlarını kapsamıyor.

**Windows uyumluluğu** — Deniz’in ayar kaydı, Git’teki LF satır sonlarıyla hesaplanmış etiket özetini içeriyor. Windows kopyasındaki CRLF farklı bir özet üretiyor. 172 özgün Git dosyasını ayrı bir klasöre çıkardık ve yalnızca satır sonlarının değiştiğini doğruladık. Bu dosyalarla etiket, manifest, bölünme ve parametre kontrolleri geçti. Resmî çalıştırmada aynı özgün etiketleri kullanın. Ekipçe `.gitattributes` içine `data/labels/*.txt text eol=lf` eklemeyi değerlendirin.

Etiketler değişirse eğitimi ve eşik seçimini yeniden değerlendirin. E3 ayar uyumunu doğrulayıp birleşik testleri tekrar çalıştırın.

## Ek teknik inceleme · Test sonrası

[Berra’nın ilettiği CSV](QA_berra_codex.csv) aynı 20 örneğe ait. İnceleyen alanı Codex olduğu için bu kayıt insan onayından ayrı tutuldu. 18 kabul, bir düzeltme önerisi ve bir yeniden inceleme isteği var. Kayıt, Deniz’in 03 çekimlerindeki dokuz kapalı TV’nin etiketlenmediğini de bildiriyor.

- `email_view_002__berra__03` için alt kenar menteşeye uzanıyor. Oğuz ve Çağlar küçük taşmayı not ederek kabul etmişti. Codex alt kenarı daraltmayı önerdi.
- `student_form_002__oguz__04` için üst çerçevenin bir kısmı karanlıkta kutu dışında kalıyor olabilir. Orijinal görüntünün parlaklık profilinde kutunun üst kenarından önce koyu bir bant görülüyor. Cemre ve Deniz bu örneği kabul etti. Çağlar aydınlık panelle uyumu ayrıca doğruladı.

İki görüntü de test kümesinde. Resmî sürümün kutuları ve sonuçları korunmuştur. Ekip farklı bir karar verirse gerekçeyi kaydedip yeni etiket sürümünü ayrı tutmalıdır.
