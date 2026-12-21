# E1 · Resmî test sonuçları

**YOLO11n 24 ekranın tamamını buldu. Klasik yöntem 9 ekranı buldu.** İki yöntem de aynı 24 fotoğrafı CPU üzerinde hatasız işledi. Bu sonuç yalnızca ekran tespiti için yorumlanabilir.

![24 ekran için iki yöntemin eşleşme sayıları](comparison.png)

| Yöntem | Doğru | Yanlış pozitif | Kaçırılan | Kesinlik | Duyarlılık | Genel F1 | Eşleşenlerde ortalama IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 24 | 0 | 0 | 1,0000 | 1,0000 | 1,0000 | 0,9654 |
| Klasik | 9 | 6 | 15 | 0,6000 | 0,3750 | 0,4615 | 0,7856 |

Eşleşme için aynı sınıf ve en az 0,50 IoU arandı. Klasik yöntemin 15 kaçırmasının 9’unda hiç tahmin yoktu. Altısında tek tahmin eşleşmedi. Bunların beşi ekran, biri kâğıt tahminiydi. Dört `invoice_006` çekiminde de ekran kutusu eşleşmedi. `hr_table_001__caglar__04` çekiminde ekran kâğıt olarak sınıflandırıldı.

Ekran sınıfı F1 değeri YOLO için 1,0000 ve klasik yöntem için 0,4737 oldu. Tablodaki genel F1 tüm tahminleri içerir. Klasik yöntemin hatalı kâğıt tahmini genel kesinliği düşürür. Kâğıt sınıfında gerçek örnek olmadığı için duyarlılık hesaplanamaz. İki sınıfı da içeren doğrulamadaki makro F1 ile bu tablodaki genel F1 farklı ölçümlerdir.

| Fotoğraf sahibi | Görüntü | YOLO doğru | Klasik doğru | Klasik yanlış pozitif |
|---|---:|---:|---:|---:|
| Berra | 4 | 4 | 0 | 0 |
| Çağlar | 4 | 4 | 1 | 2 |
| Cemre | 8 | 8 | 3 | 4 |
| Oğuz | 8 | 8 | 5 | 0 |

Deniz’in fotoğrafları yalnızca eğitimde. Altı çekim grubunda dörder fotoğraf var. Testteki 12 belge şablonu laptop ekranından çekildi ve D-G2-3 uyarınca ekran olarak etiketlendi. Aynı cihaz ve ortamların bölümler arasında tekrarlanması ve az sayıdaki grup, yeni cihazlara ve ortamlara genelleme konusunda belirsizlik yaratır.

## Deney kaydı

Tek test çalıştırması `20261220T215211Z_6b5f48b` için veri ve ayarlar önceden sabitlendi. Sonuçlara göre ayar değişikliği yapılmadı. Çalışma ortamı Windows, Python 3.13.5, torch 2.15.0+cpu ve torchvision 0.29.2+cpu idi. GPU yalnızca eğitimde kullanıldı.

- Cemre’nin `6b5f48b` sürümü ile Deniz’in `81735d5` sürümündeki `blackglass/imaging.py`, `blackglass/detection/classical.py` ve `configs/validation-selected/classical_detection.json` ayrı bir çalışma kopyasında kullanıldı. YOLO güven eşiği 0,70 idi. Model özeti ve eğitim ayrıntıları [doğrulama raporunda](../e1-validation/README.md).
- [Sabit test listesi](cohort.csv) 24 görüntünün ve Git’teki özgün LF etiketlerinin SHA-256 değerlerini içerir. Klasik ayar kaydının doğrulanması için doğrulama etiketleri de aynı LF biçiminde gerekir.
- [Çalışma kaydında](run_manifest.json) yerel dosya yolları proje köküne göre düzenlendi ve kullanılan ek kaynak sürümleri belirtildi. Özgün kayıt ve fotoğraf içeren bindirmeler yerel klasörde saklandı.
- [Ölçümler](metrics.json) · [Kişi](per_owner.csv) · [Sınıf](per_class.csv) · [Fotoğraf](per_sample.csv) · [Kutu eşleşmeleri](matches.csv)
