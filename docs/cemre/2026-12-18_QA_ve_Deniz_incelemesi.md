# Cemre Karabulut · 18 Aralık 2026 · 20 Aralık güncellemesi

Bu çalışma Codex tarafından Cemre'nin isteğiyle hazırlandı. İkinci ekip üyesinin görsel onayı bekleniyor.

## Veri ve etiket teslimi

Split v1 için 40 HEIC dosyasının SHA-256 değeri ve yönlendirme sonrası boyutları manifestle eşleşti. Her görüntüde laptop paneli çerçeve dahil, klavye hariç işaretlendi. 40 etiketin tamamı sınıf 0. Kişisel QA geçti. Bu kontrol çekim protokolüne uygunluğu tek başına doğrulamaz.

| Şablon | Bölüm | Adet | Durum |
|---|---|---:|---|
| email_view_003, email_view_008, hr_table_005, profile_settings_002 | train | 16 | Ekran |
| profile_settings_007 | val | 4 | Ekran, 28 hedef satır |
| employee_badge_003, invoice_001, student_form_004 | train | 12 | Kâğıt yerine ekran |
| employee_badge_008, invoice_006 | test | 8 | Kâğıt yerine ekran, 32 hedef satır |

Cemre'nin aktardığı grup kararına göre ekrandan çekimler kabul edildi. Bu 20 görüntü için yeniden çekim gerekmiyor. Ekranda belge gösterilse bile görünen ortam ekran olarak etiketlendi. Dondurulmuş manifest ve split v1 değişmedi.

Cemre Karabulut 12 fotoğraftaki 60 satırı doğruladı. Kişisel dosyalarda 28 validation ve 32 test satırı var. Her kayıtta doğrulayan kişi ve D-G2-2 biçimindeki özgün satır kimliği yer alıyor. Çağlar'ın 5b9f364 sürümündeki `read_targets` ve `check_cohort` ile Cemre kapsamı doğrulandı. Eğik fatura çekiminde (invoice_006__cemre__02) eksenlere paralel kutular bitişik satırların bir kısmını içeriyor. İkinci incelemede bu örneğe dikkat edilmeli.

## Görsel etiket kontrolü

Aşağıdaki örneklerde orijinal fotoğrafın SHA-256 değeri manifestle karşılaştırıldı. EXIF yönü düzeltilen görüntülere YOLO kutuları çizilerek kontrol edildi.

| Kaynak | Örnekler | Gözlem |
|---|---|---|
| Çağlar, ilk inceleme | invoice_002__02, employee_badge_004__01, profile_settings_003__04, hr_table_001__03 | İki basılı belge ve iki ekran kutusu görünür hedefle uyumlu. |
| Çağlar, 5b9f364 | email_view_004__02, hr_table_001__01, hr_table_006__01, profile_settings_003__01, profile_settings_008__01 | Beş karanlık karede çerçeve seçilemiyor. Kutular aydınlık paneli izliyor. Kılavuzla uyumlu. |
| Berra, bcf5db7 | email_view_002__01, email_view_007__02, hr_table_004__03, profile_settings_001__04 | Dört ekran kutusu görünür sınırlarla uyumlu. Yakın çekimlerde panel görüntü kenarına dayanıyor. |

Örnek adlarında kişi eki kısaltıldı. İkinci insan incelemecinin onayı bekleniyor. Deniz ve Oğuz'un kutuları teslim edildiğinde görsel inceleme genişletilmeli. Deniz'in 03 çekimlerinde kapalı arka plan televizyonu etiket kapsamı dışında.

## Deniz'in dalına ilişkin çapraz inceleme

İlk incelemede a4fdc25 sürümünde üç uyum sorunu belirlenmişti. 20 Aralık'ta bbe5e1c sürümündeki `blackglass/app.py` kodu yeniden incelendi.

- **YOLO eşiği** artık E1 ile aynı `configs/validation-selected/yolo_threshold.json` yolundan okunuyor.
- **Ayar kaynağı** için doğrulama kümesinde seçim kontrolü ve geliştirme varsayılanı uyarısı var. E1, resmî testte gerçek ağırlık ve manifest hash'lerini ayrıca karşılaştırıyor.
- **Yeni fotoğraf** için manuel kutu alanlarının dördü de artık `ALL_OUTPUTS` listesinde. Birleşik arayüzde iki fotoğraf arasında geçişle davranış ayrıca sınanmalı.

Bu kontrol kaynak kodu üzerinden yapıldı. Başka üyelerin dosyaları değiştirilmedi.

## Rapor için yöntem taslağı

E1'de klasik görüntü işleme ve YOLO11n, aynı EXIF yönü düzeltilmiş RGB fotoğraf üzerinde karşılaştırılacak. Ekran görüntüleri kapsam dışında. Tahminler aynı sınıftaki gerçek kutulara IoU en az 0,50 olduğunda en yüksek IoU'dan başlayarak bire bir eşlenecek. YOLO güven eşiği validation kümesinde makro F1, ardından genel kesinlik ve daha yüksek eşik sırasıyla seçilecek. Test aşamasında her iki yöntemin ayarları sabit tutulacak. Kesinlik, duyarlılık, ortalama IoU ve başarısız örnekler raporlanacak. Henüz gerçek eğitim veya test ölçümü yok.

Aynı cihaz ve ortamın farklı bölümlerde tekrarlanması genellemeyi sınırlıyor. Çağlar’ın veri denetimi bölümler arasında 20 benzer çift buldu. E1 her dedektör için kişi bazında sonuçları ve hata sayılarını da verecek. Testte basılı kâğıt örneği bulunmadığı için paper_document sınıfının test başarımı değerlendirilemez.
