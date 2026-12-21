# Cemre Karabulut · E1 sunum bölümü

## 1. Ekran ve basılı belgeyi nasıl ayırdık?

Görsel olarak [eğitim eğrilerini](e1-validation/training.png) kullan. Ekranda gösterilen faturanın neden ekran sayıldığını anlat.

> Bir faturayı bilgisayardan çektiğimizde modelin bulmasını istediğimiz yüzey bilgisayarın ekranı. Bu yüzden sınıfı belgenin içeriğine göre değil, çekilen fiziksel yüzeye göre belirledik. Aynı şablonun çekimlerini birlikte tutarak 172 fotoğrafı üçe ayırdık. YOLO11n’i 124 fotoğrafla eğittik. Ayrı 24 fotoğrafta YOLO için 12 güven eşiğini, klasik yöntemde 28 ayarı karşılaştırdık. YOLO için 0,70 eşiğini seçtik.

## 2. İki yöntem nerede ayrıştı?

[Karşılaştırma grafiğini](e1-test/comparison.png) göster. Grafikteki turuncu ve gri bölümlerin farkını açıkla.

> Testte her fotoğrafta bir ekran vardı. Bir tahminin doğru olması için hem sınıfın tutmasını hem de tahmin kutusuyla gerçek kutunun kesişim alanının birleşim alanına oranının en az yüzde 50 olmasını istedik. YOLO 24 ekranın tamamını buldu. Klasik yöntem dokuzunu buldu. Dokuz fotoğrafta hiç kutu üretmedi, altısında ise ürettiği kutu doğru eşleşmedi.

## 3. Demo ve sınırlama

[Çevrimdışı demoyu](demo.html) klasör yapısını koruyarak tarayıcıda aç. “24 fotoğrafı tek tek karşılaştır” bölümünü genişlet ve `hr_table_001 · 04` satırını göster. Demo, kaydedilmiş deney sonuçlarını okuyan sabit bir tablodur. Canlı model çalıştırmaz.

> Bu örnekte klasik yöntem ekranı kâğıt sanıyor. Böylece bir yanlış pozitif ve bir kaçırılmış ekran oluşuyor. YOLO’nun aynı örnekteki kutu örtüşmesi yaklaşık yüzde 98. Ancak testte gerçek basılı belge yoktu. Bu nedenle kâğıtları ne kadar iyi bulduğumuzu söyleyemiyoruz. Yeni bir değerlendirmede farklı cihaz ve mekânlarla birlikte gerçek basılı belgelere de yer vermeliyiz.

**Soru gelirse** 0,70 modelin tahminlerini süzen güven eşiği, 0,50 ise doğruluğu değerlendirirken kullanılan IoU eşiğidir. Ortalama IoU yalnızca eşleşen kutular üzerinden hesaplanır. İki yöntemde bu sayı sırasıyla 24 ve 9’dur.
