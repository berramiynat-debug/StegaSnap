# BLACKGLASS – Kurgusal Şablon Üreticisi

COMP 4360 final projesi için **sahte kişisel veri içeren** ekran ve belge şablonları üretir.
Ekip bu şablonları ekranda açıp veya yazdırıp fotoğraflar. Bu fotoğraflar E1–E3 veri setini oluşturur.

Her şablonun **tam ground truth'u** otomatik üretilir: her satırın metni, piksel koordinatları ve
hassas alanları (isim, T.C. no, e-posta, telefon, adres). Böylece elle transkripsiyon yükü büyük ölçüde kalkar.

## Kurulum

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
# Varsayılan: 6 şablon tipi × 5 varyant = 30 görsel, seed 42
python make_templates.py --out templates_out

# Daha fazla varyant + bbox kontrol görselleri
python make_templates.py --out templates_out --per-template 8 --debug-overlay

# Sadece belirli tipler
python make_templates.py --out templates_out --types email_view,student_form
```

Aynı `--seed` ve `--per-template` ile çalıştırınca **birebir aynı görseller** üretilir (sha256'lar aynı).
Doğum tarihleri bilgisayarın tarihine değil `--today` değerine göre hesaplanır (varsayılan `2026-12-08`, dondurulan set).

**Final set (ekiple paylaşılacak olan):**

```bash
python make_templates.py --out templates_out --per-template 8 --debug-overlay --overwrite
```

Script, içinde önceki çıktı olan bir klasöre yazmayı reddeder. Eski ve yeni dosyalar karışmasın diye
ya `--overwrite` verin (eski çıktıyı siler) ya da farklı bir `--out` klasörü seçin.

## Şablon tipleri

| Tip | Tür | Boyut | İçerik |
|---|---|---|---|
| `email_view` | screen | 1920×1080 | E-posta istemcisi: gelen kutusu + açık ileti (isim, T.C., telefon, adres) |
| `hr_table` | screen | 1920×1080 | İK personel tablosu: 13 satır isim/e-posta/telefon/T.C. |
| `profile_settings` | screen | 1920×1080 | Hesap ayarları formu (açık/koyu tema rastgele) |
| `student_form` | paper | A4 @ 200 dpi | Öğrenci bilgi formu + acil durum kişisi |
| `invoice` | paper | A4 @ 200 dpi | Fatura: müşteri bilgileri + kalem tablosu |
| `employee_badge` | paper | 85.6×54 mm @ 300 dpi | Personel kartı |

## Çıktı yapısı

```
templates_out/
  screens/<id>.png             -> ekranda tam ekran açıp fotoğraflayın
  papers/<id>.png              -> tek tek görüntüleme için
  print/papers_for_print.pdf   -> yazdırılacak tüm kağıt şablonlar (kartlar gerçek boyutta, sayfa başına 8)
  ground_truth/<id>.json       -> satırlar, bbox'lar, hassas hedefler
  debug/<id>.png               -> (--debug-overlay) mavi = satır, kırmızı = hassas hedef
  templates_manifest.csv       -> şablon başına sha256, seed, satır/hedef sayıları
```

### Ground truth formatı

```json
{
  "template_id": "email_view_001",
  "kind": "screen",
  "lines": [
    {
      "line_id": 42,
      "text": "T.C. Kimlik No: 41984406387",
      "bbox": [820, 538, 1212, 556],
      "targets": [{"field": "tc_no", "text": "41984406387", "bbox": [1050, 538, 1212, 556]}]
    }
  ]
}
```

- `bbox` PNG'nin piksel koordinatlarıdır (`[x1, y1, x2, y2]`, sol üst köşe orijin).
  **Fotoğraflarda koordinatlar değişir**, bunlar sadece orijinal PNG/screenshot için geçerlidir.
- `text` ise fotoğraflarda da aynıdır, yani transkripsiyon için doğrudan kullanılabilir.
- `targets` boş olmayan satırlar, redaction ve E3 için hedef satırlardır.

## Fotoğraf çekerken

- Her şablonun alt köşesinde **`ID: <template_id>`** yazıyor. Fotoğrafın hangi şablona ait olduğu buradan anlaşılır.
- Ekran şablonları: PNG'yi laptop/monitör/telefonda **tam ekran** açın (Windows Fotoğraflar → F11, macOS Önizleme → ⌃⌘F).
- Kağıt şablonlar: `print/papers_for_print.pdf` dosyasını **%100 ölçekle** (sayfaya sığdırmadan) yazdırın.
- Çeşitlilik: farklı açı, mesafe, ışık, yansıma, arka plan, cihaz.
- **Capture group:** Aynı şablon varyantının (ör. `invoice_003`) farklı açılardan çekilen bütün fotoğrafları
  **tek bir capture group**'tur ve split'te birlikte kalmalıdır.

## Verilerin kurgusallığı

- E-postalar yalnızca ayrılmış `example.com/.org/.net` alan adlarını kullanır.
- T.C. numaraları 11 hanelidir ama **kontrol hanesi bilerek geçersizdir**. Gerçek bir kişiye ait olamaz.
- Telefonlar `0xx` ile başlayan, abonelere atanmayan bir blokta üretilir.
- Kurum ve şirket adları uydurmadır. Her görselde "ÖRNEK · KURGUSAL VERİ" etiketi vardır.
