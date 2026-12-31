# 08 — Owned Real-Photo Data Collection Protocol (4-Person Shoot Guide)

> **%100 ticari temiz (Play Store / reklam uyumlu), çok-telefonlu ve sıfır-sızıntılı gerçek veri toplama rehberi.**
> Bu protokol, `OpenImages V7` / `SmartDoc-QA` / `CORD-v2` denetiminde görülen gürültü ve negatif sızıntısı sorunlarını tamamen ortadan kaldırmak için FairScan'in gerçek telefon fotoğrafı yaklaşımını 4 farklı kişi/cihazla ölçeklendirir.

---

## 1. Amaç & Hedef Sayılar

Tek bir beyaz masa ve birkaç kitapla çekim yapmak `domain overfitting` üretir. **4 farklı kişi × farklı telefonlar (Android + iPhone, farklı sensör/çözünürlük/`4:3`–`16:9` oranları) × farklı ortam, zemin ve ışıklar** ile çekilen temiz veri, internetten kazınan 20.000 karışık fotoğraftan kat kat üstün sonuç verir.

| Seviye | Pozitif (Belge / Kitap) | Temiz Negatif (Sıfır Kağıt) | Toplam | Kişi Başı (4 Kişi) |
|---|---:|---:|---:|---:|
| **Minimum sağlam ticari v2** | `2.000` | `500` | **`2.500`** | ~500 poz + ~125 neg |
| **Altın hedef (FairScan-üstü)** | **`3.200`** | **`800`** | **`4.000`** | **~800 poz + ~200 neg** |

- **Kişi & oturum bazlı ayrım (zorunlu):** Her kişinin fotoğraflarını kendi klasöründe tut (`kisi1_pos/`, `kisi1_neg/`, `kisi2_pos/`, ...). Değerlendirmede belirli kitap/oturum veya kişi **mühürlü test split'i** (~%35) olarak ayrılır ve eğitime asla sokulmaz.
- **Çeşitlilik > Ham adet:** Aynı sayfadan 5–10 kare yerine her 3–4 karede sayfayı, zemini, açıyı veya ışığı değiştirin.

---

## 2. Kritik ML & Maskeleme Kuralları

### 2.1 Yarım / Köşesi Kadraj Dışı Belge **ASLA** `neg/` Klasörüne Konmaz
- Yarısı kadrajda görünen gerçek yazılı kağıdı `negatif (0)` olarak etiketlemek modelin kafasını karıştırır; aynı kağıt dokusu bir karede `1`, köşesi 2 cm dışarı taşan karede `0` olursa canlı vizörde titreme ve yakın çekim reddi oluşur.
- **Doğru görev ayrımı:**
  - **Model:** Görünen kağıt kısmını yine **pozitif** maskeler (`is_doc = 1`).
  - **Uygulama (`FrameAnalyzer.kt`):** Çıkan dörtgenin kenarları ekran sınırına yapışıksa otomatik çekimi **geometri kapısı** durdurur (*"Biraz uzaklaşın, 4 köşe görünmeli"*).
- `neg/` klasörü **%100 sıfır kağıt/kitap/fiş/defter** içermelidir.

### 2.2 Tek Sayfa + Komşu Şerit vs Çift Sayfa Spread
| Kadraj Tipi | İstenen Maske (`1`) | Arka Plan (`0`) |
|---|---|---|
| **Tek sayfa odaklı** (hedef sayfa tam kadrajda, yanda komşu sayfanın ince şeridi veya spiral teli görünüyor) | **Sadece tam hedef sayfa** | Yandaki kesik komşu sayfa şeridi + spiral + masa |
| **Çift sayfa ortalı** (açık kitabın sol ve sağ sayfası birlikte kadrajda) | **İki sayfa birden (tam spread)** | Masa / yatak / el / dış çevre |

### 2.3 `SAM 2.1`'in Komşu Sayfa Şeridini Yutmasını Engelleme
- Tek sayfa çekimlerinde `SAM 2.1`'e yalnızca kaba kutu verilirse komşu şeridi de yutabilir.
- **Çözüm:**
  1. Ana sayfa kutusunun **hemen dışına — sırt/spiral çizgisinin öbür yanındaki komşu şeridin üstüne `label=0` (hariç tut) negatif noktalar** verilir; `SAM 2.1` bu sınırda durur.
  2. Her pozitif karede **`SAM 2.1` (`0°/180°` eşdeğerlik)** çıktısı mevcut **`Stage-2 640`** maskesiyle çarpıştırılır.
  3. İki modelin anlaşamadığı kareler (`IoU < 0.90`) otomatik olarak **yerel 1-tık görsel onay ekranına** düşer (sadece ~%5–10'luk zor kareler).

---

## 3. Kategori Dağılım Tabloları

### 3.1 Pozitif Senaryolar (`%100` — Hedef ~3.200 Kare)

| # | Kategori | Oran | ~Adet (3.200'de) | Neye Dikkat Edilmeli? |
|---|---|---:|---:|---|
| 1 | **Tek sayfa kitap + komşu sayfa şeridi / spiral** | `%18` | ~580 | Hedef sayfanın 4 köşesi tam içeride; yanda öteki sayfanın %5–25 şeridi veya spiral teli görünsün. |
| 2 | **Açık çift sayfa kitap (spread)** | `%15` | ~480 | Ortadan kıvrık cilt, gölgeli orta oluk, kalın kitapta alttaki yelpaze sayfalar (fanned edges) görünsün. |
| 3 | **Düz A4 / ödev / sınav / ders notu / fatura** | `%15` | ~480 | Hem temiz düz hem hafif buruşuk/katlanmış kağıtlar. |
| 4 | **Defter & kurşun/tükenmez el yazısı** | `%12` | ~380 | Kareli, çizgili, noktalı, spiralli/dikişli defterler. |
| 5 | **Beyaz / açık zemin üstünde beyaz kağıt** | `%10` | ~320 | **En zor vaka!** Beyaz masa, beyaz çarşaf/örtü üstünde beyaz sayfa + hafif gölge. |
| 6 | **Koyu / renkli / parlak kitap kapakları** | `%10` | ~320 | Siyah/lacivert/bordo/resimli kapaklar, üzerinde lamba/pencere yansıması (glare) varken. |
| 7 | **Belge + yanında dikkat dağıtıcı nesne** | `%10` | ~320 | **Çok değerli!** Belgenin hemen yanında **laptop, telefon, klavye, kupa, kalemlik, başka bir kitap/kağıt** olsun. |
| 8 | **Fiş / küçük kart / renkli kağıt / el tutuşu** | `%10` | ~320 | Market fişi, küçük not kağıdı, parmak/el sayfa kenarını tutarken, sert telefon/kol gölgesi düşerken. |

### 3.2 Zor Negatif Senaryolar (`%100` — Hedef ~800 Kare, **SIFIR KAĞIT/KİTAP!**)

| # | Negatif Kategori | Oran | ~Adet (800'de) | Neye Dikkat Edilmeli? |
|---|---|---:|---:|---|
| 1 | **Ekranlar (EN KRİTİK!)** | `%35` | ~280 | **İçinde beyaz PDF / Word / metin / slayt açık** laptop, monitör, tablet, telefon ve TV ekranları! |
| 2 | **Boş & eşyalı masalar** | `%25` | ~200 | Boş beyaz/ahşap/cam masa; üstünde klavye, mouse, kupa, çorap, kutu, kalemlik, kulaklık (kağıtsız!). |
| 3 | **Oda / mobilya / zemin** | `%25` | ~200 | Yatak, koltuk, halı, açık dolap, çekmece, mutfak tezgahı, duvar/tablo/çerçeve. |
| 4 | **Uzaktan kitaplık rafı & dikdörtgen tuzaklar** | `%15` | ~120 | Kitap sırtı dizili raf, fayans/parke, pencere, karton/ambalaj kutusu, tabak/tepsi. |

---

## 4. Kuzenler İçin 5 Turluk Yönetmen Rehberi (~30 dk = ~1.000 Foto)

Teknik kural veya yüzde anlatmaya gerek yok — **bir kişi yönetmen olur**, herkes sırayla 5 kısa tur oynar.

**Başta söylenecek TEK 2 kural:**
1. *"Çektiğin kağıdın/kitabın 4 köşesi de ekranda görünsün, kenarlarda biraz masa/yatak kalsın."*
2. *"Aynı yerden 2 kere çekme — her fotoda ya sayfayı çevir, ya telefonu biraz eğ/yan tut, ya da başka bir yere koy!"*

| Tur | Adı | Süre | Kişi Başı | Klasör | Komut |
|---|---|---:|---:|---|---|
| **1** | **Kağıtsız / Ekran Avı** | ~5 dk | ~40–50 | `neg/` | *"İlk 5 dakika HİÇ kağıt-kitap çekmiyoruz! Laptop, tablet, telefon, TV ekranı (özellikle üstünde beyaz yazı/PDF açıkken!), boş masa, klavye, koltuk, halı, açık dolap, kutu çekin — ama fotoğrafta TEK BİR KAĞIT BİLE OLMASIN!"* |
| **2** | **Kitap & Defter Gezisi** | ~10 dk | ~80–100 | `pos/` | *"3–4 farklı kitap + 1–2 defter alın. Masaya, yatağa, halıya, koltuğa koyun: bazen tek sayfayı tam çek (öteki sayfanın ucu kenarda azıcık görünebilir), bazen iki sayfayı birden açık çek, bazen kapağını kapatıp kapağını çek! Her 3–4 fotoda sayfayı çevirip yer değiştirin."* |
| **3** | **Işık & Beyaz Masa Oyunu** | ~5 dk | ~40–50 | `pos/` | *"Oda ışığını açıp kapatın, pencere önüne gidin, bir elinizle sayfa kenarını tutun, gölgeniz biraz kağıda düşsün — bir de beyaz kağıdı beyaz masa veya beyaz örtüye koyup çekin!"* |
| **4** | **Dağınık Masa** | ~5 dk | ~40–50 | `pos/` | *"Defteri/kağıdı laptopun, klavyenin, telefonun, kalemliğin ya da başka bir kitabın hemen yanına koyup çekin — asıl çektiğiniz sayfa ortada ve 4 köşesi görünür olsun!"* |
| **5** | **Fiş, A4 & Yan Telefon** | ~5 dk | ~30–40 | `pos/` | *"A4 kağıt, market fişi, küçük not kağıdı, hafif katlanmış/buruşuk kağıt çekin — yarısında telefonu yan (yatay) çevirerek çekin!"* |

- **Öneri:** Tek tek **fotoğraf** çekin (video değil — hareket bulanıklığı ve düşük keskinlik yapar).
- **Tur 1'i en başta yapmak** galeri sıralamasında negatifleri en başta toplu tutar; ayırması 10 saniye sürer.
- 2–3 farklı günde/saatte (gündüz pencere ışığı + akşam sarı lamba, farklı kitaplarla) tekrarlanınca **~2.500–3.500 temiz, 4 telefonlu** veri setine rahatça ulaşılır.

---

## 5. Kayıpsız Aktarım (Android & iOS) ve Gizlilik

- **WhatsApp normal gönderim YASAK:** Çözünürlüğü sıkıştırır ve EXIF döndürme bilgisini bozar. (Mecbur kalınırsa yalnızca *"Belge / Document"* olarak gönderilmeli.)
- **Android → PC:** `adb pull` veya **LocalSend** (PC'de kurulu!) / Quick Share / USB kablo.
- **iOS (iPhone) → Windows PC:**
  1. **LocalSend — Birincil / en pratik (PC'de zaten kurulu!):** Aynı Wi-Fi'da sıfır sıkıştırmayla doğrudan hedef klasöre (`kisiX_neg/` / `kisiX_pos/`) gönder. (`.HEIC` dosyaları Python'da `pillow-heif` ile kayıpsız açılır.)
  2. **USB kablo (yedek):** iPhone'da **`Ayarlar → Fotoğraflar → MAC VEYA PC'YE AKTAR → "Orijinalleri Tut"`** seç → USB bağla → *"Güven"* → `Apple iPhone\Internal Storage\DCIM\` içinden kopyala.
  3. **Uygulama kurmadan (yedek):** Çekim günü PC'de yerel mini Wi-Fi yükleme sayfası açılıp Safari'den doğrudan `kisiX_neg/` ve `kisiX_pos/` klasörlerine yükleme yapılabilir.
- **Hedef klasör düzeni (git-ignored!):**
  ```text
  data_private/owned_shoot_v2/
    kisi1_neg/  kisi1_pos/
    kisi2_neg/  kisi2_pos/
    kisi3_neg/  kisi3_pos/
    kisi4_neg/  kisi4_pos/
  ```
- **Gizlilik kuralı:** Kimlik, kredi kartı, şifre, kişisel/tıbbi fatura çekilmez. Bu klasör asla git'e commitlenmez veya herkese açık repolara/HF'ye yüklenmez.

---

## 6. Çekim Sonrası Otomatik İşleme & Zorunlu Görsel QC Kapısı

1. **PC ön-temizlik:** `.HEIC` → kayıpsız RGB, EXIF yön düzeltme, aşırı bulanık kare (`Laplacian variance`) ve neredeyse kopya kare (`perceptual hash`) eleme.
2. **Toplu VLM denetimi (`vLLM` batch'li, sabit `768×768`, 10× hızlı):** Otomatik alt-sınıf etiketi (`single_page_sliver`, `open_spread`, `flat_doc`, `notebook`, `white_on_white`, `dark_cover`, `distractor_pos`, `receipt_hand`, `clean_neg`, `reject`) + **`neg/` klasöründe kağıt/kitap unutulmuş kareleri otomatik veto etme**.
3. **Çift model maskeleme:** `Stage-2 640` + `SAM 2.1 Hiera Large` (`0°/180°` eşdeğerlik + komşu şeride `label=0` negatif nokta). `IoU >= 0.90` uzlaşanlar otomatik Altın Set'e, uyuşmayan ~%5–10'luk zor kareler yerel 1-tık görsel onay ekranına düşer.
4. **ZORUNLU GÖRSEL QC KAPISI (GPU Harcamadan Önce!):**
   - `real_commercial_640.tar` dersinden sonra **her alt-kaynaktan en az 20 rastgele örneği yerel olarak indirip gözle kontrol edip onaylamadan** tek 1 Colab GPU eğitim kredisi harcanmayacaktır.
   - Eğitim sonrası her aday model mutlaka `eval/run_field_regressions.py`, tüm `corpus_owner` fotoğrafları ve mühürlü yeni kişi/oturum test split'inde fotoğraf bazlı regresyon raporuyla değerlendirilir.
