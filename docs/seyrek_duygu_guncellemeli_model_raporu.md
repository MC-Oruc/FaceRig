# Seyrek Duygu Güncellemeli Face Rig Model Raporu

## 1. Amaç

Bu modelin amacı, NPC yüz ifadesini yalnızca tek karelik duygu tahmini olarak üretmek değildir.

İstenen sistem şudur:

```text
Belirsiz aralıklarla gelen duygu bilgisi
+ modelin bir önceki yüz durumu
+ zaman bilgisi
→ yeni yüz blendshape durumu
```

Model, yeni duygu girdisi gelmediği aralıklarda da yüz durumunu devam ettirmelidir.

Temel hedef:

```text
NPC yüzü, seyrek gelen duygu komutları arasında donuk kalmadan,
son verilen duygu ile tutarlı bir yüz animasyonu üretmelidir.
```

---

## 2. Gerçek Dünya Kullanımı

Gerçek kullanımda duygu güncellemeleri düzenli zaman aralıklarıyla gelmeyebilir.

Beklenen akış:

```text
t = 0s      yeni duygu girdisi gelir
t = 0-45s   model aynı duygu durumunu temel alarak yüz üretmeye devam eder
t = 45s     yeni duygu girdisi gelir
t = 45-90s  model yeni duygu durumuna göre devam eder
```

Güncelleme aralığı:

```text
çoğunlukla: 1 dakikadan az
üst sınır:  2 dakikayı aşmayacak gibi
```

Bu yüzden model yalnızca kısa sekanslar için değil, uzun duygu boşlukları için de davranış öğrenmelidir.

---

## 3. Girdi Kavramları

Model iki farklı bilgi türünü ayırt etmelidir.

### 3.1. Dış Duygu Girdisi

Dış sistemden gelen komuttur.

Örnek:

```text
emotion_type  = happy
emotion_value = 0.72
```

Bu bilgi model için hedef niyeti temsil eder.

Yani:

```text
Yüz hangi duygu durumuna bağlı kalarak devam etmeli?
```

### 3.2. Önceki Yüz Durumu

Bu, modelin hemen önce ürettiği yüz durumudur.

Yani:

```text
Yüz şu anda hangi pozisyonda?
```

Bu bilgi modelin süreklilik kurmasını sağlar.

Dış duygu girdisi ile önceki yüz durumu aynı şey değildir.

```text
dış duygu girdisi  = hedef / niyet
önceki yüz durumu  = mevcut durum / geri besleme
```

Bu iki bilgi ayrı girişler olarak kalmalıdır.

---

## 4. İstenen Model Davranışı

Model, her çalıştırıldığında bir sonraki yüz durumunu üretmelidir.

Önerilen mantık:

```text
Input:
  son bilinen duygu bilgisi
  duygu şiddeti
  önceki yüz blendshape durumu
  delta_time
  son duygu güncellemesinden beri geçen süre
  karakter/stil bilgisi

Output:
  yeni yüz blendshape durumu
```

Modelin görevi:

```text
Son duygu bilgisini koru.
Önceki yüz durumundan devam et.
Zaman bilgisini kullan.
Yeni yüz durumunu üret.
```

Bu yapı, modeli tek karelik dönüştürücü olmaktan çıkarır.

Model artık şuna yaklaşır:

```text
duygu kontrollü yüz durumu jeneratörü
```

---

## 5. Mimari Beklenti

Mevcut küçük MLP fikri tamamen yanlış değildir.

Ancak eğitim ve giriş tasarımı, gerçek kullanım senaryosuna göre güçlendirilmelidir.

İstenen mimari davranış:

```text
emotion state
+ emotion intensity
+ previous model face state
+ delta_time
+ time_since_last_emotion_update
+ style
→ next face state
```

Burada kritik nokta şudur:

```text
previous face state, gerçek kullanımda modelin kendi önceki üretimidir.
```

Bu yüzden eğitim verisi de buna dayanıklı olmalıdır.

---

## 6. Eğitim Verisi Gereksinimi

Eğitim verisi yalnızca kısa duygu geçişlerinden oluşmamalıdır.

Gerekli sekans tipleri:

- kısa duygu geçişleri
- orta süreli duygu korunumu
- uzun süre duygu güncellemesi gelmeyen aralıklar
- ani duygu değişimleri
- düşük şiddetli duygu değişimleri
- yüksek şiddetli duygu değişimleri
- karışık duygu durumları

Önemli süre aralıkları:

```text
1-5 saniye
5-20 saniye
20-60 saniye
60-120 saniye
```

Mevcut model gerçek kullanımda 1-2 dakikalık boşluk görecekse, eğitimde de bu durumun örnekleri olmalıdır.

---

## 7. Mevcut Mimari ile Karşılaştırma

Mevcut model:

```text
35 → 64 → 64 → 24 MLP
```

Mevcut giriş yapısı:

```text
7 emotion value
24 previous blendshape value
2 time value
2 style value
= 35 input
```

İstenen mimariyle örtüşen taraflar:

- Duygu bilgisi girişte var.
- Önceki yüz durumu girişte var.
- Zaman bilgisi girişte var.
- Stil bilgisi girişte var.
- Çıkış 24 blendshape değeri.
- Küçük ve hızlı MLP yaklaşımı korunabilir.

Örtüşme seviyesi:

```text
Girdi şekli:        yüksek örtüşme
Model boyutu:       yüksek örtüşme
Temel fikir:        yüksek örtüşme
Uzun süre davranışı: düşük/orta örtüşme
Eğitim senaryosu:   düşük/orta örtüşme
Gerçek kullanım dayanıklılığı: henüz eksik
```

Kısa hüküm:

```text
Mevcut mimari istenen sisteme yakın.
Ama mevcut haliyle istenen davranışı garanti etmez.
```

---

## 8. Temel Sorunlar

### 8.1. Zaman Ölçeği Kısa

Mevcut zaman girdisi kısa aralığa göre tasarlanmış durumda.

`time_since_last_emotion_update` değeri kısa sürede üst sınıra ulaşırsa, model uzun bekleme sürelerini ayırt edemez.

Sorun:

```text
10 saniye ile 90 saniye model için aynı görünebilir.
```

Bu gerçek kullanım ile uyumlu değildir.

### 8.2. Eğitim Sekansları Kısa

Mevcut sentetik veri üretimi kısa sekanslara odaklanır.

Sorun:

```text
Model 1-2 dakika duygu güncellemesi gelmeyen durumu yeterince görmez.
```

Bu yüzden uzun süreli çalışmada davranış tahmini zayıf kalabilir.

### 8.3. Geri Besleme Dayanıklılığı Garanti Değil

Gerçek kullanımda modelin önceki yüz girdisi, modelin kendi önceki üretimi olacaktır.

Eğitimde ise bu durum özel olarak zorlanmazsa model hata biriktirebilir.

Sorun:

```text
Küçük tahmin hataları sonraki girişlere taşınabilir.
Zaman içinde yüz durumu kayabilir.
```

### 8.4. Model Tek Kare Tahminine Fazla Yakın

Mevcut yapı teknik olarak önceki yüz durumunu alsa da, eğitim yeterince uzun süreli değilse model davranışı tek kare tahminine yaklaşabilir.

Sorun:

```text
Model, uzun süre boyunca kendi kendine devam eden yüz davranışını öğrenmeyebilir.
```

### 8.5. Duygu Güncelleme Aralığı Belirsizliği Yeterince Temsil Edilmiyor

Gerçek sistemde yeni duygu girdisinin ne zaman geleceği belli değildir.

Eğitimde bu belirsizlik yeterince geniş dağıtılmazsa model gerçek kullanımda zayıf genellenir.

Sorun:

```text
Model düzenli veya kısa aralıklı duygu güncellemelerine alışır.
Gerçek düzensiz akışta tutarlılık kaybedebilir.
```

---

## 9. Revizyon Önerisi

Modelin temel MLP yapısı korunabilir.

Ancak aşağıdaki revizyonlar gerekir:

- `time_since_last_emotion_update` daha uzun süre ölçeğine göre temsil edilmeli.
- Eğitim verisi 60-120 saniyeye kadar duygu boşlukları içermeli.
- Önceki yüz girdisi, modelin kendi üretimine benzer dağılımlarla eğitilmeli.
- Eğitimde birkaç adımlı devam senaryoları kullanılmalı.
- Duygu güncelleme zamanları daha düzensiz örneklenmeli.
- Düşük, orta ve yüksek duygu şiddetleri ayrı ayrı temsil edilmeli.

Önerilen nihai model tanımı:

```text
Seyrek duygu güncellemeleri arasında,
önceki model yüz durumunu geri besleme olarak kullanarak,
duygu ile tutarlı yeni blendshape durumları üreten küçük MLP.
```

---

## 10. Sonuç

Mevcut mimari doğru yöne bakıyor.

Fakat istenen gerçek dünya davranışı için yalnızca mevcut giriş boyutu ve mevcut MLP yapısı yeterli kabul edilmemelidir.

Asıl eksik nokta model boyutu değil; modelin hangi zaman davranışlarıyla eğitildiğidir.

Son karar:

```text
Model tamamen değişmek zorunda değil.
Ama eğitim senaryosu ve zaman temsili revize edilmeli.
```

Kısa özet:

```text
Mevcut model: duygu + önceki yüz → yeni yüz
İstenen model: seyrek duygu güncellemeleri arasında kendi yüz durumundan devam eden model
```
