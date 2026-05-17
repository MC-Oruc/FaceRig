# Parametre Bazlı NPC Face Rig Model Raporu

## 1. Kapsam

Bu çalışmanın amacı, NPC karakterlerde kullanılmak üzere **parametre bazlı yüz ifade modeli** geliştirmektir. Model, dışarıdan gelen duygu değerlerini alır ve bu değerlere karşılık gelen yüz blendshape değerlerini üretir.

Model lip-sync üretmez. Dudak animasyonu, ses verisine dayalı ayrı bir sistem tarafından kontrol edilir. Bu model yalnızca konuşma dışındaki yüz ifadesini üretir.

Modelin temel amacı şudur:

```text
Duygu parametreleri seyrek aralıklarla gelse bile NPC yüzü donuk kalmamalı,
yüz ifadesi doğal şekilde devam etmeli ve mikro hareketler korunmalıdır.
```

Genel sistem yapısı:

```text
Emotion Input
      ↓
Emotion State Smoothing
      ↓
Small MLP Model
      ↓
Blendshape Output
      ↓
Clamp + Constraint + Micro Motion
      ↓
MetaHuman Face Rig
```

---

## 2. Model Veri Girdileri

Modelin girdileri sayısal değerlerden oluşur. Tüm değerler `0–1` aralığında normalize edilir.

### 2.1. Duygu Girdileri

Model şu duygu değerlerini alır:

```text
angry
happy
sad
fear
surprise
disgust
neutral
```

Örnek giriş:

```text
angry = 0.857
happy = 0.000
sad = 0.120
fear = 0.050
surprise = 0.000
disgust = 0.300
neutral = 0.100
```

Model tek duyguya bağlı kalmaz. Aynı anda birden fazla duygu değeri aktif olabilir.

### 2.2. Önceki Yüz Durumu

Yüz ifadesinin bir anda zıplamaması için model önceki blendshape değerlerini de giriş olarak alır.

```text
previous_blendshape_values
```

Bu sayede model, önceki yüz pozunu dikkate alarak yeni yüz ifadesi üretir.

### 2.3. Zaman Girdileri

Model iki zaman bilgisi alır:

```text
delta_time
time_since_last_emotion_update
```

- `delta_time`: İki model çalıştırması arasındaki süre.
- `time_since_last_emotion_update`: Son duygu girdisinden beri geçen süre.

Bu bilgiler, yüz ifadesinin duygu girdisi gelmediği anlarda da doğal şekilde devam etmesini sağlar.

### 2.4. Karakter Bilgisi

Model basit bir karakter/cinsiyet bilgisi alır:

```text
gender_or_style
```

Bu değer, aynı duygu seviyesinin farklı karakterlerde küçük farklılıklarla görünmesini sağlar.

### 2.5. Toplam Giriş Yapısı

Önerilen giriş vektörü:

```text
Input = [
  7 emotion value,
  24 previous blendshape value,
  2 time value,
  2 gender/style value
]
```

Toplam giriş boyutu:

```text
35 input feature
```

---

## 3. Model Giriş Katman Yapısı

Model giriş katmanı 35 nörondan oluşur.

```text
Input Layer = 35 neurons
```

Giriş değerleri:

```text
Emotion values              → 0–1
Previous blendshape values  → 0–1
Time values                 → 0–1
Gender/style values         → 0–1
```

Zaman değerleri doğrudan büyük saniye değeri olarak verilmez. Normalize edilerek modele girilir.

Örnek:

```text
delta_time_normalized = clamp(delta_time / 0.1, 0, 1)
time_since_update_normalized = clamp(time_since_update / 5.0, 0, 1)
```

---

## 4. Model Gizli Katman Yapısı

Model küçük bir MLP yapısına sahiptir.

```text
35 → 64 → 64 → 24
```

Katman yapısı:

```text
Linear(35, 64)
GELU
Linear(64, 64)
GELU
Linear(64, 24)
Sigmoid
```

Bu yapı küçük, hızlı ve gerçek zamanlı kullanım için uygundur. Model CPU üzerinde düşük maliyetle çalışabilecek boyuttadır.

Modelin görevi:

```text
emotion state + previous face state → current blendshape state
```

---

## 5. Model Çıkış Katmanı Yapısı

Model çıkışta doğrudan duygu etiketi üretmez. Bunun yerine yüz parçalarını kontrol eden blendshape değerleri üretir.

Çıkış katmanı:

```text
Output Layer = 24 blendshape value
```

Çıkış değerleri `0–1` aralığındadır.

Önerilen 24 blendshape çıkışı:

```text
browDownLeft
browDownRight
browInnerUp
browOuterUpLeft
browOuterUpRight

eyeSquintLeft
eyeSquintRight
eyeWideLeft
eyeWideRight

cheekSquintLeft
cheekSquintRight
noseSneerLeft
noseSneerRight

mouthSmileLeft
mouthSmileRight
mouthFrownLeft
mouthFrownRight
mouthPressLeft
mouthPressRight
mouthDimpleLeft
mouthDimpleRight
mouthStretchLeft
mouthStretchRight
mouthUpperUp
```

Bu blendshape seti; öfke, mutluluk, üzüntü, korku, şaşırma ve tiksinme ifadelerini üretmek için yeterlidir.

Model `jawOpen`, `mouthClose` veya viseme çıktısı üretmez. Bu değerler lip-sync sistemine aittir.

Model çıktısı yüz rig’ine verilmeden önce sınırlandırılır:

```text
blendshape = clamp(blendshape, 0.0, 1.0)
```

Aynı anda çakışabilecek blendshape değerleri kontrol edilir:

```text
mouthSmile + mouthFrown ≤ 1.0
browDown + browOuterUp ≤ 1.0
eyeWide + eyeSquint ≤ 1.0
```

Bu işlem yüz ifadesinin bozulmasını engeller.

---

## 6. Model Eğitim Verisinin Yapısı

Eğitim verisi, video veya görüntülerden MediaPipe Face Mesh / Face Landmarker kullanılarak çıkarılır.

Veri çıkarma süreci:

```text
Video / Image Dataset
      ↓
MediaPipe Face Mesh
      ↓
Face landmark / blendshape extraction
      ↓
Emotion intensity calculation
      ↓
Training sample generation
      ↓
Model training
```

Her frame için tutulacak veri:

```text
frame_id
time
emotion_values
previous_blendshape_values
current_blendshape_values
gender_or_style
```

Eğitim örneği:

```text
X_t = [emotion_t, blendshape_t-1, delta_time, time_since_update, gender/style]
y_t = blendshape_t
```

### 6.1. Duygu Seviyesi Etiketleme

Duygu seviyeleri, yüz geometrisi üzerinden algoritma bazlı hesaplanır.

Örnek angry intensity hesabı:

```text
angry_intensity = normalize(
  brow_down_score * 0.45 +
  eye_squint_score * 0.30 +
  mouth_press_score * 0.25
)
```

Örnek happy intensity hesabı:

```text
happy_intensity = normalize(
  mouth_smile_score * 0.60 +
  cheek_squint_score * 0.40
)
```

Bu şekilde her frame için `0–1` aralığında duygu seviyesi oluşturulur.

### 6.2. Eğitim Verisi Miktarı

Model küçük olduğu için aşırı büyük veri seti gerekmez. Ancak yüz ifadesinin doğal öğrenilmesi için yeterli çeşitlilik gerekir.

Minimum veri miktarı:

```text
10.000 – 20.000 frame
```

Ders projesi için yeterli veri miktarı:

```text
30.000 – 50.000 frame
```

Daha sağlam sonuç için hedef veri miktarı:

```text
75.000 – 100.000 frame
```

Video karşılığı yaklaşık:

```text
30 FPS video için:
10.000 frame  ≈ 5.5 dakika
50.000 frame  ≈ 28 dakika
100.000 frame ≈ 55 dakika
```

Veride her temel duygu yeterince temsil edilmelidir.

Her duygu için önerilen minimum frame sayısı:

```text
angry     → 5.000+ frame
happy     → 5.000+ frame
sad       → 5.000+ frame
fear      → 5.000+ frame
surprise  → 5.000+ frame
disgust   → 5.000+ frame
neutral   → 5.000+ frame
```

Toplamda 35.000+ frame, ders projesi için yeterli başlangıç seviyesidir.

---

## 7. Model Eğitim Süreci ve Süre Tahmini

Model eğitimi için temel hedef, mevcut duygu değerleri ve önceki yüz durumundan mevcut blendshape değerlerini tahmin etmektir.

Eğitim hedefi:

```text
Input:
emotion values
previous blendshape values
time values
gender/style value

Target:
current blendshape values
```

Loss fonksiyonu:

```text
Loss = MSE(predicted_blendshape, target_blendshape)
```

Eğitim süreci:

```text
1. Video/görüntü verisi toplanır.
2. MediaPipe ile yüz verileri çıkarılır.
3. Duygu seviyeleri algoritma bazlı hesaplanır.
4. Ardışık frame çiftleri eğitim örneğine dönüştürülür.
5. Model eğitilir.
6. Validation loss kontrol edilir.
7. Model demo sistemine bağlanır.
```

Tahmini süre:

| Aşama | Süre |
|---|---:|
| Veri toplama | 1–3 saat |
| MediaPipe extraction | 30 dk – 2 saat |
| Duygu seviyesi hesaplama | 30 dk – 1 saat |
| Eğitim verisi hazırlama | 1–2 saat |
| Model eğitimi | 5–30 dk |
| Demo entegrasyonu | 2–6 saat |

Toplam gerçekçi süre:

```text
1–2 gün: Çalışan prototip
3–5 gün: Temiz raporlanabilir demo
```

Modelin kendisi küçük olduğu için eğitim süresi kısa olacaktır. En fazla zaman alan bölüm veri çıkarma, veri düzenleme ve demo entegrasyonudur.

---

## 8. Sonuç

Bu projede kullanılacak model, duygu parametrelerini blendshape değerlerine dönüştüren küçük bir MLP modelidir. Model, önceki yüz durumunu ve zaman bilgisini de giriş olarak aldığı için yüz ifadesi kareler arasında daha doğal şekilde devam eder.

Son sistem:

```text
Emotion values
      ↓
Previous face state + time values
      ↓
Small MLP
      ↓
24 blendshape output
      ↓
Clamp + constraint + micro motion
      ↓
MetaHuman face rig
```

Bu yapı; küçük, hızlı, açıklanabilir ve ders projesi için uygulanabilir bir çözümdür.

---

## 9. Gerçek Veri Öncesi Sentetik Eğitim Verisi Üretimi

Gerçek video verisi elde edilene kadar modelin ilk eğitimi için sentetik veri üretilebilir. Bu veri, gerçek yüz davranışını tamamen temsil etmez; amacı modeli çalışır hale getirmek, demo entegrasyonunu test etmek ve gerçek veri geldiğinde başlangıç ağırlığı sağlamaktır.

Sentetik veri üretiminde temel fikir şudur:

```text
Rastgele duygu parametresi
      ↓
Duyguya ait hedef blendshape şablonu
      ↓
Zaman içinde yumuşak geçiş
      ↓
Küçük mikro hareket ekleme
      ↓
Eğitim örneği üretme
```

### 9.1. Duygu Şablonları

Her temel duygu için yaklaşık blendshape hedefleri elle tanımlanır.

Örnek:

```text
angry:
  browDownLeft/Right     → yüksek
  eyeSquintLeft/Right    → orta
  mouthPressLeft/Right   → orta
  mouthSmileLeft/Right   → düşük

happy:
  mouthSmileLeft/Right   → yüksek
  cheekSquintLeft/Right  → orta
  browDownLeft/Right     → düşük

sad:
  browInnerUp            → orta-yüksek
  mouthFrownLeft/Right   → yüksek
  mouthSmileLeft/Right   → düşük
```

Bu değerler sabit kalmamalıdır. Her örnekte küçük rastgele farklar eklenmelidir.

```text
target_value = base_value + random_noise
target_value = clamp(target_value, 0.0, 1.0)
```

### 9.2. Zaman Serisi Üretimi

Model tek frame ezberlememelidir. Bu yüzden veri kısa animasyon sekansları olarak üretilmelidir.

Önerilen yapı:

```text
sequence_length = 60–300 frame
fps = 30
sequence_duration = 2–10 saniye
```

Her sekans içinde dışarıdan duygu güncellemesi rastgele zamanda yapılır.

```text
t = 0.0s    neutral
t = 1.7s    angry = 0.857
t = 4.2s    angry azalır, sad artar
```

Blendshape hedefe bir anda gitmemelidir. Yumuşak geçiş kullanılmalıdır.

```text
current = lerp(previous, target, smoothing_speed * delta_time)
```

Bu yapı, dışarıdan parametre güncelleme zamanı belli olmadığında modelin doğru davranmasını sağlar.

### 9.3. Donukluğu Önlemek İçin Mikro Hareket

Duygu güncellemesi gelmediği aralarda yüz tamamen sabit kalmamalıdır. Sentetik veriye küçük hareketler eklenmelidir.

Örnek mikro hareket kaynakları:

```text
eyeSquint küçük dalgalanma
brow küçük dalgalanma
cheek küçük dalgalanma
mouthPress çok düşük değişim
```

Bu hareketler büyük olmamalıdır.

```text
micro_motion_amplitude = 0.01–0.05
```

Amaç yeni duygu üretmek değil, mevcut ifadeyi canlı tutmaktır.

### 9.4. Çakışma Kontrolleri

Sentetik veri üretilirken geçersiz yüz ifadeleri engellenmelidir.

Kurallar:

```text
mouthSmile + mouthFrown ≤ 1.0
browDown + browOuterUp ≤ 1.0
eyeWide + eyeSquint ≤ 1.0
```

Bu kontroller hem eğitim verisinde hem model çıkışı sonrası uygulanmalıdır.

### 9.5. Eğitim Örneği Formatı

Her frame için eğitim örneği şu şekilde oluşturulur:

```text
X_t = [
  emotion_t,
  blendshape_t-1,
  delta_time,
  time_since_last_emotion_update,
  gender/style
]

y_t = blendshape_t
```

Bu yapı gerçek veri formatıyla aynı tutulmalıdır. Böylece gerçek veri geldiğinde model mimarisi değişmeden fine-tune yapılabilir.

### 9.6. Sentetik Veri Miktarı

Başlangıç için önerilen sentetik veri miktarı:

```text
20.000 – 50.000 frame
```

Daha iyi başlangıç için:

```text
100.000+ frame
```

Ancak sentetik veri tek başına yeterli kabul edilmemelidir. Gerçek veri elde edilince model mutlaka gerçek veriyle yeniden eğitilmeli veya fine-tune edilmelidir.

### 9.7. Son Karar

Gerçek veri yokken sentetik veri kullanmak doğrudur. Bu sayede model, sistem entegrasyonu ve demo erken aşamada test edilebilir.

Ancak sentetik veri sadece başlangıçtır.

```text
Sentetik veri → ilk eğitim
Gerçek veri   → fine-tune
Demo          → gerçekçi sonuç
```

Bu yaklaşım, projeyi bekletmeden ilerletir ve gerçek veri geldiğinde modeli çöpe atmadan geliştirmeyi sağlar.
