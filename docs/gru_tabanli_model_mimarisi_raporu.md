# GRU Tabanlı Face Rig Model Mimarisi Raporu

## 1. Amaç

Bu rapor, mevcut tek kare odaklı MLP yaklaşımından, zaman bağlamı taşıyan GRU tabanlı modele geçiş hedefini açıklar.

Hedeflenen model:

```text
seyrek gelen duygu bilgisi
+ önceki yüz durumu
+ zaman bilgisi
+ model iç hafızası
→ yeni yüz durumu
```

Modelin ana görevi, yalnızca verilen duyguya karşılık gelen yüz pozunu üretmek değildir.

Model, duygu güncellemeleri arasında yüz durumunu tutarlı biçimde devam ettiren bir zaman modeli olmalıdır.

---

## 2. Önceki Mimari Neydi?

Önceki yaklaşım küçük bir MLP modeliydi.

Genel yapı:

```text
Input → MLP → Blendshape Output
```

Örnek yapı:

```text
35 → 64 → 64 → 24
```

Girdi fikri:

```text
duygu bilgisi
önceki blendshape durumu
delta_time
son duygu güncellemesinden beri geçen süre
stil bilgisi
```

Bu mimari basit, hızlı ve anlaşılırdır.

Ancak temel sınırı şudur:

```text
MLP'nin kendi iç hafızası yoktur.
```

Model sadece o anda verilen inputu bilir. Geçmiş davranışı ancak input içine elle konulan değerlerden anlayabilir.

---

## 3. MLP Yaklaşımının Sınırı

Gerçek kullanımda duygu girdileri düzenli gelmez.

Örnek:

```text
t = 0s     duygu girdisi gelir
t = 1s     yeni duygu girdisi yok
t = 15s    yeni duygu girdisi yok
t = 50s    yeni duygu girdisi yok
t = 63s    yeni duygu girdisi gelir
```

Bu durumda modelin yalnızca son frame bilgisine bakması zayıf kalabilir.

MLP tarafındaki sorunlar:

- İç hafıza yoktur.
- Bağlam sadece input ile sınırlıdır.
- Yüzün önceki birkaç saniyedeki eğilimini doğal olarak taşımaz.
- Uzun duygu boşluklarında davranış kararlılığı daha zayıftır.
- Kendi önceki çıktısını tekrar input aldığında hata birikimi oluşabilir.

Bu yüzden MLP, hızlı prototip için iyi olsa da asıl hedef davranış için sınırlıdır.

---

## 4. Yeni Mimari Ne Olacak?

Yeni hedef mimari GRU tabanlıdır.

Genel yapı:

```text
Input_t + HiddenState_t-1
        ↓
      GRUCell
        ↓
 HiddenState_t
        ↓
 Output Head
        ↓
 FaceState_t
```

Yani model artık yalnızca mevcut inputu değil, kendi taşıdığı iç durumu da kullanır.

Bu iç durum modelin kısa ve orta vadeli bağlamıdır.

---

## 5. GRU Neden Daha Uygun?

Bu problem tek kare tahmin problemi değildir.

Bu problem şuna daha yakındır:

```text
zaman içinde yüz durumunu devam ettirme problemi
```

GRU bu iş için MLP'den daha uygundur çünkü:

- İç hafıza taşır.
- Duygu güncellemeleri arasındaki bağlamı korur.
- Önceki hareket eğilimini daha iyi temsil eder.
- Seyrek ve düzensiz input akışına daha doğal uyar.
- Her frame'i bağımsız tahmin etmek yerine sekans davranışı öğrenir.

Kısa fark:

```text
MLP:     şu anki inputa göre cevap ver
GRU:     şu anki input + geçmiş bağlama göre cevap ver
```

---

## 6. Hedeflenen Girdi Yapısı

GRU modeline her adımda bir input verilir.

Önerilen input kavramları:

```text
duygu tipi / duygu vektörü
duygu değeri
son bilinen duygu durumu
önceki yüz blendshape durumu
delta_time
son duygu güncellemesinden beri geçen süre
stil / karakter bilgisi
```

Bu bilgiler iki ayrı rol taşır:

```text
dış duygu bilgisi  = hedef niyet
önceki yüz durumu  = mevcut yüz durumu
hidden state       = modelin bağlam hafızası
```

Bu üç kavram birbirine karıştırılmamalıdır.

---

## 7. Hedeflenen Çıkış Yapısı

Modelin nihai çıktısı yüz blendshape durumudur.

Beklenen çıktı:

```text
24 blendshape value
```

Çıkış, bir sonraki zaman adımındaki yüz durumunu temsil eder.

Model her çalıştırıldığında:

```text
FaceState_t üretir
HiddenState_t günceller
```

Böylece model hem yüz durumunu üretir hem de bir sonraki adım için bağlamını taşır.

---

## 8. Hedef Mimari Şeması

Önerilen üst seviye mimari:

```text
Emotion Input
Time Input
Previous Face State
Style Input
        ↓
Input Projection
        ↓
GRUCell
        ↓
Output Projection
        ↓
24 Blendshape Face State
```

Örnek boyut hedefi:

```text
input_size   ≈ 35-45
hidden_size  = 32 veya 64
output_size  = 24
```

Bu yapı hala küçük ve gerçek zamanlı çalışmaya uygundur.

---

## 9. Model Davranışı

Yeni modelin beklenen davranışı:

- Yeni duygu geldiğinde yüz durumunu o duyguya göre yönlendirir.
- Yeni duygu gelmediğinde son duygu bağlamını korur.
- Önceki yüz durumundan devam eder.
- Zaman bilgisini kullanır.
- İç hafızasını güncelleyerek sekans sürekliliği sağlar.

Özet:

```text
Model, tek tek kareler değil, yüz davranışı sekansı üretmelidir.
```

---

## 10. Öncesi ve Sonrası

| Konu | Önceki MLP | Yeni GRU Hedefi |
|---|---|---|
| Model tipi | Feed-forward MLP | GRU tabanlı zaman modeli |
| Hafıza | Yok | Var |
| Bağlam | Sadece inputta verilenler | Hidden state ile taşınır |
| Kullanım tipi | Tek adım tahmin | Sekans devam ettirme |
| Duygu boşlukları | Zayıf/orta | Daha uygun |
| Seyrek input | Çalışır ama sınırlı | Hedef kullanım |
| Önceki yüz durumu | Input olarak var | Input + hidden state ile birlikte kullanılır |
| Eğitim yaklaşımı | Frame bazlı öğrenmeye yakın | Sekans bazlı öğrenmeye uygun |
| Gerçek dünya uyumu | Orta | Daha yüksek |

---

## 11. Mimari Karar

Yeni hedef mimari:

```text
GRUCell tabanlı küçük yüz durum modeli
```

Bu kararın nedeni:

```text
İstenen sistem, tek karelik ifade tahmini değil,
seyrek duygu güncellemeleri arasında yüz durumunu sürdüren zaman modelidir.
```

Kısa karar:

```text
MLP prototip için yeterliydi.
GRU gerçek hedef davranış için daha doğru mimaridir.
```

---

## 12. Sonuç

Önceki mimari:

```text
input → MLP → yüz durumu
```

Yeni hedef mimari:

```text
input + önceki hidden state → GRU → yeni hidden state → yüz durumu
```

Bu geçişin amacı modeli büyütmek değildir.

Amaç, modele zaman bağlamı kazandırmaktır.

Son hedef:

```text
Seyrek ve düzensiz duygu girdileriyle,
kendi bağlamını taşıyarak tutarlı yüz blendshape sekansı üreten model.
```
