# Sentetik Veri Üretimi

Bu modül, gerçek yüz verisi gelene kadar MLP modelini ilk kez eğitmek için sentetik eğitim verisi üretir.

Amaç gerçek insan yüzünü kusursuz taklit etmek değildir. Amaç, modelin şu ilişkiyi öğrenmesi için kontrollü başlangıç verisi üretmektir:

```text
emotion + previous_blendshape + time + style -> current_blendshape
```

## Komut

Varsayılan üretim:

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_data.py
```

Parametreli üretim:

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_data.py --frames 50000 --seed 42 --temperature 0.35
```

Özel çıktı yolu:

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_data.py --output data/synthetic/custom.npz --metadata data/synthetic/custom_metadata.json
```

## Çıktılar

Varsayılan dosyalar:

```text
data/synthetic/synthetic_face_rig.npz
data/synthetic/synthetic_face_rig_metadata.json
```

`.npz` içeriği:

```text
X                    -> model input, shape: (N, 35), float32
y                    -> model target, shape: (N, 24), float32
emotion_values       -> 7 duygu değeri
previous_blendshapes -> önceki frame blendshape değerleri
current_blendshapes  -> mevcut frame blendshape değerleri
style_values         -> 2 elemanlı stil vektörü
sequence_ids         -> sekans numarası
frame_ids            -> sekans içi frame numarası
emotion_names        -> duygu isimleri
blendshape_names     -> blendshape isimleri
```

Input dizilimi:

```text
X[0:7]    -> emotion values
X[7:31]   -> previous blendshape values
X[31:33]  -> time values
X[33:35]  -> style values
```

Target dizilimi:

```text
y[0:24] -> current blendshape values
```

## Temperature

`temperature`, sentetik verinin çeşitliliğini kontrol eder.

```text
düşük temperature  -> daha temiz, daha kontrollü veri
yüksek temperature -> daha rastgele, daha çeşitli veri
```

Etkilediği yerler:

```text
emotion karışımı
target noise
micro motion amplitude
smoothing variation
emotion update aralığı
```

Önerilen değer:

```text
0.35
```

## Modül Yapısı

Kodlar burada bulunur:

```text
src/facerig/synthetic/
```

Dosyalar:

```text
templates.py    -> duygu blendshape şablonları
constraints.py  -> çakışan blendshape kontrolleri
motion.py       -> lerp, smoothing, micro motion
dataset.py      -> sekans ve dataset üretimi
generate.py     -> CLI entrypoint
```

## Üretim Mantığı

Her sekans şu şekilde üretilir:

```text
neutral başlangıç
↓
rastgele zamanda emotion update
↓
emotion şablonundan target blendshape
↓
previous blendshape üzerinden yumuşak geçiş
↓
küçük micro motion
↓
constraint + clamp
↓
X ve y satırı
```

Model yeni duygu uydurmaz. Duygu update gelmediği aralarda mevcut ifadeyi küçük hareketlerle canlı tutar.

## Constraint Kuralları

Üretim sırasında şu çakışmalar sınırlandırılır:

```text
mouthSmile + mouthFrown <= 1.0
browDown + browOuterUp <= 1.0
eyeWide + eyeSquint <= 1.0
```

Bu kurallar hem sol hem sağ taraf için uygulanır.

## Test

Testleri çalıştırmak için:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Test edilenler:

```text
X shape == (N, 35)
y shape == (N, 24)
tüm değerler 0-1 aralığında
constraint kuralları bozulmuyor
aynı seed aynı veriyi üretiyor
temperature çıktıyı değiştiriyor
```
