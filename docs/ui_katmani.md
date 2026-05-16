# UI Katmani

Streamlit UI, yerel gelistirme ve demo icin full lab olarak tasarlandi.

## Calistirma

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\facerig\ui\app.py
```

## Sekmeler

```text
Inference -> emotion/style input, step/play/reset, blendshape output, 3D blendshape rig
Data      -> sentetik veri ve metadata kontrolu
Training  -> model egitimini UI uzerinden baslatma
Export    -> checkpoint dosyasindan ONNX uretme
Metrics   -> train/validation loss gecmisi
```

## Inference Akisi

Her frame icin input vektoru:

```text
7 emotion + 24 previous_blendshape + 2 time + 2 style = 35
```

Model output:

```text
24 blendshape
```

Output clamp ve constraint sonrasi tekrar `previous_blendshape` olarak saklanir.

## 3D Blendshape Rig

Inference sekmesi Three.js tabanli sabit 3D cizgi rig kullanir. Amac gercek yuz taklidi degil, model ciktisinin hangi yuz bolgesini nasil etkiledigini okunur gostermektir.

```text
kas       -> brow blendshape degerleri
goz       -> eyeWide / eyeSquint
agiz      -> smile / frown / press / stretch / upperUp
yanak     -> cheekSquint
burun     -> noseSneer
```

Rig otomatik donmez. Sadece kullanici mouse ile dondurur. Her inference step sonrasi component key guncellenir, boylece preview ve blendshape tablosu ayni output vektorunu gosterir.

## Model

Varsayilan checkpoint:

```text
models/facerig_mlp.pt
```

ONNX runtime kullanilmaz. ONNX sekmesi sadece export ve checker icindir.

## Canli Egitim

Training sekmesi modeli background thread icinde egitir. UI bu sirada canli olarak guncellenir.

Gosterilenler:

```text
status
auto modda secilen gercek device
epoch progress
train loss
validation loss
loss grafigi
epoch tablosu
son metrik ozeti
```

Kontroller:

```text
Start Training
Stop Training
Clear Live View
```

Stop istegi epoch ortasinda modeli sert kesmez. Mevcut epoch biter, sonra checkpoint ve metrics dosyasi kaydedilir.
