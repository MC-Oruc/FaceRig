# UI Katmani

UI katmani FastAPI backend ve vanilla HTML/CSS/JS frontend olarak tasarlandi.

## Calistirma

```powershell
.\.venv\Scripts\python.exe scripts\run_ui.py
```

Adres:

```text
http://127.0.0.1:8000
```

## Bolumler

```text
Inference -> emotion/style input, step/play/reset, blendshape output, 3D blendshape rig
Data      -> sentetik veri ve metadata kontrolu
Training  -> canli egitim kontrolu
Export    -> ONNX export ve checker
Metrics   -> train/validation loss gecmisi
```

## Neden FastAPI

FastAPI backend sayfayi yeniden render etmez. Frontend sadece gerekli DOM/canvas bolumlerini gunceller.

```text
3D canvas sabit kalir
training progress API polling ile gelir
grafikler yeniden cizilir ama sayfa yenilenmez
inference step sayfa rerun yapmaz
```

## API

```text
GET  /
GET  /api/status
POST /api/infer
GET  /api/data
GET  /api/metrics
POST /api/train/start
POST /api/train/stop
GET  /api/train/status
POST /api/export
```

## Canli Egitim

Training sekmesi modeli background thread icinde egitir.

Gosterilenler:

```text
status
auto modda secilen gercek device
epoch progress
train loss
validation loss
loss grafigi
epoch tablosu / JSON state
```

Stop istegi epoch ortasinda modeli sert kesmez. Mevcut epoch biter, sonra checkpoint ve metrics dosyasi kaydedilir.
