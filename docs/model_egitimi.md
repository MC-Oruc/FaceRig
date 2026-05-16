# Model Eğitimi

Bu aşama, sentetik veya işlenmiş veri üzerinden küçük MLP modelini eğitir.

Model mimarisi:

```text
35 -> 64 -> 64 -> 24
Linear + GELU + Linear + GELU + Linear + Sigmoid
```

## Girdi ve Çıktı

Varsayılan eğitim verisi:

```text
data/synthetic/synthetic_face_rig.npz
```

Eğitim çıktıları:

```text
models/facerig_mlp.pt
models/facerig_mlp_training_metrics.json
models/facerig_mlp.onnx
```

Input:

```text
X shape: (N, 35)
```

Target:

```text
y shape: (N, 24)
```

## Eğitim Komutu

Varsayılan eğitim:

```powershell
.\.venv\Scripts\python.exe scripts\train_model.py
```

Hızlı smoke eğitim:

```powershell
.\.venv\Scripts\python.exe scripts\train_model.py --epochs 2 --data data/synthetic/synthetic_face_rig.npz
```

Özel ayarlar:

```powershell
.\.venv\Scripts\python.exe scripts\train_model.py --epochs 50 --batch-size 256 --lr 0.001 --device auto
```

## ONNX Export

Checkpoint'ten ONNX üretmek için:

```powershell
.\.venv\Scripts\python.exe scripts\export_onnx.py
```

ONNX interface:

```text
input  name: face_rig_input
output name: blendshape_output
dynamic batch: aktif
```

## Checkpoint İçeriği

`.pt` dosyası şunları tutar:

```text
model_state_dict
model_config
training_config
metrics
emotion_names
blendshape_names
dataset_metadata
```

## Test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Test edilenler:

```text
MLP shape ve 0-1 output
dataset loader shape kontrolü
mini training
ONNX export
ONNX checker
```
