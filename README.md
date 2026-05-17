# FaceRig

Parameter based NPC face rig training workspace.

## Structure

- `configs`: YAML/JSON configuration files.
- `data`: raw, synthetic, and processed datasets. Final datasets may be committed.
- `docs`: project reports and documentation.
- `models`: final trained model outputs such as `.pth` and `.onnx`.
- `scripts`: thin command wrappers and one-off automation.
- `src/facerig`: main Python package.
- `tests`: unit and integration tests.

## Quick Commands

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_data.py
.\.venv\Scripts\python.exe scripts\train_model.py
.\.venv\Scripts\python.exe scripts\export_onnx.py
.\.venv\Scripts\python.exe scripts\run_ui.py
```

## UI Layer

Run the local FastAPI UI:

```powershell
.\.venv\Scripts\python.exe scripts\run_ui.py
```

Open:

```text
http://127.0.0.1:8000
```

Main tabs:

```text
Inference -> emotion sliders, style/timing, STEP/PLAY/RESET, blendshape bars, 3D viewport
Pipeline  -> train/stop controls, live epoch status, live loss chart, ONNX export
Analytics -> saved training metrics and historical loss table
```

Typical flow:

```text
1. Generate synthetic data.
2. Train the model.
3. Open the UI.
4. Use Inference to test emotion/style values.
5. Use Pipeline to retrain or export ONNX when needed.
```

The UI reads paths from `configs/train_config.yaml`. Expected outputs are:

```text
data/synthetic/synthetic_face_rig.npz
models/facerig_mlp.pt
models/facerig_mlp.onnx
models/facerig_mlp_training_metrics.json
```

Synthetic data options:

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_data.py --frames 50000 --seed 42 --temperature 0.35
```

Synthetic data docs:

```text
docs/sentetik_veri_uretimi.md
docs/model_egitimi.md
docs/ui_katmani.md
```

## Version Control Policy

Final datasets and final model weights belong in Git when they are part of the deliverable.
Temporary data, caches, training runs, and checkpoints stay ignored.
