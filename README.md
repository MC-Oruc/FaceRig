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
.\.venv\Scripts\python.exe -m streamlit run src\facerig\ui\app.py
```

## Version Control Policy

Final datasets and final model weights belong in Git when they are part of the deliverable.
Temporary data, caches, training runs, and checkpoints stay ignored.
