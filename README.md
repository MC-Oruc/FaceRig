# FaceRig

FaceRig is a PyTorch workspace for mapping continuous emotion parameters to 3D facial blendshape weights. It includes a synthetic data generator, a GRU training pipeline, ONNX export, and a FastAPI dashboard with a Three.js face preview.

## Features

- Predicts facial rig weights from valence, arousal, and dominance inputs.
- Generates synthetic training sequences with configurable expression constraints.
- Trains a recurrent GRU model and exports it to ONNX.
- Provides a local dashboard for inference, training progress, and model metrics.

## Requirements

- Python 3.14 or newer
- Git

## Setup

```powershell
git clone https://github.com/MC-Oruc/FaceRig.git
cd FaceRig
python -m venv .venv
```

Activate the environment and install the project:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e .
```

## Generate Data and Train

Generated datasets are not stored in the repository. Create the default 200,000-frame synthetic dataset, then train and export the model:

```powershell
python scripts/generate_synthetic_data.py
python scripts/train_model.py
python scripts/export_onnx.py
```

To prepare a dataset from BEAT facial JSON clips instead, run:

```powershell
python scripts/prepare_beat_facerig.py
```

This downloads facial JSON clips to `data/raw/beat_facerig_200k/` and creates a processed dataset under `data/processed/`. The current GRU checkpoint was trained from a processed BEAT facial-data subset. The source clips are not included here. The [BEAT dataset card](https://huggingface.co/datasets/H-Liu1997/BEAT) declares Apache-2.0; review its terms and cite the dataset paper when using BEAT data:

> Haiyang Liu et al., [“BEAT: A Large-Scale Semantic and Emotional Multi-Modal Dataset for Conversational Gestures Synthesis”](https://arxiv.org/abs/2203.05297), ECCV 2022.

Use `--help` with either data script to see its options. Synthetic data generation details are in [docs/sentetik_veri_uretimi.md](docs/sentetik_veri_uretimi.md), and training details are in [docs/model_egitimi.md](docs/model_egitimi.md).

## Run the Dashboard

```powershell
python scripts/run_ui.py
```

Open <http://127.0.0.1:8000>. The dashboard includes inference controls, a live 3D face preview, training status, loss charts, and ONNX export.

## Model Artifacts

The current GRU checkpoint and ONNX model are tracked at:

- `models/facerig_gru.pt`
- `models/facerig_gru.onnx`
- `models/facerig_gru_training_metrics.json`

Earlier GRU and MLP artifacts are retained under `models/` for reference. Training checkpoints and generated datasets remain local and are ignored by Git.

## License

Copyright 2026 MC Oruç. FaceRig's original code and model artifacts are licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE). Third-party dependencies and datasets retain their own license terms.
