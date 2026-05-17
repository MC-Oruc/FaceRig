"""Inference helpers shared by the FastAPI UI and tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.synthetic.constraints import apply_constraints

if TYPE_CHECKING:
    from facerig.models.mlp import FaceRigMLP


@dataclass(frozen=True)
class ModelLoadResult:
    model: "FaceRigMLP | None"
    checkpoint: dict | None
    message: str

    @property
    def ok(self) -> bool:
        return self.model is not None


def default_emotion_values() -> np.ndarray:
    """Return neutral emotion defaults."""

    values = np.zeros(len(EMOTION_NAMES), dtype=np.float32)
    values[EMOTION_NAMES.index("neutral")] = 1.0
    return values


def default_style_values() -> np.ndarray:
    """Return default 2-value style vector."""

    return np.asarray([0.5, 0.5], dtype=np.float32)


def build_input_vector(
    emotion_values: np.ndarray,
    previous_blendshape: np.ndarray,
    delta_time: float,
    time_since_last_emotion_update: float,
    style_values: np.ndarray,
) -> np.ndarray:
    """Build the 35-value model input vector."""

    emotion = _validate_vector("emotion_values", emotion_values, 7)
    previous = _validate_vector("previous_blendshape", previous_blendshape, 24)
    style = _validate_vector("style_values", style_values, 2)
    time_values = np.asarray(
        [
            np.clip(delta_time / 0.1, 0.0, 1.0),
            np.clip(time_since_last_emotion_update / 5.0, 0.0, 1.0),
        ],
        dtype=np.float32,
    )
    return np.concatenate([emotion, previous, time_values, style]).astype(np.float32)


_MODEL_CACHE: dict[str, tuple[float, Any, dict]] = {}


def load_checkpoint_model(path: str | Path) -> ModelLoadResult:
    """Load a FaceRigMLP checkpoint without raising UI-breaking errors (with caching)."""

    checkpoint_path = Path(path).resolve()
    if not checkpoint_path.exists():
        return ModelLoadResult(None, None, f"Model file not found: {checkpoint_path}")

    try:
        import torch

        from facerig.models.mlp import FaceRigMLP

        mtime = checkpoint_path.stat().st_mtime
        key = str(checkpoint_path)

        # Check cache
        if key in _MODEL_CACHE:
            cached_mtime, model, checkpoint = _MODEL_CACHE[key]
            if cached_mtime == mtime:
                return ModelLoadResult(model, checkpoint, f"Loaded model (cached): {checkpoint_path.name}")

        # Fresh load
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_config = checkpoint.get("model_config", {})
        model = FaceRigMLP(
            input_size=int(model_config.get("input_size", 35)),
            hidden_size=int(model_config.get("hidden_size", 64)),
            output_size=int(model_config.get("output_size", 24)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        # Determine target device
        device_str = "auto"
        if "training_config" in checkpoint and checkpoint["training_config"]:
            device_str = checkpoint["training_config"].get("device", "auto")

        try:
            from facerig.training.train import resolve_device

            device = resolve_device(device_str)
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = model.to(device)
        model.eval()

        # Update cache
        _MODEL_CACHE[key] = (mtime, model, checkpoint)
    except Exception as exc:
        return ModelLoadResult(None, None, f"Could not load model: {exc}")

    return ModelLoadResult(model, checkpoint, f"Loaded model: {checkpoint_path.name}")


def run_inference(model: "FaceRigMLP", input_vector: np.ndarray) -> np.ndarray:
    """Run one model step and apply output constraints."""

    import torch

    vector = _validate_vector("input_vector", input_vector, 35)
    device = next(model.parameters()).device
    with torch.no_grad():
        tensor = torch.from_numpy(vector).unsqueeze(0).to(device)
        output = model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    return apply_constraints(output)


def blendshape_rows(values: np.ndarray) -> list[dict[str, float | str]]:
    """Return table rows for blendshape display."""

    blendshape = _validate_vector("blendshape", values, 24)
    return [
        {"blendshape": name, "value": float(blendshape[index])}
        for index, name in enumerate(BLENDSHAPE_NAMES)
    ]


def _validate_vector(name: str, values: np.ndarray, expected_size: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (expected_size,):
        raise ValueError(f"{name} must have shape ({expected_size},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return np.clip(array, 0.0, 1.0).astype(np.float32)
