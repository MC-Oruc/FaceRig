"""Dataset loading helpers for face-rig model training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


@dataclass(frozen=True)
class FaceRigDatasetBundle:
    dataset: TensorDataset
    x: torch.Tensor
    y: torch.Tensor
    metadata: dict


def load_npz_dataset(
    path: str | Path,
    input_size: int = 35,
    output_size: int = 24,
) -> FaceRigDatasetBundle:
    """Load X/y tensors from a synthetic or processed `.npz` dataset."""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with np.load(dataset_path, allow_pickle=False) as data:
        if "X" not in data or "y" not in data:
            raise ValueError("Dataset must contain X and y arrays")
        x_array = np.asarray(data["X"], dtype=np.float32)
        y_array = np.asarray(data["y"], dtype=np.float32)
        metadata = {
            "path": str(dataset_path),
            "keys": list(data.files),
        }
        if "emotion_names" in data:
            metadata["emotion_names"] = [str(item) for item in data["emotion_names"].tolist()]
        if "blendshape_names" in data:
            metadata["blendshape_names"] = [str(item) for item in data["blendshape_names"].tolist()]

    _validate_array("X", x_array, input_size)
    _validate_array("y", y_array, output_size)
    if x_array.shape[0] != y_array.shape[0]:
        raise ValueError(f"X/y row mismatch: {x_array.shape[0]} != {y_array.shape[0]}")

    x = torch.from_numpy(x_array)
    y = torch.from_numpy(y_array)
    return FaceRigDatasetBundle(dataset=TensorDataset(x, y), x=x, y=y, metadata=metadata)


def split_indices(
    size: int,
    validation_split: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create deterministic train/validation indices."""

    if size < 2:
        raise ValueError("Dataset must contain at least 2 rows")
    if not 0.0 < validation_split < 1.0:
        raise ValueError("validation_split must be between 0 and 1")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(size, generator=generator)
    validation_size = max(1, int(round(size * validation_split)))
    validation_size = min(validation_size, size - 1)
    val_indices = indices[:validation_size]
    train_indices = indices[validation_size:]
    return train_indices, val_indices


def _validate_array(name: str, values: np.ndarray, width: int) -> None:
    if values.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {values.shape}")
    if values.shape[1] != width:
        raise ValueError(f"{name} must have width {width}, got {values.shape[1]}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    if values.min() < 0.0 or values.max() > 1.0:
        raise ValueError(f"{name} values must be in [0, 1]")
