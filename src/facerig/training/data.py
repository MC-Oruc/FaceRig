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


def load_sequence_npz_dataset(
    path: str | Path,
    input_size: int = 35,
    output_size: int = 24,
    sequence_window: int = 128,
    sequence_stride: int = 64,
) -> FaceRigDatasetBundle:
    """Load fixed-length sequence windows from a `.npz` dataset."""

    if sequence_window < 2:
        raise ValueError("sequence_window must be at least 2")
    if sequence_stride < 1:
        raise ValueError("sequence_stride must be at least 1")

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with np.load(dataset_path, allow_pickle=False) as data:
        if "X" not in data or "y" not in data:
            raise ValueError("Dataset must contain X and y arrays")
        x_array = np.asarray(data["X"], dtype=np.float32)
        y_array = np.asarray(data["y"], dtype=np.float32)
        sequence_ids = (
            np.asarray(data["sequence_ids"], dtype=np.int64)
            if "sequence_ids" in data
            else np.zeros(x_array.shape[0], dtype=np.int64)
        )
        frame_ids = (
            np.asarray(data["frame_ids"], dtype=np.int64)
            if "frame_ids" in data
            else np.arange(x_array.shape[0], dtype=np.int64)
        )
        metadata = {
            "path": str(dataset_path),
            "keys": list(data.files),
            "sequence_window": sequence_window,
            "sequence_stride": sequence_stride,
        }
        if "emotion_names" in data:
            metadata["emotion_names"] = [str(item) for item in data["emotion_names"].tolist()]
        if "blendshape_names" in data:
            metadata["blendshape_names"] = [str(item) for item in data["blendshape_names"].tolist()]

    _validate_array("X", x_array, input_size)
    _validate_array("y", y_array, output_size)
    if x_array.shape[0] != y_array.shape[0]:
        raise ValueError(f"X/y row mismatch: {x_array.shape[0]} != {y_array.shape[0]}")
    if sequence_ids.shape != (x_array.shape[0],) or frame_ids.shape != (x_array.shape[0],):
        raise ValueError("sequence_ids and frame_ids must match X row count")

    order = np.lexsort((frame_ids, sequence_ids))
    x_sorted = x_array[order]
    y_sorted = y_array[order]
    sequence_sorted = sequence_ids[order]

    x_windows: list[np.ndarray] = []
    y_windows: list[np.ndarray] = []
    for sequence_id in np.unique(sequence_sorted):
        indices = np.flatnonzero(sequence_sorted == sequence_id)
        if len(indices) < sequence_window:
            continue
        for start in range(0, len(indices) - sequence_window + 1, sequence_stride):
            window_indices = indices[start : start + sequence_window]
            x_windows.append(x_sorted[window_indices])
            y_windows.append(y_sorted[window_indices])

    if not x_windows:
        raise ValueError(
            "Dataset does not contain any sequence windows; reduce sequence_window or add longer sequences"
        )

    x = torch.from_numpy(np.asarray(x_windows, dtype=np.float32))
    y = torch.from_numpy(np.asarray(y_windows, dtype=np.float32))
    metadata["window_count"] = int(x.shape[0])
    metadata["sequence_count"] = int(len(np.unique(sequence_sorted)))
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
