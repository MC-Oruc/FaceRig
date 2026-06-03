"""Helpers for non-overwriting training artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re


DEFAULT_ARTIFACT_DIR = Path("models/trained")
DEFAULT_CHECKPOINT_PREFIX = "facerig_gru"


@dataclass(frozen=True)
class TrainingArtifactPaths:
    checkpoint: Path
    metrics: Path
    onnx: Path
    timestamp: str


def new_artifact_paths(
    root: str | Path = Path("."),
    artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
    prefix: str = DEFAULT_CHECKPOINT_PREFIX,
    timestamp: str | None = None,
) -> TrainingArtifactPaths:
    """Return a timestamped checkpoint/metrics/ONNX path set without collisions."""

    root_path = Path(root)
    base_dir = Path(artifact_dir)
    if not base_dir.is_absolute():
        base_dir = root_path / base_dir

    safe_prefix = _safe_stem(prefix) or DEFAULT_CHECKPOINT_PREFIX
    stamp = timestamp or utc_timestamp()
    for index in range(1000):
        suffix = "" if index == 0 else f"_{index:02d}"
        stem = f"{safe_prefix}_{stamp}{suffix}"
        checkpoint = base_dir / f"{stem}.pt"
        metrics = metrics_path_for_checkpoint(checkpoint)
        onnx = onnx_path_for_checkpoint(checkpoint)
        if not checkpoint.exists() and not metrics.exists() and not onnx.exists():
            return TrainingArtifactPaths(checkpoint, metrics, onnx, stamp)
    raise RuntimeError(f"Could not allocate a free training artifact path under {base_dir}")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def metrics_path_for_checkpoint(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    return path.with_name(f"{path.stem}_training_metrics.json")


def onnx_path_for_checkpoint(checkpoint_path: str | Path) -> Path:
    return Path(checkpoint_path).with_suffix(".onnx")


def _safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-")
