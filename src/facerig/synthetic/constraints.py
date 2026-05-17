"""Blendshape constraint helpers."""

from __future__ import annotations

import numpy as np

from facerig.models.blendshapes import BLENDSHAPE_NAMES

_INDEX = {name: index for index, name in enumerate(BLENDSHAPE_NAMES)}

_CONFLICT_PAIRS = [
    ("mouthSmileLeft", "mouthFrownLeft"),
    ("mouthSmileRight", "mouthFrownRight"),
    ("browDownLeft", "browOuterUpLeft"),
    ("browDownRight", "browOuterUpRight"),
    ("eyeWideLeft", "eyeSquintLeft"),
    ("eyeWideRight", "eyeSquintRight"),
]


def apply_constraints(values: np.ndarray) -> np.ndarray:
    """Clamp values and scale conflicting pairs so their sum stays <= 1."""

    constrained = np.clip(values.astype(np.float32, copy=True), 0.0, 1.0)
    for first_name, second_name in _CONFLICT_PAIRS:
        first = _INDEX[first_name]
        second = _INDEX[second_name]
        pair_sum = constrained[..., first] + constrained[..., second]
        mask = pair_sum > 1.0
        if np.any(mask):
            scale = np.ones_like(pair_sum, dtype=np.float32)
            scale[mask] = 1.0 / pair_sum[mask]
            constrained[..., first] *= scale
            constrained[..., second] *= scale
    return np.clip(constrained, 0.0, 1.0)


def has_valid_constraints(values: np.ndarray, tolerance: float = 1e-6) -> bool:
    """Return True when all configured conflict pairs are valid."""

    checked = np.asarray(values)
    for first_name, second_name in _CONFLICT_PAIRS:
        first = _INDEX[first_name]
        second = _INDEX[second_name]
        if np.any(checked[..., first] + checked[..., second] > 1.0 + tolerance):
            return False
    return True
