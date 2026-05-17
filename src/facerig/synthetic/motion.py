"""Motion helpers for synthetic face animation."""

from __future__ import annotations

import numpy as np

from facerig.models.blendshapes import BLENDSHAPE_NAMES
from facerig.synthetic.constraints import apply_constraints

_INDEX = {name: index for index, name in enumerate(BLENDSHAPE_NAMES)}

_MICRO_CHANNELS = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "eyeSquintLeft",
    "eyeSquintRight",
    "cheekSquintLeft",
    "cheekSquintRight",
    "mouthPressLeft",
    "mouthPressRight",
]


def clamp01(values: np.ndarray | float) -> np.ndarray | float:
    """Clamp numeric values to [0, 1]."""

    return np.clip(values, 0.0, 1.0)


def lerp(previous: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    """Linear interpolation with a clamped alpha."""

    alpha = float(np.clip(alpha, 0.0, 1.0))
    return previous + (target - previous) * alpha


def apply_micro_motion(
    values: np.ndarray,
    frame_index: int,
    fps: int,
    phase: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
) -> np.ndarray:
    """Add small non-emotional motion so expressions do not freeze."""

    moved = values.astype(np.float32, copy=True)
    time = frame_index / float(fps)
    amplitude = 0.01 + 0.04 * temperature
    noise_amplitude = 0.002 + 0.006 * temperature

    for channel_offset, blendshape_name in enumerate(_MICRO_CHANNELS):
        index = _INDEX[blendshape_name]
        frequency = 0.45 + 0.23 * channel_offset
        wave = np.sin((time * frequency * 2.0 * np.pi) + phase[channel_offset])
        noise = rng.normal(0.0, noise_amplitude)
        moved[index] += (wave * amplitude * 0.35) + noise

    return apply_constraints(moved)
