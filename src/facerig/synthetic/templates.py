"""Emotion-to-blendshape templates for synthetic data generation."""

from __future__ import annotations

import numpy as np

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.synthetic.constraints import apply_constraints

_INDEX = {name: index for index, name in enumerate(BLENDSHAPE_NAMES)}

_TEMPLATE_VALUES = {
    "angry": {
        "browDownLeft": 0.78,
        "browDownRight": 0.78,
        "eyeSquintLeft": 0.48,
        "eyeSquintRight": 0.48,
        "noseSneerLeft": 0.16,
        "noseSneerRight": 0.16,
        "mouthFrownLeft": 0.22,
        "mouthFrownRight": 0.22,
        "mouthPressLeft": 0.58,
        "mouthPressRight": 0.58,
    },
    "happy": {
        "eyeSquintLeft": 0.24,
        "eyeSquintRight": 0.24,
        "cheekSquintLeft": 0.58,
        "cheekSquintRight": 0.58,
        "mouthSmileLeft": 0.86,
        "mouthSmileRight": 0.86,
        "mouthDimpleLeft": 0.38,
        "mouthDimpleRight": 0.38,
        "mouthUpperUp": 0.18,
    },
    "sad": {
        "browInnerUp": 0.68,
        "browOuterUpLeft": 0.25,
        "browOuterUpRight": 0.25,
        "eyeWideLeft": 0.10,
        "eyeWideRight": 0.10,
        "mouthFrownLeft": 0.78,
        "mouthFrownRight": 0.78,
        "mouthPressLeft": 0.12,
        "mouthPressRight": 0.12,
    },
    "fear": {
        "browInnerUp": 0.58,
        "browOuterUpLeft": 0.48,
        "browOuterUpRight": 0.48,
        "eyeWideLeft": 0.82,
        "eyeWideRight": 0.82,
        "mouthFrownLeft": 0.28,
        "mouthFrownRight": 0.28,
        "mouthStretchLeft": 0.52,
        "mouthStretchRight": 0.52,
        "mouthUpperUp": 0.28,
    },
    "surprise": {
        "browInnerUp": 0.72,
        "browOuterUpLeft": 0.76,
        "browOuterUpRight": 0.76,
        "eyeWideLeft": 0.90,
        "eyeWideRight": 0.90,
        "mouthStretchLeft": 0.45,
        "mouthStretchRight": 0.45,
        "mouthUpperUp": 0.36,
    },
    "disgust": {
        "browDownLeft": 0.45,
        "browDownRight": 0.45,
        "eyeSquintLeft": 0.42,
        "eyeSquintRight": 0.42,
        "noseSneerLeft": 0.78,
        "noseSneerRight": 0.78,
        "mouthFrownLeft": 0.32,
        "mouthFrownRight": 0.32,
        "mouthPressLeft": 0.36,
        "mouthPressRight": 0.36,
        "mouthDimpleLeft": 0.24,
        "mouthDimpleRight": 0.24,
    },
    "neutral": {
        "mouthPressLeft": 0.02,
        "mouthPressRight": 0.02,
    },
}


def template_matrix() -> np.ndarray:
    """Return templates aligned to EMOTION_NAMES and BLENDSHAPE_NAMES."""

    matrix = np.zeros((len(EMOTION_NAMES), len(BLENDSHAPE_NAMES)), dtype=np.float32)
    for emotion_index, emotion_name in enumerate(EMOTION_NAMES):
        for blendshape_name, value in _TEMPLATE_VALUES[emotion_name].items():
            matrix[emotion_index, _INDEX[blendshape_name]] = value
    return apply_constraints(matrix)


def target_from_emotion(
    emotion_values: np.ndarray,
    style_values: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
) -> np.ndarray:
    """Build one noisy target pose from an emotion vector."""

    template = emotion_values.astype(np.float32) @ template_matrix()
    max_emotion = float(np.max(emotion_values[:6]))
    if max_emotion <= 0.001:
        template = template_matrix()[EMOTION_NAMES.index("neutral")].copy()

    noise_scale = 0.015 + 0.05 * temperature
    target = template + rng.normal(0.0, noise_scale, size=template.shape).astype(np.float32)

    intensity_bias = 0.92 + 0.18 * float(style_values[0])
    asymmetry = (float(style_values[1]) - 0.5) * (0.04 + 0.08 * temperature)
    target *= intensity_bias
    for left_name, right_name in [
        ("browDownLeft", "browDownRight"),
        ("browOuterUpLeft", "browOuterUpRight"),
        ("eyeSquintLeft", "eyeSquintRight"),
        ("eyeWideLeft", "eyeWideRight"),
        ("cheekSquintLeft", "cheekSquintRight"),
        ("noseSneerLeft", "noseSneerRight"),
        ("mouthSmileLeft", "mouthSmileRight"),
        ("mouthFrownLeft", "mouthFrownRight"),
        ("mouthPressLeft", "mouthPressRight"),
        ("mouthDimpleLeft", "mouthDimpleRight"),
        ("mouthStretchLeft", "mouthStretchRight"),
    ]:
        target[_INDEX[left_name]] *= 1.0 + asymmetry
        target[_INDEX[right_name]] *= 1.0 - asymmetry

    return apply_constraints(target)
