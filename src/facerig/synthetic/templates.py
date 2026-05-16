"""Emotion-to-blendshape templates for synthetic data generation."""

from __future__ import annotations

import numpy as np

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.synthetic.constraints import apply_constraints

_INDEX = {name: index for index, name in enumerate(BLENDSHAPE_NAMES)}

_TEMPLATE_VALUES = {
    "angry": {
        "browDown_L": 0.78,
        "browDown_R": 0.78,
        "eyeSquint_L": 0.48,
        "eyeSquint_R": 0.48,
        "noseSneer_L": 0.16,
        "noseSneer_R": 0.16,
        "mouthFrown_L": 0.22,
        "mouthFrown_R": 0.22,
        "mouthPress_L": 0.58,
        "mouthPress_R": 0.58,
    },
    "happy": {
        "eyeSquint_L": 0.24,
        "eyeSquint_R": 0.24,
        "cheekSquint_L": 0.58,
        "cheekSquint_R": 0.58,
        "mouthSmile_L": 0.86,
        "mouthSmile_R": 0.86,
        "mouthDimple_L": 0.38,
        "mouthDimple_R": 0.38,
        "mouthUpperUp": 0.18,
    },
    "sad": {
        "browInnerUp": 0.68,
        "browOuterUp_L": 0.25,
        "browOuterUp_R": 0.25,
        "eyeWide_L": 0.10,
        "eyeWide_R": 0.10,
        "mouthFrown_L": 0.78,
        "mouthFrown_R": 0.78,
        "mouthPress_L": 0.12,
        "mouthPress_R": 0.12,
    },
    "fear": {
        "browInnerUp": 0.58,
        "browOuterUp_L": 0.48,
        "browOuterUp_R": 0.48,
        "eyeWide_L": 0.82,
        "eyeWide_R": 0.82,
        "mouthFrown_L": 0.28,
        "mouthFrown_R": 0.28,
        "mouthStretch_L": 0.52,
        "mouthStretch_R": 0.52,
        "mouthUpperUp": 0.28,
    },
    "surprise": {
        "browInnerUp": 0.72,
        "browOuterUp_L": 0.76,
        "browOuterUp_R": 0.76,
        "eyeWide_L": 0.90,
        "eyeWide_R": 0.90,
        "mouthStretch_L": 0.45,
        "mouthStretch_R": 0.45,
        "mouthUpperUp": 0.36,
    },
    "disgust": {
        "browDown_L": 0.45,
        "browDown_R": 0.45,
        "eyeSquint_L": 0.42,
        "eyeSquint_R": 0.42,
        "noseSneer_L": 0.78,
        "noseSneer_R": 0.78,
        "mouthFrown_L": 0.32,
        "mouthFrown_R": 0.32,
        "mouthPress_L": 0.36,
        "mouthPress_R": 0.36,
        "mouthDimple_L": 0.24,
        "mouthDimple_R": 0.24,
    },
    "neutral": {
        "mouthPress_L": 0.02,
        "mouthPress_R": 0.02,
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
        ("browDown_L", "browDown_R"),
        ("browOuterUp_L", "browOuterUp_R"),
        ("eyeSquint_L", "eyeSquint_R"),
        ("eyeWide_L", "eyeWide_R"),
        ("cheekSquint_L", "cheekSquint_R"),
        ("noseSneer_L", "noseSneer_R"),
        ("mouthSmile_L", "mouthSmile_R"),
        ("mouthFrown_L", "mouthFrown_R"),
        ("mouthPress_L", "mouthPress_R"),
        ("mouthDimple_L", "mouthDimple_R"),
        ("mouthStretch_L", "mouthStretch_R"),
    ]:
        target[_INDEX[left_name]] *= 1.0 + asymmetry
        target[_INDEX[right_name]] *= 1.0 - asymmetry

    return apply_constraints(target)
