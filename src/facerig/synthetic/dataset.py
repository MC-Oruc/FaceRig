"""Synthetic dataset generation for parameter based face rig training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.synthetic.constraints import apply_constraints
from facerig.synthetic.motion import apply_micro_motion, lerp
from facerig.synthetic.templates import target_from_emotion


@dataclass(frozen=True)
class SyntheticGenerationConfig:
    frame_count: int = 50_000
    fps: int = 30
    seed: int = 42
    temperature: float = 0.35
    sequence_min_frames: int = 60
    sequence_max_frames: int = 300


@dataclass(frozen=True)
class SyntheticDataset:
    x: np.ndarray
    y: np.ndarray
    emotion_values: np.ndarray
    previous_blendshapes: np.ndarray
    current_blendshapes: np.ndarray
    style_values: np.ndarray
    sequence_ids: np.ndarray
    frame_ids: np.ndarray


def generate_dataset(config: SyntheticGenerationConfig) -> SyntheticDataset:
    """Generate a deterministic synthetic dataset."""

    if config.frame_count <= 0:
        raise ValueError("frame_count must be greater than 0")
    if config.fps <= 0:
        raise ValueError("fps must be greater than 0")
    if config.sequence_min_frames <= 1:
        raise ValueError("sequence_min_frames must be greater than 1")
    if config.sequence_max_frames < config.sequence_min_frames:
        raise ValueError("sequence_max_frames must be >= sequence_min_frames")

    temperature = float(np.clip(config.temperature, 0.0, 1.0))
    rng = np.random.default_rng(config.seed)
    delta_time = 1.0 / float(config.fps)

    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    emotion_rows: list[np.ndarray] = []
    previous_rows: list[np.ndarray] = []
    current_rows: list[np.ndarray] = []
    style_rows: list[np.ndarray] = []
    sequence_rows: list[int] = []
    frame_rows: list[int] = []

    sequence_id = 0
    while len(y_rows) < config.frame_count:
        sequence_length = int(
            rng.integers(config.sequence_min_frames, config.sequence_max_frames + 1)
        )
        remaining = config.frame_count - len(y_rows)
        sequence_length = min(sequence_length, remaining)
        rows = _generate_sequence(
            sequence_id=sequence_id,
            sequence_length=sequence_length,
            fps=config.fps,
            delta_time=delta_time,
            rng=rng,
            temperature=temperature,
        )
        for row in rows:
            x_rows.append(row["x"])
            y_rows.append(row["y"])
            emotion_rows.append(row["emotion"])
            previous_rows.append(row["previous"])
            current_rows.append(row["current"])
            style_rows.append(row["style"])
            sequence_rows.append(row["sequence_id"])
            frame_rows.append(row["frame_id"])
        sequence_id += 1

    return SyntheticDataset(
        x=np.asarray(x_rows, dtype=np.float32),
        y=np.asarray(y_rows, dtype=np.float32),
        emotion_values=np.asarray(emotion_rows, dtype=np.float32),
        previous_blendshapes=np.asarray(previous_rows, dtype=np.float32),
        current_blendshapes=np.asarray(current_rows, dtype=np.float32),
        style_values=np.asarray(style_rows, dtype=np.float32),
        sequence_ids=np.asarray(sequence_rows, dtype=np.int32),
        frame_ids=np.asarray(frame_rows, dtype=np.int32),
    )


def save_dataset(
    dataset: SyntheticDataset,
    output_path: Path,
    metadata_path: Path,
    config: SyntheticGenerationConfig,
) -> None:
    """Save generated arrays and metadata."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        X=dataset.x,
        y=dataset.y,
        emotion_values=dataset.emotion_values,
        previous_blendshapes=dataset.previous_blendshapes,
        current_blendshapes=dataset.current_blendshapes,
        style_values=dataset.style_values,
        sequence_ids=dataset.sequence_ids,
        frame_ids=dataset.frame_ids,
        emotion_names=np.asarray(EMOTION_NAMES),
        blendshape_names=np.asarray(BLENDSHAPE_NAMES),
    )

    metadata = {
        "config": asdict(config),
        "x_shape": list(dataset.x.shape),
        "y_shape": list(dataset.y.shape),
        "input_layout": {
            "emotion": [0, 7],
            "previous_blendshape": [7, 31],
            "time": [31, 33],
            "style": [33, 35],
        },
        "target_layout": {"blendshape": [0, 24]},
        "emotion_names": EMOTION_NAMES,
        "blendshape_names": BLENDSHAPE_NAMES,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _generate_sequence(
    sequence_id: int,
    sequence_length: int,
    fps: int,
    delta_time: float,
    rng: np.random.Generator,
    temperature: float,
) -> list[dict[str, np.ndarray | int]]:
    style = _sample_style(rng)
    emotion = np.zeros(len(EMOTION_NAMES), dtype=np.float32)
    emotion[EMOTION_NAMES.index("neutral")] = 1.0
    current = target_from_emotion(emotion, style, rng, temperature)

    rows: list[dict[str, np.ndarray | int]] = []
    time_since_update = 0.0
    next_update_frame = 0
    micro_phase = rng.uniform(0.0, 2.0 * np.pi, size=9).astype(np.float32)

    for frame_id in range(sequence_length):
        if frame_id >= next_update_frame:
            emotion = _sample_emotion(rng, temperature)
            time_since_update = 0.0
            next_update_frame = frame_id + _sample_update_gap_frames(rng, fps, temperature)

        previous = current.copy()
        target = target_from_emotion(emotion, style, rng, temperature)
        smoothing_speed = float(rng.uniform(4.0, 8.0 + 6.0 * temperature))
        alpha = smoothing_speed * delta_time
        current = lerp(previous, target, alpha)
        current = apply_micro_motion(current, frame_id, fps, micro_phase, rng, temperature)
        current = apply_constraints(current)

        delta_time_normalized = np.clip(delta_time / 0.1, 0.0, 1.0)
        time_since_update_normalized = np.clip(time_since_update / 5.0, 0.0, 1.0)
        time_values = np.asarray(
            [delta_time_normalized, time_since_update_normalized], dtype=np.float32
        )
        x = np.concatenate([emotion, previous, time_values, style]).astype(np.float32)

        rows.append(
            {
                "x": x,
                "y": current.astype(np.float32),
                "emotion": emotion.copy(),
                "previous": previous.astype(np.float32),
                "current": current.astype(np.float32),
                "style": style.copy(),
                "sequence_id": sequence_id,
                "frame_id": frame_id,
            }
        )
        time_since_update += delta_time

    return rows


def _sample_style(rng: np.random.Generator) -> np.ndarray:
    primary = float(rng.uniform(0.0, 1.0))
    return np.asarray([primary, 1.0 - primary], dtype=np.float32)


def _sample_update_gap_frames(
    rng: np.random.Generator,
    fps: int,
    temperature: float,
) -> int:
    min_seconds = max(0.35, 1.5 - temperature * 0.9)
    max_seconds = 4.5 + temperature * 4.0
    seconds = float(rng.uniform(min_seconds, max_seconds))
    return max(1, int(round(seconds * fps)))


def _sample_emotion(rng: np.random.Generator, temperature: float) -> np.ndarray:
    emotion = np.zeros(len(EMOTION_NAMES), dtype=np.float32)
    primary_index = int(rng.integers(0, len(EMOTION_NAMES)))
    primary_value = float(rng.uniform(0.35, 1.0))
    emotion[primary_index] = primary_value

    secondary_count = int(rng.integers(0, 1 + max(1, round(temperature * 3.0))))
    secondary_candidates = [index for index in range(len(EMOTION_NAMES)) if index != primary_index]
    rng.shuffle(secondary_candidates)
    for secondary_index in secondary_candidates[:secondary_count]:
        emotion[secondary_index] = float(rng.uniform(0.02, 0.35 + 0.25 * temperature))

    neutral_index = EMOTION_NAMES.index("neutral")
    non_neutral_max = float(np.max(np.delete(emotion, neutral_index)))
    if primary_index != neutral_index:
        neutral_base = max(0.0, 1.0 - non_neutral_max)
        emotion[neutral_index] = max(
            emotion[neutral_index],
            neutral_base * float(rng.uniform(0.15, 0.55)),
        )
    else:
        emotion[neutral_index] = max(emotion[neutral_index], float(rng.uniform(0.75, 1.0)))

    jitter = rng.normal(0.0, 0.015 * temperature, size=emotion.shape).astype(np.float32)
    return np.clip(emotion + jitter, 0.0, 1.0).astype(np.float32)
