"""Command line entry point for synthetic face-rig dataset generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from facerig.synthetic.dataset import (
    SyntheticGenerationConfig,
    generate_dataset,
    save_dataset,
)


def main() -> None:
    args = _parse_args()
    config_data = _load_yaml(args.config)

    data_config = config_data.get("data", {})
    synthetic_config = config_data.get("synthetic", {})
    frame_count = args.frames or int(data_config.get("synthetic_frame_count", 50_000))
    fps = int(data_config.get("fps", 30))
    seed = args.seed if args.seed is not None else int(synthetic_config.get("seed", 42))
    temperature = (
        args.temperature
        if args.temperature is not None
        else float(synthetic_config.get("temperature", 0.35))
    )
    output_path = Path(args.output or synthetic_config.get("output_path", "data/synthetic/synthetic_face_rig.npz"))
    metadata_path = Path(
        args.metadata
        or synthetic_config.get("metadata_path", "data/synthetic/synthetic_face_rig_metadata.json")
    )

    generation_config = SyntheticGenerationConfig(
        frame_count=frame_count,
        fps=fps,
        seed=seed,
        temperature=temperature,
        sequence_min_frames=int(synthetic_config.get("sequence_min_frames", 60)),
        sequence_max_frames=int(synthetic_config.get("sequence_max_frames", 300)),
        delta_time_jitter=float(synthetic_config.get("delta_time_jitter", 0.0)),
        emotion_gap_min_seconds=_optional_float(synthetic_config.get("emotion_gap_min_seconds")),
        emotion_gap_max_seconds=_optional_float(synthetic_config.get("emotion_gap_max_seconds")),
    )

    dataset = generate_dataset(generation_config)
    save_dataset(dataset, output_path, metadata_path, generation_config)

    print(f"Synthetic dataset written: {output_path}")
    print(f"Metadata written: {metadata_path}")
    print(f"X shape: {dataset.x.shape}")
    print(f"y shape: {dataset.y.shape}")
    print(f"temperature: {generation_config.temperature}")
    print(f"seed: {generation_config.seed}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic face-rig training data.")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    return parser.parse_args()


def _load_yaml(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


if __name__ == "__main__":
    main()
