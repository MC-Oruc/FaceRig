"""Tests for BEAT facial JSON conversion into FaceRig datasets."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.training.data import load_npz_dataset, load_sequence_npz_dataset
from facerig.training.train import TrainingRunConfig, train_model
from scripts.prepare_beat_facerig import (
    BeatJsonClip,
    PrepareConfig,
    convert_json_clips,
    prepare_dataset,
    pseudo_label_emotions,
    save_dataset,
)


class PrepareBeatFaceRigTests(unittest.TestCase):
    def test_convert_json_maps_shapes_labels_and_mouth_upper_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "clip.json"
            _write_beat_json(
                json_path,
                names=[
                    "mouthSmileLeft",
                    "mouthSmileRight",
                    "cheekSquintLeft",
                    "cheekSquintRight",
                    "mouthUpperUpLeft",
                    "mouthUpperUpRight",
                ],
                frame_count=6,
            )
            clip = _clip(json_path)
            config = PrepareConfig(
                target_frames=4,
                output_path=root / "out.npz",
                metadata_path=root / "out_metadata.json",
                raw_dir=root,
            )

            dataset, summaries = convert_json_clips([(clip, json_path)], config)

        mouth_upper = BLENDSHAPE_NAMES.index("mouthUpperUp")
        happy = EMOTION_NAMES.index("happy")
        self.assertEqual(dataset["X"].shape, (4, 35))
        self.assertEqual(dataset["y"].shape, (4, 24))
        self.assertEqual(dataset["emotion_values"].shape, (4, 7))
        self.assertTrue(np.all(dataset["X"] >= 0.0))
        self.assertTrue(np.all(dataset["X"] <= 1.0))
        self.assertTrue(np.all(dataset["y"] >= 0.0))
        self.assertTrue(np.all(dataset["y"] <= 1.0))
        self.assertTrue(np.allclose(dataset["y"][:, mouth_upper], 0.4))
        self.assertGreater(float(dataset["emotion_values"][:, happy].max()), 0.0)
        self.assertTrue(np.allclose(dataset["previous_blendshapes"][0], 0.0))
        self.assertTrue(np.allclose(dataset["previous_blendshapes"][1:], dataset["y"][:-1]))
        self.assertEqual(summaries[0]["source_frame_count"], 6)
        self.assertEqual(summaries[0]["used_frame_count"], 4)
        self.assertTrue(summaries[0]["trimmed"])

    def test_missing_channels_are_zero_filled_and_pseudo_labels_stay_in_range(self) -> None:
        values = np.zeros((3, len(BLENDSHAPE_NAMES)), dtype=np.float32)
        values[:, BLENDSHAPE_NAMES.index("browDownLeft")] = 0.8
        values[:, BLENDSHAPE_NAMES.index("browDownRight")] = 0.8
        emotions = pseudo_label_emotions(values)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "clip.json"
            _write_beat_json(json_path, names=["browDownLeft", "browDownRight"], frame_count=3)
            dataset, _ = convert_json_clips(
                [(_clip(json_path), json_path)],
                PrepareConfig(target_frames=3, output_path=root / "out.npz", metadata_path=root / "meta.json"),
            )

        missing = BLENDSHAPE_NAMES.index("mouthSmileLeft")
        self.assertTrue(np.all(emotions >= 0.0))
        self.assertTrue(np.all(emotions <= 1.0))
        self.assertGreater(float(emotions[:, EMOTION_NAMES.index("angry")].max()), 0.0)
        self.assertTrue(np.allclose(dataset["y"][:, missing], 0.0))

    def test_prepare_refuses_existing_output_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out.npz"
            metadata = root / "out_metadata.json"
            output.write_bytes(b"exists")

            with self.assertRaises(FileExistsError):
                prepare_dataset(
                    PrepareConfig(
                        target_frames=4,
                        output_path=output,
                        metadata_path=metadata,
                        raw_dir=root / "raw",
                    )
                )

    def test_saved_dataset_loads_as_frame_and_sequence_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "clip.json"
            _write_beat_json(json_path, names=["mouthSmileLeft", "mouthSmileRight"], frame_count=12)
            config = PrepareConfig(
                target_frames=12,
                output_path=root / "out.npz",
                metadata_path=root / "out_metadata.json",
                raw_dir=root,
            )
            dataset, clips = convert_json_clips([(_clip(json_path), json_path)], config)
            save_dataset(dataset, clips, config)

            frame_bundle = load_npz_dataset(config.output_path)
            sequence_bundle = load_sequence_npz_dataset(
                config.output_path,
                sequence_window=4,
                sequence_stride=4,
            )

        self.assertEqual(tuple(frame_bundle.x.shape), (12, 35))
        self.assertEqual(tuple(frame_bundle.y.shape), (12, 24))
        self.assertEqual(tuple(sequence_bundle.x.shape), (3, 4, 35))
        self.assertEqual(tuple(sequence_bundle.y.shape), (3, 4, 24))

    def test_mini_training_smoke_with_converted_beat_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "clip.json"
            _write_beat_json(
                json_path,
                names=[
                    "mouthSmileLeft",
                    "mouthSmileRight",
                    "browDownLeft",
                    "browDownRight",
                    "eyeWideLeft",
                    "eyeWideRight",
                ],
                frame_count=32,
            )
            config = PrepareConfig(
                target_frames=32,
                output_path=root / "beat.npz",
                metadata_path=root / "beat_metadata.json",
                raw_dir=root,
            )
            dataset, clips = convert_json_clips([(_clip(json_path), json_path)], config)
            save_dataset(dataset, clips, config)

            metrics = train_model(
                TrainingRunConfig(
                    data_path=config.output_path,
                    checkpoint_path=root / "facerig_gru.pt",
                    metrics_path=root / "metrics.json",
                    checkpoint_dir=root / "training_checkpoints",
                    epochs=1,
                    batch_size=2,
                    device="cpu",
                    log_interval=1,
                    sequence_window=8,
                    sequence_stride=8,
                    checkpoint_interval=0,
                )
            )

        self.assertEqual(metrics["completed_epochs"], 1)
        self.assertEqual(metrics["data_path"], str(config.output_path))


def _clip(path: Path) -> BeatJsonClip:
    return BeatJsonClip(
        speaker=1,
        stem=path.stem,
        json_path=path.name,
        json_size=path.stat().st_size,
    )


def _write_beat_json(path: Path, names: list[str], frame_count: int) -> None:
    frames = []
    for frame in range(frame_count):
        weights = []
        for index, name in enumerate(names):
            base = 0.1 + 0.03 * frame + 0.01 * index
            if name in {"mouthUpperUpLeft", "mouthUpperUpRight"}:
                base = 0.4
            weights.append(float(min(base, 0.95)))
        frames.append({"time": frame / 30.0, "weights": weights, "rotation": []})
    path.write_text(json.dumps({"names": names, "frames": frames}), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
