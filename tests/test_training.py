"""Tests for training and ONNX export."""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facerig.models.gru import FaceRigGRU
from facerig.synthetic.dataset import SyntheticGenerationConfig, generate_dataset, save_dataset
from facerig.training.data import load_npz_dataset, load_sequence_npz_dataset
from facerig.training.evaluate import evaluate_training
from facerig.training.export_onnx import export_onnx
from facerig.training.train import TrainingRunConfig, list_training_checkpoints, train_model


class TrainingTests(unittest.TestCase):
    def test_gru_shape_range_and_step_bound(self) -> None:
        model = FaceRigGRU(max_step=0.05, reference_dt=0.05)
        values = torch.zeros(4, 35)
        values[:, 31] = 0.05
        output = model(values)

        self.assertEqual(tuple(output.next_face.shape), (4, 24))
        self.assertEqual(tuple(output.hidden.shape), (4, 64))
        self.assertTrue(torch.all(output.next_face >= 0.0))
        self.assertTrue(torch.all(output.next_face <= 1.0))
        self.assertLessEqual(float(output.delta_effect.detach().abs().max()), 0.050001)

    def test_gru_zero_delta_time_does_not_move_face(self) -> None:
        model = FaceRigGRU(max_step=0.05, reference_dt=0.05, warmup_steps=0)
        values = torch.zeros(2, 35)
        values[:, 7:31] = 0.4
        values[:, 31] = 0.0
        output = model(values)

        self.assertTrue(torch.allclose(output.next_face, values[:, 7:31]))

    def test_dataset_loader_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.npz"
            np.savez(path, X=np.zeros((8, 35), dtype=np.float32), y=np.zeros((8, 24), dtype=np.float32))

            bundle = load_npz_dataset(path)

        self.assertEqual(tuple(bundle.x.shape), (8, 35))
        self.assertEqual(tuple(bundle.y.shape), (8, 24))

    def test_sequence_dataset_loader_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.npz"
            np.savez(
                path,
                X=np.zeros((12, 35), dtype=np.float32),
                y=np.zeros((12, 24), dtype=np.float32),
                sequence_ids=np.zeros(12, dtype=np.int32),
                frame_ids=np.arange(12, dtype=np.int32),
            )

            bundle = load_sequence_npz_dataset(path, sequence_window=4, sequence_stride=4)

        self.assertEqual(tuple(bundle.x.shape), (3, 4, 35))
        self.assertEqual(tuple(bundle.y.shape), (3, 4, 24))

    def test_mini_training_and_onnx_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "synthetic.npz"
            metadata_path = root / "synthetic_metadata.json"
            checkpoint_path = root / "facerig_gru.pt"
            metrics_path = root / "metrics.json"
            onnx_path = root / "facerig_gru.onnx"

            synthetic_config = SyntheticGenerationConfig(
                frame_count=192,
                seed=21,
                sequence_min_frames=96,
                sequence_max_frames=96,
            )
            synthetic_dataset = generate_dataset(synthetic_config)
            save_dataset(synthetic_dataset, data_path, metadata_path, synthetic_config)

            metrics = train_model(
                TrainingRunConfig(
                    data_path=data_path,
                    checkpoint_path=checkpoint_path,
                    metrics_path=metrics_path,
                    checkpoint_dir=root / "checkpoints",
                    epochs=2,
                    batch_size=4,
                    device="cpu",
                    log_interval=1,
                    sequence_window=32,
                    sequence_stride=16,
                )
            )
            export_onnx(checkpoint_path, onnx_path)
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            checkpoint_exists = checkpoint_path.exists()
            metrics_exists = metrics_path.exists()
            onnx_exists = onnx_path.exists()
            best_history_val = min(row["val_loss"] for row in metrics["history"])

        self.assertTrue(checkpoint_exists)
        self.assertTrue(metrics_exists)
        self.assertTrue(onnx_exists)
        self.assertEqual(metrics["epochs"], 2)
        self.assertAlmostEqual(metrics["best_val_loss"], best_history_val)
        self.assertIn("final_train_components", metrics)
        self.assertIn("final_val_components", metrics)
        self.assertIn("pose_loss", metrics["final_val_components"])
        self.assertIn("val_pose_loss", metrics["history"][-1])

    def test_training_progress_callback_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "synthetic.npz"
            metadata_path = root / "synthetic_metadata.json"
            checkpoint_path = root / "facerig_gru.pt"
            metrics_path = root / "metrics.json"
            events: list[dict] = []
            stop_event = threading.Event()

            synthetic_config = SyntheticGenerationConfig(
                frame_count=160,
                seed=31,
                sequence_min_frames=80,
                sequence_max_frames=80,
            )
            synthetic_dataset = generate_dataset(synthetic_config)
            save_dataset(synthetic_dataset, data_path, metadata_path, synthetic_config)

            def on_progress(event: dict) -> None:
                events.append(event)
                if event.get("event") == "epoch":
                    stop_event.set()

            metrics = train_model(
                TrainingRunConfig(
                    data_path=data_path,
                    checkpoint_path=checkpoint_path,
                    metrics_path=metrics_path,
                    checkpoint_dir=root / "checkpoints",
                    epochs=5,
                    batch_size=4,
                    device="cpu",
                    log_interval=1,
                    sequence_window=32,
                    sequence_stride=16,
                ),
                progress_callback=on_progress,
                stop_event=stop_event,
            )

        self.assertTrue(any(event.get("event") == "started" for event in events))
        self.assertTrue(any(event.get("event") == "epoch" for event in events))
        self.assertTrue(metrics["stopped"])
        self.assertLess(metrics["completed_epochs"], 5)

    def test_training_diagnosis_skips_invalid_history_rows(self) -> None:
        diagnosis = evaluate_training(
            [
                {"event": "started"},
                {"train_loss": "bad", "val_loss": 0.2},
                {"train_loss": 0.2, "val_loss": 0.21},
                {"train_loss": 0.1, "val_loss": 0.11},
            ]
        )

        self.assertEqual(diagnosis.metrics["epoch_count"], 2)
        self.assertEqual(diagnosis.metrics["skipped_rows"], 2)
        self.assertIn(diagnosis.overall_status, {"healthy", "warning", "critical"})

    def test_training_diagnosis_warns_when_completed_target_is_missed(self) -> None:
        history = [
            {"train_loss": 0.00070, "val_loss": 0.0040},
            {"train_loss": 0.00064, "val_loss": 0.0032},
            {"train_loss": 0.00061, "val_loss": 0.0028},
            {"train_loss": 0.00059, "val_loss": 0.0026},
        ]

        diagnosis = evaluate_training(
            history,
            {
                "epochs": 4,
                "completed_epochs": 4,
                "target_train_loss": 0.00025,
                "target_val_loss": 0.0004,
                "overfit_gap_ratio": 4.0,
            },
        )

        labels = {item.label for item in diagnosis.diagnoses}
        self.assertEqual(diagnosis.overall_status, "warning")
        self.assertIn("target_not_reached", labels)
        self.assertIn("generalization_gap", labels)

    def test_training_diagnosis_warns_for_aborted_run(self) -> None:
        diagnosis = evaluate_training(
            [
                {"train_loss": 0.01, "val_loss": 0.02},
                {"train_loss": 0.008, "val_loss": 0.018},
                {"train_loss": 0.006, "val_loss": 0.016},
            ],
            {
                "epochs": 10,
                "completed_epochs": 3,
                "stopped": True,
                "stop_reason": "aborted",
            },
        )

        labels = {item.label for item in diagnosis.diagnoses}
        self.assertEqual(diagnosis.overall_status, "warning")
        self.assertIn("aborted_run", labels)

    def test_training_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "synthetic.npz"
            metadata_path = root / "synthetic_metadata.json"
            checkpoint_path = root / "facerig_gru.pt"
            metrics_path = root / "metrics.json"
            checkpoint_dir = root / "training_checkpoints"

            synthetic_config = SyntheticGenerationConfig(
                frame_count=192,
                seed=41,
                sequence_min_frames=96,
                sequence_max_frames=96,
            )
            synthetic_dataset = generate_dataset(synthetic_config)
            save_dataset(synthetic_dataset, data_path, metadata_path, synthetic_config)

            first = train_model(
                TrainingRunConfig(
                    data_path=data_path,
                    checkpoint_path=checkpoint_path,
                    metrics_path=metrics_path,
                    checkpoint_dir=checkpoint_dir,
                    checkpoint_interval=1,
                    epochs=2,
                    batch_size=4,
                    device="cpu",
                    log_interval=1,
                    sequence_window=32,
                    sequence_stride=16,
                )
            )
            entries = list_training_checkpoints(checkpoint_dir)["entries"]
            resume_path = next(item["path"] for item in entries if item["epoch"] == 2)

            resumed = train_model(
                TrainingRunConfig(
                    data_path=data_path,
                    checkpoint_path=checkpoint_path,
                    metrics_path=metrics_path,
                    checkpoint_dir=checkpoint_dir,
                    checkpoint_interval=1,
                    resume_checkpoint=Path(resume_path),
                    epochs=3,
                    batch_size=4,
                    device="cpu",
                    log_interval=1,
                    sequence_window=32,
                    sequence_stride=16,
                )
            )

        self.assertEqual(first["completed_epochs"], 2)
        self.assertEqual(resumed["completed_epochs"], 3)
        self.assertEqual(resumed["history"][0]["epoch"], 1)
        self.assertEqual(resumed["history"][-1]["epoch"], 3)
        self.assertEqual(resumed["resume_checkpoint"], resume_path)
