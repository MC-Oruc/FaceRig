"""Tests for training and ONNX export."""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facerig.models.gru import FaceRigGRU
from facerig.synthetic.dataset import SyntheticGenerationConfig, generate_dataset, save_dataset
from facerig.training.artifacts import metrics_path_for_checkpoint, new_artifact_paths
from facerig.training.data import load_npz_dataset, load_sequence_npz_dataset
from facerig.training.evaluate import evaluate_training
from facerig.training.export_onnx import export_onnx
from facerig.training.train import (
    TrainingRunConfig,
    _automatic_stop_reason,
    _run_signature,
    _teacher_forcing_ratio,
    build_training_config,
    list_training_checkpoints,
    train_model,
)


class TrainingTests(unittest.TestCase):
    def test_new_artifact_paths_use_timestamp_and_avoid_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = new_artifact_paths(root, "models/trained", timestamp="20260603-120000")
            first.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            first.checkpoint.write_bytes(b"exists")

            second = new_artifact_paths(root, "models/trained", timestamp="20260603-120000")

        self.assertEqual(first.checkpoint.name, "facerig_gru_20260603-120000.pt")
        self.assertEqual(second.checkpoint.name, "facerig_gru_20260603-120000_01.pt")
        self.assertEqual(second.metrics, metrics_path_for_checkpoint(second.checkpoint))

    def test_build_training_config_defaults_to_timestamped_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "train_config.yaml"
            artifact_dir = root / "models" / "trained"
            config_path.write_text(
                "export:\n"
                f"  artifact_dir: {artifact_dir.as_posix()}\n"
                "  checkpoint_prefix: facerig_gru\n"
                "training:\n"
                "  checkpoint_dir: models/training_checkpoints\n",
                encoding="utf-8",
            )
            args = SimpleNamespace(
                config=str(config_path),
                data=None,
                checkpoint=None,
                metrics=None,
                checkpoint_dir=None,
                checkpoint_interval=None,
                resume=None,
                epochs=1,
                batch_size=2,
                lr=None,
                device="cpu",
            )

            config = build_training_config(args)

        self.assertEqual(config.checkpoint_path.parent, artifact_dir)
        self.assertTrue(config.checkpoint_path.name.startswith("facerig_gru_"))
        self.assertEqual(config.checkpoint_path.suffix, ".pt")
        self.assertEqual(config.metrics_path, metrics_path_for_checkpoint(config.checkpoint_path))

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
        self.assertIn("final_train_rollout_loss", metrics)
        self.assertIn("final_train_rollout_components", metrics)
        self.assertIn("final_val_components", metrics)
        self.assertIn("pose_loss", metrics["final_train_rollout_components"])
        self.assertIn("pose_loss", metrics["final_val_components"])
        self.assertIn("train_rollout_loss", metrics["history"][-1])
        self.assertIn("train_rollout_pose_loss", metrics["history"][-1])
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

    def test_training_diagnosis_uses_rollout_loss_for_gap(self) -> None:
        diagnosis = evaluate_training(
            [
                {"train_loss": 0.00010, "train_rollout_loss": 0.012, "val_loss": 0.013},
                {"train_loss": 0.00009, "train_rollout_loss": 0.011, "val_loss": 0.012},
                {"train_loss": 0.00008, "train_rollout_loss": 0.010, "val_loss": 0.011},
            ],
            {
                "epochs": 3,
                "completed_epochs": 3,
                "target_train_loss": 0.0006,
                "target_val_loss": 0.002,
                "overfit_gap_ratio": 4.0,
            },
        )

        labels = {item.label for item in diagnosis.diagnoses}
        self.assertEqual(diagnosis.metrics["gap_basis"], "train_rollout_loss")
        self.assertAlmostEqual(diagnosis.metrics["loss_gap_ratio"], 1.1)
        self.assertNotIn("generalization_gap", labels)
        self.assertIn("Train rollout loss", diagnosis.summary)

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

    def test_training_diagnosis_warns_for_premature_train_target_stop(self) -> None:
        history = [
            {"train_loss": 0.00012, "val_loss": 0.0040},
            {"train_loss": 0.00013, "val_loss": 0.0034},
            {
                "train_loss": 0.00013,
                "val_loss": 0.0030,
                "early_stopped": True,
                "stop_reason": "target_train_loss",
            },
        ]

        diagnosis = evaluate_training(
            history,
            {
                "epochs": 400,
                "completed_epochs": 212,
                "early_stopped": True,
                "stop_reason": "target_train_loss",
                "target_train_loss": 0.0006,
                "target_val_loss": 0.002,
                "overfit_gap_ratio": 4.0,
            },
        )

        labels = {item.label for item in diagnosis.diagnoses}
        self.assertEqual(diagnosis.overall_status, "warning")
        self.assertIn("premature_train_target_stop", labels)
        self.assertIn("generalization_gap", labels)

    def test_training_diagnosis_ignores_old_stop_reason_after_resume(self) -> None:
        diagnosis = evaluate_training(
            [
                {
                    "train_loss": 0.00013,
                    "val_loss": 0.0030,
                    "early_stopped": True,
                    "stop_reason": "target_train_loss",
                },
                {"train_loss": 0.00020, "val_loss": 0.0025, "stop_reason": None},
                {"train_loss": 0.00030, "val_loss": 0.0022, "stop_reason": None},
            ],
            {
                "epochs": 400,
                "completed_epochs": 400,
                "early_stopped": False,
                "stop_reason": None,
                "target_train_loss": 0.0006,
                "target_val_loss": 0.002,
                "overfit_gap_ratio": 4.0,
            },
        )

        labels = {item.label for item in diagnosis.diagnoses}
        self.assertNotIn("premature_train_target_stop", labels)

    def test_auto_stop_does_not_stop_on_train_loss_when_disabled(self) -> None:
        reason = _automatic_stop_reason(
            epoch=100,
            train_loss=0.0001,
            val_loss=0.0029,
            stale_epochs=0,
            config=TrainingRunConfig(
                target_train_loss=0.0006,
                target_val_loss=0.002,
                early_stopping_min_epochs=40,
            ),
        )

        self.assertIsNone(reason)

    def test_auto_stop_can_stop_on_train_loss_when_enabled(self) -> None:
        reason = _automatic_stop_reason(
            epoch=100,
            train_loss=0.0001,
            val_loss=0.0029,
            stale_epochs=0,
            config=TrainingRunConfig(
                target_train_loss=0.0006,
                target_val_loss=0.002,
                early_stopping_min_epochs=40,
                stop_on_target_train_loss=True,
            ),
        )

        self.assertEqual(reason, "target_train_loss")

    def test_teacher_forcing_uses_epoch_decay_window(self) -> None:
        config = TrainingRunConfig(
            epochs=4000,
            final_teacher_forcing_ratio=0.0,
            teacher_decay_start_epoch=200,
            teacher_decay_epochs=800,
        )

        self.assertAlmostEqual(_teacher_forcing_ratio(199, config), 1.0)
        self.assertAlmostEqual(_teacher_forcing_ratio(200, config), 1.0)
        self.assertAlmostEqual(_teacher_forcing_ratio(600, config), 0.5)
        self.assertAlmostEqual(_teacher_forcing_ratio(1000, config), 0.0)

    def test_run_signature_ignores_stop_rules(self) -> None:
        base = {
            "dataset": {"path": "data.npz", "size_bytes": 10, "mtime_ns": 1},
            "model": {"hidden_size": 64},
            "training": {
                "batch_size": 256,
                "learning_rate": 0.0005,
                "weight_decay": 0.0001,
                "validation_split": 0.1,
                "seed": 42,
                "final_teacher_forcing_ratio": 0.4,
                "warmup_loss_steps": 4,
                "target_val_loss": 0.002,
                "target_train_loss": 0.0006,
            },
            "stop_rules": {
                "stop_on_target_train_loss": False,
                "target_val_loss": 0.002,
            },
        }
        changed = {
            **base,
            "training": {
                **base["training"],
                "target_val_loss": 0.001,
                "target_train_loss": 0.0002,
            },
            "stop_rules": {
                "stop_on_target_train_loss": True,
                "target_val_loss": 0.001,
            },
        }

        self.assertEqual(_run_signature(base), _run_signature(changed))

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
