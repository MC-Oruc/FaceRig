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

from facerig.models.mlp import FaceRigMLP
from facerig.synthetic.dataset import SyntheticGenerationConfig, generate_dataset, save_dataset
from facerig.training.data import load_npz_dataset
from facerig.training.evaluate import evaluate_training
from facerig.training.export_onnx import export_onnx
from facerig.training.train import TrainingRunConfig, train_model


class TrainingTests(unittest.TestCase):
    def test_mlp_shape_and_range(self) -> None:
        model = FaceRigMLP()
        output = model(torch.zeros(4, 35))

        self.assertEqual(tuple(output.shape), (4, 24))
        self.assertTrue(torch.all(output >= 0.0))
        self.assertTrue(torch.all(output <= 1.0))

    def test_dataset_loader_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.npz"
            np.savez(path, X=np.zeros((8, 35), dtype=np.float32), y=np.zeros((8, 24), dtype=np.float32))

            bundle = load_npz_dataset(path)

        self.assertEqual(tuple(bundle.x.shape), (8, 35))
        self.assertEqual(tuple(bundle.y.shape), (8, 24))

    def test_mini_training_and_onnx_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "synthetic.npz"
            metadata_path = root / "synthetic_metadata.json"
            checkpoint_path = root / "facerig_mlp.pt"
            metrics_path = root / "metrics.json"
            onnx_path = root / "facerig_mlp.onnx"

            synthetic_config = SyntheticGenerationConfig(frame_count=192, seed=21)
            synthetic_dataset = generate_dataset(synthetic_config)
            save_dataset(synthetic_dataset, data_path, metadata_path, synthetic_config)

            metrics = train_model(
                TrainingRunConfig(
                    data_path=data_path,
                    checkpoint_path=checkpoint_path,
                    metrics_path=metrics_path,
                    epochs=2,
                    batch_size=64,
                    device="cpu",
                    log_interval=1,
                )
            )
            export_onnx(checkpoint_path, onnx_path)
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            checkpoint_exists = checkpoint_path.exists()
            metrics_exists = metrics_path.exists()
            onnx_exists = onnx_path.exists()

        self.assertTrue(checkpoint_exists)
        self.assertTrue(metrics_exists)
        self.assertTrue(onnx_exists)
        self.assertEqual(metrics["epochs"], 2)

    def test_training_progress_callback_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "synthetic.npz"
            metadata_path = root / "synthetic_metadata.json"
            checkpoint_path = root / "facerig_mlp.pt"
            metrics_path = root / "metrics.json"
            events: list[dict] = []
            stop_event = threading.Event()

            synthetic_config = SyntheticGenerationConfig(frame_count=160, seed=31)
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
                    epochs=5,
                    batch_size=64,
                    device="cpu",
                    log_interval=1,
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
