"""Tests for the FastAPI UI layer."""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facerig.models.gru import FaceRigGRU
import facerig.ui.app as ui_app


class UIApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_root = ui_app.ROOT
        self.old_config_path = ui_app.CONFIG_PATH
        self.old_start_training_job = ui_app._start_training_job
        self.old_model_path = ui_app.app.state.model_path
        ui_app.ROOT = self.root
        ui_app.app.state.model_path = None
        ui_app._checkpoint_model_type.cache_clear()
        model = FaceRigGRU()
        self.checkpoint_path = self.root / "facerig_gru.pt"
        torch.save(
            {"model_state_dict": model.state_dict(), "model_config": model.config_dict()},
            self.checkpoint_path,
        )
        config_path = self.root / "train_config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model": model.config_dict(),
                    "synthetic": {
                        "output_path": str(self.root / "missing_data.npz"),
                        "metadata_path": str(self.root / "missing_metadata.json"),
                    },
                    "training": {
                        "metrics_path": str(self.root / "missing_metrics.json"),
                        "checkpoint_dir": str(self.root / "training_checkpoints"),
                    },
                    "export": {
                        "checkpoint_path": str(self.checkpoint_path),
                        "onnx_path": str(self.root / "facerig_gru.onnx"),
                        "opset_version": 18,
                    },
                }
            ),
            encoding="utf-8",
        )
        ui_app.CONFIG_PATH = config_path
        self.client = TestClient(ui_app.app)

    def tearDown(self) -> None:
        ui_app.ROOT = self.old_root
        ui_app.CONFIG_PATH = self.old_config_path
        ui_app._start_training_job = self.old_start_training_job
        ui_app.app.state.model_path = self.old_model_path
        ui_app._checkpoint_model_type.cache_clear()
        self.tmp.cleanup()

    def test_index_and_status(self) -> None:
        index = self.client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn("FaceRig Lab", index.text)

        status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        payload = status.json()
        self.assertEqual(len(payload["emotion_names"]), 7)
        self.assertEqual(len(payload["blendshape_names"]), 24)

    def test_inference_endpoint(self) -> None:
        payload = {
            "stream_id": "test-api",
            "emotion_values": [0, 1, 0, 0, 0, 0, 0],
            "previous_blendshape": [0] * 24,
            "delta_time": 1 / 30,
            "time_since_last_emotion_update": 0,
            "style_values": [0.5, 0.5],
        }
        response = self.client.post("/api/infer", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data["blendshape_values"]), 24)
        self.assertEqual(len(data["blendshape_rows"]), 24)

    def test_inference_websocket(self) -> None:
        payload = {
            "stream_id": "test-ws",
            "emotion_values": [0, 1, 0, 0, 0, 0, 0],
            "previous_blendshape": [0] * 24,
            "delta_time": 1 / 30,
            "time_since_last_emotion_update": 0,
            "style_values": [0.5, 0.5],
        }

        with self.client.websocket_connect("/ws/infer") as websocket:
            websocket.send_json(payload)
            data = websocket.receive_json()

        self.assertTrue(data["ok"])
        self.assertEqual(len(data["blendshape_values"]), 24)
        self.assertEqual(len(data["blendshape_rows"]), 24)

    def test_data_and_metrics_endpoints(self) -> None:
        data = self.client.get("/api/data")
        metrics = self.client.get("/api/metrics")

        self.assertEqual(data.status_code, 200)
        self.assertEqual(metrics.status_code, 200)

    def test_datasets_endpoint_lists_synthetic_and_processed(self) -> None:
        synthetic = self.root / "data" / "synthetic" / "synthetic_face_rig.npz"
        processed = self.root / "data" / "processed" / "beat_facerig_200k.npz"
        _write_npz(synthetic, rows=8)
        _write_npz(processed, rows=12)

        response = self.client.get("/api/datasets")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        names = {item["name"] for item in payload["options"]}
        kinds = {item["kind"] for item in payload["options"]}
        self.assertIn("synthetic_face_rig.npz", names)
        self.assertIn("beat_facerig_200k.npz", names)
        self.assertIn("synthetic", kinds)
        self.assertIn("processed", kinds)

    def test_train_start_uses_selected_dataset_path(self) -> None:
        selected = self.root / "data" / "processed" / "beat_facerig_200k.npz"
        _write_npz(selected, rows=128)
        captured = {}

        def fake_start_training_job(config, actual_device):
            captured["data_path"] = config.data_path
            captured["checkpoint_path"] = config.checkpoint_path
            captured["metrics_path"] = config.metrics_path
            captured["device"] = actual_device

        ui_app._start_training_job = fake_start_training_job

        response = self.client.post(
            "/api/train/start",
            json={
                "data_path": str(selected),
                "epochs": 1,
                "batch_size": 2,
                "learning_rate": 0.0005,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured["data_path"], selected)
        self.assertEqual(captured["checkpoint_path"].parent, self.root / "models" / "trained")
        self.assertTrue(captured["checkpoint_path"].name.startswith("facerig_gru_"))
        self.assertEqual(
            captured["metrics_path"].name,
            f"{captured['checkpoint_path'].stem}_training_metrics.json",
        )

    def test_models_endpoint_lists_trained_and_legacy_models(self) -> None:
        trained = self.root / "models" / "trained" / "facerig_gru_20260603-092700.pt"
        root_model = self.root / "models" / "facerig_gru.pt"
        legacy = self.root / "models" / "trained" / "facerig_gru_legacy_git.pt"
        _write_model(trained)
        _write_model(root_model)
        _write_model(legacy)

        response = self.client.get("/api/models")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        groups = {item["name"]: item["group"] for item in payload["options"]}
        self.assertEqual(groups["facerig_gru_20260603-092700.pt"], "trained")
        self.assertEqual(groups["facerig_gru.pt"], "root")
        self.assertEqual(groups["facerig_gru_legacy_git.pt"], "legacy")
        self.assertEqual(Path(payload["selected"]), trained)

        selected = self.client.post("/api/models/select", json={"path": str(legacy)})
        self.assertEqual(selected.status_code, 200)
        self.assertEqual(Path(selected.json()["selected"]), legacy)

    def test_diagnosis_endpoint(self) -> None:
        response = self.client.get("/api/diagnosis")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("overall_status", payload)
        self.assertIn("diagnoses", payload)
        self.assertIn("metrics", payload)

    def test_training_checkpoints_endpoint(self) -> None:
        response = self.client.get("/api/train/checkpoints")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("checkpoint_dir", payload)
        self.assertIn("entries", payload)

    def test_benchmark_endpoint(self) -> None:
        response = self.client.post("/api/benchmark", json={"iterations": 3, "warmup": 1})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["iterations"], 3)
        self.assertGreater(payload["avg_wall_ms"], 0)

    def test_device_endpoint_controls_global_device(self) -> None:
        response = self.client.post("/api/device", json={"device": "cpu"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["selected"], "cpu")

        status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["device"]["selected"], "cpu")

        response = self.client.post("/api/device", json={"device": "auto"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["selected"], "auto")


if __name__ == "__main__":
    unittest.main()


def _write_npz(path: Path, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        X=np.zeros((rows, 35), dtype=np.float32),
        y=np.zeros((rows, 24), dtype=np.float32),
        sequence_ids=np.zeros(rows, dtype=np.int32),
        frame_ids=np.arange(rows, dtype=np.int32),
    )


def _write_model(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = FaceRigGRU()
    torch.save(
        {"model_state_dict": model.state_dict(), "model_config": model.config_dict()},
        path,
    )
