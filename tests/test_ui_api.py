"""Tests for the FastAPI UI layer."""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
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
        self.old_config_path = ui_app.CONFIG_PATH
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
        ui_app.CONFIG_PATH = self.old_config_path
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
