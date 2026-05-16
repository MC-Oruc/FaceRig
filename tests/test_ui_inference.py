"""Tests for UI inference helpers."""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facerig.models.mlp import FaceRigMLP
from facerig.ui.inference import (
    build_input_vector,
    default_emotion_values,
    default_style_values,
    load_checkpoint_model,
    run_inference,
)
from facerig.ui.preview import create_face_preview_html, preview_state_hash


class UIInferenceTests(unittest.TestCase):
    def test_input_vector_shape(self) -> None:
        vector = build_input_vector(
            default_emotion_values(),
            np.zeros(24, dtype=np.float32),
            delta_time=1.0 / 30.0,
            time_since_last_emotion_update=0.5,
            style_values=default_style_values(),
        )

        self.assertEqual(vector.shape, (35,))
        self.assertTrue(np.all(vector >= 0.0))
        self.assertTrue(np.all(vector <= 1.0))

    def test_missing_model_returns_status(self) -> None:
        result = load_checkpoint_model("missing_model.pt")

        self.assertFalse(result.ok)
        self.assertIsNone(result.model)

    def test_model_load_and_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "model.pt"
            model = FaceRigMLP()
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "input_size": 35,
                        "hidden_size": 64,
                        "output_size": 24,
                    },
                },
                checkpoint_path,
            )

            result = load_checkpoint_model(checkpoint_path)
            self.assertTrue(result.ok)
            self.assertIsNotNone(result.model)

            vector = build_input_vector(
                default_emotion_values(),
                np.zeros(24, dtype=np.float32),
                delta_time=1.0 / 30.0,
                time_since_last_emotion_update=0.0,
                style_values=default_style_values(),
            )
            output = run_inference(result.model, vector)

        self.assertEqual(output.shape, (24,))
        self.assertTrue(np.all(output >= 0.0))
        self.assertTrue(np.all(output <= 1.0))

    def test_3d_preview_html_contains_three_scene(self) -> None:
        html = create_face_preview_html(np.zeros(24, dtype=np.float32))

        self.assertIn("THREE", html)
        self.assertIn("data-testid=\"facerig-3d-preview\"", html)
        self.assertIn("WebGLRenderer", html)
        self.assertIn("static 3D blendshape rig", html)
        self.assertIn("data-state-hash=", html)
        self.assertNotIn("requestAnimationFrame", html)

    def test_preview_hash_changes_with_values(self) -> None:
        first = np.zeros(24, dtype=np.float32)
        second = first.copy()
        second[0] = 0.5

        self.assertNotEqual(preview_state_hash(first), preview_state_hash(second))


if __name__ == "__main__":
    unittest.main()
