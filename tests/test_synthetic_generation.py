"""Tests for synthetic dataset generation."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facerig.synthetic.constraints import has_valid_constraints
from facerig.synthetic.dataset import SyntheticGenerationConfig, generate_dataset


class SyntheticGenerationTests(unittest.TestCase):
    def test_synthetic_dataset_shapes_and_ranges(self) -> None:
        dataset = generate_dataset(SyntheticGenerationConfig(frame_count=128, seed=7))

        self.assertEqual(dataset.x.shape, (128, 35))
        self.assertEqual(dataset.y.shape, (128, 24))
        self.assertTrue(np.all(dataset.x >= 0.0))
        self.assertTrue(np.all(dataset.x <= 1.0))
        self.assertTrue(np.all(dataset.y >= 0.0))
        self.assertTrue(np.all(dataset.y <= 1.0))
        self.assertTrue(has_valid_constraints(dataset.y))

    def test_synthetic_dataset_seed_is_deterministic(self) -> None:
        config = SyntheticGenerationConfig(frame_count=64, seed=11, temperature=0.35)
        first = generate_dataset(config)
        second = generate_dataset(config)

        self.assertTrue(np.array_equal(first.x, second.x))
        self.assertTrue(np.array_equal(first.y, second.y))

    def test_temperature_changes_output(self) -> None:
        cold = generate_dataset(SyntheticGenerationConfig(frame_count=64, seed=13, temperature=0.0))
        hot = generate_dataset(SyntheticGenerationConfig(frame_count=64, seed=13, temperature=1.0))

        self.assertFalse(np.array_equal(cold.x, hot.x))
        self.assertFalse(np.array_equal(cold.y, hot.y))

    def test_delta_time_jitter_changes_time_feature(self) -> None:
        dataset = generate_dataset(
            SyntheticGenerationConfig(
                frame_count=128,
                seed=17,
                delta_time_jitter=0.2,
                emotion_gap_min_seconds=0.5,
                emotion_gap_max_seconds=1.0,
            )
        )

        delta_times = dataset.x[:, 31]
        self.assertGreater(float(delta_times.max() - delta_times.min()), 0.0)


if __name__ == "__main__":
    unittest.main()
