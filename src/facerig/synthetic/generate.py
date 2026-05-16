"""Placeholder synthetic dataset generator."""

from pathlib import Path


def main() -> None:
    output_dir = Path("data/synthetic")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Synthetic data generator placeholder. Output: {output_dir}")
