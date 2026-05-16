"""Export trained FaceRig MLP checkpoints to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
import yaml

from facerig.models.mlp import FaceRigMLP


def main() -> None:
    args = _parse_args()
    config_data = _load_yaml(args.config)
    export_config = config_data.get("export", {})
    checkpoint_path = Path(args.checkpoint or export_config.get("checkpoint_path", "models/facerig_mlp.pt"))
    output_path = Path(args.output or export_config.get("onnx_path", "models/facerig_mlp.onnx"))
    opset_version = int(args.opset or export_config.get("opset_version", 18))
    export_onnx(checkpoint_path, output_path, opset_version)


def export_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    opset_version: int = 18,
) -> Path:
    """Export a checkpoint to ONNX and validate it with onnx.checker."""

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = checkpoint["model_config"]
    model = FaceRigMLP(
        input_size=int(model_config["input_size"]),
        hidden_size=int(model_config["hidden_size"]),
        output_size=int(model_config["output_size"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.zeros(1, model.input_size, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["face_rig_input"],
        output_names=["blendshape_output"],
        dynamic_axes={
            "face_rig_input": {0: "batch"},
            "blendshape_output": {0: "batch"},
        },
        dynamo=False,
    )

    exported = onnx.load(output_path)
    onnx.checker.check_model(exported)
    print(f"ONNX written: {output_path}")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained face-rig MLP to ONNX.")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--opset", type=int, default=None)
    return parser.parse_args()


def _load_yaml(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


if __name__ == "__main__":
    main()
