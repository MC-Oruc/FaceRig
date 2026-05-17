"""Model training entry point for the face-rig GRU."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import yaml

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.models.gru import DEFAULT_INPUT_LAYOUT, FaceRigGRU
from facerig.training.data import load_sequence_npz_dataset, split_indices


LOSS_METRIC_NAMES = (
    "loss",
    "pose_loss",
    "delta_loss",
    "velocity_loss",
    "jerk_loss",
    "range_loss",
)


@dataclass(frozen=True)
class TrainingRunConfig:
    data_path: Path = Path("data/synthetic/synthetic_face_rig.npz")
    checkpoint_path: Path = Path("models/facerig_gru.pt")
    metrics_path: Path = Path("models/facerig_gru_training_metrics.json")
    input_size: int = 35
    hidden_size: int = 64
    output_size: int = 24
    max_step: float = 0.05
    reference_dt: float = 0.05
    warmup_steps: int = 10
    sequence_window: int = 128
    sequence_stride: int = 64
    final_teacher_forcing_ratio: float = 0.40
    warmup_loss_steps: int = 4
    epochs: int = 400
    batch_size: int = 256
    learning_rate: float = 0.0005
    weight_decay: float = 0.0001
    validation_split: float = 0.1
    device: str = "auto"
    num_workers: int = 0
    log_interval: int = 10
    seed: int = 42
    early_stopping_patience: int = 30
    early_stopping_min_delta: float = 0.00001
    early_stopping_min_epochs: int = 40
    target_val_loss: float = 0.002
    target_train_loss: float = 0.0006
    divergence_loss: float = 0.25
    overfit_gap_ratio: float = 4.0


def main() -> None:
    args = _parse_args()
    config = build_training_config(args)
    train_model(config)


def build_training_config(args: argparse.Namespace) -> TrainingRunConfig:
    """Merge YAML config and CLI overrides into one training config."""

    config_data = _load_yaml(args.config)
    model_config = config_data.get("model", {})
    training_config = config_data.get("training", {})
    synthetic_config = config_data.get("synthetic", {})
    export_config = config_data.get("export", {})

    data_path = Path(args.data or synthetic_config.get("output_path", "data/synthetic/synthetic_face_rig.npz"))
    checkpoint_path = Path(args.checkpoint or export_config.get("checkpoint_path", "models/facerig_gru.pt"))
    metrics_path = Path(
        args.metrics
        or training_config.get("metrics_path", "models/facerig_gru_training_metrics.json")
    )

    return TrainingRunConfig(
        data_path=data_path,
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
        input_size=int(model_config.get("input_size", 35)),
        hidden_size=int(model_config.get("hidden_size", 64)),
        output_size=int(model_config.get("output_size", 24)),
        max_step=float(model_config.get("max_step", 0.05)),
        reference_dt=float(model_config.get("reference_dt", 0.05)),
        warmup_steps=int(model_config.get("warmup_steps", 10)),
        sequence_window=int(training_config.get("sequence_window", 128)),
        sequence_stride=int(training_config.get("sequence_stride", 64)),
        final_teacher_forcing_ratio=float(training_config.get("final_teacher_forcing_ratio", 0.25)),
        warmup_loss_steps=int(training_config.get("warmup_loss_steps", 4)),
        epochs=int(args.epochs or training_config.get("epochs", 50)),
        batch_size=int(args.batch_size or training_config.get("batch_size", 256)),
        learning_rate=float(args.lr or training_config.get("learning_rate", 0.001)),
        weight_decay=float(training_config.get("weight_decay", 0.0001)),
        validation_split=float(training_config.get("validation_split", 0.1)),
        device=str(args.device or training_config.get("device", "auto")),
        num_workers=int(training_config.get("num_workers", 0)),
        log_interval=int(training_config.get("log_interval", 10)),
        seed=int(training_config.get("seed", 42)),
        early_stopping_patience=int(training_config.get("early_stopping_patience", 12)),
        early_stopping_min_delta=float(training_config.get("early_stopping_min_delta", 0.00001)),
        early_stopping_min_epochs=int(training_config.get("early_stopping_min_epochs", 10)),
        target_val_loss=float(training_config.get("target_val_loss", 0.0004)),
        target_train_loss=float(training_config.get("target_train_loss", 0.00025)),
        divergence_loss=float(training_config.get("divergence_loss", 0.25)),
        overfit_gap_ratio=float(training_config.get("overfit_gap_ratio", 4.0)),
    )


ProgressCallback = Callable[[dict], None]


def train_model(
    config: TrainingRunConfig,
    progress_callback: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
) -> dict:
    """Train the GRU model and save checkpoint + metrics."""

    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = resolve_device(config.device)
    bundle = load_sequence_npz_dataset(
        config.data_path,
        config.input_size,
        config.output_size,
        config.sequence_window,
        config.sequence_stride,
    )
    train_indices, val_indices = split_indices(len(bundle.dataset), config.validation_split, config.seed)
    loader_generator = torch.Generator().manual_seed(config.seed)

    train_loader = DataLoader(
        Subset(bundle.dataset, train_indices.tolist()),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        Subset(bundle.dataset, val_indices.tolist()),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    model = FaceRigGRU(
        input_size=config.input_size,
        hidden_size=config.hidden_size,
        output_size=config.output_size,
        max_step=config.max_step,
        reference_dt=config.reference_dt,
        warmup_steps=config.warmup_steps,
        input_layout=DEFAULT_INPUT_LAYOUT,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: list[dict] = []
    best_val_loss = float("inf")
    early_stop_best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stopped = False
    early_stopped = False
    stop_reason: str | None = None
    stale_epochs = 0
    run_started_at = time.perf_counter()

    if progress_callback is not None:
        progress_callback(
            {
                "event": "started",
                "device": str(device),
                "epochs": config.epochs,
                "train_size": len(train_indices),
                "validation_size": len(val_indices),
            }
        )

    for epoch in range(1, config.epochs + 1):
        if _wait_if_paused(pause_event, stop_event):
            stopped = True
            stop_reason = "aborted"
            break

        teacher_forcing_ratio = _teacher_forcing_ratio(epoch, config)
        train_metrics = _train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
            config,
            teacher_forcing_ratio,
            stop_event,
            pause_event,
        )
        train_loss = train_metrics["loss"]
        if stop_event is not None and stop_event.is_set():
            stopped = True
            stop_reason = "aborted"

        val_metrics = _evaluate(model, val_loader, device, config)
        val_loss = val_metrics["loss"]
        elapsed_seconds = time.perf_counter() - run_started_at
        avg_epoch_seconds = elapsed_seconds / max(1, epoch)
        remaining_seconds = avg_epoch_seconds * max(0, config.epochs - epoch)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        improved = val_loss < (early_stop_best_val_loss - config.early_stopping_min_delta)
        if improved:
            early_stop_best_val_loss = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "teacher_forcing_ratio": teacher_forcing_ratio,
            "stopped": stopped,
            "elapsed_seconds": elapsed_seconds,
            "eta_seconds": remaining_seconds,
            "early_stopped": False,
            "stop_reason": None,
            **_prefixed_metrics("train", train_metrics),
            **_prefixed_metrics("val", val_metrics),
        }
        history.append(row)

        if _should_log(epoch, config):
            print(
                f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"teacher_forcing={teacher_forcing_ratio:.3f}"
            )

        if progress_callback is not None:
            progress_callback({"event": "epoch", **row})

        if stopped:
            break
        stop_reason = _automatic_stop_reason(epoch, train_loss, val_loss, stale_epochs, config)
        if stop_reason is not None:
            early_stopped = True
            history[-1]["early_stopped"] = True
            history[-1]["stop_reason"] = stop_reason
            if progress_callback is not None:
                progress_callback({"event": "auto_stopped", **history[-1]})
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    if not history:
        metrics = {
            "data_path": str(config.data_path),
            "device": str(device),
            "training_config": _serializable_config(config),
            "epochs": config.epochs,
            "completed_epochs": 0,
            "train_size": len(train_indices),
            "validation_size": len(val_indices),
            "best_val_loss": None,
            "final_train_loss": None,
            "final_val_loss": None,
            "final_train_components": None,
            "final_val_components": None,
            "stopped": True,
            "early_stopped": False,
            "stop_reason": stop_reason or "aborted",
            "history": history,
        }
    else:
        metrics = {
            "data_path": str(config.data_path),
            "device": str(device),
            "training_config": _serializable_config(config),
            "epochs": config.epochs,
            "completed_epochs": len(history),
            "train_size": len(train_indices),
            "validation_size": len(val_indices),
            "best_val_loss": best_val_loss,
            "final_train_loss": history[-1]["train_loss"],
            "final_val_loss": history[-1]["val_loss"],
            "final_train_components": _components_from_row("train", history[-1]),
            "final_val_components": _components_from_row("val", history[-1]),
            "stopped": stopped,
            "early_stopped": early_stopped,
            "stop_reason": stop_reason,
            "history": history,
        }
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "model_config": model.config_dict(),
        "training_config": _serializable_config(config),
        "metrics": metrics,
        "emotion_names": EMOTION_NAMES,
        "blendshape_names": BLENDSHAPE_NAMES,
        "dataset_metadata": bundle.metadata,
    }

    config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    config.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, config.checkpoint_path)
    config.metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Checkpoint written: {config.checkpoint_path}")
    print(f"Metrics written: {config.metrics_path}")
    if progress_callback is not None:
        progress_callback({"event": "finished", **metrics})
    return metrics


def resolve_device(requested: str) -> torch.device:
    """Resolve `auto`, `cpu`, or `cuda` into a torch device."""

    normalized = requested.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    return torch.device(normalized)


def _train_epoch(
    model: FaceRigGRU,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    config: TrainingRunConfig,
    teacher_forcing_ratio: float,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
) -> dict[str, float]:
    model.train()
    totals = {name: 0.0 for name in LOSS_METRIC_NAMES}
    total_windows = 0
    batch_generator = torch.Generator(device=device).manual_seed(config.seed + epoch)
    for x_batch, y_batch in loader:
        if _wait_if_paused(pause_event, stop_event):
            break
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        losses = _sequence_loss_components(
            model,
            x_batch,
            y_batch,
            config,
            teacher_forcing_ratio=teacher_forcing_ratio,
            batch_generator=batch_generator,
        )
        loss = losses["loss"]
        loss.backward()
        optimizer.step()
        batch_size = x_batch.shape[0]
        for name in LOSS_METRIC_NAMES:
            totals[name] += float(losses[name].detach().cpu()) * batch_size
        total_windows += batch_size
    return {name: value / max(1, total_windows) for name, value in totals.items()}


@torch.no_grad()
def _evaluate(
    model: FaceRigGRU,
    loader: DataLoader,
    device: torch.device,
    config: TrainingRunConfig,
) -> dict[str, float]:
    model.eval()
    totals = {name: 0.0 for name in LOSS_METRIC_NAMES}
    total_windows = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        losses = _sequence_loss_components(
            model,
            x_batch,
            y_batch,
            config,
            teacher_forcing_ratio=0.0,
            batch_generator=None,
        )
        batch_size = x_batch.shape[0]
        for name in LOSS_METRIC_NAMES:
            totals[name] += float(losses[name].detach().cpu()) * batch_size
        total_windows += batch_size
    return {name: value / max(1, total_windows) for name, value in totals.items()}


def _sequence_loss(
    model: FaceRigGRU,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    config: TrainingRunConfig,
    teacher_forcing_ratio: float,
    batch_generator: torch.Generator | None,
) -> torch.Tensor:
    return _sequence_loss_components(
        model,
        x_batch,
        y_batch,
        config,
        teacher_forcing_ratio,
        batch_generator,
    )["loss"]


def _sequence_loss_components(
    model: FaceRigGRU,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    config: TrainingRunConfig,
    teacher_forcing_ratio: float,
    batch_generator: torch.Generator | None,
) -> dict[str, torch.Tensor]:
    batch_size, sequence_length, _ = x_batch.shape
    hidden = model.initial_hidden(batch_size, x_batch.device, x_batch.dtype)
    previous_slice = _previous_face_slice(model)
    predictions: list[torch.Tensor] = []
    previous_inputs: list[torch.Tensor] = []
    raw_nexts: list[torch.Tensor] = []
    previous_prediction: torch.Tensor | None = None

    for timestep in range(sequence_length):
        x_step = x_batch[:, timestep, :].clone()
        if timestep > 0 and previous_prediction is not None:
            if teacher_forcing_ratio <= 0.0:
                x_step[:, previous_slice] = previous_prediction.detach()
            elif teacher_forcing_ratio < 1.0:
                random_values = torch.rand(
                    (batch_size, 1),
                    device=x_batch.device,
                    generator=batch_generator,
                    dtype=x_batch.dtype,
                )
                use_model = random_values > teacher_forcing_ratio
                x_step[:, previous_slice] = torch.where(
                    use_model,
                    previous_prediction.detach(),
                    x_step[:, previous_slice],
                )

        output = model(x_step, hidden, steps_since_reset=timestep)
        hidden = output.hidden
        previous_prediction = output.next_face
        predictions.append(output.next_face)
        previous_inputs.append(x_step[:, previous_slice])
        raw_nexts.append(output.raw_next)

    pred = torch.stack(predictions, dim=1)
    prev = torch.stack(previous_inputs, dim=1)
    raw_next = torch.stack(raw_nexts, dim=1)
    weights = _timestep_weights(
        sequence_length,
        config.warmup_loss_steps,
        device=x_batch.device,
        dtype=x_batch.dtype,
    ).view(1, sequence_length, 1)

    pose_loss = _weighted_mse(pred, y_batch, weights)
    delta_loss = _weighted_mse(pred - prev, y_batch - prev, weights)
    velocity_loss = torch.zeros((), device=x_batch.device, dtype=x_batch.dtype)
    if sequence_length >= 2:
        velocity_loss = _weighted_mse(
            pred[:, 1:, :] - pred[:, :-1, :],
            y_batch[:, 1:, :] - y_batch[:, :-1, :],
            weights[:, 1:, :],
        )
    jerk_loss = torch.zeros((), device=x_batch.device, dtype=x_batch.dtype)
    if sequence_length >= 3:
        jerk_loss = _weighted_mse(
            pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :],
            y_batch[:, 2:, :] - 2.0 * y_batch[:, 1:-1, :] + y_batch[:, :-2, :],
            weights[:, 2:, :],
        )
    range_loss = _weighted_mean(
        torch.relu(raw_next - 1.0).square() + torch.relu(-raw_next).square(),
        weights,
    )

    loss = (
        pose_loss
        + 0.2 * delta_loss
        + 0.05 * velocity_loss
        + 0.02 * jerk_loss
        + 0.01 * range_loss
    )
    return {
        "loss": loss,
        "pose_loss": pose_loss,
        "delta_loss": delta_loss,
        "velocity_loss": velocity_loss,
        "jerk_loss": jerk_loss,
        "range_loss": range_loss,
    }


def _teacher_forcing_ratio(epoch: int, config: TrainingRunConfig) -> float:
    if config.epochs <= 1:
        return config.final_teacher_forcing_ratio
    progress = (epoch - 1) / max(1, config.epochs - 1)
    final = float(max(0.0, min(1.0, config.final_teacher_forcing_ratio)))
    if progress <= 0.4:
        return 1.0
    if progress >= 0.9:
        return final
    local = (progress - 0.4) / 0.5
    return 1.0 + (final - 1.0) * local


def _prefixed_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {
        f"{prefix}_{name}": float(value)
        for name, value in metrics.items()
        if name != "loss"
    }


def _components_from_row(prefix: str, row: dict) -> dict[str, float]:
    return {
        name: float(row[f"{prefix}_{name}"])
        for name in LOSS_METRIC_NAMES
        if name != "loss" and f"{prefix}_{name}" in row
    }


def _previous_face_slice(model: FaceRigGRU) -> slice:
    start = int(model.input_layout["previous_face_start"])
    size = int(model.input_layout["previous_face_size"])
    return slice(start, start + size)


def _timestep_weights(
    sequence_length: int,
    warmup_loss_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    weights = torch.ones(sequence_length, device=device, dtype=dtype)
    if warmup_loss_steps > 0:
        weights[: min(sequence_length, warmup_loss_steps)] = 0.5
    return weights


def _weighted_mse(values: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return _weighted_mean((values - targets).square(), weights)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    expanded = weights.expand_as(values)
    return (values * expanded).sum() / expanded.sum().clamp_min(1.0)


def _wait_if_paused(
    pause_event: threading.Event | None,
    stop_event: threading.Event | None,
) -> bool:
    while pause_event is not None and pause_event.is_set():
        if stop_event is not None and stop_event.is_set():
            return True
        time.sleep(0.1)
    return stop_event is not None and stop_event.is_set()


def _automatic_stop_reason(
    epoch: int,
    train_loss: float,
    val_loss: float,
    stale_epochs: int,
    config: TrainingRunConfig,
) -> str | None:
    if epoch < config.early_stopping_min_epochs:
        return None
    if val_loss <= config.target_val_loss:
        return "target_val_loss"
    if train_loss <= config.target_train_loss and val_loss <= config.target_val_loss * 1.5:
        return "target_train_loss"
    if val_loss >= config.divergence_loss:
        return "divergence_loss"
    if stale_epochs >= config.early_stopping_patience:
        return "plateau"
    if stale_epochs >= max(3, config.early_stopping_patience // 2):
        safe_train_loss = max(train_loss, 1e-12)
        if val_loss / safe_train_loss >= config.overfit_gap_ratio:
            return "overfit_gap"
    return None


def _should_log(epoch: int, config: TrainingRunConfig) -> bool:
    return epoch == 1 or epoch == config.epochs or epoch % max(1, config.log_interval) == 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the face-rig GRU.")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _load_yaml(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _serializable_config(config: TrainingRunConfig) -> dict:
    values = asdict(config)
    for key, value in list(values.items()):
        if isinstance(value, Path):
            values[key] = str(value)
    return values


if __name__ == "__main__":
    main()
