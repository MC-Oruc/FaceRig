"""Model training entry point for the face-rig GRU."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.models.gru import DEFAULT_INPUT_LAYOUT, FaceRigGRU
from facerig.training.artifacts import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_CHECKPOINT_PREFIX,
    metrics_path_for_checkpoint,
    new_artifact_paths,
)
from facerig.training.data import load_sequence_npz_dataset, split_indices


LOSS_METRIC_NAMES = (
    "loss",
    "pose_loss",
    "delta_loss",
    "velocity_loss",
    "jerk_loss",
    "range_loss",
)

SIGNATURE_TRAINING_KEYS = {
    "batch_size",
    "learning_rate",
    "weight_decay",
    "validation_split",
    "seed",
    "final_teacher_forcing_ratio",
    "warmup_loss_steps",
}


@dataclass(frozen=True)
class TrainingRunConfig:
    data_path: Path = Path("data/synthetic/synthetic_face_rig.npz")
    checkpoint_path: Path = Path("models/facerig_gru.pt")
    metrics_path: Path = Path("models/facerig_gru_training_metrics.json")
    checkpoint_dir: Path = Path("models/training_checkpoints")
    resume_checkpoint: Path | None = None
    checkpoint_interval: int = 20
    input_size: int = 35
    hidden_size: int = 64
    output_size: int = 24
    max_step: float = 0.05
    reference_dt: float = 0.05
    warmup_steps: int = 10
    sequence_window: int = 128
    sequence_stride: int = 64
    final_teacher_forcing_ratio: float = 0.40
    teacher_decay_start_epoch: int = 200
    teacher_decay_epochs: int = 800
    warmup_loss_steps: int = 4
    epochs: int = 400
    batch_size: int = 256
    learning_rate: float = 0.0005
    weight_decay: float = 0.0001
    validation_split: float = 0.1
    device: str = "auto"
    num_workers: int = 0
    log_interval: int = 10
    metric_eval_interval: int = 5
    seed: int = 42
    early_stopping_patience: int = 30
    early_stopping_min_delta: float = 0.00001
    early_stopping_min_epochs: int = 40
    target_val_loss: float = 0.002
    target_train_loss: float = 0.0006
    divergence_loss: float = 0.25
    overfit_gap_ratio: float = 4.0
    stop_on_target_val_loss: bool = True
    stop_on_target_train_loss: bool = False
    stop_on_divergence_loss: bool = True
    stop_on_plateau: bool = True
    stop_on_overfit_gap: bool = True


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
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        metrics_path = Path(args.metrics) if args.metrics else metrics_path_for_checkpoint(checkpoint_path)
    else:
        artifact_paths = new_artifact_paths(
            artifact_dir=export_config.get("artifact_dir", DEFAULT_ARTIFACT_DIR),
            prefix=export_config.get("checkpoint_prefix", DEFAULT_CHECKPOINT_PREFIX),
        )
        checkpoint_path = artifact_paths.checkpoint
        metrics_path = Path(args.metrics) if args.metrics else artifact_paths.metrics
    checkpoint_dir = Path(training_config.get("checkpoint_dir", "models/training_checkpoints"))

    return TrainingRunConfig(
        data_path=data_path,
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
        checkpoint_dir=Path(args.checkpoint_dir or checkpoint_dir),
        resume_checkpoint=Path(args.resume) if args.resume else None,
        checkpoint_interval=int(
            args.checkpoint_interval
            if args.checkpoint_interval is not None
            else training_config.get("checkpoint_interval", 20)
        ),
        input_size=int(model_config.get("input_size", 35)),
        hidden_size=int(model_config.get("hidden_size", 64)),
        output_size=int(model_config.get("output_size", 24)),
        max_step=float(model_config.get("max_step", 0.05)),
        reference_dt=float(model_config.get("reference_dt", 0.05)),
        warmup_steps=int(model_config.get("warmup_steps", 10)),
        sequence_window=int(training_config.get("sequence_window", 128)),
        sequence_stride=int(training_config.get("sequence_stride", 64)),
        final_teacher_forcing_ratio=float(training_config.get("final_teacher_forcing_ratio", 0.40)),
        teacher_decay_start_epoch=int(training_config.get("teacher_decay_start_epoch", 200)),
        teacher_decay_epochs=int(training_config.get("teacher_decay_epochs", 800)),
        warmup_loss_steps=int(training_config.get("warmup_loss_steps", 4)),
        epochs=int(args.epochs or training_config.get("epochs", 400)),
        batch_size=int(args.batch_size or training_config.get("batch_size", 256)),
        learning_rate=float(args.lr or training_config.get("learning_rate", 0.0005)),
        weight_decay=float(training_config.get("weight_decay", 0.0001)),
        validation_split=float(training_config.get("validation_split", 0.1)),
        device=str(args.device or training_config.get("device", "auto")),
        num_workers=int(training_config.get("num_workers", 0)),
        log_interval=int(training_config.get("log_interval", 20)),
        metric_eval_interval=int(training_config.get("metric_eval_interval", 5)),
        seed=int(training_config.get("seed", 42)),
        early_stopping_patience=int(training_config.get("early_stopping_patience", 30)),
        early_stopping_min_delta=float(training_config.get("early_stopping_min_delta", 0.00001)),
        early_stopping_min_epochs=int(training_config.get("early_stopping_min_epochs", 40)),
        target_val_loss=float(training_config.get("target_val_loss", 0.002)),
        target_train_loss=float(training_config.get("target_train_loss", 0.0006)),
        divergence_loss=float(training_config.get("divergence_loss", 0.25)),
        overfit_gap_ratio=float(training_config.get("overfit_gap_ratio", 4.0)),
        stop_on_target_val_loss=bool(training_config.get("stop_on_target_val_loss", True)),
        stop_on_target_train_loss=bool(training_config.get("stop_on_target_train_loss", False)),
        stop_on_divergence_loss=bool(training_config.get("stop_on_divergence_loss", True)),
        stop_on_plateau=bool(training_config.get("stop_on_plateau", True)),
        stop_on_overfit_gap=bool(training_config.get("stop_on_overfit_gap", True)),
    )


ProgressCallback = Callable[[dict], None]


@dataclass(frozen=True)
class _CudaTrainingTensors:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    metadata: dict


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
    _configure_training_device(device)
    bundle = load_sequence_npz_dataset(
        config.data_path,
        config.input_size,
        config.output_size,
        config.sequence_window,
        config.sequence_stride,
    )
    run_metadata = _run_metadata(config, bundle.metadata)
    run_signature = _run_signature(run_metadata)
    run_id = _new_run_id(run_signature)
    train_indices, val_indices = split_indices(len(bundle.dataset), config.validation_split, config.seed)
    loader_generator = torch.Generator().manual_seed(config.seed)
    cuda_tensors = _prepare_cuda_training_tensors(bundle, train_indices, val_indices, device)
    dataset_metadata = cuda_tensors.metadata if cuda_tensors is not None else bundle.metadata

    train_loader: DataLoader | None = None
    train_eval_loader: DataLoader | None = None
    val_loader: DataLoader | None = None
    if cuda_tensors is None:
        train_loader = DataLoader(
            Subset(bundle.dataset, train_indices.tolist()),
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            generator=loader_generator,
        )
        train_eval_loader = DataLoader(
            Subset(bundle.dataset, train_indices.tolist()),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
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
    start_epoch = 1
    stopped = False
    early_stopped = False
    stop_reason: str | None = None
    stale_epochs = 0
    run_started_at = time.perf_counter()

    if config.resume_checkpoint is not None:
        resume_state = _load_resume_checkpoint(config.resume_checkpoint, run_signature, device)
        model.load_state_dict(resume_state["model_state_dict"])
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        _move_optimizer_to_device(optimizer, device)
        training_state = resume_state["training_state"]
        history = list(training_state.get("history", []))
        best_val_loss = float(training_state.get("best_val_loss", float("inf")))
        early_stop_best_val_loss = float(
            training_state.get("early_stop_best_val_loss", best_val_loss)
        )
        best_state = training_state.get("best_state_dict")
        stale_epochs = int(training_state.get("stale_epochs", 0))
        start_epoch = int(resume_state["epoch"]) + 1
        run_id = str(resume_state["run_id"])
        if start_epoch > config.epochs:
            raise ValueError(
                f"Resume checkpoint is at epoch {start_epoch - 1}, but requested epochs is {config.epochs}"
            )

    if progress_callback is not None:
        progress_callback(
            {
                "event": "started",
                "device": str(device),
                "epochs": config.epochs,
                "start_epoch": start_epoch,
                "run_id": run_id,
                "run_signature": run_signature,
                "checkpoint_dir": str(config.checkpoint_dir),
                "checkpoint_interval": config.checkpoint_interval,
                "resume_checkpoint": str(config.resume_checkpoint) if config.resume_checkpoint else None,
                "train_size": len(train_indices),
                "validation_size": len(val_indices),
                "cuda_fast_path": cuda_tensors is not None,
            }
        )

    last_training_checkpoint: str | None = None
    last_train_rollout_metrics: dict[str, float] | None = None
    last_val_metrics: dict[str, float] | None = None

    for epoch in range(start_epoch, config.epochs + 1):
        if _wait_if_paused(pause_event, stop_event):
            stopped = True
            stop_reason = "aborted"
            break

        teacher_forcing_ratio = _teacher_forcing_ratio(epoch, config)
        if cuda_tensors is not None:
            train_metrics = _train_epoch_tensors(
                model,
                cuda_tensors.train_x,
                cuda_tensors.train_y,
                optimizer,
                epoch,
                config,
                teacher_forcing_ratio,
                stop_event,
                pause_event,
            )
        else:
            assert train_loader is not None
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

        evaluate_metrics = _should_evaluate_metrics(epoch, config)
        if cuda_tensors is not None and evaluate_metrics:
            train_rollout_metrics = _evaluate_tensors(
                model,
                cuda_tensors.train_x,
                cuda_tensors.train_y,
                config,
            )
            last_train_rollout_metrics = train_rollout_metrics
        elif cuda_tensors is None and evaluate_metrics:
            assert train_eval_loader is not None
            train_rollout_metrics = _evaluate(model, train_eval_loader, device, config)
            last_train_rollout_metrics = train_rollout_metrics
        elif last_train_rollout_metrics is not None:
            train_rollout_metrics = last_train_rollout_metrics
        else:
            train_rollout_metrics = dict(train_metrics)
        train_rollout_loss = train_rollout_metrics["loss"]
        if cuda_tensors is not None and evaluate_metrics:
            val_metrics = _evaluate_tensors(
                model,
                cuda_tensors.val_x,
                cuda_tensors.val_y,
                config,
            )
            last_val_metrics = val_metrics
        elif cuda_tensors is None and evaluate_metrics:
            assert val_loader is not None
            val_metrics = _evaluate(model, val_loader, device, config)
            last_val_metrics = val_metrics
        elif last_val_metrics is not None:
            val_metrics = last_val_metrics
        else:
            val_metrics = dict(train_metrics)
        val_loss = val_metrics["loss"]
        elapsed_seconds = time.perf_counter() - run_started_at
        avg_epoch_seconds = elapsed_seconds / max(1, epoch)
        remaining_seconds = avg_epoch_seconds * max(0, config.epochs - epoch)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = _clone_state_dict(model.state_dict())
        improved = val_loss < (early_stop_best_val_loss - config.early_stopping_min_delta)
        if improved:
            early_stop_best_val_loss = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_rollout_loss": train_rollout_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "teacher_forcing_ratio": teacher_forcing_ratio,
            "stopped": stopped,
            "elapsed_seconds": elapsed_seconds,
            "eta_seconds": remaining_seconds,
            "early_stopped": False,
            "stop_reason": None,
            **_prefixed_metrics("train", train_metrics),
            **_prefixed_metrics("train_rollout", train_rollout_metrics),
            **_prefixed_metrics("val", val_metrics),
        }
        history.append(row)

        if _should_log(epoch, config):
            print(
                f"epoch={epoch} train_loss={train_loss:.6f} "
                f"train_rollout_loss={train_rollout_loss:.6f} val_loss={val_loss:.6f} "
                f"teacher_forcing={teacher_forcing_ratio:.3f}"
            )

        if progress_callback is not None:
            progress_callback({"event": "epoch", **row})

        if _should_save_training_checkpoint(epoch, config):
            last_training_checkpoint = _save_training_checkpoint(
                config,
                model,
                optimizer,
                epoch,
                run_id,
                run_signature,
                run_metadata,
                history,
                best_val_loss,
                early_stop_best_val_loss,
                best_state,
                stale_epochs,
                row,
            )
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "checkpoint",
                        "epoch": epoch,
                        "path": last_training_checkpoint,
                        "run_id": run_id,
                        "val_loss": val_loss,
                        "best_val_loss": best_val_loss,
                    }
                )

        if stopped:
            break
        stop_reason = _automatic_stop_reason(
            epoch,
            train_loss,
            val_loss,
            stale_epochs,
            config,
            gap_train_loss=train_rollout_loss,
        )
        if stop_reason is not None:
            early_stopped = True
            history[-1]["early_stopped"] = True
            history[-1]["stop_reason"] = stop_reason
            if progress_callback is not None:
                progress_callback({"event": "auto_stopped", **history[-1]})
            break

    if history:
        last_row = history[-1]
        last_training_checkpoint = _save_training_checkpoint(
            config,
            model,
            optimizer,
            int(last_row["epoch"]),
            run_id,
            run_signature,
            run_metadata,
            history,
            best_val_loss,
            early_stop_best_val_loss,
            best_state,
            stale_epochs,
            last_row,
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "checkpoint",
                    "epoch": int(last_row["epoch"]),
                    "path": last_training_checkpoint,
                    "run_id": run_id,
                    "val_loss": last_row["val_loss"],
                    "best_val_loss": best_val_loss,
                }
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    if not history:
        metrics = {
            "data_path": str(config.data_path),
            "device": str(device),
            "training_config": _serializable_config(config),
            "checkpoint_path": str(config.checkpoint_path),
            "metrics_path": str(config.metrics_path),
            "run_id": run_id,
            "run_signature": run_signature,
            "checkpoint_dir": str(config.checkpoint_dir),
            "resume_checkpoint": str(config.resume_checkpoint) if config.resume_checkpoint else None,
            "last_training_checkpoint": last_training_checkpoint,
            "epochs": config.epochs,
            "completed_epochs": 0,
            "train_size": len(train_indices),
            "validation_size": len(val_indices),
            "best_val_loss": None,
            "final_train_loss": None,
            "final_train_rollout_loss": None,
            "final_val_loss": None,
            "final_train_components": None,
            "final_train_rollout_components": None,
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
            "checkpoint_path": str(config.checkpoint_path),
            "metrics_path": str(config.metrics_path),
            "run_id": run_id,
            "run_signature": run_signature,
            "checkpoint_dir": str(config.checkpoint_dir),
            "resume_checkpoint": str(config.resume_checkpoint) if config.resume_checkpoint else None,
            "last_training_checkpoint": last_training_checkpoint,
            "epochs": config.epochs,
            "completed_epochs": len(history),
            "train_size": len(train_indices),
            "validation_size": len(val_indices),
            "best_val_loss": best_val_loss,
            "final_train_loss": history[-1]["train_loss"],
            "final_train_rollout_loss": history[-1].get("train_rollout_loss"),
            "final_val_loss": history[-1]["val_loss"],
            "final_train_components": _components_from_row("train", history[-1]),
            "final_train_rollout_components": _components_from_row("train_rollout", history[-1]),
            "final_val_components": _components_from_row("val", history[-1]),
            "stopped": stopped,
            "early_stopped": early_stopped,
            "stop_reason": stop_reason,
            "history": history,
        }
    checkpoint = {
        "run_id": run_id,
        "run_signature": run_signature,
        "model_state_dict": _state_dict_cpu(model.state_dict()),
        "model_config": model.config_dict(),
        "training_config": _serializable_config(config),
        "metrics": metrics,
        "emotion_names": EMOTION_NAMES,
        "blendshape_names": BLENDSHAPE_NAMES,
        "dataset_metadata": dataset_metadata,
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


def _configure_training_device(device: torch.device) -> None:
    if device.type != "cuda":
        return
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True


def _prepare_cuda_training_tensors(
    bundle,
    train_indices: torch.Tensor,
    val_indices: torch.Tensor,
    device: torch.device,
) -> _CudaTrainingTensors | None:
    if device.type != "cuda":
        return None

    x = bundle.x.to(device, non_blocking=True)
    y = bundle.y.to(device, non_blocking=True)
    train_indices = train_indices.to(device, non_blocking=True)
    val_indices = val_indices.to(device, non_blocking=True)
    metadata = {
        **bundle.metadata,
        "resident_device": str(device),
        "cuda_fast_path": True,
    }
    return _CudaTrainingTensors(
        train_x=x.index_select(0, train_indices).contiguous(),
        train_y=y.index_select(0, train_indices).contiguous(),
        val_x=x.index_select(0, val_indices).contiguous(),
        val_y=y.index_select(0, val_indices).contiguous(),
        metadata=metadata,
    )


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
    totals = _new_loss_totals(device)
    total_windows = 0
    batch_generator = torch.Generator(device=device).manual_seed(config.seed + epoch)
    for x_batch, y_batch in loader:
        if _wait_if_paused(pause_event, stop_event):
            break
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        teacher_forcing_mask = _teacher_forcing_mask(
            x_batch.shape[0],
            x_batch.shape[1],
            teacher_forcing_ratio,
            x_batch.device,
            x_batch.dtype,
            batch_generator,
        )
        losses = _sequence_loss_components(
            model,
            x_batch,
            y_batch,
            config,
            teacher_forcing_ratio=teacher_forcing_ratio,
            batch_generator=batch_generator,
            teacher_forcing_mask=teacher_forcing_mask,
        )
        loss = losses["loss"]
        loss.backward()
        optimizer.step()
        batch_size = x_batch.shape[0]
        _accumulate_loss_totals(totals, losses, batch_size)
        total_windows += batch_size
    return _finalize_loss_totals(totals, total_windows)


def _train_epoch_tensors(
    model: FaceRigGRU,
    x: torch.Tensor,
    y: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: TrainingRunConfig,
    teacher_forcing_ratio: float,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
) -> dict[str, float]:
    model.train()
    totals = _new_loss_totals(x.device)
    total_windows = 0
    batch_size = max(1, min(int(config.batch_size), x.shape[0]))
    shuffle_generator = torch.Generator(device=x.device).manual_seed(
        config.seed * 1_000_003 + epoch
    )
    batch_generator = torch.Generator(device=x.device).manual_seed(config.seed + epoch)
    order = torch.randperm(x.shape[0], device=x.device, generator=shuffle_generator)

    for batch_indices in order.split(batch_size):
        if _wait_if_paused(pause_event, stop_event):
            break
        x_batch = x.index_select(0, batch_indices)
        y_batch = y.index_select(0, batch_indices)
        optimizer.zero_grad(set_to_none=True)
        teacher_forcing_mask = _teacher_forcing_mask(
            x_batch.shape[0],
            x_batch.shape[1],
            teacher_forcing_ratio,
            x_batch.device,
            x_batch.dtype,
            batch_generator,
        )
        losses = _sequence_loss_components(
            model,
            x_batch,
            y_batch,
            config,
            teacher_forcing_ratio=teacher_forcing_ratio,
            batch_generator=batch_generator,
            teacher_forcing_mask=teacher_forcing_mask,
        )
        loss = losses["loss"]
        loss.backward()
        optimizer.step()
        current_batch_size = x_batch.shape[0]
        _accumulate_loss_totals(totals, losses, current_batch_size)
        total_windows += current_batch_size

    return _finalize_loss_totals(totals, total_windows)


@torch.inference_mode()
def _evaluate(
    model: FaceRigGRU,
    loader: DataLoader,
    device: torch.device,
    config: TrainingRunConfig,
) -> dict[str, float]:
    model.eval()
    totals = _new_loss_totals(device)
    total_windows = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        losses = _sequence_loss_components(
            model,
            x_batch,
            y_batch,
            config,
            teacher_forcing_ratio=0.0,
            batch_generator=None,
        )
        batch_size = x_batch.shape[0]
        _accumulate_loss_totals(totals, losses, batch_size)
        total_windows += batch_size
    return _finalize_loss_totals(totals, total_windows)


@torch.inference_mode()
def _evaluate_tensors(
    model: FaceRigGRU,
    x: torch.Tensor,
    y: torch.Tensor,
    config: TrainingRunConfig,
) -> dict[str, float]:
    model.eval()
    totals = _new_loss_totals(x.device)
    total_windows = 0
    batch_size = max(1, x.shape[0])

    for start in range(0, x.shape[0], batch_size):
        current_batch_size = min(batch_size, x.shape[0] - start)
        x_batch = x.narrow(0, start, current_batch_size)
        y_batch = y.narrow(0, start, current_batch_size)
        losses = _sequence_loss_components(
            model,
            x_batch,
            y_batch,
            config,
            teacher_forcing_ratio=0.0,
            batch_generator=None,
        )
        _accumulate_loss_totals(totals, losses, current_batch_size)
        total_windows += current_batch_size

    return _finalize_loss_totals(totals, total_windows)


def _teacher_forcing_mask(
    batch_size: int,
    sequence_length: int,
    teacher_forcing_ratio: float,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor | None:
    if (
        sequence_length <= 1
        or teacher_forcing_ratio <= 0.0
        or teacher_forcing_ratio >= 1.0
    ):
        return None
    random_values = torch.rand(
        (batch_size, sequence_length - 1, 1),
        device=device,
        generator=generator,
        dtype=dtype,
    )
    return random_values > teacher_forcing_ratio


def _new_loss_totals(device: torch.device) -> dict[str, torch.Tensor]:
    return {name: torch.zeros((), device=device) for name in LOSS_METRIC_NAMES}


def _accumulate_loss_totals(
    totals: dict[str, torch.Tensor],
    losses: dict[str, torch.Tensor],
    batch_size: int,
) -> None:
    for name in LOSS_METRIC_NAMES:
        totals[name].add_(losses[name].detach() * batch_size)


def _finalize_loss_totals(totals: dict[str, torch.Tensor], total_windows: int) -> dict[str, float]:
    denominator = max(1, total_windows)
    return {
        name: float((value / denominator).detach().cpu())
        for name, value in totals.items()
    }


def _sequence_loss(
    model: FaceRigGRU,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    config: TrainingRunConfig,
    teacher_forcing_ratio: float,
    batch_generator: torch.Generator | None,
    teacher_forcing_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return _sequence_loss_components(
        model,
        x_batch,
        y_batch,
        config,
        teacher_forcing_ratio,
        batch_generator,
        teacher_forcing_mask,
    )["loss"]


def _sequence_loss_components(
    model: FaceRigGRU,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    config: TrainingRunConfig,
    teacher_forcing_ratio: float,
    batch_generator: torch.Generator | None,
    teacher_forcing_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    batch_size, sequence_length, _ = x_batch.shape
    hidden = model.initial_hidden(batch_size, x_batch.device, x_batch.dtype)
    previous_slice = _previous_face_slice(model)
    step_values = torch.arange(sequence_length, device=x_batch.device, dtype=x_batch.dtype)
    predictions: list[torch.Tensor] = []
    previous_inputs: list[torch.Tensor] = []
    raw_nexts: list[torch.Tensor] = []
    previous_prediction: torch.Tensor | None = None

    for timestep in range(sequence_length):
        x_source = x_batch[:, timestep, :]
        x_step = x_source
        if timestep > 0 and previous_prediction is not None:
            if teacher_forcing_mask is not None:
                x_step = x_source.clone()
                use_model = teacher_forcing_mask[:, timestep - 1, :]
                x_step[:, previous_slice] = torch.where(
                    use_model,
                    previous_prediction.detach(),
                    x_step[:, previous_slice],
                )
            elif teacher_forcing_ratio <= 0.0:
                x_step = x_source.clone()
                x_step[:, previous_slice] = previous_prediction.detach()
            elif teacher_forcing_ratio < 1.0:
                x_step = x_source.clone()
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

        output = model(x_step, hidden, steps_since_reset=step_values[timestep])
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
    final = float(max(0.0, min(1.0, config.final_teacher_forcing_ratio)))
    start_epoch = max(1, int(config.teacher_decay_start_epoch))
    if epoch < start_epoch:
        return 1.0
    decay_epochs = max(1, int(config.teacher_decay_epochs))
    progress = (epoch - start_epoch) / decay_epochs
    if progress >= 1.0:
        return final
    return 1.0 + (final - 1.0) * max(0.0, progress)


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


def _run_metadata(config: TrainingRunConfig, dataset_metadata: dict) -> dict:
    dataset_path = Path(config.data_path).resolve()
    stat = dataset_path.stat()
    return {
        "dataset": {
            "path": str(dataset_path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "window_count": dataset_metadata.get("window_count"),
            "sequence_count": dataset_metadata.get("sequence_count"),
            "sequence_window": config.sequence_window,
            "sequence_stride": config.sequence_stride,
        },
        "model": {
            "input_size": config.input_size,
            "hidden_size": config.hidden_size,
            "output_size": config.output_size,
            "max_step": config.max_step,
            "reference_dt": config.reference_dt,
            "warmup_steps": config.warmup_steps,
            "input_layout": DEFAULT_INPUT_LAYOUT,
        },
        "training": {
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "validation_split": config.validation_split,
            "seed": config.seed,
            "final_teacher_forcing_ratio": config.final_teacher_forcing_ratio,
            "teacher_decay_start_epoch": config.teacher_decay_start_epoch,
            "teacher_decay_epochs": config.teacher_decay_epochs,
            "warmup_loss_steps": config.warmup_loss_steps,
        },
        "stop_rules": {
            "target_val_loss": config.target_val_loss,
            "target_train_loss": config.target_train_loss,
            "divergence_loss": config.divergence_loss,
            "overfit_gap_ratio": config.overfit_gap_ratio,
            "early_stopping_patience": config.early_stopping_patience,
            "early_stopping_min_delta": config.early_stopping_min_delta,
            "early_stopping_min_epochs": config.early_stopping_min_epochs,
            "stop_on_target_val_loss": config.stop_on_target_val_loss,
            "stop_on_target_train_loss": config.stop_on_target_train_loss,
            "stop_on_divergence_loss": config.stop_on_divergence_loss,
            "stop_on_plateau": config.stop_on_plateau,
            "stop_on_overfit_gap": config.stop_on_overfit_gap,
        },
    }


def _run_signature(metadata: dict) -> str:
    payload = json.dumps(_signature_metadata(metadata), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _signature_metadata(metadata: dict) -> dict:
    training = dict(metadata.get("training", {}))
    return {
        "dataset": metadata.get("dataset", {}),
        "model": metadata.get("model", {}),
        "training": {
            key: training[key]
            for key in sorted(SIGNATURE_TRAINING_KEYS)
            if key in training
        },
    }


def _new_run_id(signature: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"run_{stamp}_{signature[:10]}"


def _should_save_training_checkpoint(epoch: int, config: TrainingRunConfig) -> bool:
    return config.checkpoint_interval > 0 and epoch % config.checkpoint_interval == 0


def _should_evaluate_metrics(epoch: int, config: TrainingRunConfig) -> bool:
    interval = max(1, int(config.metric_eval_interval))
    return epoch == 1 or epoch == config.epochs or epoch % interval == 0


def _save_training_checkpoint(
    config: TrainingRunConfig,
    model: FaceRigGRU,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    run_id: str,
    run_signature: str,
    run_metadata: dict,
    history: list[dict],
    best_val_loss: float,
    early_stop_best_val_loss: float,
    best_state: dict[str, torch.Tensor] | None,
    stale_epochs: int,
    row: dict,
) -> str:
    checkpoint_path = config.checkpoint_dir / run_id / f"epoch_{epoch:04d}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_kind": "training_resume",
        "epoch": epoch,
        "run_id": run_id,
        "run_signature": run_signature,
        "run_metadata": run_metadata,
        "model_state_dict": _state_dict_cpu(model.state_dict()),
        "optimizer_state_dict": _optimizer_state_cpu(optimizer.state_dict()),
        "training_state": {
            "history": list(history),
            "best_val_loss": best_val_loss,
            "early_stop_best_val_loss": early_stop_best_val_loss,
            "best_state_dict": _state_dict_cpu(best_state) if best_state is not None else None,
            "stale_epochs": stale_epochs,
        },
        "model_config": model.config_dict(),
        "training_config": _serializable_config(config),
        "emotion_names": EMOTION_NAMES,
        "blendshape_names": BLENDSHAPE_NAMES,
    }
    torch.save(payload, checkpoint_path)
    _update_checkpoint_manifest(
        config.checkpoint_dir,
        {
            "path": str(checkpoint_path.resolve()),
            "run_id": run_id,
            "run_signature": run_signature,
            "epoch": epoch,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "train_loss": row.get("train_loss"),
            "val_loss": row.get("val_loss"),
            "best_val_loss": row.get("best_val_loss"),
            "teacher_forcing_ratio": row.get("teacher_forcing_ratio"),
            "dataset": run_metadata["dataset"],
            "model": run_metadata["model"],
            "training": run_metadata["training"],
            "stop_rules": run_metadata.get("stop_rules", {}),
        },
    )
    return str(checkpoint_path)


def _load_resume_checkpoint(
    checkpoint_path: Path,
    expected_signature: str,
    device: torch.device,
) -> dict:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("checkpoint_kind") != "training_resume":
        raise ValueError("Selected checkpoint is not a resumable training checkpoint")
    actual_signature = str(checkpoint.get("run_signature", ""))
    metadata_signature = _run_signature(checkpoint.get("run_metadata", {}))
    if actual_signature != expected_signature and metadata_signature != expected_signature:
        raise ValueError(
            "Resume checkpoint does not match current dataset/model/training settings. "
            f"checkpoint={actual_signature[:10]} current={expected_signature[:10]}"
        )
    required = {"model_state_dict", "optimizer_state_dict", "training_state", "epoch", "run_id"}
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"Resume checkpoint is missing fields: {', '.join(missing)}")
    return checkpoint


def _clone_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().clone() if torch.is_tensor(tensor) else tensor
        for name, tensor in state.items()
    }


def _state_dict_cpu(state: dict[str, torch.Tensor] | None) -> dict[str, torch.Tensor] | None:
    if state is None:
        return None
    return {
        name: tensor.detach().cpu().clone() if torch.is_tensor(tensor) else tensor
        for name, tensor in state.items()
    }


def _optimizer_state_cpu(state: dict) -> dict:
    return _move_nested_tensors(state, torch.device("cpu"))


def _move_optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    optimizer.state = _move_nested_tensors(optimizer.state, device)


def _move_nested_tensors(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: _move_nested_tensors(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_nested_tensors(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_nested_tensors(item, device) for item in value)
    return value


def _manifest_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "manifest.json"


def _update_checkpoint_manifest(checkpoint_dir: Path, entry: dict) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = _manifest_path(checkpoint_dir)
    entries: list[dict] = []
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = list(data.get("entries", []))
        except (json.JSONDecodeError, OSError):
            entries = []
    entry_path = str(Path(entry["path"]).resolve())
    entries = [item for item in entries if str(Path(item.get("path", "")).resolve()) != entry_path]
    entries.append(entry)
    entries.sort(key=lambda item: (str(item.get("run_id", "")), int(item.get("epoch", 0))))
    manifest_path.write_text(
        json.dumps({"version": 1, "entries": entries}, indent=2),
        encoding="utf-8",
    )


def list_training_checkpoints(checkpoint_dir: str | Path) -> dict:
    directory = Path(checkpoint_dir)
    manifest_path = _manifest_path(directory)
    entries: list[dict] = []
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = list(data.get("entries", []))
        except (json.JSONDecodeError, OSError):
            entries = []
    existing: list[dict] = []
    for entry in entries:
        path = Path(str(entry.get("path", "")))
        if path.exists():
            item = dict(entry)
            item["path"] = str(path)
            existing.append(item)
    existing.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    return {
        "checkpoint_dir": str(directory),
        "manifest": str(manifest_path),
        "entries": existing,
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
    gap_train_loss: float | None = None,
) -> str | None:
    if epoch < config.early_stopping_min_epochs:
        return None
    if config.stop_on_target_val_loss and val_loss <= config.target_val_loss:
        return "target_val_loss"
    if (
        config.stop_on_target_train_loss
        and train_loss <= config.target_train_loss
        and val_loss <= config.target_val_loss * 1.5
    ):
        return "target_train_loss"
    if config.stop_on_divergence_loss and val_loss >= config.divergence_loss:
        return "divergence_loss"
    if config.stop_on_plateau and stale_epochs >= config.early_stopping_patience:
        return "plateau"
    if config.stop_on_overfit_gap and stale_epochs >= max(3, config.early_stopping_patience // 2):
        safe_train_loss = max(gap_train_loss if gap_train_loss is not None else train_loss, 1e-12)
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
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--resume", default=None)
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
