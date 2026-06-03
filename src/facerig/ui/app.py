"""FastAPI UI server for FaceRig Lab."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import yaml

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.training.artifacts import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_CHECKPOINT_PREFIX,
    metrics_path_for_checkpoint,
    new_artifact_paths,
    onnx_path_for_checkpoint,
)
from facerig.training.evaluate import diagnosis_to_dict, evaluate_training
from facerig.ui.inference import (
    blendshape_rows,
    build_input_vector,
    default_emotion_values,
    default_style_values,
)
from facerig.ui.model_worker import ModelWorker
from facerig.ui.telemetry import TelemetrySampler


CONFIG_PATH = ROOT / "configs" / "train_config.yaml"
STATIC_DIR = Path(__file__).resolve().parent / "static"
MESH_DIR = ROOT / "mesh"


class InferenceRequest(BaseModel):
    stream_id: str
    emotion_values: list[float] = Field(default_factory=lambda: default_emotion_values().tolist())
    previous_blendshape: list[float] = Field(default_factory=lambda: [0.0] * len(BLENDSHAPE_NAMES))
    delta_time: float = 1.0 / 30.0
    time_since_last_emotion_update: float = 0.0
    style_values: list[float] = Field(default_factory=lambda: default_style_values().tolist())
    reset_state: bool = False


class TrainingRequest(BaseModel):
    data_path: str | None = None
    epochs: int = 400
    batch_size: int = 256
    learning_rate: float = 0.0005
    checkpoint_interval: int | None = None
    metric_eval_interval: int | None = None
    resume_checkpoint: str | None = None
    final_teacher_forcing_ratio: float | None = None
    teacher_decay_start_epoch: int | None = None
    teacher_decay_epochs: int | None = None
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float | None = None
    early_stopping_min_epochs: int | None = None
    target_val_loss: float | None = None
    target_train_loss: float | None = None
    divergence_loss: float | None = None
    overfit_gap_ratio: float | None = None
    stop_on_target_val_loss: bool | None = None
    stop_on_target_train_loss: bool | None = None
    stop_on_divergence_loss: bool | None = None
    stop_on_plateau: bool | None = None
    stop_on_overfit_gap: bool | None = None


class DeviceRequest(BaseModel):
    device: str


class ModelSelectionRequest(BaseModel):
    path: str


class BenchmarkRequest(BaseModel):
    iterations: int = Field(default=1000, ge=1, le=10000)
    warmup: int = Field(default=50, ge=0, le=1000)


class ExportRequest(BaseModel):
    opset_version: int | None = None


class TrainingJobState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.version = 0
        self.subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict]]] = []
        self.thread: threading.Thread | None = None
        self.stop_event: threading.Event | None = None
        self.pause_event: threading.Event | None = None
        self.events: list[dict] = []
        self.metrics: dict | None = None
        self.error: str | None = None
        self.status = "idle"
        self.actual_device = "unknown"
        self.config: Any | None = None

    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def touch(self) -> None:
        self.version += 1
        payload = self._snapshot_unlocked()
        for loop, queue in list(self.subscribers):
            loop.call_soon_threadsafe(_offer_training_payload, queue, payload)

    def snapshot(self) -> dict:
        with self.lock:
            return self._snapshot_unlocked()

    def subscribe(self) -> asyncio.Queue[dict]:
        queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=10)
        loop = asyncio.get_running_loop()
        with self.lock:
            self.subscribers.append((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict]) -> None:
        with self.lock:
            self.subscribers = [
                (loop, item) for loop, item in self.subscribers if item is not queue
            ]

    def _epoch_history(self) -> list[dict]:
        return [
            {k: v for k, v in evt.items() if k != "event"}
            for evt in self.events
            if evt.get("event") == "epoch"
        ]

    def _diagnosis_snapshot(self) -> dict | None:
        history = self._epoch_history()
        if len(history) < 2:
            return None
        config_dict: dict[str, Any] = {}
        if self.config is not None:
            for field_name in (
                "target_val_loss",
                "target_train_loss",
                "divergence_loss",
                "overfit_gap_ratio",
                "early_stopping_patience",
            ):
                val = getattr(self.config, field_name, None)
                if val is not None:
                    config_dict[field_name] = val
            config_dict["epochs"] = getattr(self.config, "epochs", None)
        config_dict["completed_epochs"] = len(history)
        config_dict["run_status"] = self.status
        if self.metrics:
            for field_name in ("stopped", "early_stopped", "stop_reason"):
                config_dict[field_name] = self.metrics.get(field_name)
        return diagnosis_to_dict(evaluate_training(history, config_dict))

    def _snapshot_unlocked(self) -> dict:
        return {
            "version": self.version,
            "status": self.status,
            "running": self.running(),
            "actual_device": self.actual_device,
            "events": list(self.events),
            "metrics": self.metrics,
            "error": self.error,
            "config": _training_config_payload(self.config),
            "diagnosis": self._diagnosis_snapshot(),
        }


def _offer_training_payload(queue: asyncio.Queue[dict], payload: dict) -> None:
    if queue.full():
        queue.get_nowait()
    queue.put_nowait(payload)


training_job = TrainingJobState()

app = FastAPI(title="FaceRig Lab", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/mesh", StaticFiles(directory=MESH_DIR), name="mesh")
app.state.model_worker = ModelWorker()
app.state.telemetry_sampler = TelemetrySampler()
app.state.device_mode = "auto"
app.state.model_path = None


def model_worker() -> ModelWorker:
    return app.state.model_worker


def telemetry_sampler() -> TelemetrySampler:
    return app.state.telemetry_sampler


def selected_device() -> str:
    return app.state.device_mode


def selected_model_path() -> Path:
    if app.state.model_path:
        return _project_path(str(app.state.model_path))
    options = _model_options()
    if options:
        return Path(options[0]["path"])
    return _paths_from_config(_load_config())["checkpoint"]


@app.on_event("startup")
def _on_startup() -> None:
    model_worker().start()
    telemetry_sampler().prime(model_worker().pid)


@app.on_event("shutdown")
def _on_shutdown() -> None:
    model_worker().stop()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    config = _load_config()
    paths = _paths_from_config(config)
    device = _device_payload()
    return {
        "emotion_names": EMOTION_NAMES,
        "blendshape_names": BLENDSHAPE_NAMES,
        "paths": {key: str(value) for key, value in paths.items()},
        "files": {key: value.exists() for key, value in paths.items()},
        "device": device,
        "model": _model_payload(),
    }


@app.get("/api/device")
def get_device() -> dict:
    return _device_payload()


@app.post("/api/device")
def set_device(request: DeviceRequest) -> dict:
    mode = _normalize_device(request.device)
    if mode == "cuda":
        probe = model_worker().device_status("cuda")
        if not probe.get("ok") or str(probe.get("effective", "")).startswith("error:"):
            raise HTTPException(status_code=400, detail=probe.get("effective", "CUDA is not available"))
    app.state.device_mode = mode
    return _device_payload()


@app.get("/api/models")
def get_models() -> dict:
    return _model_payload()


@app.post("/api/models/select")
def select_model(request: ModelSelectionRequest) -> dict:
    path = _project_path(request.path)
    models_root = ROOT / "models"
    try:
        path.resolve().relative_to(models_root.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Model must be inside project models directory") from exc
    if path.suffix.lower() != ".pt":
        raise HTTPException(status_code=400, detail="Model must be a .pt checkpoint")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Model file not found: {path}")
    if not _is_supported_model(path):
        raise HTTPException(status_code=400, detail="Model must be a compatible GRU FaceRig checkpoint")
    app.state.model_path = str(path)
    return _model_payload()


@app.post("/api/benchmark")
def benchmark(request: BenchmarkRequest) -> dict:
    checkpoint = selected_model_path()
    if not checkpoint.exists():
        raise HTTPException(status_code=404, detail=f"Model file not found: {checkpoint}")

    result = model_worker().benchmark(
        str(checkpoint),
        selected_device(),
        iterations=request.iterations,
        warmup=request.warmup,
    )
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail=result.get("error", "Benchmark failed"))
    return result


@app.post("/api/infer")
def infer(request: InferenceRequest) -> dict:
    try:
        return _run_inference(request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.websocket("/ws/infer")
async def infer_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            try:
                request = InferenceRequest(**payload)
                result = await run_in_threadpool(_run_inference, request)
                await websocket.send_json({"ok": True, **result})
            except Exception as exc:
                await websocket.send_json({"ok": False, "error": str(exc)})
    except WebSocketDisconnect:
        return


@app.websocket("/ws/train")
async def train_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    queue = training_job.subscribe()
    try:
        await websocket.send_json(training_job.snapshot())
        while True:
            await websocket.send_json(await queue.get())
    except WebSocketDisconnect:
        return
    finally:
        training_job.unsubscribe(queue)


def _run_inference(request: InferenceRequest) -> dict:
    start = time.perf_counter()

    checkpoint = selected_model_path()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Model file not found: {checkpoint}")

    input_vector = build_input_vector(
        np.asarray(request.emotion_values, dtype=np.float32),
        np.asarray(request.previous_blendshape, dtype=np.float32),
        request.delta_time,
        request.time_since_last_emotion_update,
        np.asarray(request.style_values, dtype=np.float32),
    )

    result = model_worker().infer(
        str(checkpoint),
        input_vector,
        selected_device(),
        request.stream_id,
        request.reset_state,
    )
    if not result.get("ok"):
        raise RuntimeError(result.get("error", "Inference failed"))

    total_ms = (time.perf_counter() - start) * 1000.0

    telemetry = telemetry_sampler().sample(model_worker().pid)
    output = np.asarray(result["output"], dtype=np.float32)

    return {
        "blendshape_values": result["output"],
        "blendshape_rows": blendshape_rows(output),
        "model_message": result["message"],
        "latency_ms": round(total_ms, 3),
        "telemetry": {
            "device": result.get("device", "cpu"),
            "system_cpu_pct": round(telemetry.system_cpu_pct, 1),
            "api_process": {
                "cpu_pct": round(telemetry.api_process.cpu_pct, 2),
                "ram_mb": round(telemetry.api_process.ram_mb, 1),
            },
            "model_process": {
                "cpu_pct": round(telemetry.model_process.cpu_pct, 2),
                "ram_mb": round(telemetry.model_process.ram_mb, 1),
                "model_weights_mb": result.get("model_weights_mb", 0.0),
            },
            "infer_ms": result.get("infer_ms", 0.0),
            "gpu": result.get("gpu"),
        },
    }


@app.get("/api/datasets")
def datasets() -> dict:
    return _dataset_payload()


@app.get("/api/data")
def data_info(path: str | None = None) -> dict:
    paths = _paths_from_config(_load_config())
    data_path = _resolve_dataset_path(path, paths["data"]) if path else paths["data"]
    metadata_path = _metadata_path_for_dataset(data_path, paths["synthetic_metadata"])
    payload: dict[str, Any] = {
        "data_path": str(data_path),
        "metadata_path": str(metadata_path),
        "data_exists": data_path.exists(),
        "metadata_exists": metadata_path.exists(),
    }
    if data_path.exists():
        with np.load(data_path, allow_pickle=False) as data:
            x = data["X"]
            y = data["y"]
            payload["x_shape"] = list(x.shape)
            payload["y_shape"] = list(y.shape)
            payload["x_dtype"] = str(x.dtype)
            payload["y_dtype"] = str(y.dtype)
            payload["first_input"] = x[0].astype(float).round(5).tolist()
    if metadata_path.exists():
        payload["metadata"] = _read_json(metadata_path)
    return payload


@app.get("/api/metrics")
def metrics(path: str | None = None) -> dict:
    paths = _paths_from_config(_load_config())
    metrics_path = _resolve_metrics_path(path, paths["metrics"])
    if not metrics_path.exists():
        return {"exists": False, "path": str(metrics_path)}
    data = _read_json(metrics_path)
    data["exists"] = True
    data["path"] = str(metrics_path)
    return data


@app.get("/api/metrics/options")
def metrics_options() -> dict:
    paths = _paths_from_config(_load_config())
    selected = _resolve_metrics_path(None, paths["metrics"])
    options = _metrics_options(paths["metrics"])
    if selected.exists() and not any(option["path"] == str(selected) for option in options):
        options.insert(0, _metrics_option(selected, selected=True))
    return {"selected": str(selected), "options": options}


@app.get("/api/train/checkpoints")
def train_checkpoints() -> dict:
    from facerig.training.train import list_training_checkpoints

    paths = _paths_from_config(_load_config())
    return list_training_checkpoints(paths["checkpoint_dir"])


@app.get("/api/diagnosis")
def diagnosis(path: str | None = None) -> dict:
    paths = _paths_from_config(_load_config())
    metrics_path = _resolve_metrics_path(path, paths["metrics"])
    use_live_history = path is None or str(metrics_path.resolve()) == str(paths["metrics"].resolve())

    with training_job.lock:
        history = training_job._epoch_history() if use_live_history else []

    if len(history) >= 2:
        config_dict: dict[str, Any] = {}
        with training_job.lock:
            if training_job.config is not None:
                for field_name in (
                    "target_val_loss",
                    "target_train_loss",
                    "divergence_loss",
                    "overfit_gap_ratio",
                    "early_stopping_patience",
                ):
                    val = getattr(training_job.config, field_name, None)
                    if val is not None:
                        config_dict[field_name] = val
                config_dict["epochs"] = getattr(training_job.config, "epochs", None)
            config_dict["completed_epochs"] = len(history)
            config_dict["run_status"] = training_job.status
            if training_job.metrics:
                for field_name in ("stopped", "early_stopped", "stop_reason"):
                    config_dict[field_name] = training_job.metrics.get(field_name)
        result = evaluate_training(history, config_dict)
        return diagnosis_to_dict(result)

    if not metrics_path.exists():
        return {"overall_status": "no_data", "summary": "No training data available for diagnosis.", "diagnoses": [], "metrics": {}}

    saved = _read_json(metrics_path)
    saved_history = saved.get("history", [])
    if len(saved_history) < 2:
        return {"overall_status": "insufficient_data", "summary": "Insufficient epoch data in saved metrics.", "diagnoses": [], "metrics": {"epoch_count": len(saved_history)}}

    training_config = saved.get("training_config") or _load_config().get("training", {})
    config_dict = {
        "target_val_loss": float(training_config.get("target_val_loss", 0.002)),
        "target_train_loss": float(training_config.get("target_train_loss", 0.0006)),
        "divergence_loss": float(training_config.get("divergence_loss", 0.25)),
        "overfit_gap_ratio": float(training_config.get("overfit_gap_ratio", 4.0)),
        "early_stopping_patience": int(training_config.get("early_stopping_patience", 30)),
        "epochs": saved.get("epochs"),
        "completed_epochs": saved.get("completed_epochs"),
        "stopped": saved.get("stopped"),
        "early_stopped": saved.get("early_stopped"),
        "stop_reason": saved.get("stop_reason"),
        "run_status": "saved",
    }
    result = evaluate_training(saved_history, config_dict)
    payload = diagnosis_to_dict(result)
    payload["source"] = "saved_metrics"
    return payload


@app.post("/api/train/start")
def train_start(request: TrainingRequest) -> dict:
    from facerig.training.train import TrainingRunConfig

    if training_job.running():
        raise HTTPException(status_code=409, detail="Training is already running")

    config_data = _load_config()
    paths = _paths_from_config(config_data)
    model_config = config_data.get("model", {})
    training_config = config_data.get("training", {})
    export_config = config_data.get("export", {})
    device_mode = selected_device()
    actual_device = _resolve_device_label(device_mode)
    if actual_device.startswith("error:"):
        raise HTTPException(status_code=400, detail=actual_device)
    data_path = _resolve_dataset_path(request.data_path, paths["data"])
    artifact_paths = new_artifact_paths(
        ROOT,
        export_config.get("artifact_dir", DEFAULT_ARTIFACT_DIR),
        export_config.get("checkpoint_prefix", DEFAULT_CHECKPOINT_PREFIX),
    )

    run_config = TrainingRunConfig(
        data_path=data_path,
        checkpoint_path=artifact_paths.checkpoint,
        metrics_path=artifact_paths.metrics,
        checkpoint_dir=paths["checkpoint_dir"],
        resume_checkpoint=Path(request.resume_checkpoint) if request.resume_checkpoint else None,
        checkpoint_interval=int(
            request.checkpoint_interval
            if request.checkpoint_interval is not None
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
        final_teacher_forcing_ratio=float(
            request.final_teacher_forcing_ratio
            if request.final_teacher_forcing_ratio is not None
            else training_config.get("final_teacher_forcing_ratio", 0.40)
        ),
        teacher_decay_start_epoch=int(
            request.teacher_decay_start_epoch
            if request.teacher_decay_start_epoch is not None
            else training_config.get("teacher_decay_start_epoch", 200)
        ),
        teacher_decay_epochs=int(
            request.teacher_decay_epochs
            if request.teacher_decay_epochs is not None
            else training_config.get("teacher_decay_epochs", 800)
        ),
        warmup_loss_steps=int(training_config.get("warmup_loss_steps", 4)),
        epochs=int(request.epochs),
        batch_size=int(request.batch_size),
        learning_rate=float(request.learning_rate),
        weight_decay=float(training_config.get("weight_decay", 0.0001)),
        validation_split=float(training_config.get("validation_split", 0.1)),
        device=device_mode,
        num_workers=int(training_config.get("num_workers", 0)),
        log_interval=int(training_config.get("log_interval", 20)),
        metric_eval_interval=int(
            request.metric_eval_interval
            if request.metric_eval_interval is not None
            else training_config.get("metric_eval_interval", 5)
        ),
        seed=int(training_config.get("seed", 42)),
        early_stopping_patience=int(
            request.early_stopping_patience
            if request.early_stopping_patience is not None
            else training_config.get("early_stopping_patience", 30)
        ),
        early_stopping_min_delta=float(
            request.early_stopping_min_delta
            if request.early_stopping_min_delta is not None
            else training_config.get("early_stopping_min_delta", 0.00001)
        ),
        early_stopping_min_epochs=int(
            request.early_stopping_min_epochs
            if request.early_stopping_min_epochs is not None
            else training_config.get("early_stopping_min_epochs", 40)
        ),
        target_val_loss=float(
            request.target_val_loss
            if request.target_val_loss is not None
            else training_config.get("target_val_loss", 0.002)
        ),
        target_train_loss=float(
            request.target_train_loss
            if request.target_train_loss is not None
            else training_config.get("target_train_loss", 0.0006)
        ),
        divergence_loss=float(
            request.divergence_loss
            if request.divergence_loss is not None
            else training_config.get("divergence_loss", 0.25)
        ),
        overfit_gap_ratio=float(
            request.overfit_gap_ratio
            if request.overfit_gap_ratio is not None
            else training_config.get("overfit_gap_ratio", 4.0)
        ),
        stop_on_target_val_loss=bool(
            request.stop_on_target_val_loss
            if request.stop_on_target_val_loss is not None
            else training_config.get("stop_on_target_val_loss", True)
        ),
        stop_on_target_train_loss=bool(
            request.stop_on_target_train_loss
            if request.stop_on_target_train_loss is not None
            else training_config.get("stop_on_target_train_loss", False)
        ),
        stop_on_divergence_loss=bool(
            request.stop_on_divergence_loss
            if request.stop_on_divergence_loss is not None
            else training_config.get("stop_on_divergence_loss", True)
        ),
        stop_on_plateau=bool(
            request.stop_on_plateau
            if request.stop_on_plateau is not None
            else training_config.get("stop_on_plateau", True)
        ),
        stop_on_overfit_gap=bool(
            request.stop_on_overfit_gap
            if request.stop_on_overfit_gap is not None
            else training_config.get("stop_on_overfit_gap", True)
        ),
    )
    _start_training_job(run_config, actual_device)
    return {
        "ok": True,
        "checkpoint_path": str(artifact_paths.checkpoint),
        "metrics_path": str(artifact_paths.metrics),
    }


@app.post("/api/train/stop")
def train_pause() -> dict:
    with training_job.lock:
        if training_job.pause_event is not None and training_job.running():
            training_job.pause_event.set()
            training_job.status = "paused"
            training_job.events.append({"event": "paused", "time": time.time()})
            training_job.touch()
    return {"ok": True}


@app.post("/api/train/resume")
def train_resume() -> dict:
    with training_job.lock:
        if training_job.pause_event is not None:
            training_job.pause_event.clear()
        if training_job.running():
            training_job.status = "running"
            training_job.events.append({"event": "resumed", "time": time.time()})
            training_job.touch()
    return {"ok": True}


@app.post("/api/train/abort")
def train_abort() -> dict:
    with training_job.lock:
        if training_job.stop_event is not None:
            training_job.stop_event.set()
        if training_job.pause_event is not None:
            training_job.pause_event.clear()
        if training_job.running():
            training_job.status = "stopping"
            training_job.touch()
    return {"ok": True}


@app.post("/api/train/clear")
def train_clear() -> dict:
    with training_job.lock:
        if training_job.running():
            raise HTTPException(status_code=409, detail="Training is running")
        training_job.events = []
        training_job.metrics = None
        training_job.error = None
        training_job.status = "idle"
        training_job.actual_device = "unknown"
        training_job.config = None
        training_job.stop_event = None
        training_job.pause_event = None
        training_job.touch()
    return {"ok": True}


@app.post("/api/export")
def export(request: ExportRequest) -> dict:
    import onnx

    from facerig.training.export_onnx import export_onnx

    config = _load_config()
    opset = int(request.opset_version or config.get("export", {}).get("opset_version", 18))
    checkpoint = selected_model_path()
    output = onnx_path_for_checkpoint(checkpoint)
    try:
        output_path = export_onnx(checkpoint, output, opset)
        model = onnx.load(output_path)
        onnx.checker.check_model(model)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "ok": True,
        "onnx_path": str(output_path),
        "input": model.graph.input[0].name,
        "output": model.graph.output[0].name,
        "nodes": len(model.graph.node),
    }


def main() -> None:
    import uvicorn

    uvicorn.run("facerig.ui.app:app", host="127.0.0.1", port=8000, reload=False)


def _start_training_job(config: Any, actual_device: str) -> None:
    stop_event = threading.Event()
    pause_event = threading.Event()

    with training_job.lock:
        training_job.stop_event = stop_event
        training_job.pause_event = pause_event
        training_job.events = []
        training_job.metrics = None
        training_job.error = None
        training_job.status = "running"
        training_job.actual_device = actual_device
        training_job.config = config

    def on_progress(event: dict) -> None:
        with training_job.lock:
            event.setdefault("time", time.time())
            training_job.events.append(event)
            training_job.touch()

    def worker() -> None:
        from facerig.training.train import train_model

        try:
            result = train_model(
                config,
                progress_callback=on_progress,
                stop_event=stop_event,
                pause_event=pause_event,
            )
            with training_job.lock:
                training_job.metrics = result
                training_job.status = "stopped" if result.get("stopped") else "finished"
                training_job.touch()
        except Exception:
            with training_job.lock:
                training_job.error = traceback.format_exc()
                training_job.status = "failed"
                training_job.touch()

    thread = threading.Thread(target=worker, daemon=True)
    with training_job.lock:
        training_job.thread = thread
        training_job.touch()
    thread.start()


def _paths_from_config(config: dict) -> dict[str, Path]:
    synthetic_config = config.get("synthetic", {})
    training_config = config.get("training", {})
    export_config = config.get("export", {})
    return {
        "data": _project_path(synthetic_config.get("output_path", "data/synthetic/synthetic_face_rig.npz")),
        "synthetic_metadata": _project_path(
            synthetic_config.get("metadata_path", "data/synthetic/synthetic_face_rig_metadata.json")
        ),
        "checkpoint": _project_path(export_config.get("checkpoint_path", "models/facerig_gru.pt")),
        "onnx": _project_path(export_config.get("onnx_path", "models/facerig_gru.onnx")),
        "artifact_dir": _project_path(export_config.get("artifact_dir", DEFAULT_ARTIFACT_DIR)),
        "metrics": _project_path(
            training_config.get("metrics_path", "models/facerig_gru_training_metrics.json")
        ),
        "checkpoint_dir": _project_path(
            training_config.get("checkpoint_dir", "models/training_checkpoints")
        ),
    }


def _dataset_payload(selected_path: str | Path | None = None) -> dict:
    paths = _paths_from_config(_load_config())
    selected = _resolve_dataset_path(selected_path, paths["data"]) if selected_path else paths["data"]
    options = _dataset_options(selected)
    if not selected.exists() and options:
        selected = Path(options[0]["path"])
    return {"selected": str(selected), "options": options}


def _dataset_options(selected: Path) -> list[dict]:
    options: list[dict] = []
    for kind, directory in (("synthetic", ROOT / "data" / "synthetic"), ("processed", ROOT / "data" / "processed")):
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.npz")):
            options.append(_dataset_option(path, kind, path.resolve() == selected.resolve()))
    return options


def _dataset_option(path: Path, kind: str, selected: bool) -> dict:
    payload = {
        "path": str(path),
        "name": path.name,
        "kind": kind,
        "selected": selected,
        "size_mb": round(path.stat().st_size / 1048576, 3),
        "frames": None,
        "duration_seconds": None,
    }
    try:
        with np.load(path, allow_pickle=False) as data:
            if "y" in data:
                frames = int(data["y"].shape[0])
                payload["frames"] = frames
                payload["duration_seconds"] = round(frames / 30.0, 3)
    except Exception:
        pass
    return payload


def _resolve_dataset_path(value: str | Path | None, default: Path) -> Path:
    path = _project_path(value) if value else default
    allowed_roots = [ROOT / "data" / "synthetic", ROOT / "data" / "processed"]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {path}")
    if path.suffix.lower() != ".npz":
        raise HTTPException(status_code=400, detail="Dataset must be a .npz file")
    if path.resolve() == default.resolve():
        return path
    if not any(_is_relative_to(path, root) for root in allowed_roots):
        raise HTTPException(status_code=400, detail="Dataset must be under data/synthetic or data/processed")
    return path


def _metadata_path_for_dataset(data_path: Path, fallback: Path) -> Path:
    if data_path.resolve() == _paths_from_config(_load_config())["data"].resolve():
        return fallback
    return data_path.with_name(f"{data_path.stem}_metadata.json")


def _model_payload() -> dict:
    selected = selected_model_path()
    options = _model_options()
    if selected.exists() and not any(option["path"] == str(selected) for option in options):
        options.insert(0, _model_option(selected, "selected"))
    return {
        "selected": str(selected),
        "selected_name": selected.name,
        "options": options,
    }


def _model_options() -> list[dict]:
    models_root = ROOT / "models"
    trained_paths = [path for path in (models_root / "trained").glob("*.pt") if "legacy" not in path.stem.lower()]
    root_paths = list(models_root.glob("*.pt"))
    legacy_paths = list((models_root / "trained").glob("*legacy*.pt"))
    candidate_groups = (
        ("trained", sorted(trained_paths, key=_path_mtime, reverse=True)),
        ("root", sorted(root_paths, key=lambda item: item.name.lower())),
        ("legacy", sorted(legacy_paths, key=lambda item: item.name.lower())),
    )
    seen: set[Path] = set()
    options = []
    for group, paths in candidate_groups:
        for path in paths:
            resolved = path.resolve()
            if resolved in seen or not _is_supported_model(path):
                continue
            seen.add(resolved)
            options.append(_model_option(path, group))
    return options


def _model_option(path: Path, group: str) -> dict:
    stat = path.stat()
    try:
        label = str(path.relative_to(ROOT))
    except ValueError:
        label = str(path)
    metrics_path = metrics_path_for_checkpoint(path)
    onnx_path = onnx_path_for_checkpoint(path)
    return {
        "path": str(path),
        "label": label,
        "name": path.name,
        "group": group,
        "size_mb": round(stat.st_size / (1024 * 1024), 3),
        "mtime": stat.st_mtime,
        "metrics_path": str(metrics_path) if metrics_path.exists() else None,
        "onnx_path": str(onnx_path) if onnx_path.exists() else None,
    }


def _path_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _is_supported_model(path: Path) -> bool:
    try:
        return _checkpoint_model_type(str(path), path.stat().st_mtime) == "gru"
    except OSError:
        return False


@lru_cache(maxsize=512)
def _checkpoint_model_type(path: str, mtime: float) -> str:
    del mtime
    try:
        import torch

        checkpoint = torch.load(path, map_location="cpu")
        return str((checkpoint.get("model_config") or {}).get("model_type", ""))
    except Exception:
        return ""


def _resolve_metrics_path(value: str | None, default: Path) -> Path:
    path = _project_path(value) if value else default
    if value:
        try:
            path.resolve().relative_to((ROOT / "models").resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Metrics must be inside project models directory") from exc
    if path.suffix.lower() != ".json":
        raise HTTPException(status_code=400, detail="Metrics must be a JSON file")
    return path


def _metrics_options(default: Path) -> list[dict]:
    models_root = ROOT / "models"
    paths = sorted(models_root.glob("*_training_metrics.json"))
    paths.extend(sorted((models_root / "trained").glob("*_training_metrics.json")))
    paths.extend(sorted((models_root / "training_checkpoints").glob("**/*_training_metrics.json")))
    seen: set[Path] = set()
    options = []
    default_resolved = default.resolve()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            options.append(_metrics_option(path, selected=resolved == default_resolved))
        except OSError:
            continue
    group_rank = {"trained": 0, "selected": 1, "legacy": 2, "metrics": 3, "checkpoint": 4}
    options.sort(
        key=lambda item: (
            group_rank.get(item["group"], 9),
            -float(item.get("mtime", 0.0)),
            item["model_name"].lower(),
        )
    )
    return options


def _metrics_option(path: Path, selected: bool = False) -> dict:
    data = _read_json(path)
    training_config = data.get("training_config") or {}
    checkpoint_path = training_config.get("checkpoint_path")
    model_name = Path(checkpoint_path).name if checkpoint_path else path.name.replace("_training_metrics.json", ".pt")
    if selected:
        group = "selected"
    elif "training_checkpoints" in path.parts:
        group = "checkpoint"
    elif "legacy" in path.stem.lower():
        group = "legacy"
    elif "trained" in path.parts:
        group = "trained"
    else:
        group = "metrics"
    try:
        label = str(path.relative_to(ROOT))
    except ValueError:
        label = str(path)
    return {
        "path": str(path),
        "label": label,
        "name": path.name,
        "model_name": model_name,
        "group": group,
        "completed_epochs": data.get("completed_epochs"),
        "best_val_loss": data.get("best_val_loss"),
        "mtime": path.stat().st_mtime,
    }


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _load_config(path: Path | None = None) -> dict:
    config_path = CONFIG_PATH if path is None else path
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read {path}: {exc}") from exc


def _resolve_device_label(device: str) -> str:
    try:
        from facerig.training.train import resolve_device

        return str(resolve_device(device))
    except Exception as exc:
        return f"error: {exc}"


def _device_payload() -> dict:
    device = model_worker().device_status(selected_device())
    if not device.get("ok"):
        return {
            "selected": selected_device(),
            "effective": "unknown",
            "cuda_available": False,
            "modes": ["auto", "cpu", "cuda"],
        }
    return {
        "selected": device["selected"],
        "effective": device["effective"],
        "cuda_available": device["cuda_available"],
        "modes": device["modes"],
    }


def _normalize_device(device: str) -> str:
    normalized = str(device or "auto").lower()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise HTTPException(status_code=400, detail="device must be auto, cpu, or cuda")
    return normalized


def _training_config_payload(config: Any | None) -> dict | None:
    if config is None:
        return None
    payload = asdict(config)
    for key, value in list(payload.items()):
        if isinstance(value, Path):
            payload[key] = str(value)
    return payload


if __name__ == "__main__":
    main()
