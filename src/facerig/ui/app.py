"""FastAPI UI server for FaceRig Lab."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import threading
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import onnx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import yaml

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.training.export_onnx import export_onnx
from facerig.training.train import TrainingRunConfig, resolve_device, train_model
from facerig.ui.inference import (
    blendshape_rows,
    build_input_vector,
    default_emotion_values,
    default_style_values,
    load_checkpoint_model,
    run_inference,
)

import psutil
import torch

CONFIG_PATH = ROOT / "configs" / "train_config.yaml"
STATIC_DIR = Path(__file__).resolve().parent / "static"

_PROCESS = psutil.Process()
_PROCESS.cpu_percent(interval=None)


class InferenceRequest(BaseModel):
    emotion_values: list[float] = Field(default_factory=lambda: default_emotion_values().tolist())
    previous_blendshape: list[float] = Field(default_factory=lambda: [0.0] * len(BLENDSHAPE_NAMES))
    delta_time: float = 1.0 / 30.0
    time_since_last_emotion_update: float = 0.0
    style_values: list[float] = Field(default_factory=lambda: default_style_values().tolist())


class TrainingRequest(BaseModel):
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 0.001
    device: str = "auto"


class ExportRequest(BaseModel):
    opset_version: int | None = None


class TrainingJobState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event: threading.Event | None = None
        self.events: list[dict] = []
        self.metrics: dict | None = None
        self.error: str | None = None
        self.status = "idle"
        self.actual_device = "unknown"
        self.config: TrainingRunConfig | None = None

    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())


training_job = TrainingJobState()

app = FastAPI(title="FaceRig Lab", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    config = _load_config()
    paths = _paths_from_config(config)
    return {
        "emotion_names": EMOTION_NAMES,
        "blendshape_names": BLENDSHAPE_NAMES,
        "paths": {key: str(value) for key, value in paths.items()},
        "files": {key: value.exists() for key, value in paths.items()},
        "device": {
            "auto": _resolve_device_label("auto"),
            "cuda_available": _cuda_available(),
        },
    }


@app.post("/api/infer")
def infer(request: InferenceRequest) -> dict:
    import time
    start_step = time.perf_counter()
    
    paths = _paths_from_config(_load_config())
    load_result = load_checkpoint_model(paths["checkpoint"])
    if not load_result.ok or load_result.model is None:
        raise HTTPException(status_code=404, detail=load_result.message)

    input_vector = build_input_vector(
        np.asarray(request.emotion_values, dtype=np.float32),
        np.asarray(request.previous_blendshape, dtype=np.float32),
        request.delta_time,
        request.time_since_last_emotion_update,
        np.asarray(request.style_values, dtype=np.float32),
    )
    
    start_model = time.perf_counter()
    output = run_inference(load_result.model, input_vector)
    model_time = time.perf_counter() - start_model
    step_time = time.perf_counter() - start_step
    
    # Process CPU and memory metrics
    try:
        proc_cpu = _PROCESS.cpu_percent(interval=None)
        num_cores = psutil.cpu_count() or 1
        
        # Convert process CPU to standard system CPU percentage (0-100% scale)
        proc_cpu_sys = proc_cpu / num_cores
        
        model_ratio = model_time / max(1e-6, step_time)
        model_cpu = proc_cpu_sys * model_ratio
        code_cpu = max(0.0, proc_cpu_sys - model_cpu)
        
        proc_ram_mb = _PROCESS.memory_info().rss / (1024 * 1024)
    except Exception:
        proc_cpu_sys = 0.0
        model_cpu = 0.0
        code_cpu = 0.0
        proc_ram_mb = 0.0

    # Device metrics & Model specific memory footprint
    device_type = "cpu"
    model_mem_mb = 0.0
    gpu_metrics = None
    
    try:
        # Calculate model weight size in bytes
        model_weights_bytes = sum(p.numel() * p.element_size() for p in load_result.model.parameters())
        model_weights_bytes += sum(b.numel() * b.element_size() for b in load_result.model.buffers())
        model_mem_mb = model_weights_bytes / (1024 * 1024)
        
        is_cuda = next(load_result.model.parameters()).is_cuda
        if is_cuda:
            device_type = "cuda"
            # On GPU, use active GPU allocated memory
            model_mem_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            model_gpu_reserved_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            
            # System-wide GPU VRAM tracking
            free_vram, total_vram = torch.cuda.mem_get_info()
            used_vram_mb = (total_vram - free_vram) / (1024 * 1024)
            total_vram_mb = total_vram / (1024 * 1024)
            vram_pct = (used_vram_mb / total_vram_mb) * 100
            
            gpu_metrics = {
                "model_allocated_mb": round(model_mem_mb, 2),
                "model_reserved_mb": round(model_gpu_reserved_mb, 2),
                "system_used_mb": round(used_vram_mb, 1),
                "system_total_mb": round(total_vram_mb, 1),
                "system_pct": round(vram_pct, 1)
            }
    except Exception:
        pass

    return {
        "blendshape_values": output.tolist(),
        "blendshape_rows": blendshape_rows(output),
        "model_message": load_result.message,
        "latency_ms": round(step_time * 1000.0, 3),
        "telemetry": {
            "device": device_type,
            "cpu": {
                "total_pct": round(proc_cpu_sys, 2),
                "model_pct": round(model_cpu, 3),
                "code_pct": round(code_cpu, 3)
            },
            "memory": {
                "program_ram_mb": round(proc_ram_mb, 2),
                "model_ram_mb": round(model_mem_mb, 5)
            },
            "gpu": gpu_metrics
        }
    }


@app.get("/api/data")
def data_info() -> dict:
    paths = _paths_from_config(_load_config())
    data_path = paths["data"]
    metadata_path = paths["synthetic_metadata"]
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
def metrics() -> dict:
    paths = _paths_from_config(_load_config())
    if not paths["metrics"].exists():
        return {"exists": False, "path": str(paths["metrics"])}
    data = _read_json(paths["metrics"])
    data["exists"] = True
    data["path"] = str(paths["metrics"])
    return data


@app.post("/api/train/start")
def train_start(request: TrainingRequest) -> dict:
    if training_job.running():
        raise HTTPException(status_code=409, detail="Training is already running")

    config_data = _load_config()
    paths = _paths_from_config(config_data)
    model_config = config_data.get("model", {})
    training_config = config_data.get("training", {})
    actual_device = _resolve_device_label(request.device)
    if actual_device.startswith("error:"):
        raise HTTPException(status_code=400, detail=actual_device)

    run_config = TrainingRunConfig(
        data_path=paths["data"],
        checkpoint_path=paths["checkpoint"],
        metrics_path=paths["metrics"],
        input_size=int(model_config.get("input_size", 35)),
        hidden_size=int(model_config.get("hidden_size", 64)),
        output_size=int(model_config.get("output_size", 24)),
        epochs=int(request.epochs),
        batch_size=int(request.batch_size),
        learning_rate=float(request.learning_rate),
        weight_decay=float(training_config.get("weight_decay", 0.0001)),
        validation_split=float(training_config.get("validation_split", 0.1)),
        device=str(request.device),
        num_workers=int(training_config.get("num_workers", 0)),
        log_interval=int(training_config.get("log_interval", 10)),
        seed=int(training_config.get("seed", 42)),
    )
    _start_training_job(run_config, actual_device)
    return train_status()


@app.post("/api/train/stop")
def train_stop() -> dict:
    with training_job.lock:
        if training_job.stop_event is not None:
            training_job.stop_event.set()
        if training_job.running():
            training_job.status = "stopping"
    return train_status()


@app.get("/api/train/status")
def train_status() -> dict:
    with training_job.lock:
        thread_alive = training_job.running()
        return {
            "status": training_job.status,
            "running": thread_alive,
            "actual_device": training_job.actual_device,
            "events": list(training_job.events),
            "metrics": training_job.metrics,
            "error": training_job.error,
            "config": _training_config_payload(training_job.config),
        }


@app.post("/api/export")
def export(request: ExportRequest) -> dict:
    config = _load_config()
    paths = _paths_from_config(config)
    opset = int(request.opset_version or config.get("export", {}).get("opset_version", 18))
    try:
        output_path = export_onnx(paths["checkpoint"], paths["onnx"], opset)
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


def _start_training_job(config: TrainingRunConfig, actual_device: str) -> None:
    stop_event = threading.Event()

    with training_job.lock:
        training_job.stop_event = stop_event
        training_job.events = []
        training_job.metrics = None
        training_job.error = None
        training_job.status = "running"
        training_job.actual_device = actual_device
        training_job.config = config

    def on_progress(event: dict) -> None:
        with training_job.lock:
            training_job.events.append(event)

    def worker() -> None:
        try:
            result = train_model(config, progress_callback=on_progress, stop_event=stop_event)
            with training_job.lock:
                training_job.metrics = result
                training_job.status = "stopped" if result.get("stopped") else "finished"
        except Exception:
            with training_job.lock:
                training_job.error = traceback.format_exc()
                training_job.status = "failed"

    thread = threading.Thread(target=worker, name="facerig-training", daemon=True)
    with training_job.lock:
        training_job.thread = thread
    thread.start()


def _paths_from_config(config: dict) -> dict[str, Path]:
    synthetic_config = config.get("synthetic", {})
    training_config = config.get("training", {})
    export_config = config.get("export", {})
    return {
        "data": Path(synthetic_config.get("output_path", "data/synthetic/synthetic_face_rig.npz")),
        "synthetic_metadata": Path(
            synthetic_config.get("metadata_path", "data/synthetic/synthetic_face_rig_metadata.json")
        ),
        "checkpoint": Path(export_config.get("checkpoint_path", "models/facerig_mlp.pt")),
        "onnx": Path(export_config.get("onnx_path", "models/facerig_mlp.onnx")),
        "metrics": Path(
            training_config.get("metrics_path", "models/facerig_mlp_training_metrics.json")
        ),
    }


def _load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read {path}: {exc}") from exc


def _resolve_device_label(device: str) -> str:
    try:
        return str(resolve_device(device))
    except Exception as exc:
        return f"error: {exc}"


def _cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def _training_config_payload(config: TrainingRunConfig | None) -> dict | None:
    if config is None:
        return None
    payload = asdict(config)
    for key, value in list(payload.items()):
        if isinstance(value, Path):
            payload[key] = str(value)
    return payload


if __name__ == "__main__":
    main()
