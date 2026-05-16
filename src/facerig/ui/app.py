"""Streamlit full-lab UI for FaceRig experiments."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import onnx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yaml

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.synthetic.constraints import apply_constraints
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
from facerig.ui.preview import create_face_preview_html

CONFIG_PATH = Path("configs/train_config.yaml")


def main() -> None:
    st.set_page_config(page_title="FaceRig Lab", layout="wide")
    _inject_css()
    _ensure_state()

    config = _load_config(CONFIG_PATH)
    paths = _paths_from_config(config)

    st.title("FaceRig Lab")
    tabs = st.tabs(["Inference", "Data", "Training", "Export", "Metrics"])

    with tabs[0]:
        _render_inference_tab(paths)
    with tabs[1]:
        _render_data_tab(paths)
    with tabs[2]:
        _render_training_tab(config, paths)
    with tabs[3]:
        _render_export_tab(config, paths)
    with tabs[4]:
        _render_metrics_tab(paths)


def _render_inference_tab(paths: dict[str, Path]) -> None:
    left, middle, right = st.columns([0.9, 1.1, 1.0], gap="large")

    with left:
        st.subheader("Emotion")
        changed = False
        emotion_values = st.session_state["emotion_values"].copy()
        for index, name in enumerate(EMOTION_NAMES):
            new_value = st.slider(
                name,
                min_value=0.0,
                max_value=1.0,
                value=float(emotion_values[index]),
                step=0.001,
                key=f"emotion_{name}",
            )
            if abs(new_value - float(emotion_values[index])) > 1e-6:
                changed = True
                emotion_values[index] = new_value
        if changed:
            st.session_state["emotion_values"] = emotion_values.astype(np.float32)
            st.session_state["time_since_last_emotion_update"] = 0.0
            _run_one_inference_step(paths["checkpoint"])

        st.subheader("Style")
        style_a = st.slider(
            "style_a",
            0.0,
            1.0,
            float(st.session_state["style_values"][0]),
            0.001,
            key="style_a_slider",
        )
        st.session_state["style_values"] = np.asarray([style_a, 1.0 - style_a], dtype=np.float32)
        st.session_state["delta_time"] = st.number_input(
            "delta_time",
            min_value=0.001,
            max_value=0.2,
            value=float(st.session_state["delta_time"]),
            step=0.001,
            format="%.3f",
            key="delta_time_input",
        )

        controls = st.columns(3)
        if controls[0].button("Step", use_container_width=True):
            _run_one_inference_step(paths["checkpoint"])
        if controls[1].button("Reset", use_container_width=True):
            st.session_state["pending_reset"] = True
            st.rerun()
        play_label = "Pause" if st.session_state["is_playing"] else "Play"
        if controls[2].button(play_label, use_container_width=True):
            st.session_state["is_playing"] = not st.session_state["is_playing"]
            st.rerun()

    if st.session_state["is_playing"]:
        _run_one_inference_step(paths["checkpoint"])
        time.sleep(float(st.session_state["delta_time"]))
        st.rerun()

    output = st.session_state["previous_blendshape"]
    with middle:
        st.subheader("Blendshape Output")
        chart_data = pd.DataFrame(blendshape_rows(output)).set_index("blendshape")
        st.bar_chart(chart_data)
        st.dataframe(chart_data, use_container_width=True, height=420)

    with right:
        st.subheader("3D Blendshape Rig")
        components.html(create_face_preview_html(output), height=430)
        st.caption(
            f"frame={st.session_state['frame_index']} | "
            f"time_since_update={st.session_state['time_since_last_emotion_update']:.3f}s"
        )

    load_result = load_checkpoint_model(paths["checkpoint"])
    if load_result.ok:
        st.success(load_result.message)
    else:
        st.warning(load_result.message)


def _render_data_tab(paths: dict[str, Path]) -> None:
    st.subheader("Synthetic Dataset")
    data_path = paths["data"]
    metadata_path = paths["synthetic_metadata"]
    _status_line("Dataset", data_path)
    _status_line("Metadata", metadata_path)

    if data_path.exists():
        with np.load(data_path, allow_pickle=False) as data:
            x = data["X"]
            y = data["y"]
            st.write({"X": x.shape, "y": y.shape, "X dtype": str(x.dtype), "y dtype": str(y.dtype)})
            sample = pd.DataFrame(
                {
                    "feature": [f"X_{index}" for index in range(min(35, x.shape[1]))],
                    "value": x[0, : min(35, x.shape[1])],
                }
            )
            st.dataframe(sample, use_container_width=True, height=260)

    if metadata_path.exists():
        st.subheader("Metadata")
        st.json(_read_json(metadata_path))


def _render_training_tab(config: dict, paths: dict[str, Path]) -> None:
    st.subheader("Training")
    training_config = config.get("training", {})
    model_config = config.get("model", {})
    _finalize_training_job_if_done()

    col_a, col_b, col_c, col_d = st.columns(4)
    epochs = col_a.number_input("epochs", 1, 500, int(training_config.get("epochs", 50)))
    batch_size = col_b.number_input("batch_size", 1, 8192, int(training_config.get("batch_size", 256)))
    learning_rate = col_c.number_input(
        "learning_rate",
        min_value=0.000001,
        max_value=1.0,
        value=float(training_config.get("learning_rate", 0.001)),
        step=0.0001,
        format="%.6f",
    )
    device = col_d.selectbox("device", ["auto", "cpu", "cuda"], index=0)
    actual_device = _resolve_device_label(device)

    _status_line("Training data", paths["data"])
    st.info(f"Selected device: {device} -> actual: {actual_device}")

    is_running = _training_job_running()
    controls = st.columns([1, 1, 2])
    if controls[0].button("Start Training", type="primary", disabled=is_running):
        run_config = TrainingRunConfig(
            data_path=paths["data"],
            checkpoint_path=paths["checkpoint"],
            metrics_path=paths["metrics"],
            input_size=int(model_config.get("input_size", 35)),
            hidden_size=int(model_config.get("hidden_size", 64)),
            output_size=int(model_config.get("output_size", 24)),
            epochs=int(epochs),
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            weight_decay=float(training_config.get("weight_decay", 0.0001)),
            validation_split=float(training_config.get("validation_split", 0.1)),
            device=str(device),
            num_workers=int(training_config.get("num_workers", 0)),
            log_interval=int(training_config.get("log_interval", 10)),
            seed=int(training_config.get("seed", 42)),
        )
        _start_training_job(run_config, actual_device)
        st.rerun()

    if controls[1].button("Stop Training", disabled=not is_running):
        _request_training_stop()
        st.warning("Stop requested. Current epoch will finish first.")

    if controls[2].button("Clear Live View", disabled=is_running):
        _clear_training_job_state()
        st.rerun()

    _render_live_training_state()
    if _training_job_running():
        time.sleep(0.75)
        st.rerun()


def _render_export_tab(config: dict, paths: dict[str, Path]) -> None:
    st.subheader("ONNX Export")
    export_config = config.get("export", {})
    opset = int(export_config.get("opset_version", 18))

    _status_line("Checkpoint", paths["checkpoint"])
    _status_line("ONNX", paths["onnx"])
    if st.button("Export ONNX", type="primary"):
        with st.spinner("Exporting ONNX..."):
            export_onnx(paths["checkpoint"], paths["onnx"], opset)
        st.success("ONNX export complete")

    if paths["onnx"].exists():
        try:
            model = onnx.load(paths["onnx"])
            onnx.checker.check_model(model)
            st.success("ONNX checker OK")
            st.write(
                {
                    "input": model.graph.input[0].name,
                    "output": model.graph.output[0].name,
                    "nodes": len(model.graph.node),
                }
            )
        except Exception as exc:
            st.error(f"ONNX checker failed: {exc}")


def _render_metrics_tab(paths: dict[str, Path]) -> None:
    st.subheader("Training Metrics")
    if not paths["metrics"].exists():
        st.warning(f"Metrics not found: {paths['metrics']}")
        return

    metrics = _read_json(paths["metrics"])
    summary = {key: value for key, value in metrics.items() if key != "history"}
    st.json(summary)
    history = metrics.get("history", [])
    if history:
        frame = pd.DataFrame(history)
        st.line_chart(frame.set_index("epoch")[["train_loss", "val_loss"]])
        st.dataframe(frame, use_container_width=True)


def _run_one_inference_step(checkpoint_path: Path) -> None:
    load_result = load_checkpoint_model(checkpoint_path)
    if not load_result.ok or load_result.model is None:
        return

    input_vector = build_input_vector(
        st.session_state["emotion_values"],
        st.session_state["previous_blendshape"],
        float(st.session_state["delta_time"]),
        float(st.session_state["time_since_last_emotion_update"]),
        st.session_state["style_values"],
    )
    output = run_inference(load_result.model, input_vector)
    st.session_state["previous_blendshape"] = apply_constraints(output)
    st.session_state["frame_index"] += 1
    st.session_state["time_since_last_emotion_update"] += float(st.session_state["delta_time"])


def _ensure_state() -> None:
    defaults = {
        "emotion_values": default_emotion_values(),
        "previous_blendshape": np.zeros(len(BLENDSHAPE_NAMES), dtype=np.float32),
        "delta_time": 1.0 / 30.0,
        "time_since_last_emotion_update": 0.0,
        "style_values": default_style_values(),
        "frame_index": 0,
        "is_playing": False,
        "training_job": None,
        "training_events": [],
        "training_metrics": None,
        "training_error": None,
        "training_status": "idle",
        "training_actual_device": "unknown",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state.pop("pending_reset", False):
        _reset_inference_state()


def _reset_inference_state() -> None:
    emotion_values = default_emotion_values()
    st.session_state["emotion_values"] = emotion_values
    for index, name in enumerate(EMOTION_NAMES):
        st.session_state[f"emotion_{name}"] = float(emotion_values[index])
    st.session_state["previous_blendshape"] = np.zeros(len(BLENDSHAPE_NAMES), dtype=np.float32)
    st.session_state["delta_time"] = 1.0 / 30.0
    st.session_state["delta_time_input"] = 1.0 / 30.0
    st.session_state["time_since_last_emotion_update"] = 0.0
    st.session_state["style_values"] = default_style_values()
    st.session_state["style_a_slider"] = 0.5
    st.session_state["frame_index"] = 0
    st.session_state["is_playing"] = False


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


def _load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _status_line(label: str, path: Path) -> None:
    if path.exists():
        st.success(f"{label}: {path} ({path.stat().st_size} bytes)")
    else:
        st.warning(f"{label} missing: {path}")


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; }
        div[data-testid="stMetricValue"] { font-size: 1.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _start_training_job(config: TrainingRunConfig, actual_device: str) -> None:
    stop_event = threading.Event()
    lock = threading.Lock()
    st.session_state["training_events"] = []
    st.session_state["training_metrics"] = None
    st.session_state["training_error"] = None
    st.session_state["training_status"] = "running"
    st.session_state["training_actual_device"] = actual_device

    job = {
        "thread": None,
        "stop_event": stop_event,
        "lock": lock,
        "events": [],
        "metrics": None,
        "error": None,
        "status": "running",
        "config": config,
    }

    def on_progress(event: dict) -> None:
        with lock:
            job["events"].append(event)

    def worker() -> None:
        try:
            metrics = train_model(config, progress_callback=on_progress, stop_event=stop_event)
            with lock:
                job["metrics"] = metrics
                job["status"] = "stopped" if metrics.get("stopped") else "finished"
        except Exception:
            with lock:
                job["error"] = traceback.format_exc()
                job["status"] = "failed"

    thread = threading.Thread(target=worker, name="facerig-training", daemon=True)
    job["thread"] = thread
    st.session_state["training_job"] = job
    thread.start()


def _training_job_running() -> bool:
    job = st.session_state.get("training_job")
    thread = job.get("thread") if isinstance(job, dict) else None
    return bool(thread and thread.is_alive())


def _request_training_stop() -> None:
    job = st.session_state.get("training_job")
    if isinstance(job, dict):
        stop_event = job.get("stop_event")
        if stop_event is not None:
            stop_event.set()
        job["status"] = "stopping"
        st.session_state["training_status"] = "stopping"


def _finalize_training_job_if_done() -> None:
    job = st.session_state.get("training_job")
    if not isinstance(job, dict):
        return

    lock = job.get("lock")
    if lock is None:
        return

    with lock:
        st.session_state["training_events"] = list(job.get("events", []))
        st.session_state["training_metrics"] = job.get("metrics")
        st.session_state["training_error"] = job.get("error")
        st.session_state["training_status"] = job.get("status", "idle")


def _clear_training_job_state() -> None:
    st.session_state["training_job"] = None
    st.session_state["training_events"] = []
    st.session_state["training_metrics"] = None
    st.session_state["training_error"] = None
    st.session_state["training_status"] = "idle"


def _render_live_training_state() -> None:
    events = st.session_state.get("training_events", [])
    metrics = st.session_state.get("training_metrics")
    error = st.session_state.get("training_error")
    status = st.session_state.get("training_status", "idle")
    actual_device = st.session_state.get("training_actual_device", "unknown")
    epoch_rows = [event for event in events if event.get("event") == "epoch"]
    start_events = [event for event in events if event.get("event") == "started"]
    total_epochs = int(start_events[-1].get("epochs", 0)) if start_events else 0
    completed = int(epoch_rows[-1]["epoch"]) if epoch_rows else 0
    progress = completed / total_epochs if total_epochs else 0.0

    st.subheader("Live Training")
    cols = st.columns(5)
    cols[0].metric("Status", status)
    cols[1].metric("Device", actual_device)
    cols[2].metric("Epoch", f"{completed}/{total_epochs}" if total_epochs else "0/0")
    cols[3].metric(
        "Train Loss",
        f"{epoch_rows[-1]['train_loss']:.6f}" if epoch_rows else "-",
    )
    cols[4].metric(
        "Val Loss",
        f"{epoch_rows[-1]['val_loss']:.6f}" if epoch_rows else "-",
    )
    st.progress(min(1.0, max(0.0, progress)))

    if epoch_rows:
        frame = pd.DataFrame(epoch_rows)
        st.line_chart(frame.set_index("epoch")[["train_loss", "val_loss"]])
        st.dataframe(frame, use_container_width=True, height=260)
    else:
        st.caption("No epoch data yet.")

    if metrics:
        st.success("Training result ready.")
        st.json({key: value for key, value in metrics.items() if key != "history"})
    if error:
        st.error("Training failed.")
        st.code(error)


def _resolve_device_label(device: str) -> str:
    try:
        resolved = resolve_device(device)
    except Exception as exc:
        return f"error: {exc}"
    return str(resolved)


if __name__ == "__main__":
    main()
