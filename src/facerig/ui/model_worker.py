"""Dedicated model inference process."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import itertools
import multiprocessing as mp
import os
import queue
from pathlib import Path
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from facerig.ui.inference import load_checkpoint_model, run_inference


HIDDEN_STATE_TTL_SECONDS = 10.0


def _collect_model_metrics(model) -> dict:
    device_type = "cpu"
    weights_mb = 0.0
    gpu_metrics = None

    try:
        import torch

        wb = sum(p.numel() * p.element_size() for p in model.parameters())
        wb += sum(b.numel() * b.element_size() for b in model.buffers())
        weights_mb = wb / (1024 * 1024)

        is_cuda = next(model.parameters()).is_cuda
        if is_cuda:
            device_type = "cuda"
            allocated = torch.cuda.memory_allocated() / (1024 * 1024)
            reserved = torch.cuda.memory_reserved() / (1024 * 1024)
            free, total = torch.cuda.mem_get_info()
            used = (total - free) / (1024 * 1024)
            total_mb = total / (1024 * 1024)
            gpu_metrics = {
                "model_allocated_mb": round(allocated, 2),
                "model_reserved_mb": round(reserved, 2),
                "system_used_mb": round(used, 1),
                "system_total_mb": round(total_mb, 1),
                "system_pct": round((used / total_mb) * 100, 1),
            }
    except Exception:
        pass

    return {
        "device": device_type,
        "model_weights_mb": round(weights_mb, 5),
        "gpu": gpu_metrics,
    }


def _device_status(device: str) -> dict:
    try:
        from facerig.training.train import resolve_device

        import torch

        effective = str(resolve_device(device))
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        effective = f"error: {exc}"
        cuda_available = False
    return {
        "selected": device,
        "effective": effective,
        "cuda_available": cuda_available,
        "modes": ["auto", "cpu", "cuda"],
    }


def _worker_loop(req_q: mp.Queue, res_q: mp.Queue, parent_pid: int) -> None:
    next_parent_check = 0.0
    hidden_states: dict[tuple[str, str, str], dict[str, Any]] = {}
    while True:
        now = time.perf_counter()
        if now >= next_parent_check:
            next_parent_check = now + 2.0
            if not _process_is_alive(parent_pid):
                break

        try:
            req = req_q.get(timeout=0.5)
        except queue.Empty:
            continue

        if req is None:
            break

        request_id = req.get("request_id")
        try:
            if req["type"] == "device_status":
                res_q.put(
                    {"ok": True, "request_id": request_id, **_device_status(req["device"])}
                )
            elif req["type"] == "infer":
                start = time.perf_counter()

                load_result = load_checkpoint_model(req["checkpoint_path"], req["device"])
                if not load_result.ok or load_result.model is None:
                    res_q.put({"ok": False, "request_id": request_id, "error": load_result.message})
                    continue

                input_vec = np.asarray(req["input_vector"], dtype=np.float32)
                stream_id = str(req["stream_id"])
                key = _hidden_key(req["checkpoint_path"], req["device"], stream_id)
                checkpoint_mtime = Path(req["checkpoint_path"]).resolve().stat().st_mtime
                state = hidden_states.get(key)
                expired = bool(state and now - float(state["last_seen"]) > HIDDEN_STATE_TTL_SECONDS)
                reset = bool(req.get("reset_state")) or expired or (
                    bool(state) and float(state["checkpoint_mtime"]) != checkpoint_mtime
                )
                if reset:
                    hidden_states.pop(key, None)
                    state = None

                inference = run_inference(
                    load_result.model,
                    input_vec,
                    hidden=None if state is None else state["hidden"],
                    steps_since_reset=0 if state is None else int(state["steps_since_reset"]),
                )
                hidden_states[key] = {
                    "hidden": inference.hidden,
                    "last_seen": now,
                    "checkpoint_mtime": checkpoint_mtime,
                    "steps_since_reset": 1 if state is None else int(state["steps_since_reset"]) + 1,
                }
                output = inference.output
                elapsed = (time.perf_counter() - start) * 1000.0

                metrics = _collect_model_metrics(load_result.model)
                res_q.put(
                    {
                        "ok": True,
                        "request_id": request_id,
                        "output": output.tolist(),
                        "message": load_result.message,
                        "infer_ms": round(elapsed, 3),
                        "device": metrics["device"],
                        "model_weights_mb": metrics["model_weights_mb"],
                        "gpu": metrics["gpu"],
                    }
                )
            elif req["type"] == "benchmark":
                res_q.put(
                    {
                        "ok": True,
                        "request_id": request_id,
                        **_benchmark_model(
                            req["checkpoint_path"],
                            req["device"],
                            int(req["iterations"]),
                            int(req["warmup"]),
                        ),
                    }
                )
        except Exception as exc:
            res_q.put({"ok": False, "request_id": request_id, "error": str(exc)})


def _benchmark_model(
    checkpoint_path: str,
    device: str,
    iterations: int,
    warmup: int,
) -> dict:
    iterations = max(1, min(iterations, 10000))
    warmup = max(0, min(warmup, 1000))
    load_result = load_checkpoint_model(checkpoint_path, device)
    if not load_result.ok or load_result.model is None:
        raise RuntimeError(load_result.message)

    input_vec = np.zeros(35, dtype=np.float32)
    input_vec[int(load_result.model.input_layout["delta_time_index"])] = float(load_result.model.reference_dt)
    hidden = None
    steps = 0
    for _ in range(warmup):
        result = run_inference(load_result.model, input_vec, hidden, steps)
        hidden = result.hidden
        steps += 1

    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    for _ in range(iterations):
        result = run_inference(load_result.model, input_vec, hidden, steps)
        hidden = result.hidden
        steps += 1
    cpu_ms = (time.process_time() - start_cpu) * 1000.0
    wall_ms = (time.perf_counter() - start_wall) * 1000.0

    metrics = _collect_model_metrics(load_result.model)
    try:
        import torch

        torch_threads = torch.get_num_threads()
        torch_interop_threads = torch.get_num_interop_threads()
    except Exception:
        torch_threads = None
        torch_interop_threads = None

    avg_wall_ms = wall_ms / iterations
    return {
        "iterations": iterations,
        "warmup": warmup,
        "wall_ms_total": round(wall_ms, 3),
        "cpu_ms_total": round(cpu_ms, 3),
        "avg_wall_ms": round(avg_wall_ms, 4),
        "avg_cpu_ms": round(cpu_ms / iterations, 4),
        "throughput_fps": round(1000.0 / max(avg_wall_ms, 1e-9), 1),
        "device": metrics["device"],
        "model_weights_mb": metrics["model_weights_mb"],
        "torch_threads": torch_threads,
        "torch_interop_threads": torch_interop_threads,
    }


def _hidden_key(checkpoint_path: str, device: str, stream_id: str) -> tuple[str, str, str]:
    return (str(Path(checkpoint_path).resolve()), str(device), stream_id)


def _process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    if os.name == "nt":
        return _windows_process_is_alive(pid)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _windows_process_is_alive(pid: int) -> bool:
    synchronize = 0x00100000
    wait_timeout = 0x00000102
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
    finally:
        kernel32.CloseHandle(handle)


class ModelWorker:
    def __init__(self) -> None:
        self._req_q: mp.Queue = mp.Queue()
        self._res_q: mp.Queue = mp.Queue()
        self._process: mp.Process | None = None
        self._request_ids = itertools.count(1)
        self._lock = threading.Lock()

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process and self._process.is_alive() else None

    def start(self) -> None:
        if self._process and self._process.is_alive():
            return

        self._process = mp.Process(
            target=_worker_loop,
            args=(self._req_q, self._res_q, os.getpid()),
            daemon=True,
            name="model-worker",
        )
        self._process.start()

    def stop(self) -> None:
        if self._process and self._process.is_alive():
            self._req_q.put(None)
            self._process.join(timeout=5.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=1.0)

    def infer(
        self,
        checkpoint_path: str,
        input_vector: Any,
        device: str,
        stream_id: str,
        reset_state: bool = False,
    ) -> dict:
        return self._request(
            {
                "type": "infer",
                "checkpoint_path": checkpoint_path,
                "input_vector": np.asarray(input_vector, dtype=np.float32).tolist(),
                "device": device,
                "stream_id": stream_id,
                "reset_state": reset_state,
            }
        )

    def device_status(self, device: str) -> dict:
        return self._request({"type": "device_status", "device": device}, timeout_s=10.0)

    def benchmark(
        self,
        checkpoint_path: str,
        device: str,
        iterations: int = 1000,
        warmup: int = 50,
    ) -> dict:
        return self._request(
            {
                "type": "benchmark",
                "checkpoint_path": checkpoint_path,
                "device": device,
                "iterations": iterations,
                "warmup": warmup,
            },
            timeout_s=60.0,
        )

    def _request(self, payload: dict, timeout_s: float = 30.0) -> dict:
        with self._lock:
            if not self._process or not self._process.is_alive():
                self.start()

            request_id = next(self._request_ids)
            self._req_q.put({"request_id": request_id, **payload})
            try:
                while True:
                    result = self._res_q.get(timeout=timeout_s)
                    if result.get("request_id") == request_id:
                        result.pop("request_id", None)
                        return result
            except queue.Empty:
                return {"ok": False, "error": "Model worker timeout"}
