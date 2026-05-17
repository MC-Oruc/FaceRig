"""Runtime telemetry sampling for the FaceRig UI."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover - local dev env may not be installed yet
    psutil = None


@dataclass(frozen=True)
class ProcessTelemetry:
    cpu_pct: float = 0.0
    ram_mb: float = 0.0


@dataclass(frozen=True)
class RuntimeTelemetry:
    system_cpu_pct: float = 0.0
    api_process: ProcessTelemetry = field(default_factory=ProcessTelemetry)
    model_process: ProcessTelemetry = field(default_factory=ProcessTelemetry)


class TelemetrySampler:
    """Cache psutil CPU samples so the UI does not become its own workload."""

    def __init__(self, sample_interval_s: float = 0.5) -> None:
        self._api_process = psutil.Process() if psutil is not None else None
        self._cpu_count = (psutil.cpu_count() or 1) if psutil is not None else 1
        self._sample_interval_s = sample_interval_s
        self._last_sample_at = 0.0
        self._last = RuntimeTelemetry()
        self.prime()

    def prime(self, model_pid: int | None = None) -> None:
        if psutil is None:
            return
        psutil.cpu_percent(interval=None)
        if self._api_process is not None:
            self._api_process.cpu_percent(interval=None)
        model_process = self._process(model_pid)
        if model_process is not None:
            model_process.cpu_percent(interval=None)

    def sample(self, model_pid: int | None = None) -> RuntimeTelemetry:
        if psutil is None:
            return RuntimeTelemetry()

        now = time.perf_counter()
        if self._last_sample_at and now - self._last_sample_at < self._sample_interval_s:
            return self._last

        self._last_sample_at = now
        model_process = self._process(model_pid)
        self._last = RuntimeTelemetry(
            system_cpu_pct=psutil.cpu_percent(interval=None),
            api_process=self._sample_process(self._api_process),
            model_process=self._sample_process(model_process),
        )
        return self._last

    def _sample_process(self, process: Any | None) -> ProcessTelemetry:
        if process is None:
            return ProcessTelemetry()
        try:
            return ProcessTelemetry(
                cpu_pct=max(0.0, process.cpu_percent(interval=None) / self._cpu_count),
                ram_mb=process.memory_info().rss / (1024 * 1024),
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return ProcessTelemetry()

    @staticmethod
    def _process(pid: int | None) -> Any | None:
        if psutil is None or not pid:
            return None
        try:
            return psutil.Process(pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None
