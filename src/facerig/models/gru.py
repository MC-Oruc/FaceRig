"""GRU-based face rig dynamics model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


DEFAULT_INPUT_LAYOUT = {
    "previous_face_start": 7,
    "previous_face_size": 24,
    "delta_time_index": 31,
    "time_since_update_index": 32,
}


@dataclass(frozen=True)
class FaceRigGRUOutput:
    next_face: torch.Tensor
    hidden: torch.Tensor
    raw_next: torch.Tensor
    delta_effect: torch.Tensor
    raw_delta_effect: torch.Tensor
    gate: torch.Tensor
    step_scale: torch.Tensor
    warmup_scale: torch.Tensor


class FaceRigGRU(nn.Module):
    """Small stateful model that predicts bounded face-state transitions."""

    model_type = "gru"

    def __init__(
        self,
        input_size: int = 35,
        hidden_size: int = 64,
        output_size: int = 24,
        max_step: float = 0.05,
        reference_dt: float = 0.05,
        warmup_steps: int = 10,
        input_layout: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.max_step = float(max_step)
        self.reference_dt = float(reference_dt)
        self.warmup_steps = int(warmup_steps)
        self.input_layout = dict(DEFAULT_INPUT_LAYOUT if input_layout is None else input_layout)

        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
        )
        self.gru_cell = nn.GRUCell(hidden_size, hidden_size)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_size * 2),
        )

    def forward(
        self,
        values: torch.Tensor,
        hidden: torch.Tensor | None = None,
        steps_since_reset: torch.Tensor | int | float | None = None,
    ) -> FaceRigGRUOutput:
        if values.ndim != 2 or values.shape[-1] != self.input_size:
            raise ValueError(f"values must have shape (batch, {self.input_size})")

        batch_size = values.shape[0]
        if hidden is None:
            hidden = self.initial_hidden(batch_size, values.device, values.dtype)

        previous_face = self.previous_face(values)
        delta_time = self.delta_time(values)
        projected = self.input_projection(values)
        next_hidden = self.gru_cell(projected, hidden)
        delta_raw, gate_raw = self.output_head(next_hidden).chunk(2, dim=-1)

        step_scale = self._step_scale(delta_time).unsqueeze(-1)
        warmup_scale = self._warmup_scale(steps_since_reset, values).unsqueeze(-1)
        delta = self.max_step * step_scale * torch.tanh(delta_raw)
        gate = torch.sigmoid(gate_raw)
        raw_delta_effect = gate * delta
        raw_next = previous_face + warmup_scale * raw_delta_effect
        next_face = torch.clamp(raw_next, 0.0, 1.0)
        delta_effect = next_face - previous_face

        return FaceRigGRUOutput(
            next_face=next_face,
            hidden=next_hidden,
            raw_next=raw_next,
            delta_effect=delta_effect,
            raw_delta_effect=raw_delta_effect,
            gate=gate,
            step_scale=step_scale,
            warmup_scale=warmup_scale,
        )

    def initial_hidden(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_size, device=device, dtype=dtype)

    def previous_face(self, values: torch.Tensor) -> torch.Tensor:
        start = int(self.input_layout["previous_face_start"])
        size = int(self.input_layout["previous_face_size"])
        return values[..., start : start + size]

    def delta_time(self, values: torch.Tensor) -> torch.Tensor:
        return values[..., int(self.input_layout["delta_time_index"])]

    def config_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "max_step": self.max_step,
            "reference_dt": self.reference_dt,
            "warmup_steps": self.warmup_steps,
            "input_layout": dict(self.input_layout),
        }

    def _step_scale(self, delta_time: torch.Tensor) -> torch.Tensor:
        if self.reference_dt <= 0:
            raise ValueError("reference_dt must be greater than 0")
        return torch.clamp(delta_time / self.reference_dt, 0.0, 2.0)

    def _warmup_scale(
        self,
        steps_since_reset: torch.Tensor | int | float | None,
        values: torch.Tensor,
    ) -> torch.Tensor:
        if steps_since_reset is None or self.warmup_steps <= 0:
            return torch.ones(values.shape[0], device=values.device, dtype=values.dtype)
        if isinstance(steps_since_reset, torch.Tensor):
            steps = steps_since_reset.to(device=values.device, dtype=values.dtype)
            if steps.ndim == 0:
                steps = steps.expand(values.shape[0])
        else:
            steps = torch.full(
                (values.shape[0],),
                float(steps_since_reset),
                device=values.device,
                dtype=values.dtype,
            )
        return torch.clamp(steps / float(self.warmup_steps), 0.0, 1.0)
