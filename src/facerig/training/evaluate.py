"""Training evaluation and diagnosis for the FaceRig model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Trend(str, Enum):
    DECREASING = "decreasing"
    STABLE = "stable"
    INCREASING = "increasing"


WINDOW_SHORT = 5
WINDOW_MEDIUM = 10
MIN_EPOCHS = 3


@dataclass(frozen=True)
class Diagnosis:
    severity: Severity
    label: str
    message: str
    confidence: float
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingDiagnosis:
    diagnoses: list[Diagnosis]
    overall_status: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)


def evaluate_training(
    history: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> TrainingDiagnosis:
    valid_history = _valid_loss_rows(history)
    skipped_rows = len(history) - len(valid_history)

    if len(valid_history) < 2:
        return TrainingDiagnosis(
            diagnoses=[],
            overall_status="insufficient_data",
            summary="Insufficient epoch data for diagnosis (need at least 2 epochs).",
            metrics={"epoch_count": len(valid_history), "skipped_rows": skipped_rows},
        )

    config = config or {}
    target_val_loss = float(config.get("target_val_loss", 0.0004))
    target_train_loss = float(config.get("target_train_loss", 0.00025))
    divergence_loss = float(config.get("divergence_loss", 0.25))
    overfit_gap_ratio = float(config.get("overfit_gap_ratio", 4.0))
    patience = int(config.get("early_stopping_patience", 12))

    train_losses = np.array([h["train_loss"] for h in valid_history], dtype=np.float64)
    val_losses = np.array([h["val_loss"] for h in valid_history], dtype=np.float64)

    diagnoses: list[Diagnosis] = []
    diagnoses.extend(_check_overfit(train_losses, val_losses, overfit_gap_ratio))
    diagnoses.extend(_check_underfit(train_losses, val_losses, target_train_loss, target_val_loss))
    diagnoses.extend(_check_instability(train_losses, val_losses))
    diagnoses.extend(_check_divergence(train_losses, val_losses, divergence_loss))
    diagnoses.extend(_check_plateau(train_losses, val_losses, patience))
    diagnoses.extend(_check_convergence(train_losses, val_losses, target_train_loss, target_val_loss))
    diagnoses.extend(_check_capacity(train_losses, val_losses))

    if not diagnoses:
        diagnoses.append(
            Diagnosis(
                severity=Severity.INFO,
                label="stable",
                message="Training is progressing normally.",
                confidence=0.7,
                metrics={},
            )
        )

    overall_status = _compute_overall_status(diagnoses)
    summary = _generate_summary(diagnoses, train_losses, val_losses)
    diag_metrics = {
        "epoch_count": len(valid_history),
        "skipped_rows": skipped_rows,
        "current_train_loss": float(train_losses[-1]),
        "current_val_loss": float(val_losses[-1]),
        "best_val_loss": float(val_losses.min()),
        "loss_gap": float(val_losses[-1] - train_losses[-1]),
        "loss_gap_ratio": float(val_losses[-1] / max(train_losses[-1], 1e-10)),
        "train_loss_trend": _trend(train_losses).value,
        "val_loss_trend": _trend(val_losses).value,
    }

    return TrainingDiagnosis(
        diagnoses=diagnoses,
        overall_status=overall_status,
        summary=summary,
        metrics=diag_metrics,
    )


def _valid_loss_rows(history: list[dict[str, Any]]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for row in history:
        try:
            train_loss = float(row["train_loss"])
            val_loss = float(row["val_loss"])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            continue
        rows.append({"train_loss": train_loss, "val_loss": val_loss})
    return rows


def _trend(values: np.ndarray, window: int = WINDOW_SHORT) -> Trend:
    if len(values) < 2:
        return Trend.STABLE
    recent = values[-window:] if len(values) >= window else values
    if len(recent) < 2:
        return Trend.STABLE
    x = np.arange(len(recent), dtype=np.float64)
    slope = float(np.polyfit(x, recent, 1)[0])
    mean_val = float(recent.mean())
    if mean_val < 1e-10:
        return Trend.STABLE
    relative_slope = slope / mean_val
    if relative_slope < -0.02:
        return Trend.DECREASING
    if relative_slope > 0.02:
        return Trend.INCREASING
    return Trend.STABLE


def _volatility(values: np.ndarray, window: int = WINDOW_SHORT) -> float:
    if len(values) < 2:
        return 0.0
    recent = values[-window:] if len(values) >= window else values
    mean = float(recent.mean())
    if mean < 1e-10:
        return 0.0
    return float(recent.std() / mean)


def _gap_ratio(train_losses: np.ndarray, val_losses: np.ndarray) -> float:
    t = float(train_losses[-1])
    if t < 1e-10:
        return 0.0
    return float(val_losses[-1] / t)


def _check_overfit(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    overfit_gap_ratio: float,
) -> list[Diagnosis]:
    n = len(train_losses)
    if n < MIN_EPOCHS:
        return []

    current_gap = _gap_ratio(train_losses, val_losses)
    train_trend = _trend(train_losses)
    val_trend = _trend(val_losses)

    window = min(n, WINDOW_MEDIUM)
    gaps = val_losses[-window:] / np.maximum(train_losses[-window:], 1e-10)
    gap_trend = _trend(gaps)

    results: list[Diagnosis] = []

    if current_gap >= overfit_gap_ratio and val_trend == Trend.INCREASING:
        results.append(
            Diagnosis(
                severity=Severity.CRITICAL,
                label="overfit",
                message=(
                    f"Model is overfitting. Validation loss is increasing (ratio: {current_gap:.1f}x) "
                    "while training loss keeps decreasing. Consider reducing model complexity, "
                    "adding regularization, or increasing data."
                ),
                confidence=min(0.95, 0.6 + 0.1 * min(n, 5)),
                metrics={
                    "gap_ratio": round(current_gap, 3),
                    "train_trend": train_trend.value,
                    "val_trend": val_trend.value,
                },
            )
        )
    elif gap_trend == Trend.INCREASING and current_gap >= 2.0:
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="approaching_overfit",
                message=(
                    f"Model may be approaching overfitting. The train/val loss gap is growing "
                    f"(ratio: {current_gap:.1f}x). Consider monitoring closely."
                ),
                confidence=min(0.85, 0.4 + 0.1 * min(n, 4)),
                metrics={"gap_ratio": round(current_gap, 3), "gap_trend": gap_trend.value},
            )
        )
    elif (
        current_gap >= 2.0
        and val_trend in (Trend.STABLE, Trend.INCREASING)
        and train_trend == Trend.DECREASING
    ):
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="mild_overfit",
                message=(
                    f"Mild overfitting detected. Validation loss has plateaued while training "
                    f"loss continues to decrease (ratio: {current_gap:.1f}x)."
                ),
                confidence=0.6,
                metrics={"gap_ratio": round(current_gap, 3)},
            )
        )

    return results


def _check_underfit(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    target_train: float,
    target_val: float,
) -> list[Diagnosis]:
    n = len(train_losses)
    if n < MIN_EPOCHS:
        return []

    current_train = float(train_losses[-1])
    current_val = float(val_losses[-1])
    train_trend = _trend(train_losses)

    results: list[Diagnosis] = []
    above_target = current_train > target_train * 5 and current_val > target_val * 5
    slow_progress = train_trend != Trend.DECREASING

    if above_target and slow_progress and n >= 10:
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="underfit",
                message=(
                    f"Model appears to be underfitting. Both losses remain high "
                    f"(train: {current_train:.6f}, val: {current_val:.6f}) and are not improving. "
                    "Consider increasing model capacity, reducing regularization, or checking data quality."
                ),
                confidence=min(0.9, 0.5 + 0.05 * n),
                metrics={
                    "current_train": round(current_train, 6),
                    "current_val": round(current_val, 6),
                    "train_trend": train_trend.value,
                },
            )
        )
    elif above_target and n >= 5:
        results.append(
            Diagnosis(
                severity=Severity.INFO,
                label="high_loss",
                message=(
                    f"Both losses are still above target levels "
                    f"(train: {current_train:.6f}, val: {current_val:.6f}). "
                    "Training may need more epochs or different hyperparameters."
                ),
                confidence=0.6,
                metrics={
                    "current_train": round(current_train, 6),
                    "current_val": round(current_val, 6),
                },
            )
        )

    return results


def _check_instability(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
) -> list[Diagnosis]:
    n = len(train_losses)
    if n < MIN_EPOCHS:
        return []

    val_vol = _volatility(val_losses)
    train_vol = _volatility(train_losses)

    results: list[Diagnosis] = []

    if val_vol > 0.3:
        results.append(
            Diagnosis(
                severity=Severity.CRITICAL,
                label="unstable",
                message=(
                    f"Training is highly unstable. Validation loss volatility is {val_vol:.1%}. "
                    "Consider reducing learning rate, increasing batch size, or adding gradient clipping."
                ),
                confidence=min(0.95, 0.6 + val_vol),
                metrics={
                    "val_volatility": round(val_vol, 4),
                    "train_volatility": round(train_vol, 4),
                },
            )
        )
    elif val_vol > 0.15:
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="moderate_instability",
                message=(
                    f"Training shows moderate instability. Validation loss volatility is {val_vol:.1%}. "
                    "Consider monitoring or reducing learning rate."
                ),
                confidence=0.7,
                metrics={"val_volatility": round(val_vol, 4)},
            )
        )

    if n >= 4:
        diffs = np.diff(val_losses)
        mean_diff = float(diffs.mean())
        std_diff = float(diffs.std())
        if std_diff > 1e-10:
            recent = diffs[-min(3, len(diffs)):]
            spike_count = int(np.sum(np.abs(recent) > abs(mean_diff) + 2 * std_diff))
            if spike_count > 0:
                results.append(
                    Diagnosis(
                        severity=Severity.WARNING,
                        label="loss_spikes",
                        message=(
                            "Sudden loss spikes detected in recent epochs. "
                            "This may indicate learning rate is too high or data issues."
                        ),
                        confidence=0.7,
                        metrics={"spike_count": spike_count},
                    )
                )

    return results


def _check_divergence(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    divergence_loss: float,
) -> list[Diagnosis]:
    results: list[Diagnosis] = []

    if val_losses[-1] >= divergence_loss:
        results.append(
            Diagnosis(
                severity=Severity.CRITICAL,
                label="divergence",
                message=(
                    f"Training has diverged. Validation loss ({val_losses[-1]:.6f}) has exceeded "
                    f"the divergence threshold ({divergence_loss}). "
                    "Consider reducing learning rate or restarting training."
                ),
                confidence=0.95,
                metrics={
                    "current_val": round(float(val_losses[-1]), 6),
                    "threshold": divergence_loss,
                },
            )
        )
    elif len(val_losses) >= 4:
        recent = val_losses[-4:]
        if all(float(recent[i]) > float(recent[i - 1]) for i in range(1, len(recent))):
            rate = float((recent[-1] - recent[0]) / max(recent[0], 1e-10))
            if rate > 0.5:
                results.append(
                    Diagnosis(
                        severity=Severity.WARNING,
                        label="approaching_divergence",
                        message=(
                            "Validation loss is rapidly increasing. Training may be diverging. "
                            "Consider reducing learning rate."
                        ),
                        confidence=0.8,
                        metrics={"recent_increase_rate": round(rate, 4)},
                    )
                )

    return results


def _check_plateau(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    patience: int,
) -> list[Diagnosis]:
    n = len(val_losses)
    if n < max(patience // 2, MIN_EPOCHS):
        return []

    window = min(n, patience)
    best_in_window = float(val_losses[-window:].min())
    current_val = float(val_losses[-1])
    improvement = (best_in_window - current_val) / max(best_in_window, 1e-10)

    results: list[Diagnosis] = []

    if abs(improvement) < 0.001 and n >= patience // 2:
        val_trend = _trend(val_losses)
        train_trend = _trend(train_losses)

        if val_trend == Trend.STABLE and train_trend == Trend.STABLE:
            results.append(
                Diagnosis(
                    severity=Severity.INFO,
                    label="plateau",
                    message=(
                        f"Training has plateaued. Neither train nor validation loss is improving "
                        f"significantly over the last {window} epochs. The model may have reached its capacity."
                    ),
                    confidence=0.75,
                    metrics={"window_epochs": window, "improvement": round(improvement, 6)},
                )
            )

    return results


def _check_convergence(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    target_train: float,
    target_val: float,
) -> list[Diagnosis]:
    n = len(train_losses)
    if n < MIN_EPOCHS:
        return []

    current_train = float(train_losses[-1])
    current_val = float(val_losses[-1])
    gap = _gap_ratio(train_losses, val_losses)

    results: list[Diagnosis] = []

    if current_train <= target_train * 1.5 and current_val <= target_val * 1.5 and gap < 2.0:
        results.append(
            Diagnosis(
                severity=Severity.INFO,
                label="converging_well",
                message=(
                    f"Model is converging well. Both losses are near target levels "
                    f"(train: {current_train:.6f}, val: {current_val:.6f}) with a small gap."
                ),
                confidence=0.8,
                metrics={
                    "current_train": round(current_train, 6),
                    "current_val": round(current_val, 6),
                    "gap_ratio": round(gap, 3),
                },
            )
        )
    elif current_val <= target_val:
        results.append(
            Diagnosis(
                severity=Severity.INFO,
                label="val_target_reached",
                message=(
                    f"Validation loss has reached the target ({current_val:.6f} <= {target_val})."
                ),
                confidence=0.9,
                metrics={"current_val": round(current_val, 6)},
            )
        )

    return results


def _check_capacity(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
) -> list[Diagnosis]:
    n = len(train_losses)
    if n < 10:
        return []

    train_trend = _trend(train_losses, window=min(n, 15))

    results: list[Diagnosis] = []

    if train_trend == Trend.STABLE and float(train_losses[-1]) > 0.01:
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="capacity_issue",
                message=(
                    "Training loss is not improving despite many epochs. The model may lack "
                    "sufficient capacity to learn the data patterns. Consider increasing hidden_size."
                ),
                confidence=0.65,
                metrics={
                    "train_loss": round(float(train_losses[-1]), 6),
                    "train_trend": train_trend.value,
                },
            )
        )

    return results


def _compute_overall_status(diagnoses: list[Diagnosis]) -> str:
    severities = {d.severity for d in diagnoses}
    if Severity.CRITICAL in severities:
        return "critical"
    if Severity.WARNING in severities:
        return "warning"
    return "healthy"


def _generate_summary(
    diagnoses: list[Diagnosis],
    train_losses: np.ndarray,
    val_losses: np.ndarray,
) -> str:
    overall = _compute_overall_status(diagnoses)
    critical = [d for d in diagnoses if d.severity == Severity.CRITICAL]
    warnings = [d for d in diagnoses if d.severity == Severity.WARNING]

    parts: list[str] = []

    if overall == "critical":
        parts.append(f"CRITICAL: {critical[0].label.replace('_', ' ').title()}")
        if len(critical) > 1:
            for c in critical[1:]:
                parts.append(f"Also: {c.label.replace('_', ' ').title()}")
        if warnings:
            parts.append(f"Warnings: {', '.join(w.label.replace('_', ' ') for w in warnings)}")
    elif overall == "warning":
        parts.append(f"WARNING: {warnings[0].label.replace('_', ' ').title()}")
        if len(warnings) > 1:
            for w in warnings[1:]:
                parts.append(f"Also: {w.label.replace('_', ' ').title()}")
    else:
        info_labels = [d.label for d in diagnoses]
        if "converging_well" in info_labels or "val_target_reached" in info_labels:
            parts.append("Training is converging well.")
        else:
            parts.append("Training is progressing normally.")

    parts.append(
        f"Train loss: {train_losses[-1]:.6f} | Val loss: {val_losses[-1]:.6f} | "
        f"Gap ratio: {_gap_ratio(train_losses, val_losses):.2f}x"
    )

    return " ".join(parts)


def diagnosis_to_dict(diagnosis: TrainingDiagnosis) -> dict[str, Any]:
    return {
        "overall_status": diagnosis.overall_status,
        "summary": diagnosis.summary,
        "metrics": diagnosis.metrics,
        "diagnoses": [
            {
                "severity": d.severity.value,
                "label": d.label,
                "message": d.message,
                "confidence": round(d.confidence, 3),
                "metrics": d.metrics,
            }
            for d in diagnosis.diagnoses
        ],
    }
