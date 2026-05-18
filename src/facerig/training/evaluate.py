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
    target_val_loss = float(config.get("target_val_loss", 0.002))
    target_train_loss = float(config.get("target_train_loss", 0.0006))
    divergence_loss = float(config.get("divergence_loss", 0.25))
    overfit_gap_ratio = float(config.get("overfit_gap_ratio", 4.0))
    patience = int(config.get("early_stopping_patience", 12))
    total_epochs = _optional_int(config.get("epochs") or config.get("total_epochs"))
    completed_epochs = _optional_int(config.get("completed_epochs")) or len(valid_history)
    stopped = _optional_bool(config.get("stopped"))
    early_stopped = _optional_bool(config.get("early_stopped"))
    run_status = str(config.get("run_status") or "").lower()
    stop_reason = _stop_reason(history, config)

    train_losses = np.array([h["train_loss"] for h in valid_history], dtype=np.float64)
    val_losses = np.array([h["val_loss"] for h in valid_history], dtype=np.float64)
    rollout_history = [h for h in valid_history if "train_rollout_loss" in h]
    has_rollout_loss = len(rollout_history) >= 2
    gap_train_losses = np.array(
        [h["train_rollout_loss"] for h in rollout_history] if has_rollout_loss else train_losses,
        dtype=np.float64,
    )
    gap_val_losses = np.array(
        [h["val_loss"] for h in rollout_history] if has_rollout_loss else val_losses,
        dtype=np.float64,
    )
    gap_basis = "train_rollout_loss" if has_rollout_loss else "train_loss"
    gap_label = "train rollout loss" if has_rollout_loss else "training loss"

    diagnoses: list[Diagnosis] = []
    diagnoses.extend(
        _check_run_state(
            total_epochs,
            completed_epochs,
            stopped,
            early_stopped,
            stop_reason,
            run_status,
        )
    )
    diagnoses.extend(_check_divergence(train_losses, val_losses, divergence_loss))
    diagnoses.extend(
        _check_target_progress(
            train_losses,
            val_losses,
            target_train_loss,
            target_val_loss,
            total_epochs,
            completed_epochs,
            run_status,
            early_stopped,
            stop_reason,
        )
    )
    diagnoses.extend(
        _check_generalization_gap(
            gap_train_losses,
            gap_val_losses,
            overfit_gap_ratio,
            target_val_loss,
            gap_label,
        )
    )
    diagnoses.extend(_check_overfit(gap_train_losses, gap_val_losses, overfit_gap_ratio, gap_label))
    diagnoses.extend(_check_underfit(train_losses, val_losses, target_train_loss, target_val_loss))
    diagnoses.extend(_check_instability(train_losses, val_losses))
    diagnoses.extend(_check_plateau(train_losses, val_losses, patience, target_val_loss))
    diagnoses.extend(
        _check_convergence(gap_train_losses, gap_val_losses, target_train_loss, target_val_loss, gap_label)
    )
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
    summary = _generate_summary(diagnoses, train_losses, val_losses, gap_train_losses, gap_basis, gap_val_losses)
    diag_metrics = {
        "epoch_count": len(valid_history),
        "skipped_rows": skipped_rows,
        "current_train_loss": float(train_losses[-1]),
        "current_val_loss": float(val_losses[-1]),
        "best_val_loss": float(val_losses.min()),
        "loss_gap": float(gap_val_losses[-1] - gap_train_losses[-1]),
        "loss_gap_ratio": float(gap_val_losses[-1] / max(gap_train_losses[-1], 1e-10)),
        "gap_basis": gap_basis,
        "train_loss_trend": _trend(train_losses).value,
        "gap_train_loss_trend": _trend(gap_train_losses).value,
        "val_loss_trend": _trend(val_losses).value,
        "target_train_loss": target_train_loss,
        "target_val_loss": target_val_loss,
        "current_train_to_target": float(train_losses[-1] / max(target_train_loss, 1e-10)),
        "current_val_to_target": float(val_losses[-1] / max(target_val_loss, 1e-10)),
        "best_val_to_target": float(val_losses.min() / max(target_val_loss, 1e-10)),
        "completed_epochs": completed_epochs,
        "total_epochs": total_epochs,
        "stopped": stopped,
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
    }
    if has_rollout_loss:
        diag_metrics["current_train_rollout_loss"] = float(gap_train_losses[-1])
        diag_metrics["current_train_rollout_to_target"] = float(
            gap_train_losses[-1] / max(target_train_loss, 1e-10)
        )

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
        entry = {"train_loss": train_loss, "val_loss": val_loss}
        try:
            train_rollout_loss = float(row["train_rollout_loss"])
        except (KeyError, TypeError, ValueError):
            train_rollout_loss = float("nan")
        if np.isfinite(train_rollout_loss):
            entry["train_rollout_loss"] = train_rollout_loss
        rows.append(entry)
    return rows


def _optional_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def _stop_reason(history: list[dict[str, Any]], config: dict[str, Any]) -> str | None:
    if "stop_reason" in config:
        reason = config.get("stop_reason")
        return str(reason) if reason else None
    reason = config.get("stop_reason")
    if reason:
        return str(reason)
    for row in reversed(history):
        row_reason = row.get("stop_reason")
        if row_reason:
            return str(row_reason)
    return None


def _run_is_active(run_status: str) -> bool:
    return run_status in {"running", "stopping", "paused"}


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


def _check_run_state(
    total_epochs: int | None,
    completed_epochs: int,
    stopped: bool | None,
    early_stopped: bool | None,
    stop_reason: str | None,
    run_status: str,
) -> list[Diagnosis]:
    results: list[Diagnosis] = []
    active = _run_is_active(run_status)
    automatic_reasons = {
        "target_val_loss",
        "target_train_loss",
        "divergence_loss",
        "plateau",
        "overfit_gap",
    }

    if stop_reason == "aborted":
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="aborted_run",
                message="Training was aborted. Treat this as an incomplete run, not a final model result.",
                confidence=0.95,
                metrics={
                    "completed_epochs": completed_epochs,
                    "total_epochs": total_epochs,
                },
            )
        )
        return results

    incomplete = (
        not active
        and total_epochs is not None
        and completed_epochs < total_epochs
        and not early_stopped
        and stop_reason not in automatic_reasons
    )
    if incomplete or (stopped is True and stop_reason is None and not early_stopped):
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="incomplete_run",
                message=(
                    f"Training ended before the planned epoch count "
                    f"({completed_epochs}/{total_epochs or '?'}). Do not read this as a completed run."
                ),
                confidence=0.85,
                metrics={
                    "completed_epochs": completed_epochs,
                    "total_epochs": total_epochs,
                    "stop_reason": stop_reason,
                },
            )
        )

    return results


def _check_target_progress(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    target_train: float,
    target_val: float,
    total_epochs: int | None,
    completed_epochs: int,
    run_status: str,
    early_stopped: bool | None,
    stop_reason: str | None,
) -> list[Diagnosis]:
    n = len(train_losses)
    if n < MIN_EPOCHS:
        return []

    current_train = float(train_losses[-1])
    current_val = float(val_losses[-1])
    best_val = float(val_losses.min())
    train_ratio = current_train / max(target_train, 1e-10)
    current_val_ratio = current_val / max(target_val, 1e-10)
    best_val_ratio = best_val / max(target_val, 1e-10)
    val_trend = _trend(val_losses)
    run_complete = (
        not _run_is_active(run_status)
        and total_epochs is not None
        and completed_epochs >= total_epochs
    )
    run_finished = not _run_is_active(run_status) and (run_complete or early_stopped is True)

    if best_val <= target_val:
        return []

    results: list[Diagnosis] = []
    if stop_reason == "target_train_loss":
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="premature_train_target_stop",
                message=(
                    f"Training stopped on train loss, but validation missed target "
                    f"({best_val:.6f} > {target_val:.6f}, {best_val_ratio:.1f}x). "
                    "Continue from a saved checkpoint and stop on validation/plateau instead."
                ),
                confidence=0.95,
                metrics={
                    "best_val": round(best_val, 6),
                    "target_val": target_val,
                    "best_val_to_target": round(best_val_ratio, 3),
                    "train_to_target": round(train_ratio, 3),
                    "stop_reason": stop_reason,
                },
            )
        )
    elif run_finished and best_val_ratio > 1.2:
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="target_not_reached",
                message=(
                    f"Training ended, but validation did not reach target "
                    f"({best_val:.6f} > {target_val:.6f}, {best_val_ratio:.1f}x)."
                ),
                confidence=0.9,
                metrics={
                    "best_val": round(best_val, 6),
                    "target_val": target_val,
                    "best_val_to_target": round(best_val_ratio, 3),
                    "train_to_target": round(train_ratio, 3),
                },
            )
        )
    elif n >= 5 and current_val_ratio >= 5.0:
        results.append(
            Diagnosis(
                severity=Severity.WARNING,
                label="validation_above_target",
                message=(
                    f"Validation loss is still far above target "
                    f"({current_val:.6f} vs {target_val:.6f}, {current_val_ratio:.1f}x)."
                ),
                confidence=0.8 if val_trend == Trend.DECREASING else 0.9,
                metrics={
                    "current_val": round(current_val, 6),
                    "target_val": target_val,
                    "current_val_to_target": round(current_val_ratio, 3),
                    "val_trend": val_trend.value,
                },
            )
        )
    elif run_finished and best_val_ratio > 1.0:
        results.append(
            Diagnosis(
                severity=Severity.INFO,
                label="near_target_miss",
                message=(
                    f"Validation missed target slightly "
                    f"({best_val:.6f} > {target_val:.6f})."
                ),
                confidence=0.7,
                metrics={
                    "best_val": round(best_val, 6),
                    "target_val": target_val,
                    "best_val_to_target": round(best_val_ratio, 3),
                },
            )
        )

    return results


def _check_generalization_gap(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    overfit_gap_ratio: float,
    target_val: float,
    train_label: str = "training loss",
) -> list[Diagnosis]:
    n = len(train_losses)
    if n < MIN_EPOCHS:
        return []

    current_gap = _gap_ratio(train_losses, val_losses)
    current_val = float(val_losses[-1])
    if current_gap < overfit_gap_ratio:
        return []
    if current_val <= target_val and current_gap < overfit_gap_ratio * 3:
        return []

    severe_gap = current_gap >= overfit_gap_ratio * 10
    severity = Severity.CRITICAL if severe_gap else Severity.WARNING
    label = "severe_generalization_gap" if severe_gap else "generalization_gap"
    message = (
        f"Validation loss is much higher than {train_label} "
        f"(gap: {current_gap:.1f}x). The model may not generalize well."
    )
    return [
        Diagnosis(
            severity=severity,
            label=label,
            message=message,
            confidence=0.9 if severe_gap else 0.8,
            metrics={
                "gap_ratio": round(current_gap, 3),
                "threshold": overfit_gap_ratio,
                "current_val": round(current_val, 6),
            },
        )
    ]


def _check_overfit(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    overfit_gap_ratio: float,
    train_label: str = "training loss",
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
                    f"while {train_label} keeps decreasing. Consider reducing model complexity, "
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
                    f"Model may be approaching overfitting. The {train_label}/val loss gap is growing "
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
                    f"Mild overfitting detected. Validation loss has plateaued while {train_label} "
                    f"continues to decrease (ratio: {current_gap:.1f}x)."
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
    target_val: float,
) -> list[Diagnosis]:
    n = len(val_losses)
    if n < max(patience, MIN_EPOCHS):
        return []

    best_index = int(np.argmin(val_losses))
    epochs_since_best = n - best_index - 1
    if epochs_since_best < patience:
        return []

    current_val = float(val_losses[-1])
    best_val = float(val_losses[best_index])
    degradation = (current_val - best_val) / max(best_val, 1e-10)

    results: list[Diagnosis] = []

    val_trend = _trend(val_losses)
    train_trend = _trend(train_losses)
    if val_trend == Trend.DECREASING:
        return []

    severity = Severity.WARNING if current_val > target_val * 1.5 else Severity.INFO
    results.append(
        Diagnosis(
            severity=severity,
            label="plateau",
            message=(
                f"Validation has not improved for {epochs_since_best} epochs. "
                "Training may have plateaued."
            ),
            confidence=0.8,
            metrics={
                "epochs_since_best": epochs_since_best,
                "best_val": round(best_val, 6),
                "current_val": round(current_val, 6),
                "degradation": round(degradation, 6),
                "train_trend": train_trend.value,
                "val_trend": val_trend.value,
            },
        )
    )

    return results


def _check_convergence(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    target_train: float,
    target_val: float,
    train_label: str = "training loss",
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
                    f"({train_label}: {current_train:.6f}, val: {current_val:.6f}) with a small gap."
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
    gap_train_losses: np.ndarray | None = None,
    gap_basis: str = "train_loss",
    gap_val_losses: np.ndarray | None = None,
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

    gap_losses = gap_train_losses if gap_train_losses is not None else train_losses
    comparison_val_losses = gap_val_losses if gap_val_losses is not None else val_losses
    train_label = "Train rollout loss" if gap_basis == "train_rollout_loss" else "Train loss"
    parts.append(
        f"{train_label}: {gap_losses[-1]:.6f} | Val loss: {comparison_val_losses[-1]:.6f} | "
        f"Gap ratio: {_gap_ratio(gap_losses, comparison_val_losses):.2f}x"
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
