"""Gradient Norm Stability Index (GNSI) — Section 5.

GNSI(t, W) = 1 - sigma_W(g) / (mu_W(g) + eps)

is a bounded transform of the rolling coefficient of variation of the
gradient norm. It maps low relative dispersion (stable optimization) to
values near 1, and heavy-tailed / high-variance gradient behavior to
values near or below 0.

This module also implements:
  - Definition 5.2: the three-state anomaly classification rule
  - Section 5.3: the recovery-based test that distinguishes a benign
    spike event from chronic Dr. GRPO length-bias accumulation
  - Appendix B: the per-run threshold calibration procedure
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

EPS_DEFAULT = 1e-8


class State(str, Enum):
    STABLE = "STABLE"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class GNSIThresholds:
    """Anomaly classification thresholds (Definition 5.2).

    Defaults are the paper's reference-run values; Appendix B's
    calibration procedure (see ``calibrate``) should be used to derive
    run-specific values instead of assuming these transfer (Section 8.6).
    """

    alpha_stable: float = 0.7
    alpha_warning: float = 0.4

    def __post_init__(self) -> None:
        if not (self.alpha_warning <= self.alpha_stable):
            raise ValueError("alpha_warning must be <= alpha_stable")


def gnsi(window: Sequence[float], eps: float = EPS_DEFAULT) -> float:
    """Compute GNSI (Eq. 5) over a single window of gradient norms."""
    w = np.asarray(list(window), dtype=float)
    if w.size == 0:
        raise ValueError("window must contain at least one value")
    if w.size == 1:
        return 1.0
    mu = w.mean()
    sigma = w.std(ddof=0)
    return float(1.0 - sigma / (mu + eps))


def gnsi_series(
    values: Sequence[float], window: int, eps: float = EPS_DEFAULT
) -> np.ndarray:
    """Rolling GNSI over a full gradient-norm time series.

    Returns an array the same length as ``values``; entries before the
    first full window are computed on the partial (expanding) window,
    matching the observer's live behavior at the start of a run.
    """
    v = np.asarray(list(values), dtype=float)
    out = np.empty_like(v)
    for t in range(v.size):
        lo = max(0, t - window + 1)
        out[t] = gnsi(v[lo : t + 1], eps=eps)
    return out


DEFAULT_THRESHOLDS = GNSIThresholds()


def classify_state(score: float, thresholds: GNSIThresholds = DEFAULT_THRESHOLDS) -> State:
    """Definition 5.2: map a GNSI score to {STABLE, WARNING, CRITICAL}."""
    if score >= thresholds.alpha_stable:
        return State.STABLE
    if score >= thresholds.alpha_warning:
        return State.WARNING
    return State.CRITICAL


@dataclass(frozen=True)
class RecoveryVerdict:
    """Result of the Section 5.3 spike-vs-length-bias recovery test."""

    onset_index: int | None
    recovered: bool
    recovery_index: int | None
    label: str  # "healthy" | "spike_event" | "length_bias_accumulation"


def classify_recovery(
    scores: Sequence[float],
    window: int,
    thresholds: GNSIThresholds = DEFAULT_THRESHOLDS,
) -> RecoveryVerdict:
    """Distinguish a benign spike event from chronic length-bias accumulation.

    Let t0 be the first step at which GNSI drops below alpha_warning. If
    GNSI recovers to >= alpha_stable within one window (t0, t0+W], this is
    a **spike event** (Section 6.5). If it does not recover within the
    window, this is **length bias accumulation** (Section 4.3(4), tied to
    the Dr. GRPO correction of Liu et al. 2025).
    """
    s = np.asarray(list(scores), dtype=float)
    below = np.where(s < thresholds.alpha_warning)[0]
    if below.size == 0:
        return RecoveryVerdict(None, True, None, "healthy")

    t0 = int(below[0])
    horizon_end = min(s.size, t0 + window + 1)
    horizon = s[t0 + 1 : horizon_end]
    recovered_offsets = np.where(horizon >= thresholds.alpha_stable)[0]

    if recovered_offsets.size > 0:
        t1 = t0 + 1 + int(recovered_offsets[0])
        return RecoveryVerdict(t0, True, t1, "spike_event")
    return RecoveryVerdict(t0, False, None, "length_bias_accumulation")


@dataclass(frozen=True)
class CalibrationResult:
    alpha_stable: float
    alpha_warning: float
    median_gnsi: float
    mad_gnsi: float
    ok: bool
    reason: str = ""


def calibrate(
    grad_norms: Sequence[float],
    window: int = 20,
    warmup_steps: int = 50,
    calibration_steps: int = 100,
    min_alpha_stable: float = 0.3,
    warning_gap: float = 0.3,
) -> CalibrationResult:
    """Appendix B: per-run GNSI threshold calibration.

    Excludes the warm-up transient, computes the rolling GNSI over the
    calibration window, and sets:
        alpha_stable   = median(GNSI) - MAD(GNSI)
        alpha_warning  = max(0, alpha_stable - warning_gap)

    The median/MAD (rather than mean/std) keep a single in-window spike
    from depressing the thresholds. If the resulting alpha_stable is
    below ``min_alpha_stable`` the calibration window itself was not
    stable and calibration should be retried with a longer warm-up.
    """
    g = np.asarray(list(grad_norms), dtype=float)
    end = warmup_steps + calibration_steps
    if g.size < end:
        raise ValueError(
            f"need at least {end} samples (warmup + calibration), got {g.size}"
        )

    calib_window = g[warmup_steps:end]
    rolling = gnsi_series(calib_window, window=window)

    median_g = float(np.median(rolling))
    mad_g = float(np.median(np.abs(rolling - median_g)))

    alpha_stable = median_g - mad_g
    alpha_warning = max(0.0, alpha_stable - warning_gap)

    if alpha_stable < min_alpha_stable:
        return CalibrationResult(
            alpha_stable=alpha_stable,
            alpha_warning=alpha_warning,
            median_gnsi=median_g,
            mad_gnsi=mad_g,
            ok=False,
            reason=(
                f"alpha_stable={alpha_stable:.3f} < min_alpha_stable="
                f"{min_alpha_stable}: calibration window was not stable; "
                "extend warmup_steps and retry"
            ),
        )

    return CalibrationResult(
        alpha_stable=alpha_stable,
        alpha_warning=alpha_warning,
        median_gnsi=median_g,
        mad_gnsi=mad_g,
        ok=True,
    )


def clip_saturation_rate(grad_norms: Iterable[float], clip_threshold: float, window: int) -> float:
    """rho_bar_W (Section 6.5): fraction of the last W steps that were clipped."""
    g = np.asarray(list(grad_norms), dtype=float)
    w = g[-window:]
    if w.size == 0:
        return 0.0
    return float(np.mean(w > clip_threshold))


def displacement_stability(displacements: Sequence[float], window: int, eps: float = EPS_DEFAULT) -> float:
    """GNSI_delta (Section 6.5): apply the GNSI transform to parameter
    displacement instead of gradient norm, to separate 'the proposed step
    was large' from 'the realized step was large'."""
    d = np.asarray(list(displacements), dtype=float)
    return gnsi(d[-window:], eps=eps)
