"""RSL teacher monitoring protocol — Algorithm 3, Section 8.3.

Three phases, run once per polling cycle (event-driven: a GNSI state
change or a heartbeat timeout, Section 8.4):

  1. Monitor.   Compute GNSI over the trailing window. If Stable, do
     nothing and remember this as the last-stable step.
  2. Diagnose.  If not Stable, and the excursion has lasted longer than
     one window without recovery, check whether it is chronic
     (length-bias accumulation, Section 5.3) or classify the joint
     trajectory (Section 4.3) and ask the teacher policy for a patch.
  3. Intervene. Run the proposed patch through ``InterventionGuard``
     (schema validation, magnitude bound, two-cycle confirmation,
     cumulative bound, prompt-concentration screening). Apply only if it
     passes every gate.

The "teacher policy" — the callable that turns a classified mode plus
recent rows into a config patch — is intentionally pluggable. The
default, ``default_teacher_policy``, is the deterministic Section 4.3
failure-mode -> intervention map (i.e. no LLM weights required); this is
exactly the zero-parameter baseline that Table 7 in the paper compares a
learned local teacher model against. Swap in a real local LLM by passing
a callable with the same signature to ``RSLTeacherMonitor``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from sml.failure_modes import FailureMode, classify_trajectory
from sml.gnsi import GNSIThresholds, classify_recovery, gnsi_series
from sml.rsl.schema import InterventionGuard

TeacherPolicy = Callable[[FailureMode, pd.DataFrame, dict[str, Any]], dict[str, Any]]


def default_teacher_policy(
    mode: FailureMode, df: pd.DataFrame, current_config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The deterministic Section 4.3 intervention map, expressed as
    Sigma-schema patches (Section 8.3). ``current_config`` supplies the
    live hyperparameters (beta, learning_rate, ...) the patch is relative
    to; a real learned teacher would read these the same way plus the
    trailing rows of ``df``.
    """
    current_beta = float((current_config or {}).get("beta", 0.04))

    if mode is FailureMode.LENGTH_BIAS_ACCUMULATION:
        return {"loss_type": "dr_grpo"}
    if mode is FailureMode.REWARD_HACKING:
        return {"beta": min(1.0, current_beta * 2.0)}
    if mode is FailureMode.KL_OVER_CONSTRAINT:
        return {"beta": max(0.0, current_beta * 0.5)}
    # PLATEAU and HEALTHY require a new reward term or no action, neither
    # of which is expressible as a Sigma patch (Section 11, "Constrained
    # action space"); fall back to the human-approval path.
    return {}


@dataclass
class InterventionEvent:
    step: int
    mode: FailureMode | str
    patch: dict[str, Any]
    applied: bool
    reason: str = ""


@dataclass
class RSLTeacherMonitor:
    """Drives Algorithm 3 one polling cycle at a time via ``step()``."""

    window: int = 20
    thresholds: GNSIThresholds = field(default_factory=GNSIThresholds)
    guard: InterventionGuard = field(default_factory=InterventionGuard)
    policy: TeacherPolicy = default_teacher_policy

    last_stable_index: int = field(init=False, default=0)
    history: list[InterventionEvent] = field(init=False, default_factory=list)

    def step(self, df: pd.DataFrame, current_config: dict[str, Any]) -> InterventionEvent | None:
        """Evaluate one polling cycle against the accumulated log ``df``
        (columns: global_step, reward_mean, grad_norm, prompt_id, ...).
        Returns the ``InterventionEvent`` for this cycle, or ``None`` if
        training is Stable and no action was considered.
        """
        t = int(df["global_step"].iloc[-1])
        rolling = gnsi_series(df["grad_norm"].to_numpy(), window=self.window)
        score = float(rolling[-1])

        if score >= self.thresholds.alpha_stable:
            self.last_stable_index = len(df) - 1
            return None

        duration = (len(df) - 1) - self.last_stable_index
        if duration <= self.window:
            # Within one window of the last Stable reading: may still
            # resolve as a benign spike (Section 5.3) — keep watching.
            return None

        verdict = classify_recovery(rolling.tolist(), window=self.window, thresholds=self.thresholds)

        if verdict.label == "length_bias_accumulation":
            mode: FailureMode | str = FailureMode.LENGTH_BIAS_ACCUMULATION
            patch = {"loss_type": "dr_grpo"}
        else:
            classification = classify_trajectory(
                reward=df["reward_mean"].to_numpy(),
                grad_norm=df["grad_norm"].to_numpy(),
                sigma_window=self.window,
            )
            mode = classification.mode
            patch = self.policy(mode, df, current_config)

        if not patch:
            event = InterventionEvent(step=t, mode=mode, patch={}, applied=False, reason="no schema-expressible action")
            self.history.append(event)
            return event

        excursion_ids = (
            df["prompt_id"].tail(self.window).astype(str).tolist()
            if "prompt_id" in df
            else []
        )
        mode_key = mode.value if isinstance(mode, FailureMode) else str(mode)
        applied = self.guard.evaluate(patch, current_config, mode_key, excursion_ids)
        reason = "" if applied else (self.guard.rejections[-1] if self.guard.rejections else "rejected")

        event = InterventionEvent(step=t, mode=mode, patch=patch, applied=applied, reason=reason)
        self.history.append(event)
        return event
