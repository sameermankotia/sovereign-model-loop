"""The RSL typed configuration-patch schema Sigma — Section 8.3.

The RSL teacher never gets a shell, filesystem write access outside the
patch path, or a code-execution tool (Section 8.3, Section 11
"Constrained action space"). Its entire action space is a mapping over a
closed schema with a fixed key set, each key carrying a declared type
and an admissible range; the training loop validates every patch against
Sigma before applying it and rejects (and logs) anything outside it.

This module also implements the write-side bounds from Section 3.2 and
Section 11:

  * a single intervention may not change ``learning_rate`` or ``beta``
    by more than a factor of two in one step;
  * an intervention is applied only if the same classification is
    confirmed on two consecutive poll cycles;
  * the *cumulative* product of all learning-rate adjustments over a run
    is bounded (default factor of four), so repeated small cuts cannot
    compound into a stall;
  * a prompt-concentration check: if a disproportionate share of a
    gradient-norm excursion traces to a single ``prompt_id``, the guard
    declines to act (defense against a poisoned-dataset trigger, Section
    11 "Adversarial input to the teacher").
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

LOSS_TYPES = ("grpo", "dr_grpo")

SCHEMA: dict[str, dict[str, Any]] = {
    "learning_rate": {"type": float, "min": 1e-8, "max": 1e-2},
    "beta": {"type": float, "min": 0.0, "max": 1.0},
    "loss_type": {"type": str, "choices": LOSS_TYPES},
    "reward_weights": {"type": dict, "keys": {"w_format", "w_content"}},
    "max_grad_norm": {"type": float, "min": 0.01, "max": 100.0},
}

BOUNDED_KEYS = ("learning_rate", "beta")
MAX_STEP_FACTOR = 2.0
MAX_CUMULATIVE_FACTOR = 4.0


class PatchValidationError(ValueError):
    pass


def validate_patch(patch: dict[str, Any], schema: dict[str, dict[str, Any]] = SCHEMA) -> None:
    """Raise ``PatchValidationError`` if ``patch`` contains any key not in
    ``schema``, or any value outside that key's declared type/range.
    """
    for key, value in patch.items():
        if key not in schema:
            raise PatchValidationError(f"key {key!r} is not in the closed schema Sigma")

        spec = schema[key]
        expected_type = spec["type"]
        if not isinstance(value, expected_type):
            raise PatchValidationError(
                f"{key!r} must be of type {expected_type.__name__}, got {type(value).__name__}"
            )

        if expected_type in (int, float):
            lo, hi = spec.get("min"), spec.get("max")
            if lo is not None and value < lo:
                raise PatchValidationError(f"{key!r}={value} below admissible min {lo}")
            if hi is not None and value > hi:
                raise PatchValidationError(f"{key!r}={value} above admissible max {hi}")

        if expected_type is str and "choices" in spec and value not in spec["choices"]:
            raise PatchValidationError(f"{key!r}={value!r} not in {spec['choices']}")

        if expected_type is dict and "keys" in spec:
            missing = spec["keys"] - set(value)
            extra = set(value) - spec["keys"]
            if missing or extra:
                raise PatchValidationError(
                    f"{key!r} keys must be exactly {spec['keys']}; missing={missing} extra={extra}"
                )


def validate_step_magnitude(
    patch: dict[str, Any],
    current: dict[str, float],
    max_factor: float = MAX_STEP_FACTOR,
) -> None:
    """Reject a patch that changes a bounded key by more than
    ``max_factor`` in a single step (Section 3.2)."""
    for key in BOUNDED_KEYS:
        if key not in patch or key not in current:
            continue
        old, new = current[key], patch[key]
        if old <= 0:
            continue
        ratio = new / old
        if ratio > max_factor or ratio < 1.0 / max_factor:
            raise PatchValidationError(
                f"{key!r} change ratio {ratio:.3f} exceeds the single-step "
                f"bound of {max_factor}x (old={old}, new={new})"
            )


@dataclass
class InterventionGuard:
    """Stateful gate in front of the (v_I, v_O) edge for autonomous RSL
    writes: schema validation, step-magnitude bound, two-cycle
    confirmation, cumulative-adjustment bound, and prompt-concentration
    screening, in that order.
    """

    schema: dict[str, dict[str, Any]] = field(default_factory=lambda: SCHEMA)
    max_step_factor: float = MAX_STEP_FACTOR
    max_cumulative_factor: float = MAX_CUMULATIVE_FACTOR
    confirmation_cycles: int = 2
    prompt_concentration_threshold: float = 0.5

    _pending_mode: str | None = field(init=False, default=None, repr=False)
    _pending_count: int = field(init=False, default=0, repr=False)
    _cumulative_lr_factor: float = field(init=False, default=1.0, repr=False)
    _rejections: list[str] = field(init=False, default_factory=list, repr=False)

    @property
    def rejections(self) -> list[str]:
        return list(self._rejections)

    def _reject(self, reason: str) -> None:
        self._rejections.append(reason)

    def confirm(self, mode: str) -> bool:
        """Track classification stability across poll cycles. Returns
        True once ``mode`` has been observed on ``confirmation_cycles``
        consecutive calls."""
        if mode == self._pending_mode:
            self._pending_count += 1
        else:
            self._pending_mode = mode
            self._pending_count = 1
        return self._pending_count >= self.confirmation_cycles

    def check_prompt_concentration(self, excursion_prompt_ids: Sequence[str]) -> bool:
        """Returns True if the excursion is *not* dominated by a single
        prompt_id (i.e. it is safe to consider intervening). Guards
        against a poisoned-dataset trigger (Section 11)."""
        ids = list(excursion_prompt_ids)
        if not ids:
            return True
        counts = Counter(ids)
        _, top_count = counts.most_common(1)[0]
        share = top_count / len(ids)
        return share <= self.prompt_concentration_threshold

    def evaluate(
        self,
        patch: dict[str, Any],
        current: dict[str, float],
        mode: str,
        excursion_prompt_ids: Sequence[str] = (),
    ) -> bool:
        """Full gate. Returns True iff the patch should be applied; every
        rejection reason is appended to ``self.rejections`` for audit.
        """
        try:
            validate_patch(patch, self.schema)
            validate_step_magnitude(patch, current, self.max_step_factor)
        except PatchValidationError as exc:
            self._reject(str(exc))
            return False

        if not self.check_prompt_concentration(excursion_prompt_ids):
            self._reject(
                f"excursion concentrated on a single prompt_id "
                f"(mode={mode}); declining to act"
            )
            return False

        if not self.confirm(mode):
            self._reject(f"mode {mode!r} not yet confirmed on two consecutive cycles")
            return False

        if "learning_rate" in patch and "learning_rate" in current and current["learning_rate"] > 0:
            projected = self._cumulative_lr_factor * (patch["learning_rate"] / current["learning_rate"])
            if projected > self.max_cumulative_factor or projected < 1.0 / self.max_cumulative_factor:
                self._reject(
                    f"cumulative learning_rate adjustment factor {projected:.3f} "
                    f"would exceed the run-level bound of {self.max_cumulative_factor}x"
                )
                return False
            self._cumulative_lr_factor = projected

        return True
