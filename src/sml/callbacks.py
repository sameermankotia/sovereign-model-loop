"""CSVLogger — the Optimizer -> Logger edge of the SML process graph
(Section 3.2, v_O -> v_L). Implements the metric row

    m_t = (step, r_t, g_t, rho_t, delta_t, kappa_t, ell_t, prompt_id)

described in Section 3.2 and extended with the clip factor and realized
parameter displacement in Section 6.5, plus an optional per-row hash
chain (Section 7.3) for tamper evidence.

This module has a single soft dependency: it expects a HuggingFace
``transformers``/``trl`` style ``TrainerCallback`` base class to be
importable at *use* time. It is imported lazily inside
``get_trainer_callback`` so that the rest of this package (rewards,
GNSI, decimation, integrity, RSL schema) stays installable and testable
without pulling in torch/transformers/trl.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from typing import Any

from sml.integrity import HashChainLogger

COLUMNS: tuple[str, ...] = (
    "global_step",
    "reward_mean",
    "grad_norm",
    "clip_factor",
    "delta_norm",
    "kl_div",
    "loss",
    "prompt_id",
    "row_hash",
)

# The type each hashed field must be coerced to when read back from CSV,
# before recomputing the hash chain (Section 7.3). This matters because
# CSV round-trips are lossy in ways that change a canonical JSON
# serialization even though the *value* is unchanged: an empty
# ``prompt_id`` string reads back as NaN by default, and integer step
# counts can come back as numpy.int64 rather than ``int``. Any consumer
# recomputing row hashes from a re-loaded CSV (see
# ``scripts/verify_log_integrity.py``) must apply this same coercion.
HASHED_FIELD_TYPES: dict[str, type] = {
    "global_step": int,
    "reward_mean": float,
    "grad_norm": float,
    "clip_factor": float,
    "delta_norm": float,
    "kl_div": float,
    "loss": float,
    "prompt_id": str,
}


def coerce_hashed_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct a metric row's canonical types from a raw CSV record
    (e.g. ``pandas.read_csv(..., keep_default_na=False).to_dict(orient="records")``),
    so its recomputed hash matches the value written by ``CSVMetricLogger``.
    """
    coerced: dict[str, Any] = {}
    for key, cast in HASHED_FIELD_TYPES.items():
        value = raw.get(key, "" if cast is str else 0)
        if cast is str and (value == "" or (isinstance(value, float) and math.isnan(value))):
            coerced[key] = ""
        else:
            coerced[key] = cast(value)
    return coerced


@dataclass
class CSVMetricLogger:
    """Framework-agnostic metric logger: append a validated metric row to
    a CSV file every ``k`` steps, optionally hash-chained.

    Kept separate from any ``TrainerCallback`` subclass so it can be
    driven directly from a plain training loop (or from tests) without a
    transformers/trl dependency; ``get_trainer_callback`` below wraps
    this in a TRL-compatible callback for real training runs.
    """

    path: str
    k: int = 10
    max_grad_norm: float = 1.0
    enable_hash_chain: bool = False
    run_config: dict[str, Any] = field(default_factory=dict)

    _chain: HashChainLogger | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.enable_hash_chain:
            self._chain = HashChainLogger(run_config=self.run_config)

        write_header = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
        if write_header:
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(COLUMNS)

    def clip_factor(self, grad_norm: float) -> float:
        """rho_t = min(1, c / g_t) (Section 3.2)."""
        if grad_norm <= 0:
            return 1.0
        return min(1.0, self.max_grad_norm / grad_norm)

    def should_log(self, global_step: int) -> bool:
        return self.k <= 1 or global_step % self.k == 0

    def log_row(
        self,
        global_step: int,
        reward_mean: float,
        grad_norm: float,
        delta_norm: float,
        kl_div: float = 0.0,
        loss: float = 0.0,
        prompt_id: str = "",
    ) -> dict[str, Any]:
        """Append one metric row and return it (with row_hash filled in
        if hash chaining is enabled)."""
        row: dict[str, Any] = {
            "global_step": global_step,
            "reward_mean": reward_mean,
            "grad_norm": grad_norm,
            "clip_factor": self.clip_factor(grad_norm),
            "delta_norm": delta_norm,
            "kl_div": kl_div,
            "loss": loss,
            "prompt_id": prompt_id,
        }
        row["row_hash"] = self._chain.append(row) if self._chain is not None else ""

        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row[c] for c in COLUMNS])

        return row


def get_trainer_callback(logger: CSVMetricLogger, param_flatten_fn=None):
    """Build a ``transformers.TrainerCallback`` bound to ``logger``.

    ``param_flatten_fn`` defaults to flattening every parameter of the
    model passed into ``on_step_end`` (see Appendix A's ``_delta_norm``);
    override it if you need a cheaper displacement proxy (e.g. sampling a
    parameter subset) for very large student models.

    Imports transformers lazily so importing ``sml.callbacks`` never
    requires torch/transformers to be installed.
    """
    import torch
    from transformers import TrainerCallback

    def _default_flatten(model) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    flatten_fn = param_flatten_fn or _default_flatten

    class _CSVLoggerCallback(TrainerCallback):
        def __init__(self) -> None:
            self._prev_params: torch.Tensor | None = None

        def _delta_norm(self, model) -> float:
            flat = flatten_fn(model)
            if self._prev_params is None:
                d = 0.0
            else:
                d = torch.norm(flat - self._prev_params).item()
            self._prev_params = flat.clone()
            return d

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if not logger.should_log(state.global_step):
                return control

            logs = state.log_history[-1] if state.log_history else {}
            grad_norm = float(logs.get("grad_norm", 0.0))
            delta = self._delta_norm(model) if model is not None else 0.0

            logger.log_row(
                global_step=state.global_step,
                reward_mean=float(logs.get("reward", 0.0)),
                grad_norm=grad_norm,
                delta_norm=delta,
                kl_div=float(logs.get("kl_div", 0.0)),
                loss=float(logs.get("loss", 0.0)),
                prompt_id=str(logs.get("prompt_id", "")),
            )
            return control

    return _CSVLoggerCallback()
