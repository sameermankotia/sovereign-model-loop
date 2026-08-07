"""Sovereign Model Loop (SML) — fully local RL fine-tuning observability stack.

Reference implementation accompanying:
  Mankotia, S. and Rimal, B. P. "The Terminal Is Enough: Formalizing the
  Sovereign Model Loop for Fully Local Reinforcement Learning Fine-Tuning
  on Consumer Silicon." ACM TIST, 2026.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sovereign-model-loop")
except PackageNotFoundError:  # pragma: no cover - local/editable checkout
    __version__ = "0.0.0+local"

from sml.gnsi import GNSIThresholds, State, classify_state, gnsi, gnsi_series

__all__ = [
    "GNSIThresholds",
    "State",
    "__version__",
    "classify_state",
    "gnsi",
    "gnsi_series",
]
