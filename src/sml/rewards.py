"""Deterministic, auditable reward functions — Section 6.2 and Section 7.1.

R(o, q) = w_f * R_format(o) + w_c * R_content(o, q)

Both components are pure CPU Python arithmetic over integer token counts,
which is what gives epsilon_R = 0 in the Reward Auditability analysis of
Section 7.1: recomputing R(o, q) from the logged completion string on any
IEEE-754-compliant platform reproduces the training-time value exactly.

This module intentionally does not import torch, transformers, or any
accelerator-backed library — see "Scope of the determinism claim" in
Section 7.1: the audit boundary is CPU arithmetic over a *stored*
completion, not model regeneration.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_JSON_SCHEMA_REQUIRED_KEYS = ("answer",)


def format_reward(completion: str, required_keys: tuple[str, ...] = _JSON_SCHEMA_REQUIRED_KEYS) -> float:
    """R_format(o) in {0, 1}: does the completion parse as JSON containing
    the required schema keys?

    A completion is rewarded 1.0 only if it is valid JSON (after trimming
    common markdown code-fence wrapping) and an object containing every
    key in ``required_keys``.
    """
    text = completion.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()

    try:
        parsed: Any = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return 0.0

    if not isinstance(parsed, dict):
        return 0.0

    if not all(key in parsed for key in required_keys):
        return 0.0

    return 1.0


_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_reward(completion: str, ground_truth: str) -> float:
    """R_content(o, q) in [0, 1]: token-level F1 between the extracted
    answer and the ground truth.

    If the completion is valid-format JSON, the "answer" field is scored;
    otherwise the raw completion text is scored, so a content signal is
    still available (with an expected penalty from R_format = 0) rather
    than short-circuiting to zero.
    """
    answer_text = completion
    text = completion.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "answer" in parsed:
            answer_text = str(parsed["answer"])
    except (json.JSONDecodeError, ValueError):
        pass

    pred_tokens = _tokenize(answer_text)
    gold_tokens = _tokenize(ground_truth)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    for tok in pred_tokens:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1

    gold_counts: dict[str, int] = {}
    for tok in gold_tokens:
        gold_counts[tok] = gold_counts.get(tok, 0) + 1

    overlap = sum(min(pred_counts[t], gold_counts.get(t, 0)) for t in pred_counts)
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return float(f1)


@dataclass(frozen=True)
class RewardWeights:
    """w_f and w_c in Eq. 7. Defaults match Table 2's reference run."""

    w_format: float = 0.3
    w_content: float = 0.7

    def __post_init__(self) -> None:
        total = self.w_format + self.w_content
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"weights must sum to 1.0, got {total}")


DEFAULT_WEIGHTS = RewardWeights()


def reward(
    completion: str,
    ground_truth: str,
    weights: RewardWeights = DEFAULT_WEIGHTS,
) -> dict[str, float]:
    """R(o, q) (Eq. 7), returning every component so the full breakdown
    can be logged per completion (Section 6.2 / Section 7.1 A1).

    Returns a dict rather than a bare float: Proposition 7.2's
    retrievability property requires that every scalar applied at
    training time — not just the weighted sum — be recorded.
    """
    r_format = format_reward(completion)
    r_content = content_reward(completion, ground_truth)
    total = weights.w_format * r_format + weights.w_content * r_content
    return {
        "reward_format": r_format,
        "reward_content": r_content,
        "reward_total": total,
    }


def repr_full_precision(value: float) -> str:
    """Full-precision (17 significant digit) string form for logging,
    per Section 7.1's guidance for any reward component that is not
    exact integer/rational arithmetic: log with ``repr()``, not display
    precision, so recomputation can be checked to the stated tolerance.
    """
    return repr(float(value))
