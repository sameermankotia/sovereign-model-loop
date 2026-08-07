"""Reward-log integrity: hash chaining and external anchoring — Section 7.3.

A plain CSV satisfies retrievability (Proposition 7.2, A1) but has no
integrity property: an operator with filesystem access could delete or
rewrite the rows recording a reward-hacking incident. This module
implements the two local/offline mechanisms the paper specifies:

  h_t = SHA256(h_{t-1} || serialize(m_t)),   h_0 = SHA256(run_config)

Any edit to row t invalidates every digest from t onward, so
verification is a single linear pass (``verify_chain``). This gives
*tamper evidence*, not *tamper resistance* (attested execution, which
the paper explicitly scopes out of a consumer-device workflow); external
anchoring of the head digest (e.g. to an RFC 3161 timestamp authority or
a signed commit) upgrades this to non-repudiation for anything anchored
before time T, and is provided here as a pluggable hook rather than a
specific TSA client, since that dependency is deployment-specific.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any


def _canonical_json(obj: Any) -> bytes:
    """Deterministic serialization: sorted keys, no whitespace ambiguity.

    Using json.dumps with sort_keys=True and a fixed separator set makes
    serialize(m_t) a pure function of the row's content, independent of
    dict insertion order or platform default formatting — required for
    A2-style recomputability of the chain itself.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def genesis_hash(run_config: dict[str, Any]) -> str:
    """h_0 = SHA256(run configuration): model hash, reward function
    source hash, and hyperparameters (Table 2), pinned before step 0.
    """
    return sha256_hex(_canonical_json(run_config))


def chain_step(prev_hash: str, row: dict[str, Any]) -> str:
    """h_t = SHA256(h_{t-1} || serialize(m_t))."""
    payload = prev_hash.encode("utf-8") + _canonical_json(row)
    return sha256_hex(payload)


@dataclass
class HashChainLogger:
    """Incrementally build a hash chain over a stream of metric rows.

    Usage mirrors the Logger node v_L of Section 3.2: call ``append`` once
    per logged row (i.e. once per ``k``-step interval, not per training
    step), and persist ``self.chain`` alongside the CSV so a later
    ``verify_chain`` call can be run against both.
    """

    run_config: dict[str, Any]
    head: str = field(init=False)
    chain: list[str] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.head = genesis_hash(self.run_config)
        self.chain = [self.head]

    def append(self, row: dict[str, Any]) -> str:
        self.head = chain_step(self.head, row)
        self.chain.append(self.head)
        return self.head


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    rows_checked: int
    first_mismatch_index: int | None = None
    expected: str | None = None
    actual: str | None = None


def verify_chain(
    run_config: dict[str, Any],
    rows: Iterable[dict[str, Any]],
    recorded_chain: list[str],
) -> VerificationResult:
    """Recompute the hash chain from ``run_config`` and ``rows`` and
    compare it against ``recorded_chain`` (as produced by
    ``HashChainLogger``). Any edit, deletion, or reorder of a row is
    detected as a mismatch at the first affected index.
    """
    rows = list(rows)
    if not recorded_chain or recorded_chain[0] != genesis_hash(run_config):
        return VerificationResult(
            ok=False,
            rows_checked=0,
            first_mismatch_index=0,
            expected=genesis_hash(run_config),
            actual=recorded_chain[0] if recorded_chain else None,
        )

    head = recorded_chain[0]
    for i, row in enumerate(rows):
        expected = chain_step(head, row)
        actual = recorded_chain[i + 1] if i + 1 < len(recorded_chain) else None
        if actual != expected:
            return VerificationResult(
                ok=False,
                rows_checked=i,
                first_mismatch_index=i,
                expected=expected,
                actual=actual,
            )
        head = expected

    if len(recorded_chain) != len(rows) + 1:
        return VerificationResult(
            ok=False,
            rows_checked=len(rows),
            first_mismatch_index=len(rows),
            expected=None,
            actual=None,
        )

    return VerificationResult(ok=True, rows_checked=len(rows))


AnchorFn = Callable[[str], str]
"""A function that publishes a head digest to an external witness (an
RFC 3161 timestamp authority, a signed VCS commit, a secure-enclave key)
and returns an opaque receipt/identifier for that anchor event."""


def anchor_head(head: str, anchor_fn: AnchorFn) -> dict[str, str]:
    """Publish the current head digest to an external, operator-uncontrolled
    witness (Section 7.3, "External anchoring"). This is offline/
    asynchronous by design and does not touch training state, so it does
    not violate P5 (Sovereignty) — a failed anchor call stops nothing.
    """
    receipt = anchor_fn(head)
    return {"head": head, "receipt": receipt}
