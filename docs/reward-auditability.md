# Reward Auditability

Implementation: [`src/sml/rewards.py`](../src/sml/rewards.py), [`src/sml/integrity.py`](../src/sml/integrity.py)
Tests: [`tests/test_rewards.py`](../tests/test_rewards.py), [`tests/test_integrity.py`](../tests/test_integrity.py)

## The claim

Proposition 7.2 (Reward Auditability of the SML): a local deterministic reward function
strictly dominates a remote learned reward model on two independent properties
(Definition 7.1):

- **Retrievability (A1).** For every `(completion, prompt)` pair seen during training,
  the exact scalar reward applied at training time can be retrieved after the run.
- **Recomputability (A2).** For every such pair, the reward can be *recomputed* after
  the run and agrees with the retrieved value to within a stated tolerance `ε_R`.

## Why `ε_R = 0` here

`R_format` and `R_content` in [`sml/rewards.py`](../src/sml/rewards.py) are pure CPU
Python arithmetic over integer token counts — no embedding model, no accelerator
reduction, no unordered floating-point accumulation:

```python
from sml.rewards import format_reward, content_reward, reward, RewardWeights

format_reward('{"answer": "42"}')                       # 1.0 — valid JSON, has "answer"
content_reward('{"answer": "42"}', ground_truth="42")   # token-level F1 against ground truth
reward('{"answer": "42"}', "42", RewardWeights(0.3, 0.7))
# {'reward_format': 1.0, 'reward_content': 1.0, 'reward_total': 1.0}
```

`R_format` is integer-valued; `R_content` is an F1 score from integer token counts
followed by one IEEE-754 double-precision division, which is *correctly rounded* and
therefore bit-identical on any IEEE-754-compliant platform. **This is why auditing works
even though model inference itself is not bitwise-reproducible across backends** (Metal
Performance Shaders vs. CUDA use different reduction orders, so the same prompt need
not regenerate the same completion on a different machine): auditing rescores a
*stored* completion string rather than regenerating it. The non-determinism sits
upstream of the audited boundary — the reward is recomputed on the CPU, in double
precision, by code that never touches an accelerator kernel.

**This scope limit matters if you change the reward function.** If your reward uses an
embedding model, an accelerator reduction, or unordered floating-point accumulation,
`A2` only holds up to a nonzero `ε_R` — pin backend/library versions, state the
tolerance, and log rewards at full precision:

```python
from sml.rewards import repr_full_precision

repr_full_precision(1 / 3)   # '0.3333333333333333' — 17 significant digits, not display precision
```

## Why a remote reward model can't make the same claim

No major hosted-model provider offers a contractual guarantee that per-completion
reward values remain retrievable indefinitely, and a served model can be updated or
withdrawn between the training run and the audit — so a recomputed value need not match
the applied one, and no tolerance can even be stated in advance. Both failures are
properties of the *deployment relationship*, not of the model, which is why the paper
states this as an architectural guarantee rather than a theorem about model behavior.

## What this enables

- **Negative certification.** An operator can certify that the reward signal *never*
  incentivized a specific output category by inspecting the CSV directly and verifying
  no completion in that category cleared a threshold — exact, with no assumptions about
  a reward model's internal representations.
- **Reward-function-change auditing.** In a multi-stage run where the reward function
  changes between stages, the CSV plus a version-controlled reward function together
  give a complete audit trail of the reward signal's behavior throughout training.
- **EU AI Act Article 13 evidence.** A complete local reward audit trail provides
  documentary evidence of training intent and behavior; a remote reward-model API
  provides no equivalent, since no provider guarantees log retention or model stability
  over a compliance window.

## Log integrity: the gap a plain CSV leaves open

Moving the reward record from a provider database to a local file removes the
availability/deprecation risk above — and introduces a new one: **the operator now has
write access to the evidence.** A plain CSV satisfies retrievability but has no
integrity property; an operator could delete or rewrite the rows recording an incident.
[`sml/integrity.py`](../src/sml/integrity.py) closes this with a hash chain:

```
h_t = SHA256(h_{t-1} ‖ serialize(m_t)),    h_0 = SHA256(run_config)
```

```python
from sml.integrity import HashChainLogger, verify_chain

logger = HashChainLogger(run_config={"model": "Qwen2.5-0.5B", "beta": 0.04})
for row in metric_rows:
    logger.append(row)          # h_t depends on every h_{t-1}, ..., h_0

result = verify_chain(run_config, metric_rows, logger.chain)
result.ok                       # False if any row was edited, deleted, or reordered
result.first_mismatch_index     # exactly where the chain first diverges
```

Any edit invalidates every digest from that row onward, so verification is a single
linear pass:

```bash
python scripts/verify_log_integrity.py --log training_log.csv --chain training_log.chain.json
# OK: 600 rows verified against the hash chain.
```

**Enabling it end to end:**

```python
from sml.callbacks import CSVMetricLogger

logger = CSVMetricLogger(
    path="training_log.csv",
    enable_hash_chain=True,
    run_config={"model": "Qwen2.5-0.5B", "beta": 0.04, "learning_rate": 5e-6},
)
```

### A CSV round-trip pitfall this repo already fixes

If you write your own verification tooling against a re-loaded CSV, two `pandas`
behaviors will silently desync a *correct* hash chain and produce false tamper
positives:

1. **Empty strings become `NaN`** on the default `read_csv` — an empty `prompt_id`
   round-trips as a float `NaN`, not `""`, which serializes differently in the
   canonical JSON the hash is computed over. Fix: `keep_default_na=False`.
2. **The default C float parser silently rounds the last bit off a
   17-significant-digit float** (e.g. `0.08333333333333333` →
   `0.0833333333333333`) — exactly the precision boundary this document's "log at full
   precision" guidance depends on. Fix: `float_precision="round_trip"`.

`scripts/verify_log_integrity.py` and `sml.callbacks.coerce_hashed_row` apply both
fixes; `tests/test_callbacks.py::test_hash_chain_survives_a_full_csv_round_trip` is a
regression test for exactly this failure mode.

### Tamper evidence vs. tamper resistance

Hash chaining gives **tamper evidence** (any edit is detectable), not **tamper
resistance** (an operator could still recompute the entire chain over a falsified log
from scratch). Closing that gap requires **external anchoring** — periodically
publishing the current head digest to a witness the operator doesn't control (an RFC
3161 timestamp authority, a signed VCS commit, a device key in a secure enclave):

```python
from sml.integrity import anchor_head

anchor_head(logger.head, anchor_fn=my_timestamp_authority_client)
```

This is intentionally a pluggable hook (`AnchorFn`), not a bundled TSA client — the
choice of witness is deployment-specific, and anchoring is offline/asynchronous by
design, so it never touches training state and doesn't violate P5 (Sovereignty): a
failed anchor call stops nothing. **Full tamper resistance** — the reward computation
and logger running inside an environment the operator cannot modify and can attest to
remotely — is explicitly out of scope for a consumer-device workflow.
