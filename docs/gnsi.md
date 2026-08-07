# The Gradient Norm Stability Index (GNSI)

Implementation: [`src/sml/gnsi.py`](../src/sml/gnsi.py) · Tests: [`tests/test_gnsi.py`](../tests/test_gnsi.py)

## Why gradient norm, not loss or reward

Three properties make gradient norm the primary early-warning diagnostic for GRPO
training (Section 4.2), and motivate GNSI being computed on `g_t` rather than `r_t`
or `ℓ_t`:

- **Sensitivity.** Loss and reward are *downstream consequences* of a weight update;
  gradient norm is a *direct property of the update itself*. A pathological update
  shows up as a large `g_t` 5–20 steps before it's visible in the reward curve.
- **Interpretability.** `g_t = ‖∇_θ L‖₂` has a direct geometric meaning: the magnitude
  of the steepest-ascent step at step `t`. A spike means an unusually large step; a
  collapse means learning has stopped. Neither is directly readable from a scalar loss.
- **Agent readability.** The agentic co-observer never parses the rendered chart; it
  reads the same CSV rows and computes `Δr` and `σ_g` directly from the numeric
  columns — human and agent are two channels onto one data object (see
  [architecture.md](architecture.md#the-terminal-as-a-synchronization-boundary)).

## Definition

```
GNSI(t, W) = 1 - σ_W(g) / (μ_W(g) + ε)
```

`σ_W(g) / μ_W(g)` is the rolling coefficient of variation of the gradient norm over a
window of `W` steps — a standard measure of relative dispersion. GNSI is `1 - CV`, so
low relative dispersion (stable training) maps to values near 1:

| GNSI | Reading |
|---|---|
| `≈ 1` | Optimizer taking consistently sized steps — stable |
| `≈ 0` | `σ_W ≈ μ_W` — gradient norm varies as much as its mean: unstable |
| `< 0` | `σ_W > μ_W` — heavy-tailed gradient distribution: reward hacking, a degenerate completion group, or active length-bias accumulation |

```python
from sml.gnsi import gnsi

gnsi([12.0] * 20)                    # 1.0 — perfectly stable window
gnsi([12, 12, 12, 38.7, 12, 12])     # well below 0.7 — a spike in the window
```

## Anomaly classification (Definition 5.2)

```python
from sml.gnsi import GNSIThresholds, classify_state

classify_state(0.85)                                  # State.STABLE   (>= 0.7)
classify_state(0.55)                                  # State.WARNING  (0.4 - 0.7)
classify_state(0.1)                                   # State.CRITICAL (< 0.4)
classify_state(0.55, GNSIThresholds(0.8, 0.5))        # custom thresholds
```

```mermaid
stateDiagram-v2
    [*] --> Stable
    Stable --> Warning: GNSI < α_stable
    Warning --> Critical: GNSI < α_warning
    Warning --> Stable: GNSI ≥ α_stable
    Critical --> Stable: recovers within W steps → SPIKE EVENT (Section 6.5)
    Critical --> Critical: no recovery within W steps → LENGTH-BIAS ACCUMULATION (Section 4.3(4))
```

## The recovery check: spike event vs. length-bias accumulation

A single negative-or-near-zero GNSI reading is ambiguous — Section 5.3's key insight is
that the two failure modes that produce it have different **temporal signatures**:

| | Spike event | Length-bias accumulation |
|---|---|---|
| Cause | One high-advantage completion group | Dr. GRPO's `1/\|o_i\|` term systematically over-weighting short completions |
| GNSI shape | Drops sharply, recovers to ≥ `α_stable` within one window (5–20 steps) | Stays in `[0.0, 0.4]`, never recovers without intervention |
| Reward trend | Roughly unchanged (within one step's noise) | Slow, flat, or slightly declining |
| Correct response | None — the clip threshold already bounded the realized update | Switch to the Dr. GRPO objective (Eq. 2) or DAPO token-level normalization |

```python
from sml.gnsi import gnsi_series, classify_recovery

scores = gnsi_series(df["grad_norm"].to_numpy(), window=20)
verdict = classify_recovery(scores, window=20)

verdict.label            # "healthy" | "spike_event" | "length_bias_accumulation"
verdict.onset_index      # first step GNSI dropped below alpha_warning, or None
verdict.recovered        # bool
```

This is exactly the test [`RSLTeacherMonitor.step`](../src/sml/rsl/teacher.py) runs
before deciding whether to propose a `loss_type: dr_grpo` patch — see [rsl.md](rsl.md).

## Calibration (Appendix B)

`α_stable = 0.7` and `α_warning = 0.4` are the paper's *reference-run* values, not
universal constants (Section 8.6: they vary with group size, batch size, clip
threshold, learning-rate schedule, and — most of all — the noise floor of the reward
function itself; a discrete rule-based reward produces a lower `σ_g` than a graded one
at the *same* level of optimizer health). Calibrate per run instead:

```bash
python scripts/calibrate_gnsi.py --log training_log.csv --window 20
# alpha_stable  = 0.71
# alpha_warning = 0.41
```

The procedure, implemented in [`sml.gnsi.calibrate`](../src/sml/gnsi.py):

1. Discard the first `warmup_steps` rows (default 50) — the optimizer is genuinely
   unstable during warm-up, and calibrating there would anchor "Stable" to a value the
   run itself doesn't consider stable.
2. Compute the rolling GNSI over the next `calibration_steps` rows (default 100).
3. `α_stable = median(GNSI) - MAD(GNSI)` — median/MAD rather than mean/std so a single
   in-window spike can't depress the thresholds.
4. `α_warning = max(0, α_stable - 0.3)` — the clamp matters: an unclamped negative
   warning threshold would make `Critical` unreachable, since GNSI is negative exactly
   when `σ_W > μ_W`.
5. If the resulting `α_stable < 0.3`, the calibration window itself wasn't stable;
   `CalibrationResult.ok` is `False` and the caller should extend `warmup_steps` and
   retry rather than trust the numbers.

## Related diagnostics

Two auxiliary statistics separate "the *proposed* step was large" from "the *realized*
step was large" (Section 6.5), which matters because `g_t` is logged **pre-clipping**:

```python
from sml.gnsi import clip_saturation_rate, displacement_stability

clip_saturation_rate(df["grad_norm"], clip_threshold=1.0, window=20)  # rho_bar_W
displacement_stability(df["delta_norm"], window=20)                    # GNSI_delta
```

A GNSI drop with `GNSI_delta` staying in the Stable band (as in the paper's step-150
case study) is the signature of a *bounded update produced by an unbounded gradient* —
correct grounds for "no intervention needed." A run where both indices fall together
means large updates are actually reaching the weights.
