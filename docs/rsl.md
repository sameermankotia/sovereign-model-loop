# The Recursive Sovereign Loop (RSL)

Implementation: [`src/sml/rsl/`](../src/sml/rsl/) · Tests: [`tests/test_rsl_schema.py`](../tests/test_rsl_schema.py), [`tests/test_rsl_teacher.py`](../tests/test_rsl_teacher.py)

## Why the base SML isn't fully sovereign yet

The base SML's agentic co-observer (an agentic CLI) still makes a network call to a
hosted model — the one remaining gap in P5 (Sovereignty). An RSL (Definition 8.1) is an
SML in which the agentic half of the Intervenor is a **frozen, locally running language
model** instead, closing that gap. Two co-resident models share one unified-memory
pool: a frozen teacher `π_A` observing at low duty cycle, and a student `π_θ` training
continuously.

```mermaid
flowchart TB
    subgraph DEVICE["Single device — one unified memory pool"]
        Human(["👤 Human Engineer<br/>supervises / approves"])

        subgraph TEACHER["Teacher π_A — frozen, low duty cycle"]
            direction TB
            GM["GNSI Monitor<br/>sml.gnsi.gnsi_series"]
            FC["Failure-Mode Classifier<br/>sml.failure_modes.classify_trajectory"]
            IG["InterventionGuard<br/>sml.rsl.schema"]
            GM --> FC --> IG
        end

        CSV[("training_log.csv<br/>+ optional hash chain")]

        subgraph STUDENT["Student π_θ — continuous GRPO training"]
            direction TB
            TL["GRPO Training Loop"]
            RF["Reward Functions"]
            CL["CSVMetricLogger"]
            TL --> RF --> CL
        end

        STUDENT -- "writes every k steps" --> CSV
        CSV -- "polled every τ_A (event or heartbeat)" --> TEACHER
        TEACHER -- "validated Σ patch via inotify" --> STUDENT
        Human -.supervises.-> TEACHER
    end

    style TEACHER fill:#805ad5,color:#fff,stroke:#44337a
    style STUDENT fill:#2b6cb0,color:#fff,stroke:#1a365d
    style CSV fill:#2f855a,color:#fff,stroke:#1c4532
```

`RSLTeacherMonitor` in [`sml/rsl/teacher.py`](../src/sml/rsl/teacher.py) implements
Algorithm 3's three phases, one call to `.step(df, current_config)` per polling cycle:

```mermaid
flowchart TD
    A[New CSV rows available] --> B{GNSI ≥ α_stable?}
    B -- yes --> C[Remember as last-stable step<br/>no action]
    B -- no --> D{Excursion duration ≤ W?}
    D -- yes --> E[Keep watching —<br/>may still resolve as a spike]
    D -- no --> F[classify_recovery]
    F -- "no recovery within W" --> G["mode = LENGTH_BIAS_ACCUMULATION<br/>patch = {loss_type: dr_grpo}"]
    F -- "otherwise" --> H["classify_trajectory (Section 4.3)<br/>patch = policy(mode, df, config)"]
    G --> I[InterventionGuard.evaluate]
    H --> I
    I -- "passes all 5 gates" --> J[Apply patch — student reloads via inotify]
    I -- "rejected" --> K[Log rejection reason, do nothing]
```

## The typed patch schema Σ

The teacher never gets a shell, filesystem access outside the patch path, or a
code-execution tool (Section 8.3 / Section 11's "Constrained action space"). Its
**entire** action space is a mapping over a closed schema:

```python
from sml.rsl.schema import SCHEMA

SCHEMA == {
    "learning_rate":  {"type": float, "min": 1e-8, "max": 1e-2},
    "beta":           {"type": float, "min": 0.0,  "max": 1.0},
    "loss_type":      {"type": str,   "choices": ("grpo", "dr_grpo")},
    "reward_weights": {"type": dict,  "keys": {"w_format", "w_content"}},
    "max_grad_norm":  {"type": float, "min": 0.01, "max": 100.0},
}
```

`validate_patch` rejects anything with an unknown key, wrong type, out-of-range value,
or (for `loss_type`) a choice outside the closed set — and every rejection is a hard
`PatchValidationError`, not a silent no-op. This converts an unbounded
code-generation risk into a bounded parameter-selection risk (Section 11): the one risk
the guards below are actually able to cover. It costs expressiveness on purpose —
interventions that need genuinely new code (e.g. a new reward term) fall back to the
human-approval path of the base SML rather than being expressed some other way.

## `InterventionGuard`: five gates before any autonomous write

Every proposed patch passes through [`InterventionGuard.evaluate`](../src/sml/rsl/schema.py)
in this order:

1. **Schema validation** (`validate_patch`) — key/type/range must be in Σ.
2. **Single-step magnitude bound** (`validate_step_magnitude`) — `learning_rate` and
   `beta` may not change by more than `MAX_STEP_FACTOR` (default 2×) in one step, in
   either direction.
3. **Prompt-concentration screening** (`check_prompt_concentration`) — if more than
   `prompt_concentration_threshold` (default 50%) of the excursion's rows trace to a
   single `prompt_id`, decline to act. This is a direct defense against the threat
   model in Section 11: an adversary who can insert prompts that reliably produce
   degenerate completion groups could otherwise drive `σ_g` on a schedule and induce
   the teacher to stall learning without ever producing a visible error. Gradient-norm
   excursions caused by an optimizer pathology are spread across prompts; excursions
   caused by poisoning concentrate on a small subset.
4. **Two-cycle confirmation** (`confirm`) — the *same* classification must be observed
   on two consecutive polling cycles before it's actionable, defeating single-step
   noise or single-step injection. The counter resets if the mode changes between
   calls.
5. **Cumulative bound** — the *product* of all `learning_rate` adjustments over a run
   is capped at `MAX_CUMULATIVE_FACTOR` (default 4×), so repeated small cuts that each
   individually pass gate 2 cannot compound into a stall.

```python
from sml.rsl.schema import InterventionGuard

guard = InterventionGuard()
current = {"beta": 0.04}
patch = {"beta": 0.08}

guard.evaluate(patch, current, mode="reward_hacking")   # False — first confirmation
guard.evaluate(patch, current, mode="reward_hacking")   # True  — confirmed twice
guard.rejections   # audit trail of every reason a patch was declined
```

## Default teacher policy

`default_teacher_policy` in [`sml/rsl/teacher.py`](../src/sml/rsl/teacher.py) is the
deterministic Section 4.3 failure-mode → intervention map, expressed as Σ-schema
patches — **zero model parameters required**:

| Classified mode | Patch |
|---|---|
| `LENGTH_BIAS_ACCUMULATION` | `{"loss_type": "dr_grpo"}` |
| `REWARD_HACKING` | `{"beta": min(1.0, current_beta * 2.0)}` |
| `KL_OVER_CONSTRAINT` | `{"beta": max(0.0, current_beta * 0.5)}` |
| `PLATEAU` / `HEALTHY` | `{}` — no schema-expressible action; falls back to human approval |

This is exactly the zero-parameter baseline the paper's Table 7 compares a learned
7B local teacher model against on a labeled set of 50 trajectories (10 per class): the
deterministic GNSI recovery rule alone separates spike events from length bias by
construction, so the interesting comparison is on the two states it *cannot*
separate — reward hacking and KL-over-constraint, which both present as
non-recovering low GNSI and are distinguished only by the sign of `Δr` and the shape of
the reward distribution. `RSLTeacherMonitor(policy=...)` accepts any callable with the
same `(mode, df, current_config) -> patch` signature, so swapping in a real local LLM
is a one-line change.

## Overhead

The teacher shares the GPU and memory bandwidth with the student, so it isn't free even
at low duty cycle (Section 8.4): a first-order model for the throughput ratio is

```
T_RSL / T_base ≈ 1 - d · (n_out / v_A) / Δt_event - c_bw
```

where `d` is the fraction of polling wakes that trigger a teacher forward pass, `n_out`
is the teacher's output length, `v_A` its decode rate, `Δt_event` the mean interval
between events, and `c_bw` the standing bandwidth cost of holding the quantized teacher
resident. During healthy training (the common case, `d ≈ 0`) the steady-state cost is
dominated by `c_bw` and the teacher's resident weight footprint — see Table 5/6 in the
paper for a concrete 7B-teacher/0.5B-student memory and throughput budget on a 64GB
unified-memory machine.
