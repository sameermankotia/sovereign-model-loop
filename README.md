<div align="center">

# Sovereign Model Loop

**Fully local, terminal-observable GRPO fine-tuning with a scalar optimizer-health diagnostic and an agentic co-observer.**

Reference implementation accompanying the paper
*"The Terminal Is Enough: Formalizing the Sovereign Model Loop for Fully Local
Reinforcement Learning Fine-Tuning on Consumer Silicon"*
— Sameer Mankotia & Bhaskar P. Rimal, ACM TIST 2026.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests: 70 passing](https://img.shields.io/badge/tests-70%20passing-brightgreen.svg)](tests/)
[![Paper](https://img.shields.io/badge/paper-ACM%20TIST%202026-b31b1b.svg)](https://doi.org/XXXXXXX.XXXXXXX)
[![Archive](https://img.shields.io/badge/archive-Zenodo-1682D4.svg)](https://zenodo.org/records/19175250)

</div>

---

No cloud provider can revoke this loop's compute. No API rate limit can interrupt its
training. No network outage can block its observability. Every edge in the feedback
graph — optimizer → logger → observer → intervenor → optimizer — is local IPC, and the
whole cycle closes in under 100 ms.

This repository is the reference software for the paper: a GRPO training script, a
terminal-native observability layer (TOGD), a scalar optimizer-health diagnostic (GNSI),
deterministic auditable reward functions, and the Recursive Sovereign Loop (RSL)
architecture that replaces the human+agent pair with a fully local frozen teacher model.

## Table of contents

- [Why this exists](#why-this-exists)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Terminal-Observable Gradient Dynamics](#terminal-observable-gradient-dynamics)
- [The Gradient Norm Stability Index](#the-gradient-norm-stability-index-gnsi)
- [Deterministic, auditable rewards](#deterministic-auditable-rewards)
- [The Recursive Sovereign Loop](#the-recursive-sovereign-loop-rsl)
- [Running a real reference training run](#running-a-real-reference-training-run)
- [CLI reference](#cli-reference)
- [Testing](#testing)
- [Design principles](#design-principles)
- [Limitations](#limitations)
- [Citation](#citation)

## Why this exists

Cloud-centric RL fine-tuning carries three costs a local workflow does not:

| Cost | Cloud workflow | Sovereign Model Loop |
|---|---|---|
| **Feedback latency** | Network round trip delays observation of instabilities by 100 ms–seconds | Render path bounded at **< 100 ms** (Proposition 3.2) |
| **Reward inspectability** | Often a remote, learned reward model the practitioner cannot inspect | Local, deterministic, pure-CPU reward functions — `ε_R = 0` (Proposition 7.2) |
| **Availability** | Hard dependency on account access, billing, and service uptime | No runtime dependency on any external API (P5, Sovereignty) |

Three independent trends made this possible on a single consumer machine: sub-billion
parameter models that are actually useful (Qwen2.5-0.5B, Phi-4-Mini), unified-memory
Apple Silicon that erases the CPU/GPU copy bottleneck, and Group Relative Policy
Optimization (GRPO), which halves RLHF's memory footprint by replacing the learned
critic with a group-mean baseline.

## Architecture

The SML is a four-node process graph `S = (V, E, Π)` with one directed feedback cycle.
Every edge is local IPC (file append, filesystem poll/inotify, terminal stdout, POSIX
signal or config write) — this is what the paper's Locality (P1) and Closure (P2)
properties formalize, and what makes the < 100 ms latency bound (Proposition 3.2)
possible in the first place.

```mermaid
flowchart LR
    subgraph HOST["Single host device — no network dependency (P5: Sovereignty)"]
        direction LR
        O["<b>v_O — Optimizer</b><br/>GRPO update step<br/>reward, grad_norm, KL, loss"]
        L["<b>v_L — Logger</b><br/>CSVMetricLogger<br/>append row every k steps"]
        R["<b>v_R — Observer</b><br/>check_training.py<br/>poll τ · render TOGD · compute GNSI"]
        I["<b>v_I — Intervenor</b><br/>Human 𝑣_H  +  Agent 𝑣_A<br/>one shared terminal state"]

        O -- "file append (T_w < 1ms)" --> L
        L -- "poll / inotify (T_r < 1ms)" --> R
        R -- "terminal stdout" --> I
        I -- "SIGUSR1 / config write" --> O
    end

    style O fill:#2b6cb0,color:#fff,stroke:#1a365d
    style L fill:#2f855a,color:#fff,stroke:#1c4532
    style R fill:#805ad5,color:#fff,stroke:#44337a
    style I fill:#c05621,color:#fff,stroke:#652b19
```

The five axiomatic properties (Definition 3.1) this graph must satisfy:

| # | Property | What it requires |
|---|---|---|
| P1 | **Locality** | Every edge latency ≤ local filesystem write/read latency |
| P2 | **Closure** | The graph contains the directed cycle `v_O → v_L → v_R → v_I → v_O` |
| P3 | **Observability** | Every scalar signal (reward, grad_norm, kl_div, loss) reaches `v_I` as a lossless text stream |
| P4 | **Agenticity** | `v_I` is a `(human, agent)` pair; the agent sees everything the human sees |
| P5 | **Sovereignty** | Zero runtime dependency on any external API, auth service, or remote compute |

### End-to-end timing budget

`T_SML = T_w + T_r + T_parse + T_render`, measured (not just bounded) on the reference
hardware in [Table 1 of the paper](#citation) — every stage is local, so the sum stays
under 100 ms even though the *observation* latency (`τ + T_SML`) is dominated by the
polling interval `τ`, not the render path:

```mermaid
sequenceDiagram
    participant O as Optimizer (v_O)
    participant L as Logger (v_L)
    participant R as Observer (v_R)
    participant I as Intervenor v_I = (Human, Agent)

    Note over O,L: T_w < 1ms — NVMe append
    O->>L: metric row m_t = (step, r_t, g_t, ρ_t, δ_t, κ_t, ℓ_t, prompt_id)
    Note over L,R: T_r < 1ms — NVMe read-back
    L->>R: new rows available (poll or inotify)
    Note over R: T_parse < 5ms — CSV → DataFrame
    Note over R: T_render < 50ms — two-panel TOGD chart + GNSI status line
    R->>I: rendered chart + "[step t] GNSI=x STATE=y mode=z"
    Note over I: Human and Agent read the SAME text stream —<br/>disagreement is interpretation, never data (Section 2.8)
    I-->>O: approved intervention (config patch / SIGUSR1)
```

## Repository layout

```
sovereign-model-loop/
├── src/sml/
│   ├── gnsi.py              # Gradient Norm Stability Index (Def. 5.1/5.2, calibration)
│   ├── failure_modes.py     # Joint trajectory (Δr, σ_g) classifier (Section 4.3)
│   ├── decimation.py        # min/max + LTTB terminal-chart downsampling (Section 11)
│   ├── rewards.py           # Deterministic R_format / R_content (Eq. 7, Section 6.2)
│   ├── integrity.py         # Hash-chained, anchorable reward log (Section 7.3)
│   ├── callbacks.py         # CSVMetricLogger — the v_O → v_L edge (Appendix A)
│   ├── observer/
│   │   └── check_training.py# TOGD renderer + GNSI status line — v_R (Algorithm 2)
│   ├── training/
│   │   └── train_grpo.py    # GRPO entry point wired to TRL (Appendix A/C)
│   └── rsl/
│       ├── schema.py        # Typed patch schema Σ + InterventionGuard (Section 8.3)
│       └── teacher.py       # Three-phase monitor/diagnose/intervene loop (Algorithm 3)
├── scripts/
│   ├── generate_demo_run.py # Synthetic demo log generator
│   ├── calibrate_gnsi.py    # Appendix B: per-run threshold calibration CLI
│   └── verify_log_integrity.py # Section 7.3: hash-chain tamper verification CLI
├── configs/                 # Table 2 reference config + Dr. GRPO variant
├── examples/                # Labeled synthetic sample log for immediate exploration
└── tests/                   # 70 unit tests, no torch/trl required
```

## Installation

The core package (GNSI, decimation, rewards, integrity, RSL, the observer) has **no
torch/transformers/trl dependency** — install it anywhere to analyze or test logs:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Only if you're going to actually run GRPO training, add the training extras
(torch, transformers, trl, datasets, accelerate):

```bash
pip install -e ".[train]"
```

Development (tests, lint):

```bash
pip install -e ".[dev]"
pytest        # 70 tests, no GPU/torch required
ruff check src tests scripts
```

## Quickstart

You don't need a GPU, a downloaded model, or three hours to see the loop work. A
labeled **synthetic** sample log ships in [`examples/`](examples/), shaped like the
paper's case study (warm-up → early learning → a single gradient-norm spike → stable
learning → plateau):

```bash
# 1. Render the two-panel TOGD chart + GNSI status line for the sample run
python -m sml.observer.check_training --log examples/sample_training_log.csv --window 20 --once
```

```
                     Reward Mean                                      Gradient Norm
    ┌────────────────────────────────────────────┐    ┌────────────────────────────────────────────┐
0.73┤                                    ▗▞▀▀▀▄▄▚│38.7┤          ▟                                 │
    │                                  ▖▄▌       │    │          █                                 │
0.62┤                               ▗▌           │33.3┤          █                                 │
    │                           ▗▄▀▄▘            │    │          █                                 │
0.50┤                        ▗▄▞                 │27.9┤          █                                 │
0.39┤                   ▗▄▘▘                     │22.4┤ ▟        █                                 │
    │             ▗▗ ▞                           │    │▌▌█▌      █                                 │
0.28┤            ▖▞▀▀                            │17.0┤▌▌█▌      █             (noise floor ~12)   │
0.17┤     ▟▞▀▘                                   │11.6├▌▌▌▐█▐▚─▛▟█─▛▟▐▐▌▐▙▚▛▟▄▜▙█▌▐─█─█▚█▌▐▙▌▐─▙▙▜─┤
0.06┤█                                           │ 6.2┤     ▝    ▝▌                                │
    └┬──────────┬──────────┬─────────┬──────────┬┘    └┬──────────┬──────────┬─────────┬──────────┬┘
    0.0       149.8      299.5     449.2    599.0      6         154        302       450       598
                         Step                                              Step

[step 599] GNSI=0.94 STATE=STABLE mu=11.6 sigma=0.7 clip_rate=1.00 mode=healthy
```

```bash
# 2. Calibrate GNSI thresholds for THIS run rather than assuming the paper's
#    reference-run constants transfer (Appendix B / Section 8.6)
python scripts/calibrate_gnsi.py --log examples/sample_training_log.csv --window 20

# 3. Watch a live run continuously (poll every 30s, matching Table 2)
python -m sml.observer.check_training --log training_log.csv --poll 30 --window 20 --gref 12.0

# 4. Generate your own synthetic run (e.g. to test a different spike location)
python scripts/generate_demo_run.py --out /tmp/my_run.csv --steps 800 --spike-step 300
```

## Terminal-Observable Gradient Dynamics

**TOGD** (Definition 4.1) is the practice of rendering the joint reward/gradient-norm
time series as a two-panel ASCII chart that is *co-visible* to a human and an agentic
co-observer within the same terminal session — the agent never parses the chart image;
it reads the same CSV rows the chart is drawn from.

The joint trajectory `(Δr, σ_g)` maps to five operational states (Section 4.3):

| State | Reward trend `Δr` | Gradient-norm dispersion `σ_g` | Recommended action |
|---|---|---|---|
| **Healthy training** | rising | small | none |
| **Reward hacking** | flat | `σ_g > 1.5 · E[g_t]` (spiking) | add a format penalty / raise `β` |
| **KL over-constraint** | declining | small & collapsing | reduce `β` |
| **Length-bias accumulation** | flat/slow | chronically elevated, never spiking | switch to Dr. GRPO (Eq. 2) |
| **Plateau** | flat | small & stable | redesign the reward function |

This is implemented in [`sml/failure_modes.py`](src/sml/failure_modes.py) as
`classify_trajectory(reward, grad_norm)`.

## The Gradient Norm Stability Index (GNSI)

A single scalar summary of optimizer health, computed from the rolling coefficient of
variation of the gradient norm (Definition 5.1):

```
GNSI(t, W) = 1 - σ_W(g) / (μ_W(g) + ε)
```

`GNSI = 1` means the optimizer is taking consistently sized steps (stable). `GNSI ≤ 0`
means the gradient-norm distribution has a heavy tail — the run-time signature of a
degenerate completion group, reward hacking, or Dr. GRPO length bias.

```mermaid
stateDiagram-v2
    [*] --> Stable
    Stable --> Warning: GNSI < α_stable (0.7)
    Warning --> Critical: GNSI < α_warning (0.4)
    Warning --> Stable: GNSI ≥ α_stable
    Critical --> Stable: recovers to ≥ α_stable within W steps → SPIKE EVENT
    Critical --> Critical: still below α_stable after W steps → LENGTH-BIAS ACCUMULATION
```

The **recovery check** (Section 5.3) is what tells these two Critical excursions apart:
a spike event recovers within one GNSI window; length-bias accumulation does not, and
is the signal the RSL teacher (below) uses to autonomously switch loss functions.

```python
from sml.gnsi import gnsi_series, classify_recovery

scores = gnsi_series(df["grad_norm"].to_numpy(), window=20)
verdict = classify_recovery(scores, window=20)
# verdict.label -> "healthy" | "spike_event" | "length_bias_accumulation"
```

## Deterministic, auditable rewards

`R(o, q) = w_f · R_format(o) + w_c · R_content(o, q)` — both components are pure CPU
Python over integer token counts, which is what gives `ε_R = 0` in the paper's Reward
Auditability Theorem (Proposition 7.2): a stored completion rescored months later on any
IEEE-754-compliant machine reproduces the training-time reward *exactly*. A remote
learned reward API can guarantee neither retrievability nor recomputability.

```python
from sml.rewards import reward, RewardWeights

reward('{"answer": "42"}', ground_truth="42", weights=RewardWeights(0.3, 0.7))
# {'reward_format': 1.0, 'reward_content': 1.0, 'reward_total': 1.0}
```

Because an operator with filesystem access *could* still edit a CSV after the fact,
[`sml/integrity.py`](src/sml/integrity.py) implements the paper's Section 7.3 hash chain
— `h_t = SHA256(h_{t-1} ‖ serialize(m_t))` — so any edit, deletion, or reorder of a
logged row is detectable in a single linear pass:

```bash
python scripts/verify_log_integrity.py --log training_log.csv --chain training_log.chain.json
# OK: 600 rows verified against the hash chain.
#   -- or, if row 312 was edited --
# TAMPER DETECTED at row index 312: expected 6d69...d057, found 928e...b21d
```

## The Recursive Sovereign Loop (RSL)

The base SML's agentic co-observer (e.g. an agentic CLI) still makes a network call —
the one remaining gap in P5 (Sovereignty). The RSL (Section 8, Definition 8.1) closes it
by replacing the human+agent Intervenor with a **frozen local teacher model** that
observes the same CSV at low duty cycle while a student model trains continuously,
sharing one unified-memory pool:

```mermaid
flowchart TB
    subgraph DEVICE["Single device — one unified memory pool"]
        Human(["👤 Human Engineer<br/>supervises / approves"])

        subgraph TEACHER["Teacher π_A — frozen, low duty cycle"]
            direction TB
            GM["GNSI Monitor"]
            FC["Failure-Mode Classifier<br/>(Section 4.3)"]
            IG["InterventionGuard<br/>Σ schema · magnitude bound ·<br/>2-cycle confirm · prompt-concentration check"]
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
        CSV -- "polled every τ_A" --> TEACHER
        TEACHER -- "validated patch via inotify<br/>{loss_type, beta, learning_rate, ...}" --> STUDENT
        Human -.supervises.-> TEACHER
    end

    style TEACHER fill:#805ad5,color:#fff,stroke:#44337a
    style STUDENT fill:#2b6cb0,color:#fff,stroke:#1a365d
    style CSV fill:#2f855a,color:#fff,stroke:#1c4532
```

The teacher's **entire action space** is a mapping over a closed schema `Σ` — it never
gets a shell, filesystem access outside the patch path, or code execution (Section 8.3 /
Section 11's "Constrained action space"):

```python
from sml.rsl.schema import SCHEMA
# {"learning_rate": [1e-8, 1e-2], "beta": [0.0, 1.0],
#  "loss_type": ("grpo", "dr_grpo"),
#  "reward_weights": {"w_format", "w_content"}, "max_grad_norm": [0.01, 100.0]}
```

Every autonomous write passes through [`InterventionGuard`](src/sml/rsl/schema.py)
before it reaches the training loop:

1. **Schema validation** — reject any key/type/range outside `Σ`.
2. **Single-step magnitude bound** — `learning_rate`/`beta` may not change by more than 2× in one step.
3. **Two-cycle confirmation** — the same classification must be observed on two consecutive polls.
4. **Cumulative bound** — the product of all learning-rate adjustments over a run is capped at 4×.
5. **Prompt-concentration screening** — decline to act if the excursion traces to one `prompt_id` (a poisoned-dataset defense, Section 11).

```python
from sml.rsl.teacher import RSLTeacherMonitor

monitor = RSLTeacherMonitor(window=20)
event = monitor.step(df, current_config={"beta": 0.04, "loss_type": "grpo"})
# InterventionEvent(mode=LENGTH_BIAS_ACCUMULATION, patch={"loss_type": "dr_grpo"}, applied=True)
```

## Running a real reference training run

The [Table 2](#citation) reference configuration is wired up end to end in
[`sml/training/train_grpo.py`](src/sml/training/train_grpo.py) via
[TRL](https://github.com/huggingface/trl)'s `GRPOTrainer`:

```bash
pip install -e ".[train]"
python -m sml.training.train_grpo --config configs/reference_run.yaml

# in a second terminal pane:
python -m sml.observer.check_training --log training_log.csv --poll 30 --window 20
```

Switching to the Dr. GRPO correction (Eq. 2, Appendix C) — whether because the RSL
teacher flagged length-bias accumulation or you're training on high completion-length
variance data — is a single config field:

```bash
python -m sml.training.train_grpo --config configs/dr_grpo.yaml   # loss_type: dr_grpo
```

**Hardware and time cost, honestly stated:** this requires an Apple Silicon device with
≥16 GB unified memory (or any CUDA/MPS-capable machine — the training script is not
Apple-specific, only the paper's latency measurements were taken there); the full
600-step run took ~3 hours on the paper's reference M2 Pro. `examples/sample_training_log.csv`
is a synthetic stand-in for exercising the tooling immediately — it is **not** the
paper's archived reference run. That run, its per-completion reward records, and the
figures derived from it are archived at
[zenodo.org/records/19175250](https://zenodo.org/records/19175250) for independent
verification.

## CLI reference

| Command | Purpose |
|---|---|
| `python -m sml.training.train_grpo --config <yaml>` | Run GRPO fine-tuning (the `v_O` node) |
| `python -m sml.observer.check_training --log <csv>` | Live TOGD chart + GNSI status line (the `v_R` node) |
| `python scripts/calibrate_gnsi.py --log <csv>` | Appendix B per-run threshold calibration |
| `python scripts/verify_log_integrity.py --log <csv> --chain <json>` | Section 7.3 tamper verification |
| `python scripts/generate_demo_run.py --out <csv>` | Synthetic demo log for the observer/RSL/calibration tooling |

## Testing

```bash
pytest                              # 70 tests: GNSI, decimation, rewards, integrity,
                                     # failure modes, RSL schema/teacher, CSVLogger
pytest --cov=sml --cov-report=term-missing
ruff check src tests scripts
```

None of the test suite requires torch, transformers, or trl — only `sml.training` does,
and it is imported lazily so the rest of the package stays installable and testable
without the training extras.

## Design principles

Five principles for terminal-observable gradient dynamics systems (Section 9), each
enforced somewhere in this codebase:

1. **Dual-panel minimum** — reward and gradient norm are always co-rendered (`check_training.py`).
2. **Reference lines as first-class elements** — `--gref` draws the target gradient norm as a persistent horizontal line.
3. **Agent-readable data format** — everything is CSV/JSONL; no Protobuf event files, no browser-rendered SVGs.
4. **GNSI as the automated health signal** — every chart refresh prints a labeled status line with the recovery-based mode.
5. **Intervention provenance** — every RSL `InterventionEvent` is timestamped and reasoned (`guard.rejections` / `monitor.history`) for post-run causal analysis.

## Limitations

Stated plainly, matching Section 11 of the paper: this is a single-node system (no
distributed fine-tuning); GNSI thresholds are calibrated per run, not universal
constants; an 80-column terminal needs decimation past ~800 logged rows (handled via
min/max + LTTB, not naive stride decimation); and the RSL teacher's action space is
deliberately restricted to the typed patch schema — interventions that need genuinely
new code (e.g. a new reward term) fall back to the human-approval path by design, not
by omission.

## Citation

```bibtex
@article{mankotia2026sovereign,
  title   = {The Terminal Is Enough: Formalizing the Sovereign Model Loop for
             Fully Local Reinforcement Learning Fine-Tuning on Consumer Silicon},
  author  = {Mankotia, Sameer and Rimal, Bhaskar P.},
  journal = {ACM Transactions on Intelligent Systems and Technology},
  year    = {2026},
  volume  = {1},
  number  = {1},
  doi     = {10.1145/XXXXXXX.XXXXXXX}
}
```

See also [`CITATION.cff`](CITATION.cff) for citing this software directly.

## License

[MIT](LICENSE) © 2026 Sameer Mankotia and Bhaskar P. Rimal
