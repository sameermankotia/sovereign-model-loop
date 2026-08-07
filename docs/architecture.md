# Architecture

This document is the deep dive behind the [top-level README](../README.md)'s
architecture diagram: the formal process graph, what runs where, the exact IPC
mechanism on each edge, and where the latency bound in Proposition 3.2 comes from.
Section references are to the paper (*"The Terminal Is Enough"*, Mankotia & Rimal,
ACM TIST 2026).

## The process graph

A Sovereign Model Loop is a graph `S = (V, E, Π)`: four process nodes, a set of
communication edges, and the protocols those edges use. Concretely, in this repo:

```mermaid
flowchart LR
    subgraph HOST["Single host device — no network dependency (P5)"]
        direction LR
        O["<b>v_O — Optimizer</b><br/>sml.training.train_grpo<br/>one GRPO update step per invocation"]
        L["<b>v_L — Logger</b><br/>sml.callbacks.CSVMetricLogger<br/>append row every k steps"]
        R["<b>v_R — Observer</b><br/>sml.observer.check_training<br/>poll τ · render TOGD · compute GNSI"]
        I["<b>v_I — Intervenor</b><br/>Human 𝑣_H + Agent 𝑣_A<br/>(or, in the RSL, a frozen teacher π_A)"]

        O -- "buffered file append<br/>(T_w < 1ms)" --> L
        L -- "filesystem poll or inotify<br/>(T_r < 1ms)" --> R
        R -- "terminal stdout" --> I
        I -- "SIGUSR1 or config-file write<br/>monitored via inotify" --> O
    end

    style O fill:#2b6cb0,color:#fff,stroke:#1a365d
    style L fill:#2f855a,color:#fff,stroke:#1c4532
    style R fill:#805ad5,color:#fff,stroke:#44337a
    style I fill:#c05621,color:#fff,stroke:#652b19
```

| Node | Paper role | This repo |
|---|---|---|
| `v_O` Optimizer | Executes one GRPO update step, computes group rewards, updates policy weights, appends a metric row | [`sml/training/train_grpo.py`](../src/sml/training/train_grpo.py) driving TRL's `GRPOTrainer`, instrumented by [`sml/callbacks.py`](../src/sml/callbacks.py) |
| `v_L` Logger | Receives metric rows, writes them to CSV every `k` steps | [`CSVMetricLogger`](../src/sml/callbacks.py) |
| `v_R` Observer | Polls the CSV at interval `τ`, aggregates into a DataFrame, renders the TOGD chart | [`sml/observer/check_training.py`](../src/sml/observer/check_training.py) |
| `v_I` Intervenor | The human+agent pair that observes the chart and issues interventions | A human + an agentic CLI in the base SML; a frozen local model in the [RSL](rsl.md) |

The metric row written on every logged step is:

```
m_t = (step, r_t, g_t, ρ_t, δ_t, κ_t, ℓ_t, prompt_id)
```

where `r_t` is mean group reward, `g_t = ‖∇_θ L‖₂` is the **pre-clipping** gradient
norm, `ρ_t = min(1, c/g_t)` is the clip factor, `δ_t = ‖θ_{t+1} - θ_t‖₂` is the
*realized* parameter displacement (Section 6.5 — this is the quantity `g_t` alone
cannot tell you, since it's measured before clipping), `κ_t` is the KL divergence, and
`ℓ_t` is the scalar loss. `CSVMetricLogger.log_row` writes exactly this row (plus an
optional `row_hash`, see [reward-auditability.md](reward-auditability.md)).

## The five axioms (Definition 3.1)

| # | Property | Formal statement | Where it's enforced here |
|---|---|---|---|
| **P1** | Locality | `∀(v_i,v_j) ∈ E: ℓ(v_i,v_j) ≤ ℓ_IPC` (99th-pct local filesystem round trip) | Every edge above is a file append, filesystem poll, stdout, or POSIX signal — never a socket to a remote host |
| **P2** | Closure | `G` contains the directed cycle `v_O → v_L → v_R → v_I → v_O` | The edge set in `check_training.py` + the trainer callback closes exactly this cycle |
| **P3** | Observability | Every scalar in `{reward, grad_norm, kl_div, loss}` reaches `v_I` as a lossless text stream | CSV columns map 1:1 to logged scalars; decimation (`sml/decimation.py`) is spike-preserving, never lossy stride sampling |
| **P4** | Agenticity | `v_I = (v_H, v_A)`; the agent observes everything the human observes | The GNSI status line and the CSV are the *only* channel either party reads — no separate agent-only API |
| **P5** | Sovereignty | No runtime dependency on any external API, auth service, or remote compute | `sml.gnsi`, `sml.failure_modes`, `sml.decimation`, `sml.rewards`, `sml.integrity`, `sml.rsl` import nothing but `numpy`/`pandas`; only `sml.training` touches a (local) model, and never a network reward API |

## Latency: where `T_SML < 100ms` comes from

Proposition 3.2 decomposes the render path into four measured stages:

```mermaid
sequenceDiagram
    participant O as Optimizer (v_O)
    participant L as Logger (v_L)
    participant R as Observer (v_R)
    participant I as Intervenor (v_I)

    Note over O,L: T_w < 1ms — NVMe sequential write, <4KB payload
    O->>L: metric row m_t
    Note over L,R: T_r < 1ms — NVMe sequential read-back
    L->>R: new row(s) available
    Note over R: T_parse < 5ms — pandas CSV parse, ≤10k rows
    Note over R: T_render < 50ms — plotext two-panel chart
    R->>I: chart + GNSI status line
    I-->>O: approved intervention
```

This is an **empirical** bound, not a theorem derived from the axioms alone — the
axioms constrain *which channels* are used (P1/P2), not their physical speed. The
40-something ms of headroom against a measured worst case of ~57ms is what makes the
bound survive normal hardware variance without needing to be re-derived per machine.
Two things this implies for anyone deploying the observer:

- **`τ` dominates, not `T_SML`.** The end-to-end observation latency is `τ + T_SML`. At
  the paper's `τ = 30s` and ~3 steps/minute, the chart lags training by at most two
  steps; the same `τ` on hardware doing 60 steps/minute would lag by 30 steps. Set `τ`
  relative to measured step time, not as an absolute constant (Section 11).
- **Decimation must be spike-preserving.** Past ~800 logged rows an 80-column terminal
  needs downsampling, and *stride* decimation drops a single-step spike with probability
  `1 - 1/b`. `sml/decimation.py` implements the two schemes the paper actually
  recommends: `minmax_decimate` (keeps both the min and max of every bucket — used for
  the gradient-norm panel, where losing `max_i g_i` would defeat the primary
  diagnostic) and `lttb_decimate` (Largest-Triangle-Three-Buckets — used for the reward
  panel, where trend shape matters more than isolated extrema).

## The terminal as a synchronization boundary

The paper's Section 2.8 makes a claim worth restating precisely, because it's the
reason this architecture looks the way it does rather than shipping a dashboard: in a
browser-dashboard workflow, the human's view (`M_H`, a client-side-smoothed rendered
image) and the agent's view (`M_A`, a JSON API response) are two different projections
of the underlying data `D_t`, computed by two different pipelines with different
windowing/aggregation — so human and agent can disagree about *what happened* without
either being wrong. Here, both projections are taken from the same `D_t` (the CSV)
inside one shell session: the human's chart is a deterministic function of exactly the
rows the agent parses. Disagreement is therefore always a difference of
*interpretation*, never a difference of *data*. That property, not the specific choice
of `plotext`, is what makes a shared diagnosis between a human and an agentic
co-observer possible at all.

## Further reading

- [gnsi.md](gnsi.md) — the scalar diagnostic computed from this data, and its
  calibration procedure.
- [rsl.md](rsl.md) — what changes when `v_I` becomes a frozen local model instead of a
  human+agent pair.
- [reward-auditability.md](reward-auditability.md) — the retrievability/recomputability
  guarantees on `r_t`, and the tamper-evidence layer on top of the CSV.
- [reproducing.md](reproducing.md) — running the real `v_O` node end to end.
