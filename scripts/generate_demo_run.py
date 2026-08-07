#!/usr/bin/env python
"""Generate a SYNTHETIC demo training_log.csv shaped like the qualitative
phases described in the paper's case study (Section 6.4, Table 3):
warm-up, early learning, a single benign gradient-norm spike, stable
learning, and a plateau.

This is a demo/data-generation utility, not a claim of reproducing the
paper's archived reference run (see the Zenodo record for that). Its
purpose is to let you exercise the TOGD observer and the GNSI/RSL
diagnostics end-to-end without first running a multi-hour GRPO job.

    python scripts/generate_demo_run.py --out training_log.csv --steps 600
"""

from __future__ import annotations

import argparse
import csv

import numpy as np


def generate(steps: int, spike_step: int, seed: int, k: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []

    for step in range(0, steps, k):
        if step < 50:  # warm-up: low reward, high grad-norm variance
            reward = 0.05 + 0.15 * (step / 50) + rng.normal(0, 0.08)
            grad_norm = rng.normal(16, 4)
        elif step < 500:  # early learning -> stable learning: rising reward
            progress = (step - 50) / (500 - 50)
            reward = 0.15 + 0.55 * progress + rng.normal(0, 0.05)
            grad_norm = rng.normal(12.0, 1.5)
        else:  # plateau
            reward = 0.72 + rng.normal(0, 0.02)
            grad_norm = rng.normal(11.5, 0.8)

        # Section 6.5: single high-advantage completion group spike.
        if abs(step - spike_step) < k:
            grad_norm = 38.7
            reward -= 0.03

        grad_norm = max(0.5, grad_norm)
        clip_factor = min(1.0, 1.0 / grad_norm) if grad_norm > 1.0 else 1.0
        delta_norm = grad_norm * 5e-6

        rows.append(
            {
                "global_step": step,
                "reward_mean": round(float(np.clip(reward, 0, 1)), 5),
                "grad_norm": round(float(grad_norm), 5),
                "clip_factor": round(float(clip_factor), 5),
                "delta_norm": round(float(delta_norm), 8),
                "kl_div": round(float(rng.normal(0.01, 0.002)), 6),
                "loss": round(float(-np.log(max(reward, 1e-3))), 5),
                "prompt_id": f"p{int(step / k) % 40:03d}",
                "row_hash": "",
            }
        )

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="training_log.csv")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--spike-step", type=int, default=150)
    ap.add_argument("--log-interval", type=int, default=1, help="k in Section 3.2 (row spacing in steps)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = generate(args.steps, args.spike_step, args.seed, args.log_interval)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} synthetic rows to {args.out}")


if __name__ == "__main__":
    main()
