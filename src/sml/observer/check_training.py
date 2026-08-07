#!/usr/bin/env python
"""TOGD observer — Algorithm 2, the v_R (Observer) node of Section 3.2.

    python -m sml.observer.check_training --log training_log.csv \\
        --poll 30 --window 20 --gref 12.0

Owns no state beyond the CSV file and never writes to it, so it can be
started, killed, and restarted at any point in a run without affecting
training (Section 6.3). Each cycle:

  1. polls the log for new rows,
  2. parses the accumulated rows into a DataFrame,
  3. renders the two-panel TOGD chart (reward left, gradient norm right;
     Definition 4.1) using min/max decimation on the gradient-norm panel
     and LTTB on the reward panel (Section 11), and
  4. prints the one-line GNSI status string (Algorithm 1 / Definition
     5.2), including the spike-vs-length-bias recovery read (Section 5.3).

The status line is deliberately a single row of plain text so an
agentic co-observer (Section 4.2, "Agent readability") can consume it
with a string match instead of parsing the rendered chart.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
import plotext as plt

from sml.decimation import lttb_decimate, minmax_decimate
from sml.gnsi import GNSIThresholds, classify_recovery, classify_state, gnsi


def _smooth(y: pd.Series, k: int = 20) -> pd.Series:
    return y.rolling(k, min_periods=1).mean()


def render(df: pd.DataFrame, window: int, g_ref: float, thresholds: GNSIThresholds) -> str:
    cols = plt.terminal_width() or 80
    budget = max(20, cols - 20)

    x_r, y_r = lttb_decimate(df.global_step, _smooth(df.reward_mean), budget)
    x_g, y_g = minmax_decimate(df.global_step, df.grad_norm, budget)

    plt.clt()
    plt.cld()
    plt.subplots(1, 2)

    plt.subplot(1, 1)
    plt.plot(x_r, y_r)
    plt.title("Reward Mean")
    plt.xlabel("Step")

    plt.subplot(1, 2)
    plt.plot(x_g, y_g)
    plt.horizontal_line(g_ref)
    plt.title("Gradient Norm")
    plt.xlabel("Step")

    plt.show()

    tail = df.grad_norm.tail(window)
    score = gnsi(tail.to_numpy())
    state = classify_state(score, thresholds)

    rolling_scores = [
        gnsi(df.grad_norm.iloc[max(0, i - window + 1) : i + 1].to_numpy())
        for i in range(len(df))
    ]
    verdict = classify_recovery(rolling_scores, window=window, thresholds=thresholds)

    clip_rate = float((df.clip_factor.tail(window) < 1.0).mean()) if "clip_factor" in df else 0.0

    status = (
        f"[step {int(df.global_step.iloc[-1])}] "
        f"GNSI={score:.2f} STATE={state.value} "
        f"mu={tail.mean():.1f} sigma={tail.std():.1f} "
        f"clip_rate={clip_rate:.2f} "
        f"mode={verdict.label}"
    )
    print(status)
    return status


def watch(log_path: str, poll: float, window: int, g_ref: float, thresholds: GNSIThresholds) -> None:
    seen = 0
    while True:
        try:
            df = pd.read_csv(log_path)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            time.sleep(poll)
            continue

        if len(df) > seen:
            seen = len(df)
            render(df, window, g_ref, thresholds)

        time.sleep(poll)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", default="training_log.csv")
    ap.add_argument("--poll", type=float, default=30.0, help="Observer poll interval tau (s)")
    ap.add_argument("--window", type=int, default=20, help="GNSI window W (steps)")
    ap.add_argument("--gref", type=float, default=12.0, help="Reference gradient-norm line")
    ap.add_argument("--alpha-stable", type=float, default=0.7)
    ap.add_argument("--alpha-warning", type=float, default=0.4)
    ap.add_argument("--once", action="store_true", help="Render a single frame and exit (for scripting/CI)")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    thresholds = GNSIThresholds(args.alpha_stable, args.alpha_warning)

    if args.once:
        df = pd.read_csv(args.log)
        render(df, args.window, args.gref, thresholds)
        return

    watch(args.log, args.poll, args.window, args.gref, thresholds)


if __name__ == "__main__":
    main()
