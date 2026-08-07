#!/usr/bin/env python
"""Appendix B: per-run GNSI threshold calibration.

    python scripts/calibrate_gnsi.py --log training_log.csv --window 20

Prints the calibrated alpha_stable / alpha_warning for THIS run's
optimizer behavior, rather than assuming the paper's reference-run
constants (0.7 / 0.4) transfer to a different model, reward function, or
learning-rate schedule (Section 8.6).
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from sml.gnsi import calibrate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", default="training_log.csv")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--calibration-steps", type=int, default=100)
    args = ap.parse_args()

    df = pd.read_csv(args.log)
    result = calibrate(
        df["grad_norm"].to_numpy(),
        window=args.window,
        warmup_steps=args.warmup_steps,
        calibration_steps=args.calibration_steps,
    )

    if not result.ok:
        print(f"CALIBRATION FAILED: {result.reason}", file=sys.stderr)
        sys.exit(1)

    print(f"alpha_stable  = {result.alpha_stable:.3f}")
    print(f"alpha_warning = {result.alpha_warning:.3f}")
    print(f"median(GNSI)  = {result.median_gnsi:.3f}")
    print(f"MAD(GNSI)     = {result.mad_gnsi:.3f}")


if __name__ == "__main__":
    main()
