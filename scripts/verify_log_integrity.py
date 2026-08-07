#!/usr/bin/env python
"""Section 7.3: verify a hash-chained training_log.csv against its
recorded chain file, to certify that no row has been edited, deleted,
or reordered since it was written.

    python scripts/verify_log_integrity.py \\
        --log training_log.csv --chain training_log.chain.json \\
        --run-config outputs/qwen2.5-0.5b-grpo/run_config.json
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from sml.callbacks import coerce_hashed_row
from sml.integrity import verify_chain


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", default="training_log.csv")
    ap.add_argument("--chain", default="training_log.chain.json")
    ap.add_argument("--run-config", default=None)
    args = ap.parse_args()

    # keep_default_na=False: an empty prompt_id must stay "" rather than
    # becoming NaN. float_precision="round_trip": pandas' default C float
    # parser silently rounds the last bit off a 17-significant-digit
    # float (e.g. 0.08333333333333333 -> 0.0833333333333333), which is
    # exactly the boundary Section 7.1 flags for full-precision reward
    # logging — without this, a bit-for-bit untampered log would still
    # fail hash verification. Both matter for Section 7.3 verification.
    df = pd.read_csv(args.log, keep_default_na=False, float_precision="round_trip")
    rows = [coerce_hashed_row(row) for row in df.to_dict(orient="records")]

    with open(args.chain) as f:
        recorded_chain = json.load(f)

    run_config = {}
    if args.run_config:
        with open(args.run_config) as f:
            run_config = json.load(f)

    result = verify_chain(run_config, rows, recorded_chain)

    if result.ok:
        print(f"OK: {result.rows_checked} rows verified against the hash chain.")
        sys.exit(0)

    print(
        f"TAMPER DETECTED at row index {result.first_mismatch_index}: "
        f"expected {result.expected}, found {result.actual}",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
