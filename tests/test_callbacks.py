import csv

import pandas as pd
import pytest

from sml.callbacks import COLUMNS, CSVMetricLogger, coerce_hashed_row
from sml.integrity import verify_chain


def test_creates_header_on_first_use(tmp_path):
    path = tmp_path / "log.csv"
    CSVMetricLogger(path=str(path), k=10)

    with open(path) as f:
        header = next(csv.reader(f))
    assert tuple(header) == COLUMNS


def test_clip_factor_matches_rho_t_definition(tmp_path):
    logger = CSVMetricLogger(path=str(tmp_path / "log.csv"), max_grad_norm=1.0)
    assert logger.clip_factor(grad_norm=0.5) == 1.0   # below threshold: no clipping
    assert logger.clip_factor(grad_norm=2.0) == 0.5   # rho_t = min(1, c/g_t)
    assert logger.clip_factor(grad_norm=0.0) == 1.0   # guard against division by zero


def test_should_log_respects_interval_k(tmp_path):
    logger = CSVMetricLogger(path=str(tmp_path / "log.csv"), k=10)
    assert logger.should_log(0) is True
    assert logger.should_log(10) is True
    assert logger.should_log(15) is False


def test_log_row_appends_and_returns_row(tmp_path):
    path = tmp_path / "log.csv"
    logger = CSVMetricLogger(path=str(path), k=10, max_grad_norm=1.0)

    row = logger.log_row(global_step=10, reward_mean=0.5, grad_norm=12.0, delta_norm=0.001)

    assert row["global_step"] == 10
    assert row["clip_factor"] == pytest.approx(1.0 / 12.0)

    with open(path) as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2  # header + one row


def test_hash_chain_enabled_produces_verifiable_log(tmp_path):
    path = tmp_path / "log.csv"
    run_config = {"model": "Qwen2.5-0.5B", "beta": 0.04}
    logger = CSVMetricLogger(
        path=str(path), k=1, max_grad_norm=1.0, enable_hash_chain=True, run_config=run_config
    )

    rows = [
        logger.log_row(global_step=i * 10, reward_mean=0.1 * i, grad_norm=12.0, delta_norm=0.0)
        for i in range(5)
    ]

    chain = [logger._chain.chain[0]] + [r["row_hash"] for r in rows]
    unhashed_rows = [{k: v for k, v in r.items() if k != "row_hash"} for r in rows]

    result = verify_chain(run_config, unhashed_rows, chain)
    assert result.ok


def test_hash_chain_disabled_leaves_row_hash_blank(tmp_path):
    logger = CSVMetricLogger(path=str(tmp_path / "log.csv"), k=1)
    row = logger.log_row(global_step=0, reward_mean=0.0, grad_norm=1.0, delta_norm=0.0)
    assert row["row_hash"] == ""


def test_hash_chain_survives_a_full_csv_round_trip(tmp_path):
    # Regression test: an empty prompt_id must not silently become NaN
    # on read-back and desync the recomputed hash chain (Section 7.3).
    path = tmp_path / "log.csv"
    run_config = {"model": "demo"}
    logger = CSVMetricLogger(
        path=str(path), k=1, max_grad_norm=1.0, enable_hash_chain=True, run_config=run_config
    )
    for i in range(10):
        logger.log_row(global_step=i, reward_mean=0.1 * i, grad_norm=12.0, delta_norm=0.0)
        # every other row has no prompt_id, exercising the empty-string path

    df = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    rows = [coerce_hashed_row(r) for r in df.to_dict(orient="records")]
    chain = df["row_hash"].tolist()
    full_chain = [logger._chain.chain[0]] + chain

    result = verify_chain(run_config, rows, full_chain)
    assert result.ok
