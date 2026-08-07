
from sml.integrity import HashChainLogger, genesis_hash, verify_chain

RUN_CONFIG = {"model": "Qwen2.5-0.5B", "beta": 0.04, "learning_rate": 5e-6}


def make_rows(n: int) -> list[dict]:
    return [{"global_step": i * 10, "reward_mean": 0.1 * i, "grad_norm": 12.0} for i in range(n)]


def test_genesis_hash_is_deterministic_and_order_independent():
    a = {"x": 1, "y": 2}
    b = {"y": 2, "x": 1}
    assert genesis_hash(a) == genesis_hash(b)


def test_chain_round_trips_through_verify():
    logger = HashChainLogger(run_config=RUN_CONFIG)
    rows = make_rows(20)
    for row in rows:
        logger.append(row)

    result = verify_chain(RUN_CONFIG, rows, logger.chain)
    assert result.ok
    assert result.rows_checked == 20


def test_tampered_row_is_detected():
    logger = HashChainLogger(run_config=RUN_CONFIG)
    rows = make_rows(20)
    for row in rows:
        logger.append(row)

    tampered = [dict(r) for r in rows]
    tampered[10]["reward_mean"] = 999.0  # simulate deleting/rewriting a reward-hacking row

    result = verify_chain(RUN_CONFIG, tampered, logger.chain)
    assert not result.ok
    assert result.first_mismatch_index == 10


def test_deleted_row_is_detected():
    logger = HashChainLogger(run_config=RUN_CONFIG)
    rows = make_rows(20)
    for row in rows:
        logger.append(row)

    truncated = rows[:10] + rows[11:]  # row 10 silently deleted
    result = verify_chain(RUN_CONFIG, truncated, logger.chain)
    assert not result.ok


def test_wrong_run_config_fails_at_genesis():
    logger = HashChainLogger(run_config=RUN_CONFIG)
    rows = make_rows(5)
    for row in rows:
        logger.append(row)

    result = verify_chain({"model": "different"}, rows, logger.chain)
    assert not result.ok
    assert result.first_mismatch_index == 0


def test_reordered_rows_are_detected():
    logger = HashChainLogger(run_config=RUN_CONFIG)
    rows = make_rows(10)
    for row in rows:
        logger.append(row)

    reordered = rows.copy()
    reordered[3], reordered[4] = reordered[4], reordered[3]

    result = verify_chain(RUN_CONFIG, reordered, logger.chain)
    assert not result.ok
