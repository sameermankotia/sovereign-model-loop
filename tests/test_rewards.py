import pytest

from sml.rewards import (
    RewardWeights,
    content_reward,
    format_reward,
    repr_full_precision,
    reward,
)


def test_format_reward_accepts_valid_json_with_required_key():
    assert format_reward('{"answer": "42"}') == 1.0


def test_format_reward_accepts_markdown_fenced_json():
    completion = '```json\n{"answer": "42"}\n```'
    assert format_reward(completion) == 1.0


def test_format_reward_rejects_missing_key():
    assert format_reward('{"foo": "42"}') == 0.0


def test_format_reward_rejects_malformed_json():
    assert format_reward("not json at all") == 0.0


def test_format_reward_rejects_json_array():
    assert format_reward('["answer", "42"]') == 0.0


def test_content_reward_perfect_match_from_json_field():
    completion = '{"answer": "the cat sat on the mat"}'
    assert content_reward(completion, "the cat sat on the mat") == pytest.approx(1.0)


def test_content_reward_partial_overlap_is_between_zero_and_one():
    completion = '{"answer": "the cat sat"}'
    score = content_reward(completion, "the cat sat on the mat")
    assert 0.0 < score < 1.0


def test_content_reward_no_overlap_is_zero():
    completion = '{"answer": "completely unrelated"}'
    assert content_reward(completion, "the cat sat on the mat") == 0.0


def test_content_reward_falls_back_to_raw_text_when_not_json():
    # No JSON wrapper: still scored against ground truth rather than
    # short-circuiting to zero (format penalty is separate, via R_format).
    score = content_reward("the cat sat on the mat", "the cat sat on the mat")
    assert score == pytest.approx(1.0)


def test_content_reward_both_empty_is_perfect():
    assert content_reward("", "") == 1.0


def test_reward_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        RewardWeights(w_format=0.5, w_content=0.6)


def test_reward_combines_components_per_eq7():
    weights = RewardWeights(w_format=0.3, w_content=0.7)
    completion = '{"answer": "the cat sat on the mat"}'
    result = reward(completion, "the cat sat on the mat", weights)

    assert result["reward_format"] == 1.0
    assert result["reward_content"] == pytest.approx(1.0)
    assert result["reward_total"] == pytest.approx(0.3 * 1.0 + 0.7 * 1.0)


def test_reward_retrievability_every_component_present():
    # Proposition 7.2 (A1): every scalar applied at training time, not
    # just the weighted total, must be retrievable from the row.
    result = reward('{"answer": "x"}', "y")
    assert {"reward_format", "reward_content", "reward_total"} <= set(result)


def test_repr_full_precision_round_trips():
    value = 1 / 3
    s = repr_full_precision(value)
    assert float(s) == value
    assert len(s.split(".")[-1]) >= 15
