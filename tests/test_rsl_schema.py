import pytest

from sml.rsl.schema import (
    InterventionGuard,
    PatchValidationError,
    validate_patch,
    validate_step_magnitude,
)


def test_validate_patch_accepts_known_keys_in_range():
    validate_patch({"learning_rate": 1e-5, "beta": 0.08})


def test_validate_patch_rejects_unknown_key():
    with pytest.raises(PatchValidationError):
        validate_patch({"execute_shell_command": "rm -rf /"})


def test_validate_patch_rejects_out_of_range_value():
    with pytest.raises(PatchValidationError):
        validate_patch({"beta": 5.0})  # beta in [0, 1]


def test_validate_patch_rejects_wrong_type():
    with pytest.raises(PatchValidationError):
        validate_patch({"learning_rate": "fast"})


def test_validate_patch_enforces_loss_type_choices():
    validate_patch({"loss_type": "dr_grpo"})
    with pytest.raises(PatchValidationError):
        validate_patch({"loss_type": "made_up_loss"})


def test_validate_patch_enforces_reward_weight_key_set():
    validate_patch({"reward_weights": {"w_format": 0.3, "w_content": 0.7}})
    with pytest.raises(PatchValidationError):
        validate_patch({"reward_weights": {"w_format": 0.3}})


def test_step_magnitude_allows_up_to_factor_of_two():
    validate_step_magnitude({"beta": 0.08}, {"beta": 0.04})  # exactly 2x
    with pytest.raises(PatchValidationError):
        validate_step_magnitude({"beta": 0.09}, {"beta": 0.04})  # > 2x


def test_step_magnitude_bounds_decreases_too():
    with pytest.raises(PatchValidationError):
        validate_step_magnitude({"learning_rate": 1e-6}, {"learning_rate": 5e-6})  # 5x cut


def test_guard_requires_two_consecutive_confirmations():
    guard = InterventionGuard()
    current = {"beta": 0.04}
    patch = {"beta": 0.08}

    assert guard.evaluate(patch, current, mode="reward_hacking") is False
    assert guard.evaluate(patch, current, mode="reward_hacking") is True


def test_guard_resets_confirmation_on_mode_change():
    guard = InterventionGuard()
    current = {"beta": 0.04}
    patch = {"beta": 0.08}

    assert guard.evaluate(patch, current, mode="reward_hacking") is False
    assert guard.evaluate(patch, current, mode="kl_over_constraint") is False  # resets counter
    assert guard.evaluate(patch, current, mode="kl_over_constraint") is True


def test_guard_declines_on_prompt_concentration():
    guard = InterventionGuard(prompt_concentration_threshold=0.5)
    current = {"beta": 0.04}
    patch = {"beta": 0.08}
    poisoned_ids = ["p001"] * 18 + ["p002", "p003"]  # 90% one prompt

    result = guard.evaluate(patch, current, mode="reward_hacking", excursion_prompt_ids=poisoned_ids)
    assert result is False
    assert any("prompt_id" in r for r in guard.rejections)


def test_guard_allows_diffuse_excursion():
    guard = InterventionGuard()
    current = {"beta": 0.04}
    patch = {"beta": 0.08}
    diffuse_ids = [f"p{i:03d}" for i in range(20)]  # every prompt distinct

    guard.evaluate(patch, current, mode="reward_hacking", excursion_prompt_ids=diffuse_ids)
    result = guard.evaluate(patch, current, mode="reward_hacking", excursion_prompt_ids=diffuse_ids)
    assert result is True


def test_guard_enforces_cumulative_learning_rate_bound():
    guard = InterventionGuard(max_cumulative_factor=4.0, confirmation_cycles=1)
    current = {"learning_rate": 8e-6}

    # First cut: 2x down (within single-step and cumulative bounds).
    assert guard.evaluate({"learning_rate": 4e-6}, current, mode="kl_over_constraint") is True
    current["learning_rate"] = 4e-6

    # Second cut: another 2x down -> cumulative 4x, exactly at the bound: allowed.
    assert guard.evaluate({"learning_rate": 2e-6}, current, mode="kl_over_constraint") is True
    current["learning_rate"] = 2e-6

    # Third cut would push cumulative past 4x: rejected.
    assert guard.evaluate({"learning_rate": 1e-6}, current, mode="kl_over_constraint") is False
