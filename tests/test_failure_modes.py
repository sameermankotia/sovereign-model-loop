import numpy as np
import pytest

from sml.failure_modes import FailureMode, classify_trajectory


def test_healthy_training_rising_reward_stable_gradient():
    reward = np.linspace(0.1, 0.7, 100)
    grad_norm = np.full(100, 12.0)
    result = classify_trajectory(reward, grad_norm)
    assert result.mode is FailureMode.HEALTHY
    assert result.delta_r > 0


def test_reward_hacking_flat_reward_spiking_variance():
    # Flat reward, but the recent gradient-norm window has one large
    # outlier (a degenerate high-advantage completion group) driving
    # sigma_g past c * mean(g_t), c = 1.5 (Section 4.3).
    reward = np.full(25, 0.5)
    grad_norm = np.concatenate([np.full(5, 12.0), np.full(19, 1.0), [100.0]])
    result = classify_trajectory(reward, grad_norm, k=20, sigma_window=20)
    assert result.mode is FailureMode.REWARD_HACKING
    assert result.sigma_g > 1.5 * result.mean_g


def test_kl_over_constraint_declining_reward_collapsing_gradient():
    reward = np.linspace(0.6, 0.2, 25)
    grad_norm = np.full(25, 12.0)  # sigma_g == 0: collapsed, not spiking
    result = classify_trajectory(reward, grad_norm, k=20, sigma_window=20)
    assert result.mode is FailureMode.KL_OVER_CONSTRAINT
    assert result.delta_r < 0


def test_length_bias_accumulation_chronic_elevated_variance():
    # Moderate, sustained oscillation (not a single outlier) over more
    # than length_bias_persistence steps, with a flat reward trend: the
    # Dr. GRPO length-bias signature (Section 2.4.1 / Section 4.3(4)).
    grad_norm = np.tile([10.0, 16.0], 25)  # 50 samples, mean 13, std 3
    reward = np.full(50, 0.5)
    result = classify_trajectory(reward, grad_norm, k=20, sigma_window=20, length_bias_persistence=40)
    assert result.mode is FailureMode.LENGTH_BIAS_ACCUMULATION


def test_plateau_flat_reward_stable_gradient():
    reward = np.full(50, 0.75)
    grad_norm = np.full(50, 11.5)
    result = classify_trajectory(reward, grad_norm)
    assert result.mode is FailureMode.PLATEAU
    assert abs(result.delta_r) < 1e-6


def test_recommendation_text_is_present_for_every_mode():
    reward = np.linspace(0.1, 0.7, 100)
    grad_norm = np.full(100, 12.0)
    result = classify_trajectory(reward, grad_norm)
    assert result.recommendation


def test_requires_minimum_two_samples():
    with pytest.raises(ValueError):
        classify_trajectory([0.5], [12.0])
