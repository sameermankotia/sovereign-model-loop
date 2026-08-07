import numpy as np
import pytest

from sml.gnsi import (
    GNSIThresholds,
    State,
    calibrate,
    classify_recovery,
    classify_state,
    gnsi,
    gnsi_series,
)


def test_gnsi_constant_series_is_perfectly_stable():
    assert gnsi([12.0] * 20) == pytest.approx(1.0, abs=1e-6)


def test_gnsi_single_value_is_defined_as_stable():
    assert gnsi([5.0]) == 1.0


def test_gnsi_high_variance_series_is_low_or_negative():
    rng = np.random.default_rng(0)
    heavy_tailed = rng.pareto(1.5, size=50) * 10
    assert gnsi(heavy_tailed) < 0.5


def test_gnsi_bounded_above_by_one():
    assert gnsi([1.0, 1.0, 1.0, 1.0]) <= 1.0


def test_classify_state_thresholds():
    t = GNSIThresholds(alpha_stable=0.7, alpha_warning=0.4)
    assert classify_state(0.9, t) == State.STABLE
    assert classify_state(0.7, t) == State.STABLE
    assert classify_state(0.55, t) == State.WARNING
    assert classify_state(0.4, t) == State.WARNING
    assert classify_state(0.1, t) == State.CRITICAL
    assert classify_state(-0.12, t) == State.CRITICAL


def test_thresholds_reject_inverted_bounds():
    with pytest.raises(ValueError):
        GNSIThresholds(alpha_stable=0.3, alpha_warning=0.7)


def test_gnsi_series_matches_pointwise_gnsi_at_full_window():
    values = list(np.linspace(10, 14, 40))
    window = 10
    series = gnsi_series(values, window=window)
    expected_last = gnsi(values[-window:])
    assert series[-1] == pytest.approx(expected_last)
    assert len(series) == len(values)


def test_classify_recovery_spike_event_matches_paper_case_study():
    # Section 6.5 / Section 5.4: GNSI drops to -0.12 at the spike and
    # recovers to 0.81 within 20 steps -> classified as a spike event.
    stable = [0.85] * 30
    scores = stable + [-0.12] + [0.2, 0.5, 0.65] + [0.81] * 20
    verdict = classify_recovery(scores, window=20)
    assert verdict.label == "spike_event"
    assert verdict.recovered is True
    assert verdict.onset_index == 30


def test_classify_recovery_length_bias_never_recovers_in_window():
    stable = [0.85] * 30
    chronic = [0.2] * 60  # persistently Warning/Critical, no recovery
    scores = stable + chronic
    verdict = classify_recovery(scores, window=20)
    assert verdict.label == "length_bias_accumulation"
    assert verdict.recovered is False


def test_classify_recovery_healthy_run_has_no_onset():
    scores = [0.9] * 50
    verdict = classify_recovery(scores, window=20)
    assert verdict.label == "healthy"
    assert verdict.onset_index is None


def test_calibrate_reference_run_like_values():
    # Roughly reproduce the reference run's calibration window
    # (Appendix B): near-constant grad norm around 12.0 with small noise
    # should calibrate to a alpha_stable comfortably above 0.3.
    rng = np.random.default_rng(42)
    grad_norms = np.concatenate(
        [
            rng.normal(16, 5, size=50).clip(min=0.1),   # warm-up transient
            rng.normal(12.0, 1.2, size=100).clip(min=0.1),  # calibration window
        ]
    )
    result = calibrate(grad_norms, window=20, warmup_steps=50, calibration_steps=100)
    assert result.ok
    assert 0.3 < result.alpha_stable < 1.0
    assert result.alpha_warning == pytest.approx(max(0.0, result.alpha_stable - 0.3))


def test_calibrate_raises_on_insufficient_data():
    with pytest.raises(ValueError):
        calibrate([1.0] * 10, warmup_steps=50, calibration_steps=100)


def test_calibrate_fails_when_window_itself_unstable():
    rng = np.random.default_rng(1)
    unstable = rng.pareto(1.2, size=200) * 20  # heavy-tailed throughout
    result = calibrate(unstable, window=20, warmup_steps=50, calibration_steps=100, min_alpha_stable=0.3)
    assert not result.ok
    assert "not stable" in result.reason
