from itertools import pairwise

import numpy as np

from sml.decimation import lttb_decimate, minmax_decimate


def test_minmax_decimate_preserves_spike_above_budget():
    n = 1000
    x = list(range(n))
    y = [12.0] * n
    spike_index = 150
    y[spike_index] = 38.7  # Section 6.5 case-study spike value

    xs, ys = minmax_decimate(x, y, budget=80)

    assert max(ys) == 38.7
    assert len(xs) == len(ys)
    assert len(xs) <= n


def test_minmax_decimate_no_op_under_budget():
    x = list(range(10))
    y = [float(i) for i in range(10)]
    xs, ys = minmax_decimate(x, y, budget=80)
    assert xs == x
    assert ys == y


def test_minmax_decimate_rejects_mismatched_lengths():
    import pytest

    with pytest.raises(ValueError):
        minmax_decimate([1, 2, 3], [1, 2], budget=10)


def test_lttb_decimate_reduces_length_and_keeps_endpoints():
    n = 500
    x = list(range(n))
    y = list(np.sin(np.linspace(0, 10, n)))

    xs, ys = lttb_decimate(x, y, threshold=50)

    assert len(xs) == 50
    assert xs[0] == x[0]
    assert xs[-1] == x[-1]
    assert ys[0] == y[0]
    assert ys[-1] == y[-1]


def test_lttb_decimate_no_op_when_threshold_covers_series():
    x = list(range(10))
    y = [float(i) for i in range(10)]
    xs, ys = lttb_decimate(x, y, threshold=20)
    assert xs == x
    assert ys == y


def test_lttb_decimate_preserves_monotonic_trend_direction():
    n = 300
    x = list(range(n))
    y = list(np.linspace(0.1, 0.8, n))  # a clean rising reward trend

    _, ys = lttb_decimate(x, y, threshold=40)

    assert ys[0] < ys[-1]
    assert all(a <= b + 1e-9 for a, b in pairwise(ys))  # stays monotone
