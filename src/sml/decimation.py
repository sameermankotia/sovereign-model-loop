"""Terminal chart decimation strategies — Section 11 ("Terminal chart resolution").

An 80-column terminal can render roughly 80 distinct time points without
overplotting. For runs beyond that, naive stride decimation (keep every
b-th sample) drops a single-step spike with probability ``1 - 1/b``,
which defeats the primary gradient-norm diagnostic of Section 4.2. This
module implements the two schemes the paper recommends instead:

  * ``minmax_decimate``  — for the gradient-norm panel, where anomaly
    preservation is the requirement: every bucket contributes both its
    min and its max, so no spike above the reference line can be
    aggregated away.
  * ``lttb_decimate``    — Largest-Triangle-Three-Buckets, for the reward
    panel, where trend shape (not isolated extrema) is the diagnostic
    signal.

Both take arbitrary x (e.g. step numbers, which need not be evenly
spaced once early rows are pruned) and y arrays and return decimated
(x, y) sequences sized to a target column budget.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _as_arrays(x: Sequence[float], y: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(list(x), dtype=float)
    ya = np.asarray(list(y), dtype=float)
    if xa.shape != ya.shape:
        raise ValueError("x and y must have the same length")
    return xa, ya


def minmax_decimate(
    x: Sequence[float], y: Sequence[float], budget: int
) -> tuple[list[float], list[float]]:
    """Bucket the series and keep the (index-ordered) min and max of each
    bucket, guaranteeing max_i g_i over every bucket survives to the
    rendered chart. Effective time resolution is halved relative to
    ``budget`` since each surviving bucket emits up to two points.
    """
    xa, ya = _as_arrays(x, y)
    n = xa.size
    if n <= budget:
        return xa.tolist(), ya.tolist()

    bucket = max(2, n // max(1, budget // 2))
    xs: list[float] = []
    ys: list[float] = []

    for start in range(0, n, bucket):
        end = start + bucket
        cy = ya[start:end]
        cx = xa[start:end]
        lo = int(np.argmin(cy))
        hi = int(np.argmax(cy))
        for j in sorted({lo, hi}):
            xs.append(float(cx[j]))
            ys.append(float(cy[j]))

    return xs, ys


def lttb_decimate(
    x: Sequence[float], y: Sequence[float], threshold: int
) -> tuple[list[float], list[float]]:
    """Largest-Triangle-Three-Buckets downsampling (Steinarsson 2013).

    Emits one point per bucket, chosen to maximize the area of the
    triangle formed with the previously selected point and the average
    of the next bucket — preserving perceived trend shape better than
    plain averaging or stride decimation.
    """
    xa, ya = _as_arrays(x, y)
    n = xa.size
    if threshold >= n or threshold <= 2:
        return xa.tolist(), ya.tolist()

    sampled_x = [xa[0]]
    sampled_y = [ya[0]]

    # Bucket size for the interior points (first/last are kept whole).
    bucket_size = (n - 2) / (threshold - 2)

    a = 0  # index of the last selected point
    for i in range(threshold - 2):
        bucket_start = int(np.floor((i + 0) * bucket_size)) + 1
        bucket_end = int(np.floor((i + 1) * bucket_size)) + 1
        bucket_end = min(bucket_end, n - 1)

        next_start = bucket_end
        next_end = int(np.floor((i + 2) * bucket_size)) + 1
        next_end = min(next_end, n)
        if next_end <= next_start:
            next_end = min(next_start + 1, n)

        avg_x = float(np.mean(xa[next_start:next_end]))
        avg_y = float(np.mean(ya[next_start:next_end]))

        px, py = xa[a], ya[a]

        bucket_x = xa[bucket_start:bucket_end]
        bucket_y = ya[bucket_start:bucket_end]
        if bucket_x.size == 0:
            continue

        areas = np.abs(
            (px - avg_x) * (bucket_y - py) - (px - bucket_x) * (avg_y - py)
        ) * 0.5

        chosen = int(np.argmax(areas))
        sampled_x.append(float(bucket_x[chosen]))
        sampled_y.append(float(bucket_y[chosen]))
        a = bucket_start + chosen

    sampled_x.append(float(xa[-1]))
    sampled_y.append(float(ya[-1]))
    return sampled_x, sampled_y
