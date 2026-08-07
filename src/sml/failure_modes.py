"""Joint trajectory failure-mode map — Section 4.3.

Classifies the current optimizer state from the reward trend
Delta_r = r_t - r_{t-k} and the gradient-norm dispersion sigma_g into one
of five regions of the (Delta_r, sigma_g) plane:

    1. Healthy training          Delta_r > 0,  sigma_g small
    2. Reward hacking            Delta_r ~ 0,  sigma_g > c * E[g_t]
    3. KL over-constraint        Delta_r < 0,  sigma_g small & decreasing
    4. Length bias accumulation  Delta_r slow, sigma_g chronically elevated
    5. Plateau (convergence)     Delta_r ~ 0,  sigma_g small & stable

This is the human-facing, chart-visible counterpart to the scalar GNSI
rule in gnsi.py; the two agree by construction (Section 5.1) but this
module additionally distinguishes reward-hacking from KL-over-constraint,
which a GNSI reading alone cannot (Section 8.5).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np


class FailureMode(str, Enum):
    HEALTHY = "healthy_training"
    REWARD_HACKING = "reward_hacking"
    KL_OVER_CONSTRAINT = "kl_over_constraint"
    LENGTH_BIAS_ACCUMULATION = "length_bias_accumulation"
    PLATEAU = "plateau"


@dataclass(frozen=True)
class TrajectoryClassification:
    mode: FailureMode
    delta_r: float
    sigma_g: float
    mean_g: float
    recommendation: str


_RECOMMENDATIONS = {
    FailureMode.HEALTHY: "No intervention needed.",
    FailureMode.REWARD_HACKING: (
        "Add a format penalty or increase the KL coefficient beta in the "
        "GRPO objective (Eq. 1)."
    ),
    FailureMode.KL_OVER_CONSTRAINT: "Reduce beta; the KL penalty is preventing learning.",
    FailureMode.LENGTH_BIAS_ACCUMULATION: (
        "Switch to the Dr. GRPO objective (Eq. 2) or apply DAPO token-level "
        "normalization."
    ),
    FailureMode.PLATEAU: (
        "Policy has reached the capacity limit of the current reward signal; "
        "redesign the reward function for finer-grained signal."
    ),
}


def classify_trajectory(
    reward: Sequence[float],
    grad_norm: Sequence[float],
    k: int = 20,
    sigma_window: int = 20,
    reward_flat_eps: float = 1e-3,
    reward_decline_eps: float = -1e-3,
    hacking_sigma_multiplier: float = 1.5,
    stable_sigma_fraction: float = 0.15,
    length_bias_persistence: int = 40,
) -> TrajectoryClassification:
    """Classify the current joint (reward, grad_norm) trajectory.

    ``hacking_sigma_multiplier`` is the constant c of Section 4.3
    (c = 1.5 on the paper's reference run): reward hacking is flagged
    when sigma_g exceeds c * mean(g_t) while the reward trend is flat.
    ``length_bias_persistence`` steps of chronically elevated but
    non-spiking sigma_g without recovery, combined with a slow reward
    trend, is read as the Dr. GRPO length-bias signature rather than an
    single reward-hacking event.
    """
    r = np.asarray(list(reward), dtype=float)
    g = np.asarray(list(grad_norm), dtype=float)
    if r.size < 2 or g.size < 2:
        raise ValueError("need at least 2 samples of reward and grad_norm")

    k = min(k, r.size - 1)
    delta_r = float(r[-1] - r[-1 - k])

    g_window = g[-sigma_window:]
    sigma_g = float(np.std(g_window, ddof=0))
    mean_g = float(np.mean(g_window))

    is_flat = abs(delta_r) <= reward_flat_eps
    is_declining = delta_r < reward_decline_eps
    is_rising = delta_r > reward_flat_eps

    hacking_threshold = hacking_sigma_multiplier * mean_g
    stable_threshold = stable_sigma_fraction * mean_g

    long_g = g[-length_bias_persistence:]
    chronically_elevated = (
        long_g.size >= length_bias_persistence
        and np.std(long_g, ddof=0) > stable_threshold
        and np.std(long_g, ddof=0) <= hacking_threshold
    )

    if chronically_elevated and not is_rising:
        mode = FailureMode.LENGTH_BIAS_ACCUMULATION
    elif is_flat and sigma_g > hacking_threshold:
        mode = FailureMode.REWARD_HACKING
    elif is_declining and sigma_g <= stable_threshold:
        mode = FailureMode.KL_OVER_CONSTRAINT
    elif is_flat and sigma_g <= stable_threshold:
        mode = FailureMode.PLATEAU
    elif is_rising and sigma_g <= stable_threshold:
        mode = FailureMode.HEALTHY
    else:
        # Ambiguous region (e.g. rising reward with elevated variance):
        # default to the conservative "healthy, keep watching" read
        # rather than triggering an unwarranted intervention.
        mode = FailureMode.HEALTHY

    return TrajectoryClassification(
        mode=mode,
        delta_r=delta_r,
        sigma_g=sigma_g,
        mean_g=mean_g,
        recommendation=_RECOMMENDATIONS[mode],
    )
