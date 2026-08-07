import pandas as pd

from sml.failure_modes import FailureMode
from sml.rsl.schema import InterventionGuard
from sml.rsl.teacher import RSLTeacherMonitor, default_teacher_policy


def _make_rows(start_step, n, grad_norms, reward=0.5):
    return [
        {
            "global_step": start_step + i * 10,
            "reward_mean": reward,
            "grad_norm": grad_norms[i % len(grad_norms)],
            "prompt_id": f"p{(start_step // 10 + i) % 40:03d}",  # diffuse across many prompts
        }
        for i in range(n)
    ]


def test_stable_run_never_triggers_a_step_event():
    monitor = RSLTeacherMonitor(window=20)
    df = pd.DataFrame(_make_rows(0, 60, [12.0]))
    for i in range(20, 61, 5):
        event = monitor.step(df.iloc[:i], current_config={"beta": 0.04})
        assert event is None


def test_recovering_spike_produces_no_intervention_event():
    # Mirrors Section 6.5 / Table 4 (A1): a single high-variance group
    # event that recovers to Stable within one window should never
    # surface as an InterventionEvent at all.
    stable_before = _make_rows(0, 30, [12.0])
    spike = _make_rows(300, 2, [38.7])
    stable_after = _make_rows(320, 30, [12.0])
    df = pd.DataFrame(stable_before + spike + stable_after)

    monitor = RSLTeacherMonitor(window=20)
    events = []
    for i in range(20, len(df) + 1, 4):
        e = monitor.step(df.iloc[:i], current_config={"beta": 0.04})
        if e is not None:
            events.append(e)

    assert events == []


def test_chronic_length_bias_eventually_triggers_confirmed_intervention():
    # Sustained, moderate-but-non-recovering gradient-norm oscillation
    # with a flat reward trend: the Dr. GRPO length-bias signature
    # (Section 4.3(4)). Two consecutive confirmed cycles should produce
    # an applied dr_grpo intervention (Section 3.2's confirmation rule).
    stable = _make_rows(0, 40, [12.0])
    chronic = _make_rows(400, 120, [1.0, 30.0])  # heavy oscillation, never recovers
    df = pd.DataFrame(stable + chronic)

    monitor = RSLTeacherMonitor(window=20, guard=InterventionGuard(confirmation_cycles=2))

    events = []
    for i in range(40, len(df) + 1, 5):
        e = monitor.step(df.iloc[:i], current_config={"beta": 0.04, "loss_type": "grpo"})
        if e is not None:
            events.append(e)

    assert events, "expected at least one InterventionEvent once the run failed to recover"
    modes = {e.mode for e in events}
    assert FailureMode.LENGTH_BIAS_ACCUMULATION in modes

    applied = [e for e in events if e.applied]
    assert applied, "chronic length bias should eventually be confirmed and applied"
    assert applied[0].patch == {"loss_type": "dr_grpo"}


def test_default_teacher_policy_maps_modes_to_sigma_patches():
    df = pd.DataFrame(_make_rows(0, 25, [12.0]))
    cfg = {"beta": 0.04}
    assert default_teacher_policy(FailureMode.LENGTH_BIAS_ACCUMULATION, df, cfg) == {"loss_type": "dr_grpo"}
    assert "beta" in default_teacher_policy(FailureMode.REWARD_HACKING, df, cfg)
    assert "beta" in default_teacher_policy(FailureMode.KL_OVER_CONSTRAINT, df, cfg)
    assert default_teacher_policy(FailureMode.HEALTHY, df, cfg) == {}
