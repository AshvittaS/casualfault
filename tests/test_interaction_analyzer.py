import numpy as np
import pytest

from causalfault.causal_engine.interaction_analyzer import (
    FourCell,
    Verdict,
    configuration_shift,
    estimate_interaction,
    holm_adjust,
)


def _cells(means, n=200, sd=0.03, seed=0, paired=False):
    rng = np.random.default_rng(seed)
    q = rng.normal(0, 0.05, n) if paired else None
    out = []
    for m in means:
        base = q if paired else rng.normal(0, 0.05, n)
        out.append(m + base + rng.normal(0, sd, n))
    return FourCell(*out)


def test_worked_example_from_proposal():
    # y00=1.0, y10=0.8, y01=0.8, y11=0.2 -> I = -0.4
    e = estimate_interaction(_cells([1.0, 0.8, 0.8, 0.2], paired=True), paired=True)
    assert e.estimate == pytest.approx(-0.4, abs=0.02)
    assert e.verdict == Verdict.INTERACTION_SUPPORTED


def test_additive_faults_give_no_interaction():
    e = estimate_interaction(_cells([0.9, 0.8, 0.7, 0.6], n=400, paired=True), paired=True)
    assert abs(e.estimate) < 0.02
    assert e.verdict == Verdict.NO_INTERACTION


def test_small_sample_abstains():
    e = estimate_interaction(_cells([0.9, 0.8, 0.8, 0.66], n=4, sd=0.1, seed=3))
    assert e.verdict == Verdict.INCONCLUSIVE


def test_pairing_tightens_ci():
    c = _cells([0.9, 0.8, 0.8, 0.5], n=100, paired=True, seed=1)
    assert estimate_interaction(c, paired=True).se < estimate_interaction(c, paired=False).se


def test_config_shift():
    a = estimate_interaction(_cells([0.9, 0.8, 0.8, 0.4], paired=True), paired=True)
    b = estimate_interaction(_cells([0.9, 0.8, 0.8, 0.7], paired=True, seed=9), paired=True)
    s = configuration_shift(a, b)
    assert s.delta == pytest.approx(0.3, abs=0.03)
    assert s.verdict == Verdict.INTERACTION_SUPPORTED


def test_holm_monotone_and_bounded():
    adj = holm_adjust([0.01, 0.04, 0.03, 0.5])
    assert all(0 <= x <= 1 for x in adj)
    assert adj[0] == pytest.approx(0.04)


def test_ci_coverage_close_to_nominal():
    rng = np.random.default_rng(42)
    true_i, hits, reps = -0.2, 0, 400
    for _ in range(reps):
        n = 30
        q = rng.normal(0, 0.05, n)
        cells = [m + q + rng.normal(0, 0.05, n) for m in (0.8, 0.7, 0.7, 0.4)]
        e = estimate_interaction(FourCell(*cells), paired=True)
        hits += e.ci_low <= true_i <= e.ci_high
    assert 0.92 <= hits / reps <= 0.98
