import numpy as np
import pytest

from neurocore.anchored import (
    AMBIGUOUS,
    FAULT,
    HEALTHY,
    INSUFFICIENT,
    AnchoredFilter,
    FaultSpace,
    box_distance,
    diagnose,
    subset_distance,
)

SPACE = FaultSpace(("a", "b", "c"), (0.1, 0.1, 0.1), (0.5, 0.5, 0.5))


def random_covariance(rng, n=4):
    a = rng.normal(size=(n, n))
    return a @ a.T + 0.2 * np.eye(n)


def test_box_distance_matches_fine_reference():
    rng = np.random.default_rng(0)
    for _ in range(30):
        cov, mean = random_covariance(rng), rng.normal(size=4) * 2
        width = rng.uniform(0.05, 0.5, 4)
        fast = box_distance(mean, cov, width)
        # Projected gradient with a safe step as an independent solver.
        precision, f = np.linalg.inv(cov), np.zeros(4)
        step = 1 / np.linalg.eigvalsh(precision)[-1]
        for _ in range(20000):
            f = np.clip(f - step * precision @ (f - mean), -width, width)
        assert fast == pytest.approx((f - mean) @ precision @ (f - mean), rel=1e-4, abs=1e-6)


def test_zero_inside_box_and_batched():
    cov = np.tile(np.eye(3), (5, 1, 1))
    assert np.all(box_distance(np.full((5, 3), 0.05), cov, (0.1,) * 3) == 0)


def test_free_faults_equal_marginalisation():
    """min over the free coordinates of the quadratic form == marginal quadratic form."""
    rng = np.random.default_rng(1)
    cov, mean = random_covariance(rng), rng.normal(size=4)
    wide = np.array([1e6, 0.1, 0.1, 0.1])
    assert subset_distance(mean, cov, (0.1,) * 4, (0,)) == pytest.approx(
        box_distance(mean, cov, wide, sweeps=5000), rel=1e-5)


def test_diagnosis_states():
    tight = np.eye(3) * 0.01**2
    assert diagnose([0, 0, 0], tight, SPACE, 4.0).status == HEALTHY
    named = diagnose([0.6, 0, 0], tight, SPACE, 4.0)
    assert named.status == FAULT and named.candidates == (("a",),)
    pair = diagnose([0.6, 0.6, 0], tight, SPACE, 4.0)
    assert pair.candidates == (("a", "b"),)
    blind = diagnose([0, 0, 0], np.diag([1e-4, 1e-4, 1.0]), SPACE, 4.0)
    assert blind.status == INSUFFICIENT and blind.unresolved == ("c",)


def test_collinear_faults_are_reported_as_ambiguous():
    # Only a + b is measured: the split between them is prior, not evidence.
    flt = AnchoredFilter(np.zeros((1, 3)), np.eye(3)[None] * 0.3**2)
    for _ in range(50):
        flt.update(np.array([0.8]) - flt.x[:, 0] - flt.x[:, 1], np.array([[1.0, 1.0, 0]]), 1e-3, [True])
        flt.update(-flt.x[:, 2], np.array([[0, 0, 1.0]]), 1e-3, [True])
    result = diagnose(flt.x[0], flt.P[0], SPACE, 4.0)
    assert result.status == AMBIGUOUS and set(result.candidates) == {("a",), ("b",)}


def test_missing_measurement_changes_nothing_and_events_widen():
    flt = AnchoredFilter(np.zeros((1, 2)), np.eye(2)[None], event_level=2.0, event_rate=1.0)
    before = flt.P.copy()
    flt.update(np.array([5.0]), np.array([[1.0, 0]]), 1.0, [False])
    assert np.array_equal(flt.P, before) and np.all(flt.x == 0)
    flt.update(np.array([50.0]), np.array([[1.0, 0]]), 1.0, [True])
    narrowed = flt.P[0, 0, 0]
    assert flt.open_plasticity(np.array([1.0, 0]))[0] and flt.P[0, 0, 0] == pytest.approx(narrowed + 1)


def test_invalid_space_rejected():
    with pytest.raises(ValueError):
        FaultSpace(("a",), (0.5,), (0.4,))
