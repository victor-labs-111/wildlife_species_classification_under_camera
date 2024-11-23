import math

import numpy as np
import pytest

from camshift.selective import accept, aurc, coverage_risk, risk_coverage_curve, threshold_for_coverage


def test_eighty_of_hundred_example():
    # 100 images, 80 accepted, 4 of the accepted are wrong
    accepted = np.zeros(100, bool)
    accepted[:80] = True
    correct = np.ones(100, bool)
    correct[:4] = False        # wrong and accepted
    correct[90:95] = False     # wrong but sent to review, must not count
    r = coverage_risk(correct, accepted)
    assert r["coverage"] == pytest.approx(0.80)
    assert r["selective_risk"] == pytest.approx(0.05)
    assert r["wrong_accepted"] == 4
    assert r["residual_error"] == pytest.approx(0.04)


def test_nothing_accepted_risk_is_undefined():
    r = coverage_risk(np.array([True, False, True]), np.zeros(3, bool))
    assert r["coverage"] == 0.0
    assert r["accepted"] == 0
    assert r["selective_risk"] is None
    assert r["residual_error"] == 0.0


def test_everything_accepted_is_plain_error():
    correct = np.array([1, 1, 0, 1, 0], bool)
    r = coverage_risk(correct, np.ones(5, bool))
    assert r["coverage"] == 1.0
    assert r["selective_risk"] == pytest.approx(0.4)


def test_empty_input():
    r = coverage_risk(np.array([], bool), np.array([], bool))
    assert math.isnan(r["coverage"])
    assert r["selective_risk"] is None


def test_shape_mismatch():
    with pytest.raises(ValueError):
        coverage_risk(np.ones(3, bool), np.ones(4, bool))


def test_threshold_hits_target_coverage():
    conf = np.linspace(0.01, 1.0, 100)
    t = threshold_for_coverage(conf, 0.8)
    assert accept(conf, t).mean() == pytest.approx(0.8)


def test_threshold_zero_target_accepts_nothing():
    conf = np.random.default_rng(0).random(50)
    t = threshold_for_coverage(conf, 0.0)
    assert t == math.inf
    assert accept(conf, t).sum() == 0


def test_threshold_full_target_accepts_all():
    conf = np.random.default_rng(1).random(50)
    assert accept(conf, threshold_for_coverage(conf, 1.0)).all()


def test_threshold_with_ties_never_undershoots():
    conf = np.array([0.9, 0.9, 0.9, 0.5, 0.5])
    t = threshold_for_coverage(conf, 0.4)
    assert accept(conf, t).mean() >= 0.4


def test_bad_target():
    with pytest.raises(ValueError):
        threshold_for_coverage(np.ones(3), 1.5)


def test_risk_coverage_curve():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, False, True, True])
    cov, risk = risk_coverage_curve(conf, correct)
    np.testing.assert_allclose(cov, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [0.0, 0.5, 1 / 3, 0.25])
    assert aurc(conf, correct) == pytest.approx(np.mean([0.0, 0.5, 1 / 3, 0.25]))


def test_curve_end_matches_coverage_risk():
    rng = np.random.default_rng(2)
    conf, correct = rng.random(200), rng.random(200) > 0.3
    t = threshold_for_coverage(conf, 0.6)
    r = coverage_risk(correct, accept(conf, t))
    cov, risk = risk_coverage_curve(conf, correct)
    k = r["accepted"]
    assert cov[k - 1] == pytest.approx(r["coverage"])
    assert risk[k - 1] == pytest.approx(r["selective_risk"])
