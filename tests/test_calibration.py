import numpy as np

from medrank import calibration as cal


def synthetic(n=20000, seed=0, temp=1.0):
    """Labels drawn from sigmoid(z); logits returned scaled by `temp`
    (temp > 1 = overconfident model)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-1.5, 2.0, n)
    y = (rng.uniform(size=n) < cal.sigmoid(z)).astype(int)
    return z * temp, y


def test_perfect_calibration_small_ece():
    z, y = synthetic()
    ece, bins = cal.ece_sweep(cal.sigmoid(z), y)
    assert ece < 0.01
    assert bins >= 2


def test_overconfident_larger_ece_and_fixed_by_temperature():
    z, y = synthetic(temp=2.0)
    p = cal.sigmoid(z)
    assert cal.ece_sweep(p, y)[0] > 0.03
    t = cal.fit_temperature(z, y)
    assert abs(t - 2.0) < 0.1
    assert cal.ece_sweep(cal.sigmoid(z / t), y)[0] < 0.015


def test_temperature_keeps_ranking():
    z, y = synthetic(temp=2.0)
    t = cal.fit_temperature(z, y)
    assert np.array_equal(np.argsort(z), np.argsort(z / t))


def test_equal_mass_matches_manual():
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8])
    y = np.array([0, 0, 1, 0, 1, 1])
    # Two bins of three: confidences 0.2 and 0.6, label means 1/3 and 2/3.
    ece, _ = cal.ece_equal_mass(p, y, 2)
    assert np.isclose(ece, 0.5 * abs(0.2 - 1 / 3) + 0.5 * abs(0.6 - 2 / 3))


def test_known_constant_miscalibration():
    # Everyone predicted 0.3, true rate 0.1 -> ECE 0.2 for any binning.
    y = np.r_[np.ones(100), np.zeros(900)]
    p = np.full(1000, 0.3)
    assert np.isclose(cal.ece_equal_width(p, y), 0.2)
    assert np.isclose(cal.ece_sweep(p, y)[0], 0.2)


def test_prevalence_weights_hit_target():
    y = np.r_[np.ones(10), np.zeros(90)]
    w = cal.prevalence_weights(y, 0.3)
    assert np.isclose((w * y).sum() / w.sum(), 0.3)


def test_brier_nll_basic():
    assert cal.brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    assert cal.nll(np.array([0.5]), np.array([1])) == np.log(2)
