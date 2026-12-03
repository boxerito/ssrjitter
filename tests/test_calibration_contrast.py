"""The null of L after calibration, a known case of the contrast curve, drift removal and the detection tests."""

import numpy as np
import pytest
from scipy import stats

import ssrjitter as sj

K_GRID = (80, 120, 160)
PPC_GRID = tuple(np.round(np.geomspace(0.01, 0.5, 8), 4))


@pytest.fixture(scope="module")
def cal():
    return sj.calibrate_L(40, K_GRID, PPC_GRID, 1500, np.random.default_rng(101))


def _null_blocks(rng, n, K, ppc0):
    z = np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 1))) + sj.complex_noise(rng, (n, K), 1 / ppc0 - 1)
    return z


def test_calibrated_null_of_L(cal):
    """Independent null blocks (no jitter): the corrected L has mean 0 and 5 % above 1.645·sd."""
    rng = np.random.default_rng(202)
    Lc_all, exc = [], []
    for K in (100, 140):
        for p0 in (0.03, 0.1, 0.3):
            z = _null_blocks(rng, 4000, K, p0)
            det = sj.hotelling_p(z) < 0.01
            t = np.arange(K) - (K - 1) / 2
            zd, _ = sj.remove_drift(z, 40, t)
            lc, sd = cal.correct(sj.L_stat(zd)[0], K, sj.ppc(zd))
            Lc_all.append(lc[det])
            exc.append(lc[det] > sj.Z95 * sd[det])
    lc, ex = np.concatenate(Lc_all), np.concatenate(exc)
    assert abs(lc.mean()) < 3 * lc.std(ddof=1) / np.sqrt(len(lc))
    lo, hi = stats.binom.ppf([0.005, 0.995], len(ex), 0.05) / len(ex)
    assert lo <= ex.mean() <= hi


def test_contrast_curve_known_case(cal):
    """σ = 0: group L ≈ 0 and about 5 % of persons individually detected; the curve increases with σ."""
    rng = np.random.default_rng(303)
    templates = [(np.arange(K, dtype=float), p) for K, p in zip(rng.integers(90, 150, 50), rng.uniform(0.05, 0.4, 50))]
    r0 = sj.contrast_curve(templates, 40, 0.0, cal, 200, rng)
    assert abs(np.median(r0["L_group"])) < 0.03
    assert 0.02 < r0["frac_individual"].mean() < 0.08
    curve = sj.L_curve(templates, 40, [0.0, 0.3, 0.6, 0.9], cal, 60, rng)
    assert np.all(np.diff(curve) > 0)
    # σ recovered from the curve itself
    assert sj.sigma_from_L(curve[2], curve, [0.0, 0.3, 0.6, 0.9]) == pytest.approx(0.6)
    assert sj.sigma2_from_L(curve[0] - 0.01, curve, [0.0, 0.3, 0.6, 0.9]) < 0


def test_L_expected_large_K():
    """With K large, the median L of blocks with jitter matches the population value L_expected."""
    rng = np.random.default_rng(404)
    ppc0, th = 0.2, 0.5
    s2 = th * (-np.log(ppc0))
    N = np.exp(-s2) / ppc0 - 1
    z = np.exp(1j * rng.standard_normal((200, 20000)) * np.sqrt(s2)) + sj.complex_noise(rng, (200, 20000), N)
    assert np.median(sj.L_stat(z)[0]) == pytest.approx(float(sj.L_expected(th, ppc0)), abs=0.01)


def test_remove_drift_recovers_injected_drift():
    rng = np.random.default_rng(505)
    b = sj.simulate_block(rng, 150, 0.0, k=5.0, n_rep=200, drift_ppm=37.0, f=40.0)
    _, eps = sj.remove_drift(b["z"], 40.0, np.arange(150) - 74.5)
    assert abs(np.median(eps) - 37.0) < 2.0


def test_detection_p_values_uniform_under_null():
    rng = np.random.default_rng(606)
    z = sj.complex_noise(rng, (3000, 100), 1.0)
    for p in (sj.hotelling_p(z), sj.rayleigh_p(z)):
        assert stats.kstest(p, "uniform").pvalue > 0.001


def test_same_seed_same_result():
    a = sj.simulate_block(np.random.default_rng(7), 50, 0.4, ppc0=0.2, cv_amp=0.3)
    b = sj.simulate_block(np.random.default_rng(7), 50, 0.4, ppc0=0.2, cv_amp=0.3)
    assert np.array_equal(a["z"], b["z"]) and np.array_equal(a["noise"], b["noise"])


def test_calibration_round_trip(cal):
    c2 = sj.LCalibration.from_dict(cal.to_dict())
    assert np.array_equal(c2.expected(100, 0.2)[0], cal.expected(100, 0.2)[0])
