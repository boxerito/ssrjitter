"""The Rice PLV, its inverse and the exact factorization PPC = exp(−σ²)·PLV_Rice(k)², against simulation."""

import numpy as np
import pytest

import ssrjitter as sj


def test_limits():
    k = 1e-6
    assert sj.plv_rice(k) == pytest.approx(np.sqrt(np.pi * k) / 2, rel=1e-5)
    k = 1e4
    assert sj.plv_rice(k) == pytest.approx(1 - 1 / (4 * k), rel=1e-7)


def test_inverse_round_trip():
    for k in (0.01, 0.3, 1.0, 5.0, 80.0):
        for s2 in (0.0, 0.1, 0.5):
            p = sj.ppc_rice(k) * np.exp(-s2)
            assert sj.k_from_ppc(p, s2) == pytest.approx(k, rel=1e-10)
    assert np.isinf(sj.k_from_ppc(0.9, 0.2))           # 0.9·e^0.2 > 1: no room for noise
    assert sj.noise_power(0.3) == pytest.approx(1 / sj.k_from_ppc(0.3), rel=1e-12)


@pytest.mark.parametrize("k", [0.1, 0.5, 2.0])
def test_rice_ppc_matches_simulation(k):
    rng = np.random.default_rng(11)
    n = 400_000
    z = 1 + sj.complex_noise(rng, n, 1 / k)
    u = z / np.abs(z)
    plv = np.abs(u.mean())
    se = np.sqrt((1 - plv ** 2) / (2 * n)) * 2       # generous standard error of the PLV
    assert abs(plv - sj.plv_rice(k)) < 4 * se


@pytest.mark.parametrize("k,sigma", [(0.3, 0.0), (0.3, 0.5), (2.0, 0.3), (2.0, 0.8), (10.0, 0.6)])
def test_factorization_exact(k, sigma):
    rng = np.random.default_rng(12)
    n = 400_000
    z = np.exp(1j * rng.standard_normal(n) * sigma) + sj.complex_noise(rng, n, 1 / k)
    plv = np.abs((z / np.abs(z)).mean())
    pred = np.exp(-sigma ** 2 / 2) * sj.plv_rice(k)
    assert abs(plv - pred) < 4 * np.sqrt(1 / (2 * n)) * 2
    kk, th = sj.factorize(pred ** 2, sigma ** 2)
    assert kk == pytest.approx(k, rel=1e-8)
    assert th == pytest.approx(sigma ** 2 / (-np.log(pred ** 2)), rel=1e-12)


def test_gaussian_approximation_differs_at_low_snr():
    # the Gaussian approximation PLV ≈ exp(−1/(4k)) is wrong at low SNR; the exact Rice value is what the package uses
    k = 0.2
    assert abs(np.exp(-1 / (4 * k)) - sj.plv_rice(k)) > 0.05
