"""Recovery of σ by T and D in simulated groups, invariance of T to amplitude variability, and the bootstrap."""

import numpy as np
import pytest

import ssrjitter as sj


def _group(rng, n, K, sigma, cv, ppc0=0.3):
    rows = []
    for _ in range(n):
        b = sj.simulate_block(rng, K, sigma, ppc0=ppc0, cv_amp=cv)
        rows.append(sj.moments(b["z"][0], b["noise"][:, 0]))
    return {k: np.array([r[k] for r in rows]) for k in ("P", "C", "VY", "VX", "N")}


def _replicas(seed, n, K, sigma, cv, R):
    rng = np.random.default_rng(seed)
    s2T, s2D = [], []
    for _ in range(R):
        m = _group(rng, n, K, sigma, cv)
        s2T.append(float(sj.group_T(m["P"], m["C"], m["VY"], m["N"])["s2T"]))
        s2D.append(float(sj.sigma2_D(m["VY"], m["VX"], m["C"], m["N"])))
    return np.array(s2T), np.array(s2D)


@pytest.mark.parametrize("sigma", [0.0, 0.3, 0.5, 0.7])
@pytest.mark.parametrize("n", [46, 69])
def test_T_and_D_recover_sigma(sigma, n):
    """The criterion of the original simulation: |bias of σ²| smaller than its SD across replicas."""
    s2T, s2D = _replicas(20 + int(10 * sigma) + n, n, 120, sigma, 0.0, R=60)
    for v in (s2T, s2D):
        v = v[np.isfinite(v)]
        assert abs(v.mean() - sigma ** 2) < v.std(ddof=1)


@pytest.mark.parametrize("cv", [0.2, 0.4])
def test_T_is_not_affected_by_amplitude_variability(cv):
    s2T0, _ = _replicas(31, 69, 120, 0.5, 0.0, R=60)
    s2T1, _ = _replicas(32, 69, 120, 0.5, cv, R=60)
    se = np.sqrt(s2T0.var(ddof=1) / len(s2T0) + s2T1.var(ddof=1) / len(s2T1))
    assert abs(s2T1.mean() - s2T0.mean()) < 4 * se


def test_sigma2_T_exact_on_population_moments():
    # population moments of the model: E|Z|² = E[A²] + N, |E Z|² = e^{−σ²}, Var(Y) = N/2 + E[A²](1 − e^{−2σ²})/2
    for s2 in (0.0, 0.1, 0.4):
        N, EA2 = 2.0, 1.0
        r = sj.sigma2_T(EA2 + N, np.exp(-s2), N / 2 + EA2 * (1 - np.exp(-2 * s2)) / 2, N)
        assert float(r["s2T"]) == pytest.approx(s2, abs=1e-12)
        assert float(r["cv2"]) == pytest.approx(0.0, abs=1e-12)


def test_group_T_bootstrap_shapes_and_idx():
    rng = np.random.default_rng(5)
    m = _group(rng, 40, 100, 0.4, 0.0)
    idx = rng.integers(0, 40, (300, 40))
    v = sj.group_T(m["P"], m["C"], m["VY"], m["N"], idx=idx)["s2T"]
    assert v.shape == (300,)
    lo, hi, vals = sj.bootstrap_ci(lambda i: sj.group_T(m["P"], m["C"], m["VY"], m["N"], idx=i)["s2T"], 40, idx=idx)
    assert np.array_equal(vals, v)
    assert lo < float(sj.group_T(m["P"], m["C"], m["VY"], m["N"])["s2T"]) < hi


def test_theta_and_ms():
    assert sj.theta(0.1, np.exp(-0.5)) == pytest.approx(0.2)
    assert sj.sigma_to_ms(2 * np.pi * 40 / 1000, 40) == pytest.approx(1.0)
