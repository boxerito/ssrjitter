"""Group estimators of the phase jitter σ and the factorisation θ.

Model per epoch: Z = A·exp(i(φ0 + δ)) + ε, with δ ~ N(0, σ²) (wrapped), A random with E[A] = a and CV_A, and ε circular
Gaussian noise of power N, estimated from the neighbouring frequency bins.

* T (tangential variance): after rotating by the mean phase, Var(Y) = N/2 + E[A²]·(1 − exp(−2σ²))/2, with
  E[A²] = P − N, so σ²_T = −½·ln(1 − 2(Var(Y) − N/2)/(P − N)). Amplitude variability does not enter Var(Y).
* D (tangential minus radial): with a constant amplitude, Var(Y) − Var(X) = |E Z|²·(1 − exp(−σ²)), and the noise
  cancels. In its group form, σ²_D = −ln(1 − mean(VY − VX)/mean(C)), with C the unbiased |E Z|². It does not need N,
  but, unlike T, it is affected by amplitude variability.
* θ = σ²/(−ln PPC): the share of the phase inconsistency (−ln PPC) explained by the jitter; the rest, −ln PLV_Rice(k)²,
  is the noise.

Group versions follow the original analysis: the moments of each person are divided by that person's own noise power
N before averaging (the estimand is a σ weighted by each person's SNR); σ² keeps its sign (no truncation at 0) and
σ = √max(0, σ²) only for presentation.
"""

import numpy as np

from .rice import k_from_ppc

__all__ = ["sigma2_T", "group_T", "sigma2_D", "theta", "factorize", "bootstrap_ci", "sigma_to_ms"]


def sigma2_T(P, C, VY, N=1.0):
    """Estimators T and M and CV_A² from the moments (per person, or averaged over persons). Returns a dict with s2T, s2M,
    cv2 and EA2 (E[A²] = P − N); nan where a logarithm's argument is not positive."""
    with np.errstate(all="ignore"):
        EA2 = P - N
        argT = 1 - 2 * (VY - N / 2) / EA2
        s2T = np.where((EA2 > 0) & (argT > 0), -0.5 * np.log(argT), np.nan)
        s2M = np.where((EA2 > 0) & (C > 0), -np.log(C / EA2), np.nan)
        cv2 = EA2 / (C * np.exp(s2T)) - 1
    return {"s2T": s2T, "s2M": s2M, "cv2": cv2, "EA2": EA2}


def group_T(P, C, VY, N, idx=None, scale=1.0):
    """Group σ²_T with per-person normalisation by N. P, C, VY, N: arrays (n persons). ``idx`` (B, n) of bootstrap
    indices gives B resampled values; ``scale`` multiplies N (e.g. a correction of a distant noise reference; a scalar
    or, with idx, an array (B,)). Returns the dict of ``sigma2_T`` for the point estimate (idx None) or for each row."""
    m = {k: np.asarray(v, float) / np.asarray(N, float) for k, v in (("P", P), ("C", C), ("VY", VY))}
    if idx is None:
        return sigma2_T(*(m[k].mean() / scale for k in ("P", "C", "VY")), 1.0)
    s = np.broadcast_to(np.asarray(scale, float), (len(idx),))
    return sigma2_T(*(m[k][idx].mean(axis=1) / s for k in ("P", "C", "VY")), np.ones(len(idx)))


def sigma2_D(VY, VX, C, N=None):
    """Group σ²_D = −ln(1 − mean(VY − VX)/mean(C)) over the last axis (persons). With N, the moments are normalised by
    each person's N first (as in the original group estimator). nan where the argument is not positive."""
    VY, VX, C = (np.asarray(v, float) for v in (VY, VX, C))
    if N is not None:
        VY, VX, C = VY / N, VX / N, C / N
    with np.errstate(all="ignore"):
        a = 1 - (VY - VX).mean(axis=-1) / C.mean(axis=-1)
        return np.where(a > 0, -np.log(a), np.nan)


def theta(sigma2, ppc):
    """θ = σ²/(−ln PPC). With a group σ², use the group mean PPC of the same persons."""
    with np.errstate(all="ignore"):
        return np.asarray(sigma2, float) / (-np.log(np.asarray(ppc, float)))


def factorize(ppc, sigma2):
    """Factorisation of a PPC with jitter σ²: returns (k, θ), with k the power SNR such that
    PLV_Rice(k)²·exp(−σ²) = PPC."""
    return k_from_ppc(ppc, sigma2), theta(sigma2, ppc)


def bootstrap_ci(stat, n, B=2000, rng=None, idx=None, level=95.0):
    """Percentile bootstrap interval of ``stat(idx_row)`` over persons. Either pass ``idx`` (B, n) or a Generator
    ``rng`` (draws idx = rng.integers(0, n, (B, n))). ``stat`` may also be vectorised (accept the whole (B, n) array
    and return B values). Returns (low, high, values)."""
    if idx is None:
        idx = rng.integers(0, n, (B, n))
    try:
        vals = np.asarray(stat(idx), float)
        if vals.shape != (len(idx),):
            raise ValueError
    except (ValueError, TypeError, IndexError):
        vals = np.array([stat(i) for i in idx], float)
    a = (100 - level) / 2
    lo, hi = np.nanpercentile(vals, [a, 100 - a])
    return float(lo), float(hi), vals


def sigma_to_ms(sigma, f):
    """Phase jitter in rad at frequency f (Hz) expressed as a timing jitter in ms: 1000·σ/(2πf)."""
    return 1000 * np.asarray(sigma, float) / (2 * np.pi * f)
