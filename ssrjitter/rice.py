"""Phase-locking of a Rice vector and its inverse.

A steady-state response measured in one epoch is modelled as Z = A·exp(i(φ0 + δ)) + ε, with ε circular complex Gaussian
noise of power N = E|ε|². The per-epoch power signal-to-noise ratio is k = A²/N (dimensionless).

Without phase jitter (δ = 0), the phase of Z follows the phase distribution of a Rice vector, whose phase-locking value
is exactly

    PLV_Rice(k) = √(πk)/2 · exp(−k/2) · [I0(k/2) + I1(k/2)].

With a Gaussian (wrapped normal) jitter of variance σ², independent of the noise, PLV = exp(−σ²/2)·PLV_Rice(k), so the
pairwise phase consistency (PPC, an unbiased estimator of PLV²) factorises as PPC = exp(−σ²)·PLV_Rice(k)².
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ive

__all__ = ["plv_rice", "ppc_rice", "k_from_ppc", "noise_power"]

_LOG_K_MIN, _LOG_K_MAX = np.log(1e-8), np.log(1e8)


def plv_rice(k):
    """Exact PLV of the phase of a Rice vector with power SNR k = A²/N (array-like, k ≥ 0). Dimensionless."""
    k = np.asarray(k, dtype=float)
    return np.sqrt(np.pi * k) / 2 * (ive(0, k / 2) + ive(1, k / 2))


def ppc_rice(k):
    """Expected PPC (= PLV²) of the phase of a Rice vector with power SNR k. Dimensionless."""
    return plv_rice(k) ** 2


def _k_scalar(q):
    return float(np.exp(brentq(lambda lk: ppc_rice(np.exp(lk)) - q, _LOG_K_MIN, _LOG_K_MAX, xtol=1e-12)))


def k_from_ppc(ppc, sigma2=0.0):
    """Power SNR k that, with a Gaussian jitter of variance sigma2 (rad²), gives the PPC ``ppc``:
    PLV_Rice(k)² = ppc·exp(sigma2). Returns inf where ppc·exp(sigma2) ≥ 1 (everything is jitter) and nan where it is
    ≤ 0. Scalars or arrays (broadcast)."""
    q = np.asarray(ppc, dtype=float) * np.exp(np.asarray(sigma2, dtype=float))
    out = np.full(q.shape, np.nan)
    it = np.nditer(q, flags=["multi_index"])
    for v in it:
        v = float(v)
        if v >= 1:
            out[it.multi_index] = np.inf
        elif v > ppc_rice(np.exp(_LOG_K_MIN)) and v < ppc_rice(np.exp(_LOG_K_MAX)):
            out[it.multi_index] = _k_scalar(v)
    return out if out.ndim else float(out)


def noise_power(ppc, sigma2=0.0):
    """Noise power N (for a response amplitude A = 1) that, together with a jitter of variance sigma2, gives exactly
    the PPC ``ppc``: N = 1/k_from_ppc(ppc, sigma2). Returns 1e-9 when ppc·exp(sigma2) ≥ 1 − 1e-9 (no room for
    noise)."""
    q = float(ppc) * np.exp(float(sigma2))
    return 1e-9 if q >= 1 - 1e-9 else 1.0 / _k_scalar(q)
