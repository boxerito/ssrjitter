"""Per-block measures on complex Fourier coefficients.

Conventions: ``z`` is an array of shape (..., K) with the complex coefficient at the stimulus frequency bin for K
epochs of one block, in temporal order; ``noise`` is a sequence of arrays of the same shape with the coefficients of
neighbouring frequency bins (no response) for the same epochs. Coefficients may be in any unit (e.g. µV); the measures
below are either dimensionless or in that unit squared.
"""

import numpy as np
from scipy import stats

__all__ = ["epoch_times", "ppc", "hotelling_p", "rayleigh_p", "remove_drift", "L_stat", "moments", "DRIFT_GRID_PPM"]

DRIFT_GRID_PPM = np.arange(-300.0, 300.0 + 1e-9, 2.0)


def epoch_times(K, start=2.0, step=1.0):
    """Centred times (s) of K consecutive epochs: start + step·j, minus their mean."""
    t = start + step * np.arange(K)
    return t - t.mean()


def ppc(z):
    """Pairwise phase consistency of the phases of z (..., K): (|Σ u|² − K)/(K(K − 1)), u = z/|z|. Unbiased for PLV²."""
    K = z.shape[-1]
    u = z / np.abs(z)
    return (np.abs(u.sum(axis=-1)) ** 2 - K) / (K * (K - 1))


def hotelling_p(z):
    """p value of the one-sample Hotelling T² test (H0: mean 0) on (Re, Im) of z (..., K), with F(2, K − 2)."""
    K = z.shape[-1]
    x, y = z.real.astype(float), z.imag.astype(float)
    mx, my = x.mean(-1), y.mean(-1)
    sxx = ((x - mx[..., None]) ** 2).sum(-1) / (K - 1)
    syy = ((y - my[..., None]) ** 2).sum(-1) / (K - 1)
    sxy = ((x - mx[..., None]) * (y - my[..., None])).sum(-1) / (K - 1)
    det = sxx * syy - sxy ** 2
    t2 = K * (syy * mx ** 2 - 2 * sxy * mx * my + sxx * my ** 2) / det
    return stats.f.sf((K - 2) / (2 * (K - 1)) * t2, 2, K - 2)


def rayleigh_p(z):
    """p value of the Rayleigh test on the phases of z (..., K) (Zar's approximation)."""
    K = z.shape[-1]
    Rn = np.abs((z / np.abs(z)).sum(axis=-1)).astype(float)
    return np.minimum(1.0, np.exp(np.sqrt(1 + 4 * K + 4 * (K ** 2 - Rn ** 2)) - (1 + 2 * K)))


def remove_drift(z, f, t=None, grid_ppm=DRIFT_GRID_PPM):
    """Circular-linear regression of the phase on time: finds the frequency error ε (ppm) that maximises
    |Σ z·exp(−2πi f ε t)| on ``grid_ppm`` (parabolic refinement between grid points) and removes the ramp.

    z: (..., K); f: stimulus frequency (Hz); t: centred epoch times (s), default ``epoch_times(K)``. The computation keeps
    the precision of z (complex64 or complex128). Returns (z without the ramp, ε in ppm)."""
    t = epoch_times(z.shape[-1]) if t is None else np.asarray(t, float)
    cdt = np.complex64 if np.asarray(z).dtype == np.complex64 else np.complex128     # keep the precision of the input
    E = np.exp(-2j * np.pi * f * np.outer(t, grid_ppm * 1e-6)).astype(cdt)
    R = np.abs(z @ E)
    g = np.clip(R.argmax(axis=-1), 1, len(grid_ppm) - 2)
    y0, y1, y2 = (np.take_along_axis(R, (g + d)[..., None], -1)[..., 0] for d in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    off = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1), 0.0)
    eps = grid_ppm[g] + np.clip(off, -1, 1) * (grid_ppm[1] - grid_ppm[0])
    return z * np.exp(-2j * np.pi * f * eps[..., None] * 1e-6 * t).astype(cdt), eps


def L_stat(z):
    """L = ln(var_t/var_r): log ratio of the tangential to the radial variance of the coefficients around their mean
    phase (sample variances, ddof = 1). Dimensionless. Returns (L, var_t, var_r)."""
    w = z * np.exp(-1j * np.angle(z.mean(axis=-1, keepdims=True)))
    vt, vr = w.imag.var(axis=-1, ddof=1), w.real.var(axis=-1, ddof=1)
    return np.log(vt / vr), vt, vr


def moments(z, noise=None):
    """Moments of one block (or of arrays of blocks, last axis = epochs), as used by the T and D estimators.

    P = E|Z|²; C = (|ΣZ|² − Σ|Z|²)/(K(K − 1)) (unbiased |E Z|²); after rotating by the mean phase, VY and VX are the
    sample variances (ddof = 1) of the tangential and radial components; N = mean power of the neighbouring bins
    (average over bins of E|ε|²), or nan if ``noise`` is None. All in the unit of z squared, computed in double
    precision whatever the precision of the input."""
    z = np.asarray(z, dtype=np.complex128)
    K = z.shape[-1]
    p2 = np.abs(z) ** 2
    w = z * np.exp(-1j * np.angle(z.mean(axis=-1, keepdims=True)))
    out = {"K": K, "P": p2.mean(axis=-1), "C": (np.abs(z.sum(axis=-1)) ** 2 - p2.sum(axis=-1)) / (K * (K - 1)),
           "VY": w.imag.var(axis=-1, ddof=1), "VX": w.real.var(axis=-1, ddof=1)}
    out["N"] = (np.mean([(np.abs(np.asarray(v, np.complex128)) ** 2).mean(axis=-1) for v in noise], axis=0) if noise is not None
                else np.full(np.shape(out["P"]), np.nan))
    return out
