"""Contrast curves: what a group (or one person) of real blocks would show for a given amount of jitter.

A *template* is one real block described only by its epoch times t (s) and its observed PPC; the user supplies them
(the package contains none). For each replica, persons are drawn with replacement from the templates; each drawn block
is simulated with the template's K and t, a unit response with jitter, and noise set so that, with the exact Rice
relation, the PPC equals the template's. The block then goes through the same chain as the data: detection (Hotelling
T²), drift removal, L and its calibration.

Three modes: ``"fixed"`` adds a jitter σ = x (rad) to every template, with the noise of the template without jitter
(the PPC drops); ``"keep_ppc"`` adds σ = x and lowers the noise so that the PPC stays the template's (the convention of
the L(σ) curve); ``"share"`` sets θ = x, i.e. σ² = x·(−ln PPC) for each template, also keeping the template's PPC.

L can be measured on a segment of the block (``segment`` = (start, end) in s, on the template's time axis): the drift is
removed on the whole block, and L and its calibration use only the epochs of the segment.
"""

import numpy as np

from .measures import L_stat, hotelling_p, ppc, remove_drift
from .rice import noise_power
from .simulate import complex_noise

__all__ = ["contrast_curve", "L_curve", "sigma_from_L", "sigma2_from_L", "L_expected", "Z95"]

Z95 = 1.6448536269514722


def contrast_curve(templates, f, x, cal, R, rng, mode="fixed", alpha_det=0.01, noise=None, segment=None):
    """R replicas of a group of n = len(templates) persons.

    noise: None for Gaussian noise, or a callable ``noise(rng, u, M, K, N)`` returning an (M, K) complex array of noise
    for template u (e.g. the user's own resampled real noise). Returns a dict of (R,) arrays: ``L_group`` (median over
    detected blocks of the corrected L), ``frac_individual`` (fraction of persons with a detected block and
    L_c > 1.645·sd), ``ppc_group`` (median PPC) and ``frac_detected``."""
    n = len(templates)
    idx = rng.integers(0, n, (R, n))
    Lc = np.full((R, n), np.nan)
    ind = np.zeros((R, n), bool)
    pp = np.full((R, n), np.nan)
    dd = np.zeros((R, n), bool)
    for u, (t, ppc0) in enumerate(templates):
        pos = np.argwhere(idx == u)
        if not len(pos):
            continue
        t = np.asarray(t, float)
        M, K = len(pos), len(t)
        if mode == "fixed":
            sg, N = x, noise_power(ppc0, 0.0)
        elif mode == "keep_ppc":
            sg, N = x, noise_power(ppc0, x ** 2)
        elif mode == "share":
            s2 = x * (-np.log(ppc0))
            sg, N = np.sqrt(s2), noise_power(ppc0, s2)
        else:
            raise ValueError(mode)
        delta = rng.standard_normal((M, K)) * sg
        e = complex_noise(rng, (M, K), N) if noise is None else noise(rng, u, M, K, N)
        z = np.exp(1j * (rng.uniform(0, 2 * np.pi, (M, 1)) + delta)) + e
        det = hotelling_p(z) < alpha_det
        zd, _ = remove_drift(z, f, t - t.mean())
        if segment is not None:
            zd = zd[:, (t >= segment[0]) & (t < segment[1])]
        L = L_stat(zd)[0]
        lc, sd = cal.correct(L, zd.shape[-1], ppc(zd))
        Lc[pos[:, 0], pos[:, 1]] = np.where(det, lc, np.nan)
        ind[pos[:, 0], pos[:, 1]] = det & (lc > Z95 * sd)
        pp[pos[:, 0], pos[:, 1]] = ppc(z)
        dd[pos[:, 0], pos[:, 1]] = det
    with np.errstate(all="ignore"):
        return {"L_group": np.nanmedian(Lc, axis=1), "frac_individual": ind.mean(axis=1),
                "ppc_group": np.nanmedian(pp, axis=1), "frac_detected": dd.mean(axis=1)}


def L_curve(templates, f, sigma_grid, cal, R, rng, mode="keep_ppc", **kw):
    """Median over replicas of the group median corrected L, for each σ of ``sigma_grid`` (by default with the PPC of
    each template kept, the convention of the L(σ) curve)."""
    return np.array([float(np.nanmedian(contrast_curve(templates, f, float(s), cal, R, rng, mode=mode, **kw)["L_group"]))
                     for s in sigma_grid])


def sigma_from_L(L, curve, sigma_grid):
    """σ (rad) that gives the group L on the increasing part of the curve; 0 if L ≤ L(σ = 0)."""
    sigma_grid = np.asarray(sigma_grid, float)
    j = int(np.argmax(curve))
    c = np.maximum.accumulate(np.asarray(curve)[:j + 1])
    L = np.asarray(L, float)
    return np.where(L <= c[0], 0.0, np.interp(L, c, sigma_grid[:j + 1]))


def sigma2_from_L(L, curve, sigma_grid, linear_up_to=0.3):
    """σ² (rad², signed, not truncated) from the group L: interpolation in σ² on the increasing part of the curve and,
    below L(σ = 0), linear extrapolation with the straight line fitted to the points with σ ≤ ``linear_up_to``
    (near 0, L is linear in σ²)."""
    sigma_grid = np.asarray(sigma_grid, float)
    s2 = sigma_grid ** 2
    curve = np.asarray(curve, float)
    j = int(np.argmax(curve))
    c = np.maximum.accumulate(curve[:j + 1])
    m = sigma_grid <= linear_up_to + 1e-9
    slope, icpt = np.polyfit(s2[m], curve[m], 1)
    L = np.asarray(L, float)
    out = np.interp(L, c, s2[:j + 1])
    with np.errstate(all="ignore"):
        return np.where(L < c[0], (L - icpt) / slope, out)


def L_expected(theta, ppc0, c=0.0):
    """Population L (no estimation error) when the jitter explains a share θ of −ln PPC, with amplitude CV c (noise
    set with the Gaussian-ratio convention N = exp(−σ²)/PPC − (1 + c²))."""
    ppc0 = np.clip(ppc0, 2e-3, 0.9)
    s2 = theta * (-np.log(ppc0))
    N = np.exp(-s2) / ppc0 - (1 + c ** 2)
    vt = (1 + c ** 2) * (1 - np.exp(-2 * s2)) / 2 + N / 2
    vr = (1 + c ** 2) * (1 + np.exp(-2 * s2)) / 2 - np.exp(-s2) + N / 2
    return np.log(vt / vr)
