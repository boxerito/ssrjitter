"""Calibration of the null distribution of L.

Without jitter or amplitude variability, L = ln(var_t/var_r) is not exactly 0 in a finite block: it is biased by the
estimation of the mean phase (which shrinks the radial variance) and by the drift removal. The bias and spread depend
on the number of epochs K and on the observed PPC. They are calibrated by simulation (a constant response plus circular
Gaussian noise, blocks detected by Hotelling's T²), fitting

    E[L]·(K − 1)   and   Var[L]·(K − 1)

as cubic polynomials in x = ln(clip(PPC, 1e-3, 0.95)). The corrected value is L_c = L − E[L | K, PPC], and its null
standard deviation is √Var[L | K, PPC].
"""

import numpy as np

from .measures import L_stat, hotelling_p, ppc, remove_drift

__all__ = ["LCalibration", "calibrate_L"]

PPC_CLIP = (1e-3, 0.95)


def _x(p):
    return np.log(np.clip(p, *PPC_CLIP))


def _base(x, degree):
    return np.vander(np.ravel(x), degree + 1, increasing=True)


class LCalibration:
    """Calibration of L at one stimulus frequency. ``mean`` and ``var`` are the polynomial coefficients (increasing
    powers of x) of E[L]·(K − 1) and Var[L]·(K − 1)."""

    def __init__(self, mean, var, n_blocks=None):
        self.mean = np.asarray(mean, float)
        self.var = np.asarray(var, float)
        self.degree = len(self.mean) - 1
        self.n_blocks = n_blocks

    def expected(self, K, p):
        """(E[L], sd[L]) under the null for blocks with K epochs and observed PPC p (arrays broadcast)."""
        B = _base(_x(p), self.degree)
        shape = np.shape(p)
        mu = (B @ self.mean).reshape(shape) / (np.asarray(K) - 1)
        var = np.clip((B @ self.var).reshape(shape), 1e-6, None) / (np.asarray(K) - 1)
        return mu, np.sqrt(var)

    def correct(self, L, K, p):
        """(L_c, sd): L minus its null expectation, and the null standard deviation."""
        mu, sd = self.expected(K, p)
        return np.asarray(L) - mu, sd

    def to_dict(self):
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "n_blocks": self.n_blocks}

    @classmethod
    def from_dict(cls, d):
        """Inverse of ``to_dict``."""
        return cls(d["mean"], d["var"], d.get("n_blocks"))


def calibrate_L(f, K_grid, ppc_grid, n_blocks, rng, alpha_det=0.01, degree=3, drift_grid_ppm=None):
    """Simulate ``n_blocks`` null blocks for every (K, PPC) cell, keep those detected by Hotelling's T² at
    ``alpha_det``, remove the drift and fit the calibration. The PPC grid sets the noise power N = 1/PPC − 1 (A = 1);
    the fit uses the PPC observed after drift removal.

    f: stimulus frequency (Hz); rng: numpy Generator. Returns an LCalibration."""
    kw = {} if drift_grid_ppm is None else {"grid_ppm": drift_grid_ppm}
    rows = []
    for K in K_grid:
        t = np.arange(K, dtype=float) - (K - 1) / 2
        for p0 in ppc_grid:
            N = 1 / p0 - 1
            phi = rng.uniform(0, 2 * np.pi, (n_blocks, 1))
            noise = (rng.standard_normal((n_blocks, K)) + 1j * rng.standard_normal((n_blocks, K))) * np.sqrt(N / 2)
            z = np.exp(1j * phi) + noise
            det = hotelling_p(z) < alpha_det
            zd, _ = remove_drift(z, f, t, **kw)
            L = L_stat(zd)[0]
            rows.append(np.column_stack([np.full(det.sum(), K), ppc(zd)[det], L[det]]))
    D = np.vstack(rows)
    K, x, L = D[:, 0], _x(D[:, 1]), D[:, 2]
    B = _base(x, degree)
    cm = np.linalg.lstsq(B, L * (K - 1), rcond=None)[0]
    mu = B @ cm / (K - 1)
    cv = np.linalg.lstsq(B, (L - mu) ** 2 * (K - 1), rcond=None)[0]
    return LCalibration(cm, cv, int(len(L)))
