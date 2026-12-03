"""Diagnostics of the noise reference used by the T estimator.

* Circularity (isotropy) of the noise in a neighboring bin: |E ε²|/E|ε|² (after centering), compared with a null that
  keeps the real magnitude of every epoch and draws the phase at random (so heavy tails do not count as anisotropy).
* The axis of the anisotropy relative to the response: 2Δ = arg(pseudo-covariance of the noise) − 2·arg(mean response),
  one angle per block; a Rayleigh test across persons checks that the axis is random with respect to the response. If
  it is, anisotropy adds dispersion to the group T estimate but no bias.
"""

import numpy as np

from .measures import rayleigh_p

__all__ = ["circularity", "circularity_null_p95", "two_delta", "axis_rayleigh"]


def circularity(z):
    """|E z²|/E|z|² of z (..., K) after removing its mean. 0 for circular noise, 1 for noise on a line."""
    zc = z - z.mean(axis=-1, keepdims=True)
    return np.abs((zc ** 2).mean(axis=-1)) / (np.abs(zc) ** 2).mean(axis=-1)


def circularity_null_p95(z, rng, n_null=2000):
    """95th percentile of the circularity of z (K,) under the phase null (real magnitudes, random phases, re-centered).
    A block rejects circularity at 5 % if circularity(z) > this value."""
    K = z.shape[-1]
    w = np.abs(z)[None, :] * np.exp(1j * rng.uniform(0, 2 * np.pi, (n_null, K)))
    return float(np.percentile(circularity(w), 95))


def two_delta(z_resp, noise):
    """2Δ (rad) of one block: arg(mean over bins of the centered pseudo-covariance of the noise) − 2·arg(mean response).
    z_resp: (K,) response coefficients (drift already removed); noise: sequence of (K,) arrays."""
    pc = np.mean([((v - v.mean()) ** 2).mean() for v in noise])
    return float(np.angle(pc) - 2 * np.angle(np.mean(z_resp)))


def axis_rayleigh(angles):
    """Rayleigh test of the angles 2Δ across blocks: returns (R, p)."""
    e = np.exp(1j * np.asarray(angles, float))
    return float(np.abs(e.mean())), float(rayleigh_p(e))
