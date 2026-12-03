"""Simulator of steady-state responses with phase jitter, amplitude variability and noise.

Z_j = A_j·exp(i(φ0 + δ_j)) + ε_j, j = 1..K, with φ0 uniform per block, δ_j the jitter (variance σ², several shapes),
A_j gamma-distributed with mean 1 and coefficient of variation ``cv_amp``, and ε_j circular complex Gaussian noise of
power N. By default N is set, with the exact Rice relation, so that the expected PPC of the block equals ``ppc0``
(``noise_power(ppc0, σ²)``); alternatively pass ``k`` (power SNR A²/N).
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ive

from .rice import noise_power

__all__ = ["jitter", "complex_noise", "simulate_block"]


def jitter(rng, dist, sigma, shape):
    """Phase jitter with circular variance −2·ln|E exp(iδ)| = σ²: 'normal' (wrapped normal), 'von_mises', 'laplace'
    (wrapped) or 'arc' (uniform on an arc). sigma in rad."""
    if dist == "normal":
        return rng.standard_normal(shape) * sigma
    if sigma == 0:
        return np.zeros(shape)
    rho = np.exp(-sigma ** 2 / 2)
    if dist == "von_mises":
        kap = brentq(lambda k: ive(1, k) / ive(0, k) - rho, 1e-6, 1e6)
        return rng.vonmises(0.0, kap, shape)
    if dist == "laplace":
        return rng.laplace(0.0, np.sqrt(1 / rho - 1), shape)              # E exp(iδ) = 1/(1 + b²)
    if dist == "arc":
        a = brentq(lambda x: np.sin(x) / x - rho, 1e-9, np.pi)
        return rng.uniform(-a, a, shape)
    raise ValueError(f"unknown jitter distribution: {dist}")


def complex_noise(rng, shape, N):
    """Circular complex Gaussian noise of power N (E|ε|² = N)."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * np.sqrt(N / 2)


def simulate_block(rng, K, sigma, ppc0=None, k=None, cv_amp=0.0, n_rep=1, n_noise_bins=2, dist="normal",
                   drift_ppm=0.0, f=40.0, t=None):
    """Simulate ``n_rep`` blocks of K epochs.

    sigma: jitter (rad); ppc0 or k: sets the noise (see module docstring); cv_amp: amplitude CV; n_noise_bins:
    number of neighboring bins with independent noise of the same power; drift_ppm: a frequency error that adds the
    phase ramp 2π f ε t (t: centered epoch times in s, default consecutive epochs).

    Returns a dict: z (n_rep, K), noise (n_noise_bins, n_rep, K) and N."""
    if (ppc0 is None) == (k is None):
        raise ValueError("give exactly one of ppc0 or k")
    N = noise_power(ppc0, sigma ** 2) if k is None else 1.0 / k
    A = rng.gamma(1 / cv_amp ** 2, cv_amp ** 2, (n_rep, K)) if cv_amp > 0 else np.ones((n_rep, K))
    phase = rng.uniform(0, 2 * np.pi, (n_rep, 1)) + jitter(rng, dist, sigma, (n_rep, K))
    if drift_ppm:
        tt = (np.arange(K) - (K - 1) / 2) if t is None else np.asarray(t, float)
        phase = phase + 2 * np.pi * f * drift_ppm * 1e-6 * tt
    z = A * np.exp(1j * phase) + complex_noise(rng, (n_rep, K), N)
    noise = np.stack([complex_noise(rng, (n_rep, K), N) for _ in range(n_noise_bins)])
    return {"z": z, "noise": noise, "N": N}
