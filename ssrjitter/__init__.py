"""ssrjitter — phase jitter in steady-state responses.

Separates the phase inconsistency of a steady-state response (e.g. the 40 Hz auditory steady-state response) into
additive noise and trial-to-trial phase jitter, from complex Fourier coefficients per epoch. The package contains no
data: all tests and examples use simulated data.
"""

from .calibration import LCalibration, calibrate_L
from .contrast import Z95, L_curve, L_expected, contrast_curve, sigma2_from_L, sigma_from_L
from .diagnostics import axis_rayleigh, circularity, circularity_null_p95, two_delta
from .estimators import bootstrap_ci, factorize, group_T, sigma2_D, sigma2_T, sigma_to_ms, theta
from .measures import L_stat, epoch_times, hotelling_p, moments, ppc, rayleigh_p, remove_drift
from .rice import k_from_ppc, noise_power, plv_rice, ppc_rice
from .simulate import complex_noise, jitter, simulate_block

__version__ = "0.1.0"

__all__ = [
    "LCalibration", "calibrate_L", "Z95", "L_curve", "L_expected", "contrast_curve", "sigma2_from_L", "sigma_from_L",
    "axis_rayleigh", "circularity", "circularity_null_p95", "two_delta", "bootstrap_ci", "factorize", "group_T",
    "sigma2_D", "sigma2_T", "sigma_to_ms", "theta", "L_stat", "epoch_times", "hotelling_p", "moments", "ppc",
    "rayleigh_p", "remove_drift", "k_from_ppc", "noise_power", "plv_rice", "ppc_rice", "complex_noise", "jitter",
    "simulate_block",
]
