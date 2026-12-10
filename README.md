# ssrjitter

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24782285.svg)](https://doi.org/10.5281/zenodo.24782285)

Phase jitter in steady-state responses (SSR), such as the 40 Hz auditory steady-state response.

The phase consistency of an SSR across epochs (PLV, or its unbiased squared version, the PPC) mixes two things:
additive noise, which blurs the phase of each epoch, and trial-to-trial phase jitter of the response itself.
`ssrjitter` separates them from the complex Fourier coefficients of each epoch:

- **The exact factorization.** With Gaussian jitter of variance σ², PPC = exp(−σ²)·PLV_Rice(k)², where k = A²/N is the
  per-epoch power signal-to-noise ratio and PLV_Rice is the exact phase-locking of a Rice vector. θ = σ²/(−ln PPC) is
  the share of the phase inconsistency explained by jitter.
- **Three estimators of σ:**
  - **T**, from the tangential variance and a noise reference taken from neighboring frequency bins. It is robust to
    amplitude variability.
  - **D**, from the difference between tangential and radial variance. It needs no noise reference, but it is
    biased by amplitude variability.
  - **L** = ln(var_t/var_r), with a calibrated null; a simulated L(σ) curve translates a group L into σ, and
  contrast curves give the power to detect a given σ.
- **A simulator** of blocks with jitter (several shapes), amplitude variability, noise and clock drift. It also gives
  contrast curves that show what a group or a single person would show for a given σ.
- **Diagnostics of the noise reference:** circularity, and the axis of the anisotropy relative to the response.

The package contains **no data**. All tests and examples use simulated data.

## Installation

```
pip install git+https://github.com/boxerito/ssrjitter
```

The core only needs numpy and scipy. From a local copy of the repository, `pip install .[figures]` adds matplotlib (for the
examples) and `pip install .[test]` adds pytest.

## Input

For each block, an array `z` of shape `(K,)` (or `(..., K)`) holds the complex Fourier coefficients at the stimulus
frequency, one per epoch, in temporal order. A list `noise` holds the coefficients of neighboring bins (e.g. f ± 1 Hz)
for the same epochs. With 1-s epochs, bin b is b Hz.

Units:
- coefficients in any unit (e.g. µV);
- times in s, frequencies in Hz, clock drift in ppm;
- σ in rad (`sigma_to_ms` converts it to ms at a given frequency);
- k, PPC, PLV, L and θ are dimensionless.

## Minimal example

```python
import numpy as np
import ssrjitter as sj

rng = np.random.default_rng(1)
# 60 persons, 120 epochs each, true jitter σ = 0.5 rad, PPC of the block 0.3
blocks = [sj.simulate_block(rng, K=120, sigma=0.5, ppc0=0.3) for _ in range(60)]
m = [sj.moments(b["z"][0], b["noise"][:, 0]) for b in blocks]
P, C, VY, VX, N = (np.array([x[k] for x in m]) for k in ("P", "C", "VY", "VX", "N"))

s2T = sj.group_T(P, C, VY, N)["s2T"]          # σ² by T
s2D = sj.sigma2_D(VY, VX, C, N)               # σ² by D
print(np.sqrt(s2T), np.sqrt(s2D))             # ≈ 0.5
lo, hi, _ = sj.bootstrap_ci(lambda i: sj.group_T(P, C, VY, N, idx=i)["s2T"], n=60, B=2000, rng=rng)
```

## Reproducing the preprint simulations

Each example uses only the package and simulated data, and prints its table with the seed and size stated in its docstring:

| Example | Generates |
|---|---|
| `examples/rice_table.py` | Table 1: PLV of a Rice vector (Monte Carlo, exact, three-term expansion, 1 − 1/(4k), exp(−1/(4k))) |
| `examples/compare_methods.py` | Table 2: comparison with phase-locking inversions (ignore noise, ratio, Gaussian, exact Rice) and T and D |
| `examples/lapse_mixture.py` | Table S1, row "Lapses (mixture)": σ²_circ, T and D with a fraction p of random-phase epochs |
| `examples/preprint_figures.py` | The simulation figures (needs matplotlib: `pip install .[figures]`) |

## Tests

```
pytest
```

## How to cite

Fernández Guerrero, A. (2026). *ssrjitter: phase jitter in steady-state responses* (version 0.1.1) [Computer software].
https://doi.org/10.5281/zenodo.24782285 (concept DOI, all versions).

The citation metadata is in `CITATION.cff`. A preprint describing the method is in preparation.

## Acknowledgements

The method was developed in collaboration with the Leeduca group of the University of Málaga (led by Juan Luis Luque), within
the NEUROLECTIA project (DGP_PIDI_2024_02085), funded by the Junta de Andalucía and FEDER.

## License

BSD 3-Clause (see `LICENSE`).
