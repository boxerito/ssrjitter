"""Phase-locking value of a Rice vector (Table 1 of the preprint). Simulation and closed forms only, no data.

For each power SNR k: a Monte Carlo PLV of Z = 1 + ε with circular Gaussian noise of power 1/k (10⁸ epochs per row), the
exact PLV_R(k), the three-term expansion for k ≪ 1, √(πk)/2·(1 − k/4 + k²/16) (shown for k ≤ 1), and the two
approximations 1 − 1/(4k) (shown for k ≥ 1) and exp(−1/(4k)). Three decimals, rounded half up; "---" where an approximation
does not apply.

Random numbers: numpy.random.SeedSequence(20261113, spawn_key=(79, 49)), one stream for the five rows, in chunks of 5·10⁶.

    python rice_table.py
"""

from decimal import ROUND_HALF_UP, Decimal

import numpy as np

import ssrjitter as sj

SEED, SPAWN_KEY = 20261113, (79, 49)
N_MC, CHUNK = 100_000_000, 5_000_000
K_VALUES = (0.05, 0.25, 1, 5, 20)
COLUMNS = ("Monte Carlo", "Exact", "k<<1 (three terms)", "1 - 1/(4k)", "exp(-1/(4k))")


def fmt(x):
    if x is None:
        return "---"
    return f"{Decimal(repr(round(float(x), 12))).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP):f}"


def table():
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=SPAWN_KEY))
    rows = {}
    for k in K_VALUES:
        s = 0j
        for _ in range(N_MC // CHUNK):
            z = 1 + sj.complex_noise(rng, CHUNK, 1 / k)
            s += np.sum(z / np.abs(z))
        rows[k] = [abs(s) / N_MC, sj.plv_rice(k),
                   np.sqrt(np.pi * k) / 2 * (1 - k / 4 + k ** 2 / 16) if k <= 1 else None,
                   1 - 1 / (4 * k) if k >= 1 else None, np.exp(-1 / (4 * k))]
    return rows


def main():
    print(f"{'k':>5s}" + "".join(f"{c:>20s}" for c in COLUMNS))
    for k, v in table().items():
        print(f"{k:>5}" + "".join(f"{fmt(x):>20s}" for x in v))


if __name__ == "__main__":
    main()
