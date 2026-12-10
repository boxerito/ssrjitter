"""Phase lapses as a mixture (row "Lapses (mixture)" of Table S1 of the preprint). Simulation only, no data.

A fraction p of the epochs has a uniformly random phase; the rest have no jitter. Groups of 46 persons, K = 148 epochs,
SNR k = 0.23 for everyone, circular Gaussian noise of known power N = 1, R = 200 replicates. With ρ_m = E cos(mφ):
σ²_circ = −2 ln ρ1 = −2 ln(1 − p), whereas T → −½ ln ρ2 = −½ ln(1 − p) and D → −ln(ρ2/ρ1²) = ln(1 − p) < 0.

Random numbers: numpy.random.default_rng(20261209), one stream for the four values of p (0 is a control), in this order.

    python lapse_mixture.py
"""

import numpy as np

import ssrjitter as sj

SEED = 20261209
K, K_SNR, N_PERSONS, R = 148, 0.23, 46, 200
P_VALUES = (0.0, 0.05, 0.10, 0.20)


def block(rng, p, sigma=0.0):
    lapse = rng.random(K) < p
    phi = rng.normal(0.0, sigma, K)                     # drawn even when sigma = 0, to keep the stream of the preprint
    phi[lapse] = rng.uniform(-np.pi, np.pi, lapse.sum())
    return np.sqrt(K_SNR) * np.exp(1j * phi) + sj.complex_noise(rng, K, 1.0)


def estimate(rng, p):
    """Mean over replicates of the group T and D (moments averaged over persons, N = 1 known)."""
    T, D = np.empty(R), np.empty(R)
    for r in range(R):
        m = sj.moments(np.stack([block(rng, p) for _ in range(N_PERSONS)]))
        T[r] = sj.sigma2_T(*(m[q].mean() for q in ("P", "C", "VY")), 1.0)["s2T"]
        D[r] = sj.sigma2_D(m["VY"], m["VX"], m["C"])
    return float(T.mean()), float(D.mean())


def main():
    rng = np.random.default_rng(SEED)
    print(f"{'p':>5s}{'sigma2_circ':>13s}{'T':>9s}{'T theory':>10s}{'D':>9s}{'D theory':>10s}")
    for p in P_VALUES:
        T, D = estimate(rng, p)
        print(f"{p:5.2f}{-2 * np.log(1 - p):13.3f}{T:+9.3f}{-0.5 * np.log(1 - p):10.3f}{D:+9.3f}{np.log(1 - p):+10.3f}")


if __name__ == "__main__":
    main()
