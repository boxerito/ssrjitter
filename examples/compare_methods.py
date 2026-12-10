"""Comparison with existing approaches (Table 2 of the preprint). Simulation only, no data.

Groups of n = 60 persons, K = 148 epochs, wrapped-normal jitter, circular Gaussian noise, per-person SNR k ~ U(0.1, 0.5),
noise reference from two neighbouring bins with the same noise power, R = 300 replicates per condition.

Estimators of the group jitter variance (rad²):
  ignore noise : −ln(mean PPC)
  ratio        : −ln(mean PPC / mean[k̂/(1 + k̂)])
  Gaussian     : −ln(mean PPC / mean[exp(−1/(2k̂))])
  exact Rice   : −ln(mean PPC / mean[PLV_R(k̂)²])
  T, D         : the moment estimators of the package, with each person's moments divided by their own N̂
with k̂ = max((P − N̂)/N̂, 0.001) the per-person estimated SNR. The true value is σ²_circ = −2 ln|E exp(iφ)|, which equals σ²
except with lapses.

Random numbers: numpy.random.default_rng(20261209). The six conditions with fixed or variable amplitude run in one stream;
the two conditions that violate the assumptions of T (lapses and a noise excess) run in a second stream started from the
same seed. This is the order in which the preprint values were generated.

    python compare_methods.py
"""

import numpy as np

import ssrjitter as sj

SEED = 20261209
K, N_PERSONS, R = 148, 60, 300
METHODS = ("ignore noise", "ratio", "Gaussian", "exact Rice", "T", "D")


def run(rng, s2=0.0, cv_amp=0.0, lapse_p=0.0, delta=0.0):
    """One condition: R replicate groups. Returns the true σ²_circ and, per method, (mean, RMSE) over replicates."""
    shape = (R, N_PERSONS, K)
    k = rng.uniform(0.1, 0.5, (R, N_PERSONS, 1))
    if cv_amp > 0:                                      # gamma amplitudes with the same mean power E[A²] = k
        a = 1 / cv_amp ** 2
        A = np.sqrt(k) * rng.gamma(a, 1 / a, shape) / np.sqrt(1 + cv_amp ** 2)
    else:
        A = np.sqrt(k) * np.ones(shape)
    phi = sj.jitter(rng, "normal", np.sqrt(s2), shape) if s2 > 0 else np.zeros(shape)
    if lapse_p > 0:                                     # lapses: a fraction p of the epochs with a uniform phase
        lapse = rng.random(shape) < lapse_p
        phi[lapse] = rng.uniform(-np.pi, np.pi, lapse.sum())
    z = A * np.exp(1j * phi) + sj.complex_noise(rng, shape, 1.0 + delta)
    noise = [sj.complex_noise(rng, shape, 1.0), sj.complex_noise(rng, shape, 1.0)]
    m = sj.moments(z, noise)
    N = m["N"]
    k_hat = np.clip((m["P"] - N) / N, 1e-3, None)
    ppc = sj.ppc(z).mean(axis=-1)
    est = {"ignore noise": -np.log(ppc),
           "ratio": -np.log(ppc / np.mean(k_hat / (1 + k_hat), axis=-1)),
           "Gaussian": -np.log(ppc / np.mean(np.exp(-1 / (2 * k_hat)), axis=-1)),
           "exact Rice": -np.log(ppc / np.mean(sj.ppc_rice(k_hat), axis=-1)),
           "T": sj.sigma2_T(*(np.mean(m[q] / N, axis=-1) for q in ("P", "C", "VY")), 1.0)["s2T"],
           "D": sj.sigma2_D(m["VY"], m["VX"], m["C"], N=N)}
    true = s2 if lapse_p == 0 else -2 * np.log((1 - lapse_p) * np.exp(-s2 / 2))
    return true, {q: (float(np.mean(v)), float(np.sqrt(np.mean((v - true) ** 2)))) for q, v in est.items()}


def table():
    rows = []
    rng = np.random.default_rng(SEED)
    for cv in (0.0, 0.4):
        for s2 in (0.0, 0.06, 0.25):
            label = "Fixed amplitude" if cv == 0 else f"CV_A = {cv}"
            rows.append((label, *run(rng, s2=s2, cv_amp=cv)))
    rng = np.random.default_rng(SEED)
    rows.append(("Phase lapses, p = 0.10", *run(rng, lapse_p=0.10)))
    rows.append(("Noise excess, delta = 0.05", *run(rng, s2=0.06, delta=0.05)))
    return rows


def main():
    rows = table()
    print(f"{'Condition':<28s}{'True':>6s}" + "".join(f"{q:>16s}" for q in METHODS))
    for label, true, res in rows:
        print(f"{label:<28s}{true:6.2f}" + "".join(f"{res[q][0]:>9.2f} ({res[q][1]:.2f})" for q in METHODS))
    print("Entries: mean estimate (root-mean-square error) over", R, "replicates, rad².")


if __name__ == "__main__":
    main()
