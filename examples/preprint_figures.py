"""Simulation figures of the ssrjitter preprint (Figs. 1–4), with the common style of all its figures.

Everything here is simulated: no data are read. Figures 1 and 2 accept optional values (jitter and SNR) supplied by
the user; without them, they use illustrative values.

    python preprint_figures.py [output_dir]          # default: ./figures

Requires matplotlib (pip install ssrjitter[figures]).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ssrjitter as sj  # noqa: E402

SEED = 20261130
MM = 1 / 25.4
WIDTH = {1: 88 * MM, 2: 180 * MM}                 # one and two columns (journal sizes, inches)
# Okabe–Ito palette (colour-blind safe)
C = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
     "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F", "light": "#BBBBBB"}
GROUP = {"low SNR": C["vermillion"], "high SNR": C["blue"]}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
        "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "lines.linewidth": 1.2, "axes.unicode_minus": True, "pdf.fonttype": 42,
        "savefig.dpi": 300, "figure.dpi": 150})
    return plt


def fmt(x, d=2, sign=False):
    """Number with point decimal and typographic minus."""
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−")


def panel_label(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")


def save(fig, outdir, name):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    return [outdir / f"{name}.{ext}" for ext in ("png", "pdf")]


# ---------------------------------------------------------------------------------------------------------------------
def fig1(outdir, measured=None, name="fig1_cloud_vs_circle"):
    """The coefficient cloud (what L looks at) and its projection on the unit circle (what the PLV measures), for noise
    only, jitter only, jitter with high SNR and jitter at a low SNR (illustrative values, or ``measured`` = (k, sigma, label))."""
    plt = style()
    rng = np.random.default_rng(SEED)
    k_m, s_m, lab = measured if measured is not None else (0.15, 0.40, "low SNR")
    cases = [("Noise only", 1.0, 0.0), ("Jitter only", np.inf, 0.40), ("Jitter + noise,\nhigh SNR", 8.0, 0.40),
             (f"Jitter + noise,\n{lab}", k_m, s_m)]
    fig, ax = plt.subplots(2, 4, figsize=(WIDTH[2], 0.5 * WIDTH[2]))
    out = []
    for j, (tit, k, s) in enumerate(cases):
        n = 3000
        jit = rng.normal(0, s, n) if s > 0 else np.zeros(n)
        z = np.exp(1j * jit) + (sj.complex_noise(rng, n, 1 / k) if np.isfinite(k) else 0)
        m = z.mean()
        zr = z * np.exp(-1j * np.angle(m))
        L = float(sj.L_stat(z)[0])
        a = ax[0, j]
        a.scatter(zr.real, zr.imag, s=1, c=C["grey"], alpha=0.25, lw=0, rasterized=True)
        a.axhline(0, color=C["light"], lw=0.5)
        a.axvline(0, color=C["light"], lw=0.5)
        a.annotate("", xy=(abs(m), 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=C["vermillion"], lw=1.4))
        h = 3.2 * np.sqrt(1 / (2 * k)) + 0.2 if np.isfinite(k) else 0.3          # half-width of the cloud
        y = max(h, 1.15)
        x0 = min(-0.3, abs(m) - h)
        a.set_xlim(x0, x0 + 2 * y)
        a.set_ylim(-y, y)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(tit)
        a.text(0.97, 0.03, f"L = {fmt(L, 2, True)}", ha="right", transform=a.transAxes)
        b = ax[1, j]
        u = zr / np.abs(zr)
        th = np.linspace(0, 2 * np.pi, 300)
        b.plot(np.cos(th), np.sin(th), color=C["light"], lw=0.6)
        rr = 1 + rng.uniform(-0.03, 0.03, n)
        b.scatter(u.real * rr, u.imag * rr, s=1, c=C["grey"], alpha=0.2, lw=0, rasterized=True)
        c = u.mean()
        b.annotate("", xy=(c.real, c.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=C["blue"], lw=1.4))
        b.set_xlim(-1.25, 1.25)
        b.set_ylim(-1.25, 1.25)
        b.set_aspect("equal")
        b.set_xticks([])
        b.set_yticks([])
        fj, fr = np.exp(-s ** 2 / 2), (float(sj.plv_rice(k)) if np.isfinite(k) else 1.0)
        b.text(0.5, -0.1, f"PLV = {fmt(abs(c))} ≈ {fmt(fj)} × {fmt(fr)}", transform=b.transAxes, ha="center")
        out.append({"case": tit.replace("\n", " "), "k": k, "sigma": s, "L": L, "PLV": float(abs(c)), "jitter": fj, "noise": fr})
    ax[0, 0].set_ylabel("Complex plane: what L sees")
    ax[1, 0].set_ylabel("Unit circle: what the PLV sees")
    for j, a in enumerate(ax[0]):
        panel_label(a, "abcd"[j], -0.08)
    fig.text(0.5, -0.01, "PLV ≈ jitter factor exp(−σ²/2) × noise factor PLV_Rice(k). Red arrow: mean vector; blue arrow: "
             "PLV. Radial: direction of the mean vector; tangential: perpendicular to it. Simulation, 3000 epochs per panel.",
             ha="center", va="top", fontsize=6, color=C["grey"], wrap=True)
    fig.tight_layout(w_pad=0.3, h_pad=0.8)
    return save(fig, outdir, name), out


def fig2(outdir, points=None, name="fig2_factorisation"):
    """(a) The noise factor: exact Rice PLV against the Gaussian approximation; (b) θ on the (k, σ) plane, with
    optional measured points: a list of dicts {k, sigma, lo, hi, group, marker, label}."""
    plt = style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH[2], 0.38 * WIDTH[2]), gridspec_kw={"width_ratios": [1, 1.15]})
    k = np.logspace(-2, 2, 400)
    a.plot(k, sj.plv_rice(k), color=C["black"], lw=1.5, label="exact (Rice)")
    a.plot(k, np.exp(-1 / (4 * k)), color=C["blue"], ls="--", label="Gaussian: exp(−1/(4k))")
    a.plot(k[k < 1], np.sqrt(np.pi * k[k < 1]) / 2, color=C["orange"], ls=":", lw=1.5, label="low SNR: √(πk)/2")
    for p in points or []:
        a.axvline(p["k"], color=GROUP.get(p["group"], C["grey"]), lw=0.7, ls="-" if p["marker"] == "o" else "--")
    a.set_xscale("log")
    a.set_xlabel("Power SNR per epoch, k = A²/N")
    a.set_ylabel("PLV due to noise")
    a.set_ylim(0, 1.02)
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.08), handlelength=1.6)
    if points:
        a.text(0.02, 0.98, "vertical lines:\nk of the measured points\n(solid 39/41 Hz,\ndashed 38/42 Hz corr.)",
               transform=a.transAxes, va="top", ha="left", fontsize=5.6, color=C["grey"])
    panel_label(a, "a")
    kk, ss = np.logspace(-2, 2, 300), np.linspace(0.01, 1.5, 300)
    K, S = np.meshgrid(kk, ss)
    TH = S ** 2 / (S ** 2 - 2 * np.log(sj.plv_rice(K)))
    im = b.pcolormesh(K, S, TH, cmap="cividis", vmin=0, vmax=1, shading="auto", rasterized=True)
    cs = b.contour(K, S, TH, levels=[0.1, 0.5, 0.9], colors="white", linewidths=0.7)

    def sig_at(t, kx):
        return float(np.sqrt(t / (1 - t) * (-2 * np.log(sj.plv_rice(kx)))))
    for t_ in b.clabel(cs, fmt=lambda v: f"θ = {v:.1f}", fontsize=6, inline=False,
                       manual=[(kx, sig_at(t, kx)) for t, kx in ((0.1, 0.03), (0.5, 0.3), (0.9, 12.0))]):
        t_.set_rotation(0)
        t_.set_color("black")
        t_.set_bbox(dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    b.text(0.012, 0.2, "noise dominates", color="white", fontsize=6.5)
    b.text(10, 1.35, "jitter dominates", color="black", fontsize=6.5)
    for p in points or []:
        b.errorbar(p["k"], p["sigma"], yerr=[[p["sigma"] - p["lo"]], [p["hi"] - p["sigma"]]], fmt=p["marker"],
                   color=GROUP.get(p["group"], C["grey"]), ms=4, capsize=1.5, mec="white", mew=0.8, lw=0.9,
                   label=p.get("label"))
    if points:
        b.legend(frameon=True, framealpha=0.85, loc="lower right", fontsize=5.6)
    b.set_xscale("log")
    b.set_ylim(0, ss[-1])
    b.set_facecolor(im.cmap(0.0))
    b.set_xlabel("Power SNR per epoch, k = A²/N")
    b.set_ylabel("Phase jitter σ (rad)")
    cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.02)
    cb.set_label("θ = σ² / (−ln PPC)")
    panel_label(b, "b")
    fig.tight_layout()
    return save(fig, outdir, name)


def fig3(outdir, name="fig3_L_calibration"):
    """(a) L as a quadrupole: jitter elongates the cloud tangentially (L > 0), amplitude variability radially (L < 0);
    (b) the null bias of L against the PPC and K, with its calibration; (c) the calibrated null."""
    plt = style()
    rng = np.random.default_rng(SEED + 3)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH[2], 0.33 * WIDTH[2]))
    a = ax[0]
    n = 2500
    for (lab, zz, col, dx) in (
            ("jitter: L > 0", np.exp(1j * rng.normal(0, 0.5, n)) + sj.complex_noise(rng, n, 0.02), C["blue"], 0.0),
            ("amplitude: L < 0", (1 + 0.35 * rng.standard_normal(n)) + sj.complex_noise(rng, n, 0.02), C["vermillion"], 1.6)):
        a.scatter(zz.real + dx, zz.imag, s=1, c=col, alpha=0.25, lw=0, rasterized=True)
        a.text(1 + dx, -1.0, f"{lab}\nL = {fmt(float(sj.L_stat(zz)[0]), 2, True)}", ha="center", va="top", color=col, fontsize=6)
    a.set_aspect("equal")
    a.set_xlim(-0.2, 3.4)
    a.set_ylim(-1.5, 1.0)
    a.set_xticks([])
    a.set_yticks([])
    a.set_title("L = ln(var tangential / var radial)")
    panel_label(a, "a", -0.05)
    K_grid, ppc_grid = (80, 120, 160), tuple(np.geomspace(0.01, 0.5, 10))
    cal = sj.calibrate_L(40, K_grid, ppc_grid, 2000, rng)
    b = ax[1]
    cols = (C["sky"], C["blue"], C["black"])
    for K, col in zip(K_grid, cols):
        P_, L_ = [], []
        for q in np.geomspace(0.01, 0.5, 14):
            z = np.exp(1j * rng.uniform(0, 2 * np.pi, (3000, 1))) + sj.complex_noise(rng, (3000, K), 1 / q - 1)
            det = sj.hotelling_p(z) < 0.01
            zd, _ = sj.remove_drift(z, 40, np.arange(K) - (K - 1) / 2)
            P_.append(sj.ppc(zd)[det])
            L_.append(sj.L_stat(zd)[0][det])
        P_, L_ = np.concatenate(P_), np.concatenate(L_)
        edges = np.geomspace(0.02, 0.5, 13)                                   # bins of the observed PPC
        ib = np.digitize(P_, edges)
        pts = [(np.exp(np.mean(np.log(P_[ib == i]))), L_[ib == i].mean(), L_[ib == i].std() / np.sqrt((ib == i).sum()))
               for i in range(1, len(edges)) if (ib == i).sum() >= 200]
        pts = np.array(pts)
        b.errorbar(pts[:, 0], pts[:, 1], yerr=2 * pts[:, 2], fmt="o", color=col, ms=2.5, lw=0.7, capsize=1, label=f"K = {K}")
        pp = np.geomspace(0.02, 0.5, 100)
        b.plot(pp, cal.expected(K, pp)[0], color=col, lw=0.9)
    b.axhline(0, color=C["light"], lw=0.5)
    b.set_xscale("log")
    b.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
    b.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    b.minorticks_off()
    b.set_xlabel("Observed PPC of the block (bins; bars: ±2 SE)")
    b.set_ylabel("E[L] without jitter")
    b.set_title("Null bias of L and its calibration")
    b.legend(frameon=False)
    panel_label(b, "b")
    c = ax[2]
    zs, ex = [], []
    for K in (100, 140):
        for q in (0.03, 0.1, 0.3):
            z = np.exp(1j * rng.uniform(0, 2 * np.pi, (3000, 1))) + sj.complex_noise(rng, (3000, K), 1 / q - 1)
            det = sj.hotelling_p(z) < 0.01
            zd, _ = sj.remove_drift(z, 40, np.arange(K) - (K - 1) / 2)
            lc, sd = cal.correct(sj.L_stat(zd)[0], K, sj.ppc(zd))
            zs.append((lc / sd)[det])
    zs = np.concatenate(zs)
    c.hist(zs, bins=60, density=True, color=C["light"], edgecolor="none")
    x = np.linspace(-4, 4, 200)
    c.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=C["black"], lw=1)
    c.axvline(sj.Z95, color=C["vermillion"], lw=0.8, ls="--")
    frac = float(np.mean(zs > sj.Z95))
    c.text(sj.Z95 + 0.1, 0.35, f"{fmt(100 * frac, 1)} % above\n(nominal 5 %)", color=C["vermillion"], fontsize=6)
    c.set_xlabel("Calibrated L, L_c / sd")
    c.set_ylabel("Density")
    c.set_title("Calibrated null (independent blocks)")
    panel_label(c, "c")
    fig.tight_layout()
    return save(fig, outdir, name), {"frac_above_1645": frac, "n_blocks": int(len(zs))}


def fig4(outdir, name="fig4_moment_estimator", R=200, n=60, K=120):
    """The moment estimator in simulated groups: T recovers σ and CV_A whatever the amplitude variability; D recovers σ
    without amplitude variability; L, read through an L(σ) curve built without amplitude variability, is hidden by it."""
    plt = style()
    rng = np.random.default_rng(SEED + 4)
    ppc0 = rng.uniform(0.08, 0.4, n)
    t = np.arange(K, dtype=float)
    cal = sj.calibrate_L(40, (K,), tuple(np.geomspace(0.01, 0.6, 12)), 2000, rng)
    sig_grid = np.round(np.arange(0, 1.001, 0.05), 3)
    curve = sj.L_curve([(t, p) for p in ppc0], 40, sig_grid, cal, 100, rng)
    sigmas, cvs = (0.0, 0.3, 0.5, 0.7), (0.0, 0.2, 0.4)
    res = {}
    for s in sigmas:
        for cv in cvs:
            M = {k_: np.zeros((R, n)) for k_ in ("P", "C", "VY", "VX", "N", "Lc")}
            det = np.zeros((R, n), bool)
            for i in range(n):
                b = sj.simulate_block(rng, K, s, ppc0=ppc0[i], cv_amp=cv, n_rep=R)
                mo = sj.moments(b["z"], b["noise"])
                for k_ in ("P", "C", "VY", "VX", "N"):
                    M[k_][:, i] = mo[k_]
                det[:, i] = sj.hotelling_p(b["z"]) < 0.01
                zd, _ = sj.remove_drift(b["z"], 40, t - t.mean())
                M["Lc"][:, i] = cal.correct(sj.L_stat(zd)[0], K, sj.ppc(zd))[0]
            m = {k_: M[k_] / M["N"] for k_ in ("P", "C", "VY", "VX")}
            e = sj.sigma2_T(m["P"].mean(1), m["C"].mean(1), m["VY"].mean(1), np.ones(R))
            s2D = sj.sigma2_D(m["VY"], m["VX"], m["C"])
            with np.errstate(all="ignore"):
                Lg = np.nanmedian(np.where(det, M["Lc"], np.nan), axis=1)
            s2L = sj.sigma2_from_L(Lg, curve, sig_grid)
            res[(s, cv)] = {"T": e["s2T"], "cv2": e["cv2"], "D": s2D, "L": s2L}
    fig, ax2 = plt.subplots(2, 2, figsize=(WIDTH[2], 0.62 * WIDTH[2]), sharex=True)
    ax = [ax2[0, 0], ax2[1, 0], ax2[1, 1]]
    cols = dict(zip(cvs, (C["black"], C["blue"], C["vermillion"])))
    rt = lambda v: np.sqrt(np.maximum(np.nanmean(v), 0))     # noqa: E731
    a = ax2[0, 1]
    for cv in cvs:
        y = [rt(res[(s, cv)]["cv2"]) for s in sigmas]
        lo = [np.sqrt(max(np.nanpercentile(res[(s, cv)]["cv2"], 2.5), 0)) for s in sigmas]
        hi = [np.sqrt(max(np.nanpercentile(res[(s, cv)]["cv2"], 97.5), 0)) for s in sigmas]
        off = (cvs.index(cv) - 1) * 0.015
        a.errorbar(np.array(sigmas) + off, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt="o-", ms=2.5, lw=0.9,
                   capsize=1.5, color=cols[cv])
        a.axhline(cv, color=cols[cv], lw=0.6, ls="--")
    a.set_title("Estimator T: amplitude variability")
    a.set_ylabel("Estimated CV_A = √max(0, mean CV²)")
    panel_label(a, "b")
    for j, (key, tit) in enumerate((("T", "Estimator T: jitter"), ("D", "Estimator D: jitter"),
                                    ("L", "Estimator L: jitter (curve without amplitude variability)"))):
        a = ax[j]
        for cv in cvs:
            y = [rt(res[(s, cv)][key]) for s in sigmas]
            lo = [np.sqrt(max(np.nanpercentile(res[(s, cv)][key], 2.5), 0)) for s in sigmas]
            hi = [np.sqrt(max(np.nanpercentile(res[(s, cv)][key], 97.5), 0)) for s in sigmas]
            off = (cvs.index(cv) - 1) * 0.015
            a.errorbar(np.array(sigmas) + off, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt="o-", ms=2.5, lw=0.9,
                       capsize=1.5, color=cols[cv], label=f"CV_A = {fmt(cv, 1)}")
        a.plot([0, 0.75], [0, 0.75], color=C["light"], lw=0.6, ls="--")
        a.set_title(tit)
        a.set_ylabel("Estimated σ = √max(0, mean σ²) (rad)")
        panel_label(a, "acd"[j])
    for a in ax2[1]:
        a.set_xlabel("True σ (rad)")
    ax[0].legend(frameon=False, loc="upper left")
    fig.text(0.5, -0.02, f"Simulated groups of n = {n} persons, K = {K} epochs, block PPC uniform in 0.08–0.4, Gaussian "
             f"jitter, gamma amplitudes; {R} replicas per point. Bars: 2.5–97.5 percentiles of σ̂ across replicas (not a CI).",
             ha="center", va="top", fontsize=6, color=C["grey"])
    fig.tight_layout()
    summ = {f"s{s}_cv{cv}": {k_: float(np.nanmean(v)) for k_, v in r.items()} for (s, cv), r in res.items()}
    return save(fig, outdir, name), summ


def main(outdir="figures"):
    print(fig1(outdir)[0][0])
    print(fig2(outdir)[0])
    print(fig3(outdir)[0][0])
    print(fig4(outdir)[0][0])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "figures")
