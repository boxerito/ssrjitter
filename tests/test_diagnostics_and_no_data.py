"""Diagnostics of the noise reference, the jitter shapes, and a guard that the package neither contains nor reads data."""

import re
from pathlib import Path

import numpy as np
import pytest

import ssrjitter as sj

PAQUETE = Path(sj.__file__).resolve().parent


def test_circularity_null_rejects_at_5_percent():
    rng = np.random.default_rng(1)
    rej = [sj.circularity(z) > sj.circularity_null_p95(z, rng, 500) for z in sj.complex_noise(rng, (600, 120), 1.0)]
    assert 0.02 < np.mean(rej) < 0.09


def test_circularity_detects_a_line():
    rng = np.random.default_rng(2)
    z = rng.standard_normal(200) * np.exp(0.7j) + 0.1 * sj.complex_noise(rng, 200, 1.0)
    assert sj.circularity(z) > sj.circularity_null_p95(z, rng, 500)


def test_axis_random_and_aligned():
    rng = np.random.default_rng(3)
    ang = rng.uniform(-np.pi, np.pi, 60)
    assert sj.axis_rayleigh(ang)[1] > 0.01
    assert sj.axis_rayleigh(rng.normal(0.3, 0.2, 60))[1] < 1e-6
    z = np.exp(0.4j) * np.ones(100)
    noise = [rng.standard_normal(100) * np.exp(1.1j)]                 # noise on a line at 1.1 rad
    assert sj.two_delta(z, noise) == pytest.approx(2 * 1.1 - 2 * 0.4)


@pytest.mark.parametrize("dist", ["normal", "von_mises", "laplace", "arc"])
def test_jitter_shapes_have_the_requested_circular_variance(dist):
    rng = np.random.default_rng(4)
    d = sj.jitter(rng, dist, 0.6, 400_000)
    assert -2 * np.log(np.abs(np.exp(1j * d).mean())) == pytest.approx(0.36, abs=0.01)


def test_package_has_no_data_paths_or_file_reads():
    """No paths to data, no BIDS, no file reading in the package source."""
    prohibido = re.compile(r"(?i)([a-z]:[\\/])|\bbids\b|datos|read_csv|np\.load|open\(|read_raw|participants")
    for f in PAQUETE.glob("*.py"):
        for i, linea in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            assert not prohibido.search(linea), f"{f.name}:{i}"
    assert not [p for p in PAQUETE.iterdir() if p.suffix not in (".py",) and p.name != "__pycache__"]
