"""Score calibration against Monte Carlo and closed forms (no GPU needed)."""
import numpy as np
import pytest
from scipy import stats

from octodrift import noise


def test_sigma_round_trip():
    s = np.array([0.5, 3.0, 8.0, 20.0, 40.0])
    assert noise.sigma_from_logp(stats.norm.logsf(s)) == pytest.approx(s, rel=1e-9)


def test_gamma_tail_matches_scipy():
    z = np.array([1.0, 5.0, 10.0, 15.0])
    want = stats.gamma.logsf(100 + 10 * z, 100)
    assert noise.gamma_logsf(z, 100.0) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("shape", [60.0, 400.0])
def test_burst_calibration(shape):
    rng = np.random.default_rng(0)
    n = 1_000_000
    s = np.zeros(n)
    for _ in range(16):
        s += noise.burst_value((rng.gamma(shape, size=n) - shape) / np.sqrt(shape))
    s = np.sort(s / 4)
    for p in (1e-2, 1e-3, 1e-4):
        want = stats.norm.isf(p)
        assert float(noise.burst_map(shape)(s[-int(p * n)])) == pytest.approx(want, abs=0.06)
