"""Exact-enough noise statistics: map every score to a one-sided Gaussian-equivalent sigma.

Spectrogram pixels are averages of |FFT|^2, i.e. gamma distributed with shape
a = (mean/sigma)^2, not Gaussian. At 10 sigma that inflates false alarms by orders of magnitude
if ignored, so thresholds here are set in probability, not in raw S/N.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import special, stats

# Burst statistic: sum over rows of max(z - BURST_CUT, 0). It ignores rows without signal, matches
# the full on/off likelihood ratio in power and costs one max().
BURST_CUT = 2.2
LOGP_FLOOR = -300 * np.log(10)


def sigma_from_logp(logp):
    """One-sided Gaussian sigma for natural-log tail probability."""
    logp = np.asarray(logp, float)
    x = np.sqrt(np.maximum(-2 * logp, 0.0))
    x = np.where(logp < -5, x - np.log(np.maximum(x, 1) * np.sqrt(2 * np.pi)) / np.maximum(x, 1), 1.0)
    for _ in range(12):          # Newton on log survival function
        f = special.log_ndtr(-x) - logp
        slope = -np.exp(-0.5 * x * x - 0.5 * np.log(2 * np.pi) - special.log_ndtr(-x))
        x = x - f / slope
    return x


def rescale_trials(sigma, log2_ratio):
    """Significance after multiplying the tail probability by 2**log2_ratio (number or array)."""
    x = np.asarray(sigma, float)
    if not np.any(log2_ratio):
        return x
    lp = np.minimum(special.log_ndtr(-x) + log2_ratio * np.log(2), -1e-3)
    y = np.where(x > 30, x - log2_ratio * np.log(2) / np.maximum(x, 1), sigma_from_logp(lp))
    return np.where(np.equal(log2_ratio, 0), x, y)


def gamma_logsf(z, shape):
    """log P(Z > z) for a gamma variable standardised to zero mean and unit variance."""
    x = shape + np.asarray(z, float) * np.sqrt(shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log(special.gammaincc(shape, np.maximum(x, 1e-300)))
        # Laplace continued-fraction leading terms where gammaincc underflows
        tail = (shape - 1) * np.log(np.maximum(x, 1e-300)) - x - special.gammaln(shape) \
            - np.log(np.maximum(1 - (shape - 1) / np.maximum(x, 1e-300), 1e-6))
    return np.where(np.isfinite(lp) & (lp > -600), lp, tail)


def kernel_shape(pixel_shape, weights):
    """Gamma shape of a unit-norm weighted sum of independent gamma pixels (matches skewness)."""
    return pixel_shape / np.sum(np.abs(np.asarray(weights)) ** 3) ** 2


def burst_value(z):
    return (z - BURST_CUT).clip(0.0, None)          # NumPy or CuPy


class SigmaMap:
    """Monotone map score -> equivalent sigma, tabulated once per launch type."""

    def __init__(self, score, sigma, saturate):
        self.score, self.sigma, self.saturate = score, sigma, saturate

    def __call__(self, s):
        s = np.asarray(s, float)
        out = np.interp(s, self.score, self.sigma)
        if not self.saturate:       # keep ranking bright signals by S/N past the table end
            top = self.score[-1]
            out = np.where(s > top, self.sigma[-1] * s / top, out)
        return out

    def inverse(self, sigma):
        return float(np.interp(sigma, self.sigma, self.score))


@lru_cache(maxsize=256)
def linear_map(shape):
    z = np.concatenate([np.linspace(-3, 12, 600), np.geomspace(12.05, 400, 600)])
    lp = gamma_logsf(z, shape)
    ok = lp > LOGP_FLOOR
    return SigmaMap(z[ok], np.maximum.accumulate(sigma_from_logp(np.minimum(lp[ok], -1e-3))), False)


SCORES = np.concatenate([np.linspace(0, 40, 4001), np.geomspace(40.01, 1e6, 1000)])


def rescaled_map(source, log2_ratio):
    """Table of rescale_trials(source(score), log2_ratio); exact to about 1e-4 sigma, and much faster."""
    y = np.maximum.accumulate(rescale_trials(source(SCORES), log2_ratio))
    return lambda s: np.interp(s, SCORES, y)


@lru_cache(maxsize=1)
def _burst_table():
    with np.load(Path(__file__).with_name("burst_table.npz")) as t:
        return dict(t)


@lru_cache(maxsize=256)
def burst_map(row_shape):
    """Burst-score calibration, interpolated in gamma shape from the shipped table."""
    t = _burst_table()
    x = np.interp(np.log(row_shape), t["log_shape"], np.arange(len(t["log_shape"])))
    i = min(int(x), len(t["log_shape"]) - 2)
    w = x - i
    sigma = (1 - w) * t["sigma"][i] + w * t["sigma"][i + 1]
    ok = np.isfinite(sigma)
    return SigmaMap(t["score"][ok], sigma[ok], True)


def make_burst_table(path=None):
    """Regenerate burst_table.npz (run once; takes about a minute)."""
    shapes = np.geomspace(8, 2e5, 48)
    score = np.linspace(0, 14, 1200)
    out = []
    for a in shapes:
        m = burst_map_exact(a)
        out.append(np.interp(score, m.score, m.sigma, left=m.sigma[0], right=np.nan))
    np.savez_compressed(path or Path(__file__).with_name("burst_table.npz"), log_shape=np.log(shapes),
                        score=score.astype("f4"), sigma=np.array(out, "f4"))


def burst_map_exact(row_shape, rows=16, dv=0.01, steps=160):
    """Tail of sum_t burst(z_t) / sqrt(rows) for gamma noise, by exponentially tilted FFT."""
    dz = 0.002
    z = np.arange(-np.sqrt(row_shape), 60, dz)
    lpdf = stats.gamma.logpdf(row_shape + z * np.sqrt(row_shape), row_shape) + 0.5 * np.log(row_shape)
    v = burst_value(z)
    lo = v.min()
    bins = np.rint((v - lo) / dv).astype(int)
    n = 1 << int(np.ceil(np.log2(rows * (bins.max() + 1))))
    grid = np.arange(n) * dv + rows * lo
    sc, lps = [], []
    for theta in np.linspace(0.0, min(12.0, 0.85 * np.sqrt(row_shape)), steps):
        # tilt single-row law, convolve `rows` times, untilt
        w = np.nan_to_num(np.exp(lpdf + theta * (v - lo)), nan=0.0, posinf=0.0) * dz
        pm = np.bincount(bins, w)
        tot = pm.sum()
        conv = np.fft.irfft(np.fft.rfft(pm / tot, n) ** rows, n)
        mean = np.sum(np.arange(len(pm)) * pm) / tot * rows
        i = int(mean)
        j = np.arange(i, min(n, i + 40000))
        dens = np.maximum(conv[j], 0) * np.exp(-theta * dv * (j - i))
        lps.append(rows * np.log(tot) - theta * dv * i + np.log(dens.sum()))
        sc.append(grid[i] / np.sqrt(rows))
    sc, lps = np.array(sc), np.array(lps)
    order = np.argsort(sc)
    sc, lps = sc[order], np.minimum.accumulate(lps[order])
    ok = np.isfinite(lps) & (lps > LOGP_FLOOR)
    sg = np.maximum.accumulate(sigma_from_logp(np.minimum(lps[ok], -1e-3)))
    return SigmaMap(sc[ok], sg, True)
