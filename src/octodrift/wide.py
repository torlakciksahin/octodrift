"""Search a cadence for steady emission hundreds to thousands of fine channels wide (about 1-20 kHz).

Drift searches add power along tracks one or a few channels wide and subtract a smooth baseline, so
they are nearly blind to a modulated carrier. Here narrow signals are clipped out, the fine channels
are averaged into bins, every ON row is divided by the mean OFF spectrum (which removes the shape of
the receiver band), and boxes of many widths are compared with their neighbours along drifting
tracks. Swapping ON and OFF gives the false-event rate, as in the narrowband cadence search.

An event is an excess present only in the ON scans. Hydrogen, masers and satellites can cause one.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

import cupy as cp
import numpy as np

from .io import GpuLoader, Spectrogram
from .pipeline import drift_unit, pixel_shape

BIN = 64
WIDTHS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)       # in bins: 256 to 8,192 channels
WIDE = np.dtype([("channel", "f8"), ("drift", "f8"), ("width", "f4"), ("sigma", "f4"), ("excess", "f4"),
                 ("snr", "f4", (8,)), ("scatter", "f4"), ("control", "u1"), ("reason", "u1"),
                 ("background", "i4")])
REASONS = ("", "one OFF scan differs from the others", "strength changes between ON scans", "a few narrow lines",
           "strength changes during a scan", "also present in the OFF scans", "beside a dip")


@dataclass(frozen=True)
class WideConfig:
    threshold: float = 6.0
    clip: float = 5.0           # pixels this many sigma above the bin median are left out
    max_off: float = 3.5        # sigma of the largest excess or dip in one OFF scan ...
    off_ratio: float = 0.25     # ... unless it is below this fraction of the ON excess
    max_scatter: float = 3.5    # sigma-equivalent of the scatter between ON scans
    gain_scatter: float = 0.2   # change of strength allowed for a steady source
    in_off: float = 0.3         # largest excess or dip in the mean OFF spectrum, over the ON excess
    excess_noise: float = 1.25  # noise assumed by the checks, over the radiometer value (quiet bands: 1.2) ...
    most_noise: float = 2.0     # ... raised to the measured noise of the band, up to this
    local: int = 512            # bins over which the noise is measured, at least; 0: the whole window
    local_widths: int = 12      # the same in units of the box width


@lru_cache(maxsize=None)
def _module():
    return cp.RawModule(code="#define BIN %d\n" % BIN + r"""
// Mean of each bin of BIN channels without pixels far above the bin median.
extern "C" __global__ void clipped_bins(const float* __restrict__ x, int n, float top, float* __restrict__ out) {
    __shared__ float v[BIN], s[BIN];
    __shared__ int m[BIN];
    __shared__ float med;
    const int i = threadIdx.x, b = blockIdx.x, t = blockIdx.y;       // BIN threads
    v[i] = x[(size_t)t * n + (size_t)b * BIN + i];
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < BIN; ++j) rank += v[j] < v[i] || (v[j] == v[i] && j < i);
    if (rank == BIN / 2) med = v[i];
    __syncthreads();
    const bool ok = v[i] <= med * top;
    s[i] = ok ? v[i] : 0.f; m[i] = ok;
    __syncthreads();
    for (int h = BIN / 2; h > 0; h >>= 1) {
        if (i < h) { s[i] += s[i + h]; m[i] += m[i + h]; }
        __syncthreads();
    }
    if (i == 0) out[(size_t)t * (n / BIN) + b] = s[0] / m[0];
}""")


def bins(x, shape, clip=5.0):
    """Clipped bin means of one scan, each row divided by its median over the band."""
    x = cp.ascontiguousarray(x)
    n = x.shape[1] // BIN * BIN
    y = cp.empty((x.shape[0], n // BIN), "f4")
    _module().get_function("clipped_bins")((n // BIN, x.shape[0]), (BIN,), (
        x, np.int32(x.shape[1]), np.float32(1 + clip / np.sqrt(shape)), y))
    return y / cp.maximum(cp.median(y, axis=1, keepdims=True), 1e-30)


def _contrast(profile, w):
    """Box mean minus the mean of an equal box on either side (gap w/4), at every box start."""
    n, g = profile.shape[-1], max(1, w // 4)
    c = cp.concatenate([cp.zeros(profile.shape[:-1] + (1,), "f8"), cp.cumsum(profile, axis=-1, dtype="f8")], -1)
    box = (c[..., w:] - c[..., :-w]) / w                                   # box[i]: bins i..i+w
    k = n - 3 * w - 2 * g + 1                                              # starts with both sides inside
    mid = box[..., w + g:w + g + k]
    return mid - 0.5 * (box[..., :k] + box[..., 2 * (w + g):2 * (w + g) + k]), w + g


def _spread(z):
    return float(1.4826 * cp.median(cp.abs(z - cp.median(z))))


def _local_spread(c, size, gap):
    """Robust spread of the boxes near each box; c: [drift, box].

    Mean of a window of `size` boxes on either side, `gap` boxes away: a wide signal must not count
    as its own noise.
    """
    n = c.shape[1]
    if 2 * (size + gap) >= n:
        return cp.full(n, _spread(c), "f8")
    hop = size // 4
    starts = np.unique(np.append(np.arange(0, n - size, hop), n - size))
    step = max(1, size // 256)                                  # neighbouring boxes are nearly the same
    v = c[:, cp.asarray(starts)[:, None] + cp.arange(0, size, step)]
    v = v.transpose(1, 0, 2).reshape(len(starts), -1)
    v = 1.4826 * cp.median(cp.abs(v - cp.median(v, axis=1, keepdims=True)), axis=1)
    x, mid, off = cp.arange(n), cp.asarray(starts + size / 2), gap + size / 2
    left, right = cp.interp(x - off, mid, v), cp.interp(x + off, mid, v)
    left = cp.where(x < off + size / 2, right, left)            # no room on this side
    right = cp.where(x > n - off - size / 2, left, right)
    return (left + right) / 2


def _shifted(r, shifts):
    """Rows moved back by `shifts` bins and averaged."""
    n = r.shape[1]
    at = cp.arange(n)[None, :] + cp.asarray(shifts)[:, None]
    return cp.take_along_axis(r, cp.clip(at, 0, n - 1), axis=1).mean(0)


def _search(y, on, t, drifts, white, cfg):
    """y: [scan, row, bin]. Returns events of the scans marked `on` against the others."""
    off = np.flatnonzero(~on)
    ons = np.flatnonzero(on)
    n, tmid = y.shape[2], t[ons].mean()
    ref = cp.maximum(y[off].mean((0, 1)), 1e-6)
    r = y[ons] / ref - 1
    flat = r.reshape(-1, n)
    prof = cp.stack([_shifted(flat, np.rint(d * (t[ons].ravel() - tmid)).astype(int)) for d in drifts])
    best = []
    for w in WIDTHS:
        if 3 * w + 2 * max(1, w // 4) >= n:
            continue
        c, start = _contrast(prof, w)
        c -= cp.median(c, axis=1, keepdims=True)
        sd = max(white * np.sqrt(1 / len(ons) + 1 / len(off)) * np.sqrt(1.5 / w), _spread(c[len(drifts) // 2]))
        theory = white * np.sqrt(1 / len(ons) + 1 / len(off)) * np.sqrt(1.5 / w)
        if cfg.local:                                # noisier parts of the band need more
            few = c[::max(1, len(drifts) // 8)]
            sd = cp.maximum(sd, _local_spread(few, max(cfg.local, cfg.local_widths * w) // 2, 3 * w))
        else:
            sd = cp.full(c.shape[1], sd)
        top, at = c.max(0), c.argmax(0)              # best drift of every box
        i = cp.flatnonzero(top > cfg.threshold * sd)
        if len(i):
            sd = sd[i].get()
            top, at, i = top[i].get(), at[i].get(), i.get()
            best.append(np.stack([top / sd, i + start, np.full(len(i), w), at, top, sd / theory], 1))
    if not best:
        return np.empty(0, WIDE)
    best = np.concatenate(best)
    best = best[np.argsort(-best[:, 0])]
    yh = y[off].get()
    sums = ([_Sums(x) for x in r.get()], [_Sums(x) for x in yh],
            [_Sums(x / np.maximum(np.delete(yh, k, 0).mean((0, 1)), 1e-6)) if len(off) > 1 else None
             for k, x in enumerate(yh)])
    out = []
    while len(best):
        z, i, w, di, c, noise = best[0]
        e = np.zeros(1, WIDE)[0]
        e["channel"], e["drift"] = (i + w / 2) * BIN, drifts[int(di)] * BIN
        e["width"], e["sigma"], e["excess"] = w * BIN, z, c
        rel = np.clip(noise, cfg.excess_noise, cfg.most_noise)
        out.append(_measure(e, *sums, ons, off, t, tmid, int(i), int(w), drifts[int(di)], rel * white, cfg))
        gap = np.abs(best[:, 1] + best[:, 2] / 2 - i - w / 2)
        if out[-1]["reason"] == 0:          # a good event claims its whole neighbourhood
            gone = gap <= (best[:, 2] + w) / 2 + w / 2
        else:                               # a rejected one only boxes much like itself
            gone = (gap <= np.maximum(best[:, 2], w)) & (best[:, 2] <= 2 * w) & (best[:, 2] >= w / 2)
        best = best[~gone]
    return np.array(out, WIDE)


class _Sums:
    """Box means along drifting rows of one spectrogram, from running sums."""

    def __init__(self, x):
        self.x, self.rows = x, np.arange(len(x))
        self.c = np.zeros((x.shape[0], x.shape[1] + 1))
        np.cumsum(x, axis=1, dtype="f8", out=self.c[:, 1:])

    def mean(self, a, w):
        return (self.c[self.rows, a + w] - self.c[self.rows, a]) / w


def _measure(e, on_ratio, off_sums, off_ratio, ons, off, t, tmid, i, w, d, white, cfg):
    """Excess of every scan inside the box, and the reasons to distrust the event."""
    g, rows = max(1, w // 4), len(t[0])
    n = on_ratio[0].x.shape[1]
    one = white * np.sqrt(1.5 / w)                             # noise of the excess of one scan
    k = w + g                                                  # distance between box and side boxes

    def box(x, times):
        a = np.clip(i + np.rint(d * (times - tmid)).astype(int), k, n - k - w)
        side = x.mean(a - k, w), x.mean(a + k, w)
        base = 0.5 * (side[0] + side[1])
        return a, base.mean(), x.mean(a, w) - base, max(side[0].mean(), side[1].mean())

    def curved(x, times):
        """Excess over a baseline through two boxes on either side, which follows band curvature."""
        at = i + np.rint(d * (times - tmid)).astype(int)
        far = [x.mean(at + q, w).mean() if (at + q).min() >= 0 and (at + q).max() + w <= n else None
               for q in (0, -k, k, -2 * k, 2 * k)]
        if far[1] is None or far[2] is None:
            return 0.0
        near = (far[1] + far[2]) / 2
        base = near if far[3] is None or far[4] is None else (4 * near - (far[3] + far[4]) / 2) / 3
        return (far[0] - base) / base

    snr, amp, level, core, wobble, higher = np.zeros(8), [], 0.0, 0.0, 0.0, 0.0
    for s, x in zip(ons, on_ratio):
        a, base, each, side = box(x, t[s])
        v = np.take_along_axis(x.x, a[:, None] + np.arange(w), axis=1).mean(0, dtype="f8")
        higher += side / len(ons)
        amp.append(each.mean())
        snr[s] = amp[-1] / (one * np.sqrt(1 + 1 / len(off)))
        core, level = core + v / len(ons), level + base / len(ons)
        wobble += ((each - each.mean()) ** 2).sum()
    outside = False
    for s, x in zip(off, off_ratio):
        if x is None:
            snr[s] = np.nan                                    # nothing to compare a single OFF scan with
            continue
        a = box(x, t[s])[2].mean()
        snr[s] = a / (one * np.sqrt(1 + 1 / (len(off) - 1)))
        outside |= abs(snr[s]) > cfg.max_off and abs(a) > cfg.off_ratio * e["excess"]
    normal = lambda chi2, dof: (np.cbrt(chi2 / dof) - 1 + 2 / (9 * dof)) / np.sqrt(2 / (9 * dof))   # Wilson-Hilferty
    off_excess = np.mean([curved(x, t[s]) for s, x in zip(off, off_sums)])
    tol = 3 * one * np.sqrt(20 / 9 / 1.5 / len(off))           # noise of the curved baseline
    amp = np.array(amp)
    fade = (cfg.gain_scatter * amp.mean()) ** 2
    e["scatter"] = normal(((amp - amp.mean()) ** 2).sum() / (one ** 2 + fade), max(1, len(amp) - 1))
    wobble = normal(wobble / (rows * one ** 2 + fade), len(ons) * (rows - 1))
    # power concentrated in a few bins of the box is a group of lines, not a wide signal
    q = max(1, w // 8)
    trimmed = np.sort(core)[q:-q].mean() - level               # same number of bins off both ends
    e["snr"] = snr
    e["reason"] = (5 if abs(off_excess) > cfg.in_off * e["excess"] + tol
                   else 6 if core.mean() - higher < 0.5 * e["excess"] - 2 * one
                   else 1 if outside else 2 if e["scatter"] > cfg.max_scatter
                   else 3 if trimmed < 0.5 * e["excess"] - 2 * one else 4 if wobble > cfg.max_scatter else 0)
    return e


class WideSearch:
    """Wide search of one cadence, fed one coarse channel at a time."""

    def __init__(self, specs, on, max_drift, cfg):
        s0 = specs[0]
        self.specs, self.on, self.cfg, self.shape = specs, on, cfg, pixel_shape(s0)
        self.t = np.array([(s.tstart - s0.tstart) * 86400 / s0.tsamp + np.arange(s0.rows) for s in specs])
        self.core = min(s0.fine, 1 << 20)
        span = np.abs(self.t - self.t[on].mean()).max()
        top = max_drift / abs(drift_unit(s0)) / BIN
        k = int(np.ceil(top * span))
        self.drifts = np.linspace(-top, top, 2 * k + 1)
        self.white = 1 / np.sqrt(self.shape * BIN * s0.rows)       # relative noise of one bin of one scan
        # Load a margin on both sides, so that boxes and drifting signals can cross into it.
        self.pad = (int(np.ceil((1.25 * WIDTHS[-1] + top * span) * BIN / 2048)) * 2048
                    if s0.channels > self.core else 0)
        self.controlled = on.sum() == (~on).sum()
        self.found = []

    def window(self, j):
        """Channels needed to search coarse channel j."""
        return max(0, j * self.core - self.pad), min(self.specs[0].channels, (j + 1) * self.core + self.pad)

    def add(self, j, scans):
        """Search coarse channel j; `scans`: its window from every scan, as GPU arrays or an iterator."""
        y = cp.stack([bins(x, self.shape, self.cfg.clip) for x in scans])
        for c, lab in enumerate([self.on] + ([~self.on] if self.controlled else [])):
            e = _search(y, lab, self.t, self.drifts, self.white, self.cfg)
            e["channel"] += self.window(j)[0]
            e = e[(e["channel"] >= j * self.core) & (e["channel"] < (j + 1) * self.core)]
            e["control"] = c
            self.found.append(e)

    def result(self):
        """(events, control events or None)"""
        ev = np.concatenate(self.found) if self.found else np.empty(0, WIDE)
        ev = ev[np.argsort(-ev["sigma"])]
        ev, ctl = ev[ev["control"] == 0], ev[ev["control"] == 1]
        kept = np.sort(ctl["sigma"][ctl["reason"] == 0])
        ev["background"] = len(kept) - np.searchsorted(kept, ev["sigma"]) if self.controlled else -1
        return ev, ctl if self.controlled else None


def search_wide(paths, pattern=None, max_drift=4.0, config=None, coarse=None, loader=GpuLoader, **options):
    """Wide ON-only emission in a cadence. Returns (events, control events, scans).

    Without as many OFF as ON scans there is no control: it is None and `background` is -1.
    `cadence.search_cadence(..., wide=True)` does this and the narrow search in one pass."""
    specs = [p if hasattr(p, "rows") else Spectrogram(p) for p in paths]
    pattern = pattern or "ABACAD"[:len(specs)]
    on = np.array([c == pattern[0] for c in pattern])
    if on.all() or len(pattern) != len(specs) or len(specs) > 8:
        raise ValueError("the wide search needs 2 to 8 ON and OFF scans and one pattern letter per scan")
    if any(s.rows < 2 for s in specs):
        raise ValueError("the wide search needs scans of at least two rows")
    s0 = specs[0]
    if any((s.channels, s.fch1, s.foff, s.rows) != (s0.channels, s0.fch1, s0.foff, s0.rows) for s in specs):
        raise ValueError("the scans have different frequency axes or lengths")
    ws = WideSearch(specs, on, max_drift, replace(config or WideConfig(), **options))
    loaders = [loader(s, ws.core + 2 * ws.pad) for s in specs]
    device = cp.cuda.Device()

    def read(ld, j):
        with device:
            return ld.prepare(*ws.window(j))
    with ThreadPoolExecutor(len(specs)) as disk:                  # all scans at once
        for j in (range(-(-s0.channels // ws.core)) if coarse is None else coarse):
            ready = list(disk.map(lambda ld: read(ld, j), loaders))
            ws.add(j, (finish() for finish in ready))
    for ld in loaders:
        ld.close()
    return *ws.result(), specs
