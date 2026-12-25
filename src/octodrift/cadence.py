"""Joint ON/OFF cadence search.

Standard pipelines search each scan alone and keep signals that pass the threshold in every ON
scan. Here the ON scans are summed along tracks (frequency, drift, acceleration) before
thresholding, which lowers the detectable flux by up to sqrt(number of ON scans), and the OFF
scans are measured along the same track.
"""
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

import cupy as cp
import numpy as np

from . import bank, noise
from .io import GpuLoader, Spectrogram, load_stream
from .pipeline import drift_unit, pixel_shape
from .search import CELL, HERE, HIT, TRACK, KINDS, Config, Searcher, _common, _search_module, covering

EVENT = np.dtype([("channel", "f8"), ("drift", "f8"), ("accel", "f8"), ("width", "f4"),
                  ("sigma", "f4"), ("snr", "f4", (8,)), ("weakest_on", "f4"), ("off", "f4"),
                  ("rest", "f4"), ("source", "u1"), ("control", "u1"), ("off_gap", "f4"), ("crowd", "f4"), ("steady", "f4"), ("duty", "f4"), ("switch", "f4"), ("fade", "f4"), ("off_joint", "f4"), ("off_level", "f4"), ("scatter", "f4"),
                  ("comb", "f4"), ("comb_on", "f4"), ("comb_off", "f4"), ("comb_ratio", "f4"),
                  ("reason", "u1"), ("group", "i4"), ("background", "i4")])
REASONS = ("", "not drifting", "similar signal in an OFF scan", "strength jumps between ON scans",
           "switches on or off during a scan", "faint in the OFF scans together",
           "no stronger than the scatter of parallel tracks", "one line of a comb that the OFF scans show too",
           "listed as a steady signal", "among many other signals")
SEEN = 8
VARIABLE = (3, 4)       # reasons that a scintillating source can also trigger
EARTH = 8.24e-15        # peak drift acceleration from Earth's spin over frequency: w^3 R / c, s^-2
PAD = 1 << 15
GROUP_REACH = 1 << 17   # channels over which events with one common drift count as one transmitter
PULSE_CAP = 12.0        # S/N that one row can add to a pulsed signal: one bright row does not make one
CROWD = 1024            # channels either side of an event in which other hits are counted


@dataclass(frozen=True)
class CadenceConfig:
    threshold: float = 8.0          # joint ON significance (Gaussian sigma)
    scan_threshold: float = 8.0     # single-scan significance for bright hits
    max_accel: float = None         # Hz/s^2; default 1.5 x the Earth-rotation maximum
    min_scan: float = 1.5           # every ON scan must reach this S/N on a weak track
    rest: float = 4.0               # joint S/N of the ON scans without the strongest one
    off: float = 4.0                # veto if an OFF scan exceeds this S/N on the track ...
    off_ratio: float = 0.1          # ... and this fraction of the mean ON S/N
    min_travel: float = 2.0         # channels moved during the cadence; less means "not drifting"
    off_joint: float = 3.5          # veto if all OFF scans together exceed this S/N on the track ...
    off_level: float = 0.2          # ... and their mean is this fraction of the mean ON S/N
    off_near: float = 1024.0        # with a similar OFF hit this close (channels) ...
    near_drift: float = 0.7         # (similar: drifts differ by 0.3 + 20%, but at most this, channels/row,
                                    # or by the drift error of a wide track, 5% of its width)
    near_switch: float = -0.8       # ... the switching ratio must be this low per ON/OFF boundary
    min_steady: float = 0.3         # weakest over strongest ON S/N; less means "strength jumps"
    max_switch: float = 0.0         # log likelihood ratio for a switch during a scan, not between scans
    fade: float = -0.6              # the same test with the strength of each scan by itself: a ratio this low
                                    # per ON/OFF boundary excuses changes of strength between scans ...
    near_fade: float = -1.6         # ... and one this low, similar hits in the OFF scans too,
    fade_scan: float = 1.5          # if every ON scan reaches this S/N
    outliers: float = 0.05          # share of rows that may hold something else in that test
    explain: float = 0.35           # share of a track's S/N that a crossing track must supply
    skirt: float = 1.0              # sidelobes of interference over the peaks of those of a pure tone
    max_width: float = 256.0        # channels
    flatten: int = 128              # see search.Config
    local: float = 1.04             # see search.Config
    medium: int = 256               # see search.Config
    shallow: float = 8.0            # see search.Config
    comb_on: float = 7.0            # S/N of the other lines of a comb in the ON scans, to accept that there is one
    comb_off: float = 3.5           # veto if the same lines reach this S/N in the OFF scans
                                    # and off_ratio of their strength in the ON scans
    rounds: int = 6
    pulses: bool = True             # also sum the ON scans with the burst statistic, for signals that pulse
    pulse_steady: float = 0.75      # hits with power in more than this share of the rows are removed before that
    pulse_rest: float = 5.5         # significance of the pulses in the ON scans without the strongest one
    pulse_off: float = 3.3          # veto if the OFF scans hold pulses of this significance on the track
    pulse_width: float = 6.0        # channels, apart from the smear of a drifting tone; what flickers over a wider band is nearly always interference
    pulse_balance: float = 0.25     # weakest over strongest ON scan, in pulsed power
    pulse_crowd: float = 10.0       # veto if there are this many hits per scan within CROWD channels
    combs: bool = False             # also search the sum of the ON scans for combs of faint tones
    control: bool = True            # also search with ON and OFF swapped, to measure the false-event rate


def switching(flux, var, on, gain=0.2, leak=0.1, cap=6.0, outliers=0.05, own=False):
    """Log likelihood ratio: does a signal switch on or off during a scan rather than in the gaps?

    `flux`, `var`: [event, scan, row]. The telescope changes position only between scans, so a sky
    source fills every ON row and no OFF row. For each neighbouring ON/OFF pair the half scans on
    either side of the gap are compared with a switch at any row instead. The strength expected
    there comes from the other rows of the ON scans, or with `own` from the other half of the same
    scan, so that the source may have any strength in each scan. ON halves that face no OFF scan are
    then tested as well, but can only count against the signal, with three times the weight. A variation by the fraction `gain`
    is allowed, and so is a bright source leaking into the OFF beam at up to `leak` of its strength.
    Rows with zero variance are missing. For a steady source, exp(ratio) averages one, so a cut at x
    loses about exp(-x) of real signals. `cap` limits what a single gap can contribute. A fraction
    `outliers` of the rows may hold anything, such as a line that the track crosses.
    """
    on = np.asarray(on, bool)
    m, scans, rows = flux.shape
    half, total = rows // 2, np.zeros(m)
    ons = np.flatnonzero(on)
    halves = slice(0, half), slice(half, None)

    def strength(a, side):
        """Mean flux of the ON rows without half `side` of scan a, and the variance of that mean."""
        use = np.zeros((scans, rows), bool)
        use[[a] if own else ons] = True
        use[a, halves[side]] = False
        ok = use & (var > 0)
        n = np.maximum(ok.sum((1, 2)), 1)
        return (np.maximum((flux * ok).sum((1, 2)) / n, 1e-6)[:, None],
                ((var * ok).sum((1, 2)) / n ** 2)[:, None] if own else 0.0)

    def gain_of(x, v, amp, err, present):   # log p(row | switched the other way) - log p(row | as expected)
        missing, v = v <= 0, np.maximum(v, 1e-6)
        von, voff = v + (gain * amp) ** 2 + err, v + (leak * amp) ** 2
        other = outliers * np.sqrt(2 * np.pi) / (20 * np.sqrt(v) + 2 * amp)
        hi, lo = (np.log((1 - outliers) * np.exp(-0.5 * (x - c) ** 2 / q) / np.sqrt(q) + other + 1e-300)
                  for c, q in ((amp, von), (0, voff)))
        return np.where(missing, 0, (lo - hi) if present else (hi - lo))

    def ratio(alt):
        top = alt.max(1)
        return top + np.log(np.exp(alt - top[:, None]).mean(1))

    for a in ons:
        for side, b in enumerate((a - 1, a + 1)):               # the scans before and after
            order = 1 if side else -1                           # rows ordered away from the gap
            faces_off = 0 <= b < scans and not on[b]
            if not faces_off and not own:
                continue
            amp, err = strength(a, side)
            x, v = flux[:, a, halves[side]][:, ::-order], var[:, a, halves[side]][:, ::-order]
            d1 = np.cumsum(gain_of(x, v, amp, err, True), 1)
            if faces_off:
                x, v = flux[:, b, halves[1 - side]][:, ::order], var[:, b, halves[1 - side]][:, ::order]
                d0 = np.cumsum(gain_of(x, v, amp, err, False), 1)
                total += np.minimum(ratio(np.concatenate([np.zeros((m, 1)), d1, d0], 1)), cap)
            else:
                total += 3 * np.maximum(ratio(np.concatenate([np.zeros((m, 1)), d1], 1)), 0)
    return total


@lru_cache(maxsize=None)
def _module():
    return cp.RawModule(code=f"#define CELL {CELL}\n" + (HERE / "cadence.cu").read_text())


def _level_paths(level):
    """Eight trials covering slopes -4..4 grid steps per row, in (block, sign) order."""
    keep = {}
    for t in bank.level_trials(level):
        if level == 0 or t.block >= 2 or t.width == 3.0:
            keep[t.block, t.sign] = t
    trials = tuple(keep[b, s] for b in range(4) for s in (1, -1))
    slope = np.array([t.sign * (t.block + k / (bank.SEG - 1)) for t in trials for k in range(bank.SEG)])
    return trials, slope


def _path_index(x):
    a = cp.abs(x)
    b = cp.minimum(cp.floor(a + 1e-9), 3).astype("i4")
    k = cp.rint((a - b) * (bank.SEG - 1)).astype("i4")
    return cp.where(k < bank.SEG, (2 * b + (x < 0)) * bank.SEG + cp.minimum(k, bank.SEG - 1), -1)


@lru_cache(maxsize=None)
def pulse_map(row_shape, rows):
    """Significance of a burst score summed over `rows` rows."""
    return noise.burst_map_exact(row_shape, rows, dv=0.04, steps=60)


class _Plan:
    """Which scans are summed, and where their tracks lie relative to the middle one."""

    def __init__(self, on, epoch, max_drift, max_accel, top):
        self.on, self.max_drift, self.max_accel = np.asarray(on, bool), max_drift, max_accel
        self.ons = np.flatnonzero(self.on)
        self.ref = self.ons[len(self.ons) // 2]
        self.others = [s for s in self.ons if s != self.ref]
        self.epoch = np.asarray(epoch, float) - epoch[self.ref]
        self.lever = np.abs(self.epoch[self.ons]).max() + bank.SEG / 2
        self.tables = [self._tables(level) for level in range(top + 1)]

    def _tables(self, level):
        """For every reference path and (drift, acceleration) step: path and shift per ON scan."""
        g = bank.grid_step(level)
        trials, slope = _level_paths(level)
        nd = int(np.ceil(self.lever / 2 / (bank.SEG - 1)))
        bend = 0.5 * self.max_accel * self.lever ** 2 / g
        na = int(np.ceil(bend - 0.5)) if bend > 0.5 else 0
        d = np.arange(-nd, nd + 1) / self.lever
        a = 2 * np.arange(-na, na + 1) / self.lever ** 2
        dd, aa = (v.ravel() for v in np.meshgrid(d, a, indexing="ij"))
        half = (bank.SEG - 1) / 2
        gs, gd, ga = cp.asarray(slope)[:, None], cp.asarray(dd), cp.asarray(aa)
        path = cp.empty((len(slope), len(dd), len(self.others)), "i2")
        shift = cp.empty(path.shape, "i4")
        for o, s in enumerate(self.others):
            t = self.epoch[s]
            p = _path_index(gs + gd + ga * t)
            mid = half * gs + (gs + gd) * t + 0.5 * ga * t * t
            path[:, :, o] = p
            shift[:, :, o] = cp.rint(mid - half * cp.asarray(slope)[cp.maximum(p, 0)])
        path[cp.asarray(np.abs(slope) * g > self.max_drift + g / 8)] = -1
        fn, tile = _search_module(level == 0, trials, False, planes=True)
        # what each path can touch in the other scans: distinct paths, and the range of shifts
        q, sh = path.get(), shift.get()
        near = [[np.unique(v[v >= 0]) for v in row.T] for row in q]
        near_path = np.full((len(q), len(self.others), max(1, max(len(v) for r in near for v in r))), -1, "i2")
        near_shift = np.zeros((len(q) + 1, len(self.others), 2), "i4")
        for i, row in enumerate(near):
            for o, v in enumerate(row):
                near_path[i, o, :len(v)] = v
                if len(v):
                    x = sh[i, :, o][q[i, :, o] >= 0]
                    near_shift[i, o] = x.min(), x.max()
        near_shift[-1, :, 0], near_shift[-1, :, 1] = near_shift[:-1, :, 0].min(0), near_shift[:-1, :, 1].max(0)
        span = max((int(cp.abs(shift[path >= 0]).max()) if bool((path >= 0).any()) else 0), 0)
        return dict(g=g, pulse=_search_module(level == 0, trials, True, planes=True)[0], near_path=cp.asarray(near_path), near_shift=cp.asarray(near_shift), span=span, slope=slope, dd=dd, aa=aa, path=path, shift=shift, fn=fn, tile=tile,
                    width=np.repeat([t.width * max(1, g) for t in trials], bank.SEG))


class CadenceSearcher:
    """Search plan for windows of `channels` channels of one cadence.

    `epoch`: start of every scan in rows relative to the first; `on`: which scans are ON.
    """

    def __init__(self, channels, epoch, on, max_drift, max_accel, shape, cfg, dc_period, rows=bank.SEG):
        self.n, self.cfg, self.on = channels, cfg, np.asarray(on, bool)
        # Scans of fewer than 16 rows are padded with empty ones.
        self.rows = np.broadcast_to(np.asarray(rows), len(self.on))
        pixel, shape = shape, shape * self.rows.max() / bank.SEG
        self.shape, self.max_accel, self.max_drift = shape, max_accel, max_drift
        self.searcher = Searcher(channels, Config(max_drift=max_drift, max_width=max(16, cfg.max_width),
                                                  threshold=cfg.scan_threshold, dc_period=dc_period,
                                                  flatten=cfg.flatten, local=cfg.local, medium=cfg.medium, shallow=cfg.shallow,
                                                  burst=self.rows.max() == bank.SEG), shape)
        self.searcher.pixel = pixel
        top = max(bank.levels_for(max_drift, cfg.max_width)[:1])
        self.plans = [_Plan(self.on, epoch, max_drift, max_accel, top)]
        if cfg.control and (~self.on).sum() == self.on.sum():
            self.plans.append(_Plan(~self.on, epoch, max_drift, max_accel, top))
        self.pulses = cfg.pulses and self.rows.min() == bank.SEG      # padded rows are not calibrated for bursts
        self.count = cp.zeros(1, "u4")
        self.cap = -(-2 * channels // CELL) + 1       # one candidate per cell: cannot overflow
        self.cand = cp.empty(self.cap * 16, "u1")
        self.planes = None

    # -- stages -----------------------------------------------------------------------------------
    def _weak(self, plan, resid, sigma, blanked=None, last=None, pulse=False):
        """Joint tracks above `sigma` in the ON residuals: (f, d, a, width, score) at the reference.

        Also returns the best track of every cell, by level. `blanked`: channel, drift and half-width
        of the tracks removed since the last call, which returned `last`. Only cells whose track can
        meet one of them have changed. They are searched again, the others are taken from `last`.
        `pulse`: sum the burst statistic, which counts only rows that stand out on their own.
        """
        non = len(plan.others) + 1
        found, state = [], []
        scans = [plan.ref] + plan.others
        chain = {s: resid[s][0] for s in scans}
        for level, tb in enumerate(plan.tables):
            if level == 2:
                chain = {s: resid[s][-1] for s in scans}
            if level >= 2:
                for s in scans:
                    y = chain[s]
                    z = cp.empty((bank.SEG, y.shape[1] // 2), "f4")
                    _common().get_function("decimate")((-(-z.shape[1] // 256),), (256,), (
                        y, np.int32(y.shape[1]), np.int32(bank.SEG), z))
                    chain[s] = z
            n = chain[plan.ref].shape[1]
            npos, npath = (2 * n if level == 0 else n), len(tb["slope"])
            size = npath * npos
            if self.planes is None:
                self.planes = [cp.empty(size, "u2") for _ in scans]
                self.pooled = [cp.empty((npath + 1) * -(-npos // CELL), "u2") for _ in scans]
            cells = tiles = None
            if blanked is not None:
                f0, d0, half = blanked
                g = tb["g"]
                slope = np.abs(tb["slope"]) * g
                steep = slope[slope <= self.max_drift + g / 8].max() + np.abs(tb["dd"]).max() * g
                bend = 0.5 * (self.max_accel + np.abs(tb["aa"]).max() * g)
                T = plan.lever + bank.SEG
                reach = half + tb["width"].max() / 2 + 4 * g + (np.abs(d0) + steep) * T + bend * T * T
                lo, hi = (f0 - reach) * npos / self.n, (f0 + reach) * npos / self.n
                cells = covering(npos, CELL, lo, hi)
                if cells is not None:
                    tiles = covering(npos, tb["tile"], lo - tb["span"] - CELL, hi + tb["span"] + CELL)
            nt = -(-npos // tb["tile"]) if tiles is None else len(tiles)
            ncell = -(-npos // CELL) if cells is None else len(cells)
            old = None                              # best tracks of the cells that have not changed
            if cells is not None:
                where, rows = last[level]
                same = ~np.isin(where, cells)
                old = where[same], rows[same]
            if not ncell:
                found.append(old[1])
                state.append(old)
                continue
            tiles, cells = (np.intp(0) if v is None else cp.asarray(v) for v in (tiles, cells))
            allcells = -(-npos // CELL)
            for s, pl, top in zip(scans, self.planes, self.pooled):
                tb["pulse" if pulse else "fn"]((nt,), ((tb["tile"] + 47) // 32 * 32,), (
                    chain[s], np.int32(n), tiles, np.int32(0), np.float32(0), pl, self.count, np.uint32(0)))
                _module().get_function("pool_plane")((nt,), (tb["tile"] // CELL,), (
                    pl, np.int32(npos), np.int32(npath), np.int32(allcells), tiles, np.int32(tb["tile"]), top))
            ptr, tops = (cp.asarray(np.array([p.data.ptr for p in v[1:]], "u8"))
                         for v in (self.planes, self.pooled))
            shape = self.shape * 1.5 * max(1.0, tb["g"])
            smap = pulse_map(shape, bank.SEG * non) if pulse else noise.linear_map(shape * bank.SEG * non)
            least = 0.1 if pulse else self.cfg.min_scan        # a burst score has no negative values
            self.count[...] = 0
            _module().get_function("joint_search")((ncell,), (CELL,), (
                self.planes[0], ptr, np.int32(non - 1), np.int32(npos), np.int32(npath),
                np.int32(len(tb["dd"])), tb["path"], tb["shift"],
                np.int32((least + 4) * 2048), np.float32(smap.inverse(sigma)),
                np.float32(non ** -0.5), cells,
                self.pooled[0], tops, np.int32(allcells), tb["near_path"], np.int32(tb["near_path"].shape[2]),
                tb["near_shift"], self.cand, self.count, np.uint32(self.cap)))
            m = min(int(self.count[0]), self.cap)
            c = np.frombuffer(self.cand[:m * 16].get().tobytes(),
                              [("path", "i4"), ("combo", "i4"), ("pos", "i4"), ("score", "f4")])
            g = tb["g"]
            f = c["pos"] * 0.5 if level == 0 else c["pos"] * g + g - 0.5
            where = c["pos"] // CELL
            rows = np.stack([f, (tb["slope"][c["path"]] + tb["dd"][c["combo"]]) * g,
                             tb["aa"][c["combo"]] * g, tb["width"][c["path"]], c["score"]], 1)
            if old is not None:
                where, rows = np.concatenate([old[0], where]), np.concatenate([old[1], rows])
            found.append(rows)
            state.append((where, rows))
        return np.concatenate(found), state

    def _strongest(self, f, d, w, score, claim=None):
        """Indices of tracks that no stronger track touches during the reference scan.

        `claim`: further arguments for claim_tracks, which also asks what the stronger track can explain.
        """
        if not len(f):
            return np.empty(0, int), np.empty(0)
        half = w / 2 + np.abs(d) / 2 + 1.5 + np.minimum(np.sqrt(0.34 * np.maximum(score, 0) / 4 * np.sqrt(np.maximum(w, 1))), 2000)
        mid = f + d * (bank.SEG - 1) / 2
        o = np.argsort(mid, kind="stable")
        tr = np.empty(len(o), TRACK)
        tr["f0"], tr["slope"], tr["half"], tr["score"] = f[o], d[o], half[o], score[o]
        keep = cp.empty(len(o), "u1")
        reach = 2 * half.max() + np.abs(d).max() * (bank.SEG - 1) + 2
        args = (cp.asarray(tr.view("f4")), cp.asarray(mid[o].astype("f4")), np.int32(len(o)),
                np.int32(bank.SEG), np.float32(reach), np.float32(1.0))
        size = (-(-len(o) // 256),), (256,)
        if claim is None:
            _common().get_function("select_tracks")(*size, (*args, keep))
        else:
            a, epoch, snr, local, narrow = claim
            _common().get_function("claim_tracks")(*size, (
                *args, np.float32(self.cfg.explain), np.float32(self.cfg.skirt), cp.asarray(a[o].astype("f4")),
                cp.asarray(w[o].astype("f4")), cp.asarray(epoch.astype("f4")), np.int32(len(epoch)),
                cp.asarray(np.ascontiguousarray(snr[o]), "f4"), cp.asarray(np.ascontiguousarray(local[o]), "f4"),
                cp.asarray(narrow[o].astype("u1")), keep))
        k = o[np.flatnonzero(keep.get())]
        return k, half[k]

    def _follow(self, plan, cum, f, d, a, w, pivot):
        """Refine tracks on the ON scans and measure all scans along them."""
        out = np.empty((5, len(f)))
        z = np.empty((len(f), len(cum[0])), "f4")
        for layer, i in self.searcher.by_layer(cum, w, d):
            *curve, z[i] = self._follow_layer(plan, layer, f[i], d[i], a[i], w[i], pivot[i])
            out[:4, i] = curve
        return (*out[:4], z)

    def _measure(self, plan, cum, f, d, a, w):
        """S/N of every scan along the tracks as they are."""
        return self._follow_layer(plan, cum, f, d, a, w, np.zeros(len(f)), search=False)[4]

    def _follow_layer(self, plan, cum, f, d, a, w, pivot, search=True):
        m = len(f)
        na = 2 * int(np.ceil(0.5 * self.max_accel * plan.lever ** 2 / 0.8)) + 1
        nd = 2 * int(np.ceil(plan.lever / max(self.rows.max() - 1, 1))) + 1        # error of a one-scan drift
        nf, nd, na = (5, nd, na) if search else (1, 1, 1)
        cand = np.stack([f, d, a, w], 1).astype("f4")
        out, snr = cp.empty((m, 4), "f4"), cp.empty((m, len(cum)), "f4")
        _module().get_function("follow_tracks")((m,), (256,), (
            cp.asarray(np.array([c.data.ptr for c in cum], "u8")), np.int32(len(cum)),
            cp.asarray(plan.on.astype("i4")), cp.asarray(plan.epoch.astype("f4")),
            cp.asarray(pivot.astype("f4")), np.int32(self.n), np.int32(bank.SEG), cp.asarray(cand),
            np.int32(m), np.int32(nf), np.int32(nd), np.int32(na), np.float32(0.5 / plan.lever),
            np.float32(self.max_accel), cp.asarray(self.rows.astype("i4")), out, snr))
        r, z = out.get().astype("f8"), snr.get()
        t = -pivot                                   # express the curve at the reference epoch
        return (r[:, 0] + r[:, 1] * t + 0.5 * r[:, 2] * t * t, r[:, 1] + r[:, 2] * t, r[:, 2], r[:, 3], z)

    def search(self, raws, first=0):
        """`raws(i)` returns the raw GPU array of scan i. Returns (events, per-scan hits).

        Events of the swapped-label control (OFF scans summed, ON scans as veto) have control=1.
        """
        se = self.searcher
        hits, cum, resid = [], [], {}
        need = set(np.concatenate([p.ons for p in self.plans]))
        self.combs = []
        for s in range(len(self.on)):
            se.normalise(raws(s), first)
            cum.append([cp.cumsum(y, axis=1, dtype="f4") for y in se.layers()])
            se.bursts = self.rows[s] == bank.SEG
            hits.append(se.search(None))
            if s in need:
                resid[s] = [y.copy() for y in se.layers()]
        if any(len(c) > 1 for c in cum):          # [narrow layer, broad layer], each a list of scans
            cum = [[c[0] for c in cum], [c[-1] for c in cum]]
        else:
            cum = [[c[0] for c in cum]]
        ev = []
        for i, plan in enumerate(self.plans):
            left = {s: resid.pop(s) for s in plan.ons}
            e = self._combine(plan, hits, cum, left)            # removes from `left` what it finds
            if self.cfg.combs:
                from .comb import cadence_combs
                self.planes = None
                clean = [cp.diff(c, axis=1, prepend=cp.float32(0)) for c in cum[0]]
                found = cadence_combs(plan, {s: y[0] for s, y in left.items()}, clean, self.searcher.pixel,
                                      min(26.0, self.max_drift))
                found["control"] = i
                self.combs.append(found)
                del clean
            e["control"] = i
            ev.append(e)
        if self.pulses:
            resid.clear()
            for i, e in enumerate(self._pulsed(hits, cum)):
                e["control"] = i
                ev.append(e)
        return np.concatenate(ev), hits

    def _combine(self, plan, hits, cum, resid):
        cfg = self.cfg
        ons, non = plan.ons, len(plan.ons)
        parts = [(hits[s]["channel"], hits[s]["drift"], np.zeros(len(hits[s])), hits[s]["width"],
                  np.full(len(hits[s]), plan.epoch[s]), np.zeros(len(hits[s]))) for s in ons]
        blanked = last = None
        for _ in range(cfg.rounds):
            c, last = self._weak(plan, resid, cfg.threshold, blanked, last)
            k, half = self._strongest(c[:, 0], c[:, 1], c[:, 3], c[:, 4])
            if not len(k):
                break
            c = c[k]
            blanked = c[:, 0], c[:, 1], half
            parts.append((c[:, 0], c[:, 1], c[:, 2], c[:, 3], np.zeros(len(c)), np.ones(len(c))))
            for s in ons:
                t = plan.epoch[s]
                tr = np.empty(len(c), TRACK)
                tr["f0"] = c[:, 0] + c[:, 1] * t + 0.5 * c[:, 2] * t * t
                tr["slope"], tr["half"], tr["score"] = c[:, 1] + c[:, 2] * t, half, 0
                for y, b in zip(resid[s], self.searcher.blanks(tr, c[:, 3], tr["slope"], len(resid[s]))):
                    if len(b):
                        _common().get_function("blank_tracks")((len(b),), (64,), (
                            y, np.int32(self.n), np.int32(bank.SEG), cp.asarray(b.view("f4")), np.int32(len(b))))
        f, d, a, w, pivot, weak = (np.concatenate(v) for v in zip(*parts))
        if not len(f):
            return np.empty(0, EVENT)
        f, d, a, w, z = self._follow(plan, cum, f, d, a, w, pivot)
        zon, zoff = z[:, plan.on], z[:, ~plan.on]
        joint = zon.sum(1) / np.sqrt(non)
        rest = (zon.sum(1) - zon.max(1)) / np.sqrt(max(1, non - 1))
        off = zoff.max(1) if zoff.shape[1] else np.zeros(len(f))
        sig = noise.linear_map(self.shape * 1.5 * bank.SEG * non)(joint)
        ok = (sig >= cfg.threshold) & (rest >= cfg.rest) & \
             ((off < cfg.off) | (off < cfg.off_ratio * zon.mean(1)))
        # A rejected bright track still claims its pixels: neighbours of RFI must not survive it.
        broad, local, narrow = zon.copy(), zon.copy(), np.zeros(len(f), bool)
        if len(cum) > 1:                               # what every track is worth in the other copy
            for layer, i in self.searcher.by_layer(cum, w, d):
                narrow[i] = layer is cum[0]
                other, into = (cum[1], broad) if layer is cum[0] else (cum[0], local)
                into[i] = self._measure(plan, other, f[i], d[i], a[i], w[i])[:, plan.on]
        k, _ = self._strongest(f, d, w, joint, (a, plan.epoch[plan.on], broad, local, narrow))
        # The grid reaches a little past the drift limit. Such tracks claim their pixels but are not reported.
        k = k[ok[k] & (np.abs(d[k]) <= self.max_drift + 0.25)]
        ev = np.zeros(len(k), EVENT)
        ev["channel"], ev["drift"], ev["accel"], ev["width"] = f[k], d[k], a[k], w[k]
        ev["sigma"], ev["weakest_on"], ev["off"] = sig[k], zon[k].min(1), off[k]
        ev["rest"], ev["source"] = rest[k], weak[k]
        for layer, i in self.searcher.by_layer(cum, ev["width"], ev["drift"]):
            ev["scatter"][i] = self._scatter(plan, layer, ev[i])
        # The noise model holds for the bulk of the data only. Where parallel tracks scatter more
        # than it says, the significance is less.
        ev["sigma"] /= np.maximum(1, 0.9 * ev["scatter"])      # 0.9: allows for the error of the estimate
        ev["snr"][:, :z.shape[1]] = z[k]
        if zoff.shape[1]:
            ev["off_joint"] = zoff[k].sum(1) / np.sqrt(zoff.shape[1])
            ev["off_level"] = zoff[k].mean(1) / np.maximum(zon[k].mean(1), 1e-9)
        ev["steady"] = np.maximum(zon[k].min(1), 0) / np.maximum(zon[k].max(1), 1e-9)
        self._context(plan, ev, hits)
        if len(ev):
            flux, var = np.empty((2, len(ev), len(self.on), bank.SEG))
            for layer, i in self.searcher.by_layer(cum, ev["width"], ev["drift"]):
                flux[i], var[i] = self._rows(plan, layer, ev[i])
            var *= (bank.SEG / self.rows)[:, None]                          # padded scans are scaled up
            var[:, np.arange(bank.SEG) >= self.rows[:, None]] = 0          # rows that do not exist
            ev["switch"] = switching(flux, var, plan.on,
                                     leak=self.cfg.off_ratio, outliers=cfg.outliers)
            ev["fade"] = switching(flux, var, plan.on, leak=self.cfg.off_ratio, outliers=cfg.outliers, own=True)
            times = plan.epoch.min(), plan.epoch.max() + bank.SEG - 1
            alive = np.isin(check(ev.copy(), plan.on, times, cfg)["reason"], (0,) + VARIABLE)
            for i in np.flatnonzero(alive) if not plan.on.all() else ():
                ev["comb"][i], ev["comb_on"][i], ev["comb_off"][i], ev["comb_ratio"][i] = self._comb(plan, cum[0], ev[i])
        return ev

    def _pulsed(self, hits, cum):
        """Signals that are on for a few rows of every ON scan, for every plan."""
        layers = [[], []][:len(cum)]                            # the scans without their steady signals
        for s, h in enumerate(hits):
            h = h[h["on_fraction"] > self.cfg.pulse_steady]
            amp = np.maximum(h["snr"], 0) / 4 * np.sqrt(np.maximum(h["width"], 1))
            tr = np.empty(len(h), TRACK)
            tr["f0"], tr["slope"], tr["score"] = h["channel"], h["drift"], 0
            tr["half"] = h["width"] / 2 + np.abs(h["drift"]) / 2 + 1.5 + np.minimum(np.sqrt(0.34 * amp), 2000)
            for out, c, b in zip(layers, cum, self.searcher.blanks(tr, h["width"], h["drift"], len(cum))):
                out.append(cp.diff(c[s], axis=1, prepend=cp.float32(0)))
                if len(b):
                    _common().get_function("blank_tracks")((len(b),), (64,), (
                        out[-1], np.int32(self.n), np.int32(bank.SEG), cp.asarray(b.view("f4")), np.int32(len(b))))
        found = [self._weak(p, {s: [y[s] for y in layers] for s in p.ons}, self.cfg.threshold, pulse=True)[0]
                 for p in self.plans]
        for y in layers:
            for x in y:
                cp.cumsum(x, axis=1, out=x)
        return [self._pulse_events(p, c, hits, cum, layers) for p, c in zip(self.plans, found)]

    def _pulse_events(self, plan, c, hits, cum, clean):
        """Refine and measure pulsed tracks. `clean`: running sums of the scans without steady signals."""
        cfg, ons, non, ns = self.cfg, plan.ons, len(plan.ons), len(self.on)
        c = c[self._strongest(c[:, 0], c[:, 1], c[:, 3], c[:, 4])[0]]
        smear = 1.4 * np.abs(c[:, 1])                           # templates of drifting tones are narrower than this
        c = c[c[:, 3] < np.maximum(cfg.pulse_width, smear)]
        if not len(c):
            return np.empty(0, EVENT)
        nd = int(np.ceil(plan.lever / (bank.SEG - 1)))
        df = 0.4 * np.arange(-2, 3)
        dd, df = (v.ravel() for v in np.meshgrid(0.5 / plan.lever * np.arange(-nd, nd + 1), df, indexing="ij"))
        ev, z = np.zeros(len(c), EVENT), np.empty((len(c), ns, bank.SEG))
        beside = np.empty(len(c))
        burst = lambda y: noise.burst_value(y.clip(None, PULSE_CAP))                   # NumPy or CuPy
        soft = lambda y: burst(y) + PULSE_CAP * cp.log(y.clip(PULSE_CAP, None) / PULSE_CAP)
        for layer, i in self.searcher.by_layer(clean, c[:, 3], c[:, 1]):
            for i in np.split(i, range(1024, len(i), 1024)):
                f, d, a, w, _ = c[i].T
                g = np.zeros((len(i), len(df)), EVENT)
                size = np.maximum(w, 1)[:, None]
                g["drift"] = d[:, None] + dd * size
                g["channel"] = f[:, None] + df * size
                g["accel"], g["width"] = a[:, None], np.where(w < 1.4 * np.abs(d), 1, w)[:, None]
                y = self._pulse_rows(plan, layer, g)
                k = soft(y[:, :, ons]).sum((2, 3)).argmax(1).get()
                row = np.arange(len(i))
                ev[i], z[i] = g[row, k], y[row, k].get()
                ev["width"][i] = w
                off = burst(y[:, :, np.flatnonzero(~plan.on)]).sum((2, 3)).reshape(len(i), 2 * nd + 1, 5)
                beside[i] = off[row, k // 5].max(1).get()             # the best position across the track
        on = burst(z[:, plan.on]).sum(2)
        sigma = lambda x, scans: pulse_map(self.shape * 1.5, bank.SEG * scans)(x / np.sqrt(bank.SEG * scans))
        ev["sigma"] = sigma(on.sum(1), non)
        ev["rest"] = sigma(on.sum(1) - on.max(1), non - 1)
        ev["weakest_on"] = on.min(1)
        ev["steady"] = on.min(1) / np.maximum(on.max(1), 1e-9)
        ev["duty"] = (z[:, plan.on] > 0.5 * np.sort(z[:, plan.on].reshape(len(z), -1), 1)[:, -non:].mean(1)[:, None, None]).mean((1, 2))
        ev["source"] = 2
        noff = ns - non
        if noff:
            ev["off_joint"] = sigma(beside, noff)
            ev["off_level"] = beside / noff / np.maximum(on.mean(1), 1e-9)
        k, _ = self._strongest(ev["channel"], ev["drift"], ev["width"], ev["sigma"])
        k = k[(ev["sigma"][k] >= cfg.threshold) & (np.abs(ev["drift"][k]) <= self.max_drift + 0.25)]
        k = k[np.argsort(-ev["sigma"][k])]
        # A track that borrows some of its rows from a stronger signal is not one of its own.
        t = (plan.epoch[ons][:, None] + np.arange(bank.SEG)).ravel()
        at = ev["channel"][k, None] + ev["drift"][k, None] * t + ev["accel"][k, None] * t * t / 2
        half, keep = ev["width"][k] / 2 + np.abs(ev["drift"][k]) / 2 + 2, np.zeros(len(k), bool)
        lo, hi = at.min(1) - half, at.max(1) + half
        for i in range(len(k)):
            near = np.flatnonzero(keep[:i] & (lo[:i] < hi[i]) & (hi[:i] > lo[i]))
            keep[i] = not (np.abs(at[near] - at[i]).min(1, initial=np.inf) < half[near] + half[i]).any()
        ev = ev[k[keep]]
        for layer, i in self.searcher.by_layer(cum, ev["width"], ev["drift"]):
            ev["snr"][i, :ns] = self._measure(plan, layer, *(ev[q][i] for q in ("channel", "drift", "accel", "width")))
        if noff:
            ev["off"] = ev["snr"][:, :ns][:, ~plan.on].max(1)
        self._context(plan, ev, hits)
        # What tracks parallel to the event collect without it: more than noise should, and it means less.
        times = plan.epoch.min(), plan.epoch.max() + bank.SEG - 1
        ev["scatter"] = 1
        alive = np.flatnonzero(check_pulsed(ev.copy(), plan.on, times, cfg)["reason"] == 0)
        for layer, i in self.searcher.by_layer(clean, ev["width"][alive], ev["drift"][alive]):
            i = alive[i]
            g = np.repeat(ev[i][:, None], 256, 1)
            step = np.maximum(ev["width"][i], 1) + np.abs(ev["drift"][i]) / 2
            g["channel"] += step[:, None] * np.where(np.arange(256) % 2, 1, -1) * (np.arange(256) // 2 + 3)
            g["width"] = np.where(g["width"] < 1.4 * np.abs(g["drift"]), 1, g["width"])
            x = np.concatenate([sigma(burst(self._pulse_rows(plan, layer, q)[:, :, ons]).sum((2, 3)).get(), non)
                                for q in np.array_split(g, -(-len(g) // 64))])
            ev["scatter"][i] = np.quantile(x, 0.95, axis=1) / 1.645
        ev["sigma"] /= np.maximum(1, 0.9 * ev["scatter"])
        for i in alive if noff else ():
            ev["comb"][i], ev["comb_on"][i], ev["comb_off"][i], ev["comb_ratio"][i] = self._comb(plan, cum[0], ev[i])
        return ev

    def _pulse_rows(self, plan, cum, tracks):
        """S/N (GPU array) of every row of every scan along `tracks`, an EVENT array of any shape."""
        flux, var = self._rows(plan, cum, tracks.ravel(), tight=True, host=False)
        return cp.where(var > 0, flux / cp.sqrt(cp.maximum(var, 1e-6)), 0).reshape(*tracks.shape, *flux.shape[1:])

    def _comb(self, plan, cum, e, reach=8192, teeth=8):
        """Is the event one line of a comb? The event itself does not count.

        Returns the spacing in channels, the S/N of the other lines in the ON scans and in the OFF
        scans, and the ratio of their strengths (OFF / ON). Each line is compared with the gaps on
        either side of it, so a smooth excess under the event does not pass for a comb.
        """
        first = max(12.0, 2 * (e["width"] + abs(e["drift"])) + 6)          # the gaps must be clear of the event
        s = cp.arange(first, reach / (teeth + 0.5), 0.25)
        if not len(s):
            return 0.0, 0.0, 0.0, 0.0
        x = cp.arange(-reach, reach + 1)
        k = cp.asarray([j for j in range(-teeth, teeth + 1) if j])[:, None]
        at, *gaps = (cp.rint((k + q) * s).astype("i4") + reach for q in (0, -0.5, -0.25, 0.25, 0.5))
        t = np.arange(self.rows.max())
        snr, flux = [], []
        for on in (True, False):
            scans = np.flatnonzero(plan.on == on)
            p, raw, seen = cp.zeros(len(x), "f4"), cp.zeros(len(x), "f4"), cp.zeros(len(x), "f4")
            for i in scans:
                u = plan.epoch[i] + t
                c = cp.asarray(np.rint(e["channel"] + e["drift"] * u + e["accel"] * u * u / 2).astype("i4"))[:, None] + x
                row, ok = cp.asarray(t)[:, None], (c > 2) & (c < self.n - 2)
                c = cp.clip(c, 2, self.n - 2)
                v = (cum[i][row, c + 1] - cum[i][row, c - 2]) / 3 ** 0.5
                ok &= v != 0                                               # missing data
                p += (cp.clip(v, -3, 4) * ok).sum(0)
                raw += (v * ok).sum(0)
                seen += ok.sum(0)
            good = seen > 0.75 * len(scans) * len(t)
            if int(good.sum()) < reach // 4:
                return 0.0, 0.0, 0.0, 0.0
            mid = cp.median(p[good])
            p = cp.clip((p - mid) / cp.maximum(1.4826 * cp.median(cp.abs(p[good] - mid)), 1e-6), -3, 6)
            use = good[at]
            for g in gaps:
                use = use & good[g]
            n = use.sum(0)
            line = lambda y: (y[at] - sum(y[g] for g in gaps) / 4) * use
            snr.append(cp.where(n >= teeth, line(p).sum(0) / cp.sqrt(1.375 * cp.maximum(n, 1)), 0))
            flux.append((line(raw), use, len(scans)))
        j = int(cp.argmax(snr[0]))
        near = slice(max(0, j - 1), j + 2)
        size = []
        for y, use, m in flux:                                             # robust against single bright lines
            y, use = y[:, near].get(), use[:, near].get()
            size.append(max(np.median(y[u, q]) / m if u.any() else 0.0 for q, u in enumerate(use.T)))
        return float(s[j]), float(snr[0][j]), float(snr[1][near].max()), size[1] / max(size[0], 1e-6)

    def _rows(self, plan, cum, ev, tight=False, host=True):
        """Flux and variance of every row of every scan along each event."""
        m, ns = len(ev), len(cum)
        cand = np.stack([ev["channel"], ev["drift"], ev["accel"], ev["width"]], 1).astype("f4")
        flux, var = cp.empty((m, ns, bank.SEG), "f4"), cp.empty((m, ns, bank.SEG), "f4")
        _module().get_function("track_rows")((-(-flux.size // 256),), (256,), (
            cp.asarray(np.array([c.data.ptr for c in cum], "u8")), np.int32(ns), np.int32(bank.SEG),
            np.int32(self.n), cp.asarray(plan.epoch.astype("f4")), cp.asarray(cand), np.int32(m), np.int32(tight), flux, var))
        return (flux.get(), var.get()) if host else (flux, var)

    def _scatter(self, plan, cum, ev, nshift=256):
        """Robust upper spread of the joint S/N of tracks parallel to each event (1 in plain noise)."""
        out = np.ones(len(ev))
        for a in range(0, len(ev), 1 << 14):
            e = ev[a:a + (1 << 14)]
            cand = np.stack([e["channel"], e["drift"], e["accel"], e["width"]], 1).astype("f4")
            z = cp.empty((len(e), nshift), "f4")
            cap = np.maximum(3 * (bank.SEG / self.rows.min()) ** 0.5, e["snr"][:, :len(cum)][:, plan.on].mean(1) / 4)
            _module().get_function("parallel_tracks")((-(-z.size // 256),), (256,), (
                cp.asarray(np.array([c.data.ptr for c in cum], "u8")), np.int32(len(cum)),
                cp.asarray(plan.on.astype("i4")), cp.asarray(plan.epoch.astype("f4")), np.int32(self.n),
                np.int32(bank.SEG), cp.asarray(cand), np.int32(len(e)), np.int32(nshift), cp.asarray(cap.astype("f4")), z))
            z = cp.sort(z, axis=1)
            mid, one, two = (z[:, int(q * nshift)] for q in (0.5, 0.8413, 0.9545))
            out[a:a + len(e)] = cp.maximum(one - mid, (two - mid) / 1.69).get()
        return out

    def _context(self, plan, ev, hits):
        """Distance to similar hits in the OFF scans, and how crowded the neighbourhood is."""
        gap, crowd = np.full(len(ev), np.inf), np.zeros(len(ev))
        for s, h in enumerate(hits):
            t = plan.epoch[s]
            h = h[np.argsort(h["channel"])]
            at = ev["channel"] + ev["drift"] * t + ev["accel"] * t * t / 2
            crowd += np.searchsorted(h["channel"], at + CROWD) - np.searchsorted(h["channel"], at - CROWD)
            if plan.on[s]:
                continue
            lo, hi = np.searchsorted(h["channel"], at - CROWD), np.searchsorted(h["channel"], at + CROWD)
            strong = 0.1 * ev["snr"][:, :len(hits)][:, plan.on].mean(1)
            for i in range(len(ev)):
                q = h[lo[i]:hi[i]]
                d = ev["drift"][i] + ev["accel"][i] * (t + bank.SEG / 2)
                near = np.maximum(min(0.3 + 0.2 * abs(d), self.cfg.near_drift), 0.05 * np.maximum(q["width"], ev["width"][i]))
                q = q[(q["snr"] > strong[i]) & (np.abs(q["drift"] - d) < near)]
                if len(q):
                    gap[i] = min(gap[i], np.abs(q["channel"] - at[i]).min())
        ev["off_gap"], ev["crowd"] = gap, crowd / len(hits)


def _run(specs, pieces, epoch, on, max_drift, accel_ch, cfg, coarse=None, wide=None, combs=None):
    """Search coarse channel by coarse channel. `pieces`: (file index, first row) of each segment."""
    s0 = specs[0]
    core = s0.fine
    pad = PAD if s0.channels > core else 0
    n = core + 2 * pad
    plan = CadenceSearcher(n, epoch, on, max_drift / abs(drift_unit(s0)), accel_ch, pixel_shape(s0), cfg,
                           s0.fine if s0.fine % 2 == 0 else 0,
                           [min(bank.SEG, specs[f].rows - row) for f, row in pieces])
    todo = list(coarse if coarse is not None else range(s0.channels // core))
    if todo and not 0 <= min(todo) <= max(todo) < s0.channels // core:
        raise ValueError(f"coarse channels must lie in 0..{s0.channels // core - 1}")
    device, slots = cp.cuda.Device(), {}

    def fetch(j):
        """Load one coarse channel of every scan on a separate stream while the last is searched."""
        with device:
            if j % 2 not in slots:
                slots[j % 2] = [GpuLoader(s, n) for s in specs], load_stream(j % 2, device.id)
            loaders, stream = slots[j % 2]
            a, b = max(todo[j] * core - pad, 0), min((todo[j] + 1) * core + pad, s0.channels)
            ready = list(disk.map(lambda ld: read(ld, a, b), loaders))      # all scans at once
            with stream:
                out = [finish() for finish in ready]
                stream.synchronize()
            return out

    def read(loader, a, b):
        with device:
            return loader.prepare(a, b)

    events, hits = [], [[] for _ in pieces]
    with ThreadPoolExecutor(1) as ex, ThreadPoolExecutor(len(specs)) as disk:
        nxt = ex.submit(fetch, 0) if todo else None
        for j, i in enumerate(todo):
            data = nxt.result()
            nxt = ex.submit(fetch, j + 1) if j + 1 < len(todo) else None
            c0, c1 = i * core - pad, (i + 1) * core + pad
            a, b = max(c0, 0), min(c1, s0.channels)
            if wide is not None:
                lo, hi = wide.window(i)
                wide.add(i, (x[:, lo - a:hi - a] for x in data))

            def raw(k):
                f, row = pieces[k]
                x = data[f][row:row + bank.SEG]
                return cp.ascontiguousarray(x if b - a == n else cp.pad(x, ((0, 0), (a - c0, c1 - b))))
            ev, hs = plan.search(raw, first=c0)
            inside = lambda h: (h["channel"] >= pad) & (h["channel"] < pad + core)
            ev = ev[inside(ev)]
            ev["channel"] += c0
            for c in plan.combs:                    # a comb belongs to the coarse channel that holds its middle
                mid = c["channel"] + c["spacing"] * (c["teeth"] - 1) / 2
                c = c[(mid >= pad) & (mid < pad + core)]
                c["channel"] += c0
                combs.append(c)
            events.append(ev)
            for k, h in enumerate(hs):
                h = h[inside(h)]
                h["channel"] += c0
                hits[k].append(h)
    for loaders, _ in slots.values():
        for ld in loaders:
            ld.close()
    return events, hits


def search_long(spec, max_drift, threshold, max_accel=None):
    """Search one scan of more than 16 rows as jointly summed 16-row segments; returns a HIT array.

    Signals that only show in one segment are reported too, as intermittent.
    """
    if spec.rows > 8 * bank.SEG:
        spec = spec.binned(-(-spec.rows // (8 * bank.SEG)))
    k, left = divmod(spec.rows, bank.SEG)
    # A last segment with a few rows adds more noise than signal to the equally weighted sum.
    part = left > 0 and k < 8 and (k + (left / bank.SEG) ** 0.5) / (k + 1) ** 0.5 > k ** 0.5
    if left and not part:
        warnings.warn(f"the last {left} of {spec.rows} rows are not searched")
    k += part
    epoch = np.arange(k) * float(bank.SEG)
    cfg = CadenceConfig(control=False, pulses=False, threshold=threshold, scan_threshold=max(threshold, 8.0), rest=-np.inf,
                        min_scan=1.0 if k <= 4 else 0.5)
    if max_accel is None:
        max_accel = 1.5 * EARTH * max(abs(spec.frequency(0)), abs(spec.frequency(spec.channels))) * 1e6
    accel = max_accel * spec.tsamp ** 2 / abs(spec.foff * 1e6)
    events, hits = _run([spec], [(0, int(e)) for e in epoch], epoch, np.ones(k, bool), max_drift, accel, cfg)
    ev = np.concatenate(events)
    ev = ev[ev["sigma"] >= threshold]             # some lost significance to the local scatter
    ev = ev[np.argsort(-ev["sigma"])]
    h = np.zeros(len(ev), HIT)
    t = -epoch[k // 2]                            # events are quoted at the middle segment
    h["channel"] = ev["channel"] + ev["drift"] * t + ev["accel"] * t * t / 2
    h["drift"] = ev["drift"] + ev["accel"] * t
    h["width"], h["sigma"], h["snr"] = ev["width"], ev["sigma"], ev["snr"][:, :k].sum(1) / k ** 0.5
    p = np.maximum(ev["snr"][:, :k], 0)
    h["on_fraction"] = p.sum(1) ** 2 / np.maximum((p ** 2).sum(1), 1e-9) / k
    found = [h]
    mid = (bank.SEG - 1) / 2
    for i in range(k):
        q = np.concatenate(hits[i])
        if i == k - 1 and part:
            q = q[q["kind"] != KINDS.index("burst")]           # not calibrated for a padded segment
        q["sigma"] = noise.rescale_trials(q["sigma"], np.log2(k))
        q = q[(q["sigma"] >= threshold) & (np.abs(q["drift"]) <= max_drift / abs(drift_unit(spec)) + 0.25)]
        t = epoch[i] + mid                         # drop what belongs to a track found in the whole scan
        u = t - epoch[k // 2]
        at, amp = ev["channel"] + ev["drift"] * u + ev["accel"] * u * u / 2, np.maximum(h["snr"], 0) / 4 * np.sqrt(np.maximum(h["width"], 1))
        half = h["width"] / 2 + np.abs(h["drift"]) + bank.SEG / 2 + np.minimum(np.sqrt(0.34 * amp), 2000)
        o = np.argsort(at - half)
        lo, hi = (at - half)[o], np.maximum.accumulate((at + half)[o]) if len(o) else half
        x = q["channel"] + q["drift"] * mid
        j = np.searchsorted(lo, x) - 1
        q = q[(j < 0) | (x > np.append(hi, -np.inf)[j])] if len(o) else q
        q["channel"] -= q["drift"] * epoch[i]      # every hit is quoted at the first row
        q["on_fraction"] /= k
        q["kind"] = KINDS.index("burst")
        found.append(q)
    h = np.concatenate(found)
    h["drift"] /= spec.bin                         # in rows of the file, not of the averaged data
    h["channel"] -= h["drift"] * (spec.bin - 1) / 2
    return h[np.argsort(-h["sigma"], kind="stable")]


@dataclass
class CadenceResult:
    """events: ranked EVENT array (all of them; `reason` 0 marks the ones that pass every check).
    control: events of the swapped-label search, or None if there was none; then `background` is -1. hits: per-scan HIT arrays. scans: Spectrograms."""
    events: np.ndarray
    control: np.ndarray
    hits: list
    scans: list
    pulsed: np.ndarray = None           # signals that are on for part of every ON scan, and their control;
                                        # None if not searched
    pulsed_control: np.ndarray = None
    combs: np.ndarray = None            # with combs=True: comb.CADENCE_COMB arrays
    combs_control: np.ndarray = None
    wide: np.ndarray = None             # with wide=True: events and control of wide.search_wide
    wide_control: np.ndarray = None

    @property
    def candidates(self):
        return self.events[self.events["reason"] == 0]

    @property
    def variable(self):
        """ON-only events rejected just because their strength varies, as interstellar scintillation
        can make it. Interference does this too: compare `background`."""
        return self.events[np.isin(self.events["reason"], VARIABLE)]


def check(ev, on, times, cfg):
    """Set `reason` of every event: why it looks like interference (0: no reason found).

    `times`: first and last row of the cadence relative to the start of the reference scan.
    """
    turn = np.clip(-ev["drift"] / np.where(ev["accel"] == 0, 1e-30, ev["accel"]), *times)
    at = np.stack([ev["drift"] * t + ev["accel"] * t * t / 2 for t in (times[0], turn, times[1])])
    travel = at.max(0) - at.min(0)
    gaps = (on[1:] != on[:-1]).sum()
    seen = ev["weakest_on"] > cfg.fade_scan
    fades = seen & (ev["fade"] < cfg.fade * gaps)
    ev["reason"] = np.select([travel < cfg.min_travel,
                              (ev["off_gap"] < cfg.off_near) & (ev["switch"] > cfg.near_switch * gaps)
                              & ~(seen & (ev["fade"] < cfg.near_fade * gaps)),
                              (ev["off_joint"] > cfg.off_joint) & (ev["off_level"] > cfg.off_level),
                              (ev["comb_on"] > cfg.comb_on) & (ev["comb_off"] > cfg.comb_off) &
                              (ev["comb_ratio"] > cfg.off_ratio),
                              ev["sigma"] < cfg.threshold, (ev["steady"] < cfg.min_steady) & ~fades,
                              (ev["switch"] > cfg.max_switch) & ~fades], [1, 2, 5, 7, 6, 3, 4], 0)     # 3 and 4 last: VARIABLE
    return ev


def check_pulsed(ev, on, times, cfg):
    """The same for signals that pulse, whose strength may change from row to row."""
    turn = np.clip(-ev["drift"] / np.where(ev["accel"] == 0, 1e-30, ev["accel"]), *times)
    at = np.stack([ev["drift"] * t + ev["accel"] * t * t / 2 for t in (times[0], turn, times[1])])
    ev["reason"] = np.select([at.max(0) - at.min(0) < cfg.min_travel, ev["off_gap"] < cfg.off_near,
                              (ev["off_joint"] > cfg.pulse_off) & (ev["off_level"] > cfg.off_ratio),
                              (ev["comb_on"] > cfg.comb_on) & (ev["comb_off"] > cfg.comb_off) &
                              (ev["comb_ratio"] > cfg.off_ratio),
                              ev["sigma"] < cfg.threshold, (ev["rest"] < cfg.pulse_rest) | (ev["steady"] < cfg.pulse_balance),
                              ev["crowd"] > cfg.pulse_crowd], [1, 2, 5, 7, 6, 3, 9], 0)
    return ev


def group(ev, reach):
    """Number families of events that share drift and acceleration within `reach` channels."""
    label = np.arange(len(ev))
    for i in np.argsort(-ev["sigma"]):
        if label[i] != i:
            continue
        same = (np.abs(ev["channel"] - ev["channel"][i]) < reach) & (label == np.arange(len(ev))) & \
               (np.abs(ev["drift"] - ev["drift"][i]) < 0.1 + 0.02 * np.abs(ev["drift"][i])) & \
               (ev["sigma"] <= ev["sigma"][i])
        label[same] = i
    ev["group"] = np.unique(label, return_inverse=True)[1] if len(ev) else label
    return ev


def spread_comb(ev, cfg):
    """If the OFF scans show at least half of the comb lines that pass every other check in a family,
    reject the other lines too."""
    if len(ev):
        line = ev["comb_on"] > cfg.comb_on
        seen, rest = (np.bincount(ev["group"], line & (ev["reason"] == k)) for k in (7, 0))
        ev["reason"][line & np.isin(ev["reason"], (0,) + VARIABLE) & ((seen > 0) & (seen >= rest))[ev["group"]]] = 7
    return ev


def count_background(ev, control):
    """How many control families, which do not come from the target, are at least as significant as each event.

    Events that vary (VARIABLE) are compared with a control that may vary as well.
    """
    varies = np.isin(ev["reason"], VARIABLE)
    for sel, reasons in ((~varies, (0,)), (varies, (0,) + VARIABLE)):
        c = control[np.isin(control["reason"], reasons)]
        best = np.zeros(int(control["group"].max()) + 1 if len(control) else 0)
        np.maximum.at(best, c["group"], c["sigma"])
        best = np.sort(best[best > 0])
        ev["background"][sel] = len(best) - np.searchsorted(best, ev["sigma"][sel])
    return ev


def search_cadence(paths, pattern=None, max_drift=4.0, config=None, coarse=None, wide=False, **options):
    """Search a cadence of .h5/.fil files (up to 8 scans).

    pattern: string such as "ABACAD"; scans labelled like the first one are ON.
    coarse: optional range of coarse channels. wide: also look for signals 0.7 to 23 kHz wide in
    the same pass over the files. Returns a CadenceResult.
    """
    specs = [p if hasattr(p, "rows") else Spectrogram(p) for p in paths]
    pattern = pattern or "ABACAD"[:len(specs)]
    if len(pattern) != len(specs):
        raise ValueError(f"pattern {pattern!r} does not match {len(specs)} scans")
    on = np.array([c == pattern[0] for c in pattern])
    if on.sum() < 2 or len(on) > 8:
        raise ValueError("the joint search needs 2 to 8 scans, at least two of them ON; "
                         "use pipeline.search_file for a single scan")
    longest = max(s.rows for s in specs)
    if longest > bank.SEG + 2:                    # up to 18 rows: the first 16 are used
        specs = [s.binned(-(-longest // bank.SEG)) for s in specs]
    s0 = specs[0]
    if any(abs(s.tsamp / s0.tsamp - 1) > 1e-6 for s in specs):
        raise ValueError("the scans must have rows of equal length")
    for s in specs[1:]:
        if (s.channels, s.fch1, s.foff) != (s0.channels, s0.fch1, s0.foff):
            raise ValueError(f"{s.path.name} has a different frequency axis from {s0.path.name}")
    cfg = replace(config or CadenceConfig(), **options)
    epoch = np.array([(s.tstart - s0.tstart) * 86400 / s0.tsamp for s in specs])
    unit = abs(drift_unit(s0))
    accel = cfg.max_accel
    if accel is None:
        accel = 1.5 * EARTH * max(abs(s0.frequency(0)), abs(s0.frequency(s0.channels))) * 1e6
    accel_ch = accel * s0.tsamp ** 2 / abs(s0.foff * 1e6)
    pieces = [(i, 0) for i in range(len(specs))]
    ws = None
    if wide:
        from .wide import WideConfig, WideSearch
        ws = WideSearch(specs, on, max_drift, WideConfig())
        if on.all() or len({s.rows for s in specs}) > 1 or s0.rows < 2:
            raise ValueError("the wide search needs OFF scans and scans of equal length")
        if ws.core != s0.fine or ws.pad > (PAD if s0.channels > s0.fine else 0):
            raise ValueError("this file layout or drift limit needs a separate wide search")
    found = []
    events, hits = _run(specs, pieces, epoch, on, max_drift, accel_ch, cfg, coarse, ws, found)
    ev = np.concatenate(events) if events else np.empty(0, EVENT)
    ev = ev[np.argsort(-ev["sigma"])]
    pair, pulsed = [], []
    for i, label in enumerate((on, ~on)):
        ons = np.flatnonzero(label)
        ref = epoch[ons[len(ons) // 2]] if len(ons) else 0.0
        times = epoch.min() - ref, epoch.max() + bank.SEG - 1 - ref
        pulsed.append(group(check_pulsed(ev[(ev["control"] == i) & (ev["source"] == 2)], label, times, cfg), GROUP_REACH))
        e = check(ev[(ev["control"] == i) & (ev["source"] != 2)], label, times, cfg)
        pair.append(spread_comb(group(e, GROUP_REACH), cfg))
    ev, ctl = pair
    for e, p in zip(pair, pulsed):                    # the same signal in both lists
        e = e[np.isin(e["reason"], (0, 7))]
        for i in np.flatnonzero(p["reason"] == 0):
            same = e["reason"][(np.abs(e["channel"] - p["channel"][i]) < 12 + p["width"][i])
                               & (np.abs(e["drift"] - p["drift"][i]) < 0.3 + 0.1 * abs(p["drift"][i]))]
            if len(same):
                p["reason"][i] = same.max() or SEEN    # a line of a comb that the OFF scans show stays one
    pulse, pulse_ctl = pulsed
    if cfg.control and on.sum() == (~on).sum():
        ev, pulse = count_background(ev, ctl), count_background(pulse, pulse_ctl)
    else:
        ev["background"], ctl = -1, None              # not measured
        pulse["background"], pulse_ctl = -1, None
    if cfg.pulses and min(s.rows for s in specs) < bank.SEG:
        warnings.warn(f"pulsed signals were not searched: that needs {bank.SEG} rows in every scan")
        pulse = pulse_ctl = None
    combs = comb_ctl = None
    if cfg.combs:
        from .comb import CADENCE_COMB, group_combs
        found = np.concatenate([np.empty(0, CADENCE_COMB), *found])
        combs, comb_ctl = (np.sort(found[found["control"] == i], order="sigma")[::-1] for i in (0, 1))
        for c in (combs, comb_ctl):
            group_combs(c, specs[0].fine)
        good = comb_ctl[comb_ctl["reason"] == 0]
        good = np.sort([good["sigma"][good["group"] == g].max() for g in np.unique(good["group"])])
        combs["background"] = len(good) - np.searchsorted(good, combs["sigma"]) if ctl is not None else -1
        comb_ctl = comb_ctl if ctl is not None else None
    return CadenceResult(ev, ctl, [np.concatenate(h) for h in hits], specs, pulse, pulse_ctl, combs, comb_ctl,
                         *(ws.result() if wide else ()))
