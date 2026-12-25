"""GPU drift search of one 16-row spectrogram chunk (rows x channels)."""
from dataclasses import dataclass
import warnings
from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np

from . import bank, noise

HERE = Path(__file__).parent
CAND = np.dtype([("tag", "i4"), ("pos", "i4"), ("score", "f4"), ("pad", "i4")])
TRACK = np.dtype([("f0", "f4"), ("slope", "f4"), ("half", "f4"), ("score", "f4")])
HIT = np.dtype([("channel", "f8"), ("drift", "f8"), ("width", "f4"), ("snr", "f4"),
                ("sigma", "f4"), ("kind", "u1"), ("on_fraction", "f4"), ("round", "u1")])
KINDS = ("tone", "wide", "burst")
CELL = 16
BURST_OVERLAP = 0.95      # extra scout margin for the non-linear burst statistic
SCOUT_FLOOR = 3.4         # below this the scout would flag most tiles, so search everything
SCOUT_MARGIN = 0.5        # with these margins the scout lost 1 of 10513 detections
REFINE_MARGIN = 0.6       # tones this far below the cut are re-scored with the exact tone shape
REFINE_STEPS = 5          # track ends are moved by up to this many quarter grid steps
REFINE_TRIALS = (0.7, 0.35, 0.85, 1.5, 1.9, 1.9)      # log2 of the extra trials this adds, by level
LEVEL0 = 0                # significances are quoted for the number of trials on this level
TILES = {True: 256, False: 192}      # grid positions per tile on the half-channel / coarser grids


NARROW = 4.0              # channels: templates of levels 0 and 1, which may use the local background
SIDE = -1                 # data index of the decimated local copy, which only the scout of level 1 needs
RANK_MAP = noise.linear_map(1e6)      # significance of Gaussian noise


@dataclass(frozen=True)
class Config:
    """Search settings. Drift and width are in channels per time step and channels."""
    max_drift: float = 26.0
    max_width: float = 64.0
    threshold: float = 8.0      # Gaussian-equivalent sigma (false-alarm calibrated)
    burst: bool = True          # also search for tones that are on for part of the scan
    rounds: int = 16            # maximum search / blank passes
    stats_width: int = 4096     # channels per noise estimate
    clip: float = 4.0
    flatten: int = 128          # block (channels) for removing wideband bursts from single rows; 0: off
    refine: bool = True         # re-score tones with the exact shape of a drifting tone
    local: float = 1.04         # local background where the noise exceeds the radiometer value this much; 0: off
    medium: int = 256           # there, channels over which the background of all other templates is taken; 0: 4096
    shallow: float = 1e9        # wider steady hits are not blanked for templates that use the local background
    scout: bool = True          # two-stage search; False evaluates every template everywhere
    dc_period: int = 0          # fine channels per coarse channel; drops each centre channel


@lru_cache(maxsize=None)
def _common():
    return cp.RawModule(code=(HERE / "common.cu").read_text())


@lru_cache(maxsize=None)
def _tone_edge():
    """Running integral of sinc^2 on [-8, 8], for the smeared tone shape."""
    x = np.linspace(-8, 8, 512 * 16 + 1)
    y = np.sinc(x) ** 2
    s = np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2) * (x[1] - x[0])])
    return cp.asarray(s[::16].astype("f4"))


def _path_code():
    """Unrolled path sums: compile-time offsets avoid table lookups in the inner loop."""
    piece, start, inner = bank.segment_tables()
    assert start.min() >= 0 and start.max() <= 12
    add = lambda o: f"tid + {o}" if o else "tid"
    pieces = []
    for g in range(4):
        pieces.append("{ const float a = u[%d][tid];" % (4 * g))
        for j in range(4):
            pieces.append(f"s1[{4 * g + j}][tid] = a + " + " + ".join(
                f"u[{4 * g + r}][{add(inner[j][r])}]" for r in (1, 2, 3)) + ";")
        pieces.append("}")
    paths = ["s = " + " + ".join(f"s1[{4 * g + piece[k]}][{add(start[k, g])}]" for g in range(4))
             + f"; KEEP({k})"
             for k in range(bank.SEG)]
    return " ".join(pieces), " ".join(paths)


@lru_cache(maxsize=None)
def _search_module(half, trials, pulse, planes=False):
    tile = TILES[half]
    head = "\n".join(f"#define {k} {v}" for k, v in dict(
        HALF=int(half), TILE_W=tile, MARGIN=60, NTRIAL=len(trials), CELL=CELL, PULSE=int(pulse), PLANES=int(planes),
        PULSE_CUT=f"{noise.BURST_CUT}f", NTHREAD=(tile + 16 + 31) // 32 * 32, PIECES=_path_code()[0], PATHS=_path_code()[1]).items())
    # The trial table is part of the source text: CuPy reuses modules with identical source, so
    # tables written after compilation would be shared between different searches.
    lit = lambda a: "{" + ", ".join(a) + "}"
    head += "\n" + "\n".join((
        f"__constant__ int c_block[NTRIAL] = {lit(str(t.block) for t in trials)};",
        f"__constant__ int c_sign[NTRIAL] = {lit(str(t.sign) for t in trials)};",
        "__constant__ float c_kernel[NTRIAL][8] = "
        + lit(lit(f"{w:.9e}f" for w in (t.kernel + (0.0,) * 8)[:8]) for t in trials) + ";"))
    mod = cp.RawModule(code=head + "\n" + (HERE / "search.cu").read_text())
    return mod.get_function("search_level"), tile


def covering(n, size, lo, hi):
    """Indices of blocks of `size` that touch any interval [lo, hi], or None when most do."""
    nt = int(np.ceil(n / size))
    ends = np.clip(np.stack([lo // size, hi // size + 1]), 0, nt).astype(int)
    mark = np.bincount(ends[0], minlength=nt + 1) - np.bincount(ends[1], minlength=nt + 1)
    idx = np.flatnonzero(np.cumsum(mark)[:nt] > 0)
    return None if len(idx) > 0.8 * nt else idx.astype("i4")


def merged(n, lo, hi, size=256):
    """The same intervals rounded outwards to multiples of `size` and joined where they touch."""
    nt = -(-n // size)
    ends = np.clip(np.stack([lo // size, hi // size + 1]), 0, nt).astype(int)
    mark = np.cumsum(np.bincount(ends[0], minlength=nt + 1) - np.bincount(ends[1], minlength=nt + 1)) > 0
    edge = np.flatnonzero(np.diff(np.concatenate([[False], mark, [False]])))
    return edge[::2] * size, edge[1::2] * size - 1


class _Pass:
    """One compiled kernel run over a grid, with its score calibration."""

    def __init__(self, step, half, data, trials, pulse, shape):
        self.trials, self.pulse, self.data = tuple(trials), pulse, data
        self.fn, self.tile = _search_module(half, self.trials, pulse)
        k0 = np.array(self.trials[0].kernel[:4])
        cells = int(max(step, 1))
        row_shape = noise.kernel_shape(shape, np.repeat(k0 / np.sqrt(cells), cells))
        self.map = noise.burst_map(row_shape) if pulse else noise.linear_map(row_shape * bank.SEG)
        self.step = step                                # channels per grid position

    def tiles(self, n, spans):
        """Tiles covering start positions inside channel intervals `spans` (None: everything)."""
        size = self.tile * self.step
        idx = None if spans is None else covering(n, size, *spans)
        return (None, int(np.ceil(n / size))) if idx is None else (idx, len(idx))


class _Launch(_Pass):
    """Search of one level with one statistic, the scout that guards it, and candidate decoding."""

    def __init__(self, index, level, trials, pulse, shape):
        g = bank.grid_step(level)
        super().__init__(g, level == 0, max(0, level - 1), trials, pulse, shape)
        self.level, self.tag = level, index << 16
        self.scout = _Pass(bank.grid_step(level + 1), False, SIDE if level == 1 else level, bank.scout_trials(level, trials),
                           pulse, shape)
        self.overlap = bank.SCOUT_OVERLAP[min(level, 1)] * (BURST_OVERLAP if pulse else 1.0)
        self.slope = np.array([[t.sign * (t.block + k / (bank.SEG - 1)) * g
                                for k in range(bank.SEG)] for t in self.trials], "f4")
        self.width = np.array([t.width * max(g, 1) for t in self.trials], "f4")
        # channel of a grid position: level 0 pos/2; else centre of the kernel (+0.5 cell)
        self.scale, self.shift = (0.5, 0.0) if level == 0 else (g, g - 0.5)
        self.wide = np.array([level > 0 and t.block < 2 for t in self.trials])
        self.tone = np.array([not pulse and (level == 0 or t.block >= 2) for t in self.trials])
        self.extra = REFINE_TRIALS[min(level, len(REFINE_TRIALS) - 1)]
        self.margin = 0.0                               # how far below the cut candidates are taken
        self.cut = lru_cache(maxsize=8)(self._cut)
        self.sigma = lru_cache(maxsize=None)(lambda extra: noise.rescaled_map(self.map, extra - self.octaves))
        self.rank = lru_cache(maxsize=None)(lambda extra: noise.rescaled_map(RANK_MAP, extra - self.octaves))

    # Coarser grids have fewer independent positions: give every octave the same number of false
    # alarms, so broad and fast tracks are not held to the threshold of the finest grid.
    @property
    def octaves(self):
        return max(0, self.level - LEVEL0)

    def _cut(self, threshold):
        return float(noise.rescale_trials(threshold, self.octaves))

    def scout_sigma(self, threshold):
        r = self.overlap
        return r * (self.cut(threshold) - self.margin) - SCOUT_MARGIN * np.sqrt(1 - r * r)


@lru_cache(maxsize=1)
def plan(channels, config, pixel_shape):
    """The search plan of the last file, kept because the next one is usually alike."""
    return Searcher(channels, config, pixel_shape)


def _smooth(level, blocks, n, width, reach, step=4):
    """Running median over `reach` + 1 hops of the levels of local_level, taken every `step` hops.

    `blocks`: the listed blocks of `width` channels. Hops without data or outside the array do not count;
    where a median has none, its neighbour is used, and 0 (missing) where that has none either.
    """
    v = level.reshape(len(blocks), -1, level.shape[1])
    hops, half = v.shape[1], reach // 2
    first = blocks[:, None] * width + (cp.arange(hops) - (hops - width // 16) // 2) * 16      # channel of each hop
    v = cp.where((v > 0) & ((first >= 0) & (first <= n - 32))[:, :, None], v, cp.nan)
    at = np.arange(0, hops - 1 + step, step).clip(0, hops - 1)
    pick = at[:, None] + np.arange(-half, half + 1)
    v = v[:, cp.asarray(pick.clip(0, hops - 1))]                                # [block, at, hop, row]
    v[:, cp.asarray((pick < 0) | (pick >= hops))] = cp.nan
    v = cp.sort(v, axis=2)                                                      # NaN last
    m = (~cp.isnan(v)).sum(axis=2, keepdims=True)
    mid = cp.take_along_axis(v, cp.maximum(m - 1, 0) // 2, 2) + cp.take_along_axis(v, cp.minimum(m // 2, v.shape[2] - 1), 2)
    mid = cp.where(m > 0, mid / 2, 0)[:, :, 0]                                  # [block, at, row]
    j = np.minimum(np.arange(hops) // step, len(at) - 2)
    u = cp.asarray(((np.arange(hops) - at[j]) / (at[j + 1] - at[j])).astype("f4"))[:, None]
    a, b = mid[:, j], mid[:, j + 1]
    out = cp.where((a > 0) & (b > 0), a * (1 - u) + b * u, cp.maximum(a, b))
    return cp.ascontiguousarray(out.reshape(level.shape).astype("f4"))


class Searcher:
    """Reusable search plan for chunks of `channels` channels and 16 rows."""

    def __init__(self, channels, config=Config(), pixel_shape=102.0, capacity=1 << 20):
        self.n, self.cfg = int(channels), config
        self.shape = float(pixel_shape)
        self.pixel = None           # shape of one pixel, if not implied by the number of rows
        top, by_drift, by_width = bank.levels_for(config.max_drift, config.max_width)
        self.launches = []
        for level in range(top + 1):
            slope_cap = config.max_drift / bank.grid_step(level)
            tr = bank.level_trials(level, drifting=level <= by_drift, wide=level <= by_width,
                                   max_slope=slope_cap)
            if tr:
                self._add(level, tr, False)
            if config.burst and level <= by_drift:
                self._add(level, bank.level_trials(level, wide=False, max_slope=slope_cap), True)
        self.levels = top
        step = bank.grid_step(top)
        self.margin = 8 * step                      # start positions of one track on different grids
        self.reach = config.max_drift * bank.SEG + max(ln.width.max() for ln in self.launches) / 2 + self.margin
        self.capacity = capacity
        self.count = cp.zeros(1, "u4")
        self.cand = cp.empty(capacity * CAND.itemsize, "u1")
        self.work = [cp.empty((bank.SEG, self.n >> max(0, j - 1)), "f4") for j in range(1, top + 2)]
        self.overflowed = False
        self.broad = self.side = None   # see _localise and _decimate
        self.bursts = True              # off for padded scans, for which they are not calibrated

    def layers(self):
        """The arrays that hold normalised data at full resolution."""
        return [self.work[0]] if self.broad is None else [self.work[0], self.broad]

    def _add(self, level, trials, pulse):
        if trials:
            ln = _Launch(len(self.launches), level, trials, pulse, self.shape)
            if self.cfg.refine and ln.tone.any():
                ln.margin = REFINE_MARGIN
            self.launches.append(ln)

    # -- stages ---------------------------------------------------------------------------------
    def normalise(self, raw, first=0):
        """Robust per-row, per-block normalisation into the level-1 (channel) grid."""
        rows, n = raw.shape
        if rows > bank.SEG:
            raise ValueError("the kernel searches at most 16 rows; use pipeline.search_file for longer scans")
        width = min(self.cfg.stats_width, n)
        nb = n // width
        mu, sd = cp.empty((rows, nb), "f4"), cp.empty((rows, nb), "f4")
        c = _common()
        c.get_function("block_stats")((nb, rows), (256,), (raw, np.int32(n), np.int32(width),
                                      np.float32(self.cfg.clip), mu, sd, np.intp(0)))
        c.get_function("normalise")((-(-n // 256),), (256,), (raw, np.int32(n), np.int32(rows),
                                    np.int32(width), np.int32(nb),
                                    np.int32(self.cfg.dc_period), np.int32(first), mu, sd, self.work[0]))
        self.broad = None
        if self.cfg.flatten:
            self._flatten(self.work[0], rows, n)
        if self.cfg.local and width == 4096:
            self._localise(raw, rows, n, nb, mu, sd, first)
            if self.broad is not None and self.cfg.flatten and self.cfg.medium:
                self._flatten(self.broad, rows, n)
        if rows < bank.SEG:                 # pad short scans, keeping unit variance of the path sums
            for y in self.layers():
                y[:rows] *= (bank.SEG / rows) ** 0.5
                y[rows:] = 0
        return self.work[0]

    def _localise(self, raw, rows, n, nb, mu, sd, first):
        """Normalise blocks whose noise is well above the radiometer value locally, for templates of up
        to NARROW channels. The others would lose power to so local a background: they use `broad`,
        where it is the running median of the same levels over `medium` channels."""
        shape = self.pixel or self.shape * bank.SEG / rows      # of one pixel
        q = cp.median(sd / cp.maximum(mu, 1e-30), axis=0) * shape ** 0.5 > self.cfg.local
        q = cp.convolve(q.astype("f4"), cp.ones(3, "f4"))[1:nb + 1] > 0.5
        todo = cp.flatnonzero(q).astype("i4")
        m = len(todo)
        self.broad = self.work[0].copy() if m else None
        c, hops, steps, width = _common(), 256 + 2 * 26, 33, 4096
        for a in range(0, m, 256):                              # bounded scratch memory
            part = todo[a:a + 256]
            k = len(part)
            level, spread = cp.empty((k * hops, rows), "f4"), cp.empty((k * steps, rows), "f4")
            size, root = (np.int32(n), np.int32(width)), np.float32(shape ** 0.5)
            c.get_function("local_level")((k * hops, rows), (32,), (
                raw, *size, np.int32(hops), np.int32(rows), np.float32(1 + 1 / (3 * shape)), part, level))
            for y, lev in ((self.work[0], level),
                           (self.broad, _smooth(level, part, n, width, self.cfg.medium // 16) if self.cfg.medium else None)):
                if lev is None:
                    continue
                c.get_function("local_spread")((k * steps, rows), (256,), (
                    raw, *size, np.int32(hops), np.int32(steps), np.int32(rows), root, part, lev, spread))
                c.get_function("local_apply")((k * 16,), (256,), (
                    raw, *size, np.int32(hops), np.int32(steps), np.int32(rows), root, np.int32(self.cfg.dc_period),
                    np.int32(first), part, lev, spread, y))

    def _flatten(self, y, rows, n):
        c, width = _common(), self.cfg.flatten
        limit = 8 * width ** -0.5                    # 8 standard errors of a block mean
        flag = cp.empty(n // width, "u1")
        c.get_function("burst_flags")((n // width,), (32,), (
            y, np.int32(n), np.int32(rows), np.int32(width), np.float32(limit / 2),
            np.float32(1.25), flag))
        todo = cp.flatnonzero(flag).astype("i4")     # everything else is noise or steady
        m = len(todo)
        if not m:
            return
        mu, sd = cp.empty((rows, m), "f4"), cp.empty((rows, m), "f4")
        c.get_function("block_stats")((m, rows), (256,), (y, np.int32(n), np.int32(width),
                                      np.float32(self.cfg.clip), mu, sd, todo))
        # typical row: median level and lower quartile of the spread
        mu0 = cp.partition(mu, rows // 2, axis=0)[rows // 2]
        sd0 = cp.partition(sd, rows // 4, axis=0)[rows // 4]
        c.get_function("flatten")((m,), (width,), (
            y, np.int32(n), np.int32(rows), np.int32(width), todo, np.int32(m),
            np.float32(limit), np.float32(1.4), mu, sd, mu0, sd0))

    def _decimate(self):
        fn = _common().get_function("decimate")
        chain = [self.layers()[-1]] + self.work[1:]
        pairs = list(zip(chain, chain[1:]))
        if self.broad is not None and len(self.work) > 1:
            if self.side is None:
                self.side = cp.empty_like(self.work[1])
            pairs.append((self.work[0], self.side))
        for a, b in pairs:
            fn((-(-b.shape[1] // 256),), (256,), (a, np.int32(a.shape[1]), np.int32(bank.SEG), b))

    def _run(self, p, threshold, spans, tag=0):
        tiles, nt = p.tiles(self.n, spans)
        y = self.work[p.data] if p.data != SIDE else self.work[1] if self.broad is None else self.side
        if nt:
            if tiles is not None:
                key = tiles.tobytes()               # most launches of a round share their tiles
                if key not in self.tile_lists:
                    self.tile_lists[key] = cp.asarray(tiles)
                tiles = self.tile_lists[key]
            p.fn((nt,), ((p.tile + 47) // 32 * 32,), (
                y, np.int32(y.shape[1]), tiles if tiles is not None else np.intp(0), np.int32(tag),
                np.float32(p.map.inverse(threshold)), self.cand, self.count, np.uint32(self.capacity)))
        return nt

    def _drain(self):
        m = int(self.count[0])
        if m > self.capacity:
            warnings.warn(f"{m - self.capacity} of {m} candidate cells did not fit in the buffer, so signals of this "
                          "chunk may be missing. Raise the threshold or use smaller chunks.", RuntimeWarning, stacklevel=2)
            self.overflowed, m = True, self.capacity
        self.count[...] = 0
        return np.frombuffer(self.cand[:m * CAND.itemsize].get().tobytes(), CAND)

    def _candidates(self, threshold, changed=None):
        """All cells above threshold; `changed` limits the search to channel intervals."""
        self.count[...] = 0
        self.tile_lists = {}
        spans = {}
        if self.cfg.scout:
            for i, ln in enumerate(self.launches):
                sg = ln.scout_sigma(threshold)
                if sg > SCOUT_FLOOR and (self.bursts or not ln.pulse):
                    self._run(ln.scout, sg, changed, i << 16)
                    spans[i] = None
            c = self._drain()
            cells = self._by_launch(c["tag"])
            for i in spans:
                ln = self.launches[i]
                pos = c["pos"][cells[i]] // CELL * CELL
                g = ln.scout.step
                spans[i] = ((pos - 4) * g, (pos + CELL + 4) * g)
        for i, ln in enumerate(self.launches):
            if self.bursts or not ln.pulse:
                self._run(ln, ln.cut(threshold) - ln.margin, spans.get(i, changed), ln.tag)
        c = self._drain()
        m = len(c)
        ch, dr, wd, st = (np.empty(m) for _ in range(4))
        kind, rank = np.empty(m, "u1"), np.empty(m)
        score, step = c["score"].astype("f8"), np.zeros(m)
        trial, path = (c["tag"] >> 8) & 255, c["tag"] & 255
        mine = self._by_launch(c["tag"])
        for i, ln in enumerate(self.launches):
            s = mine[i]
            if len(s):
                ch[s] = c["pos"][s] * ln.scale + ln.shift
                dr[s], wd[s] = ln.slope[trial[s], path[s]], ln.width[trial[s]]
                if ln.margin:
                    step[s] = np.where(ln.tone[trial[s]], bank.grid_step(ln.level) / 4, 0)
                kind[s] = 2 if ln.pulse else ln.wide[trial[s]].astype("u1")
        t = np.flatnonzero(step)
        if len(t):
            ch[t], dr[t], score[t] = self._refine(ch[t], dr[t], step[t])
            wd[t] = np.maximum(1, np.abs(dr[t]))
        # Which of several touching tracks describes a signal best is a matter of S/N. Significance
        # favours wide templates for bright signals, because sums of more pixels are more Gaussian.
        for i, ln in enumerate(self.launches):
            for refined in (False, True):
                s = mine[i][(step[mine[i]] > 0) == refined]
                if len(s):
                    extra = ln.extra if refined else 0.0
                    st[s] = ln.sigma(extra)(score[s])
                    rank[s] = st[s] if ln.pulse else ln.rank(extra)(score[s])
        ok = st >= threshold
        return tuple(v[ok] for v in (ch, dr, wd, st, kind, score, rank))

    def _by_launch(self, tag):
        """Indices of the candidates of each launch."""
        which = (tag >> 16).astype("u1")
        ends = np.cumsum(np.bincount(which, minlength=len(self.launches)))
        return np.split(np.argsort(which, kind="stable"), ends[:-1])

    def _refine(self, ch, dr, step):
        """Best position, drift and S/N of a drifting tone near each candidate."""
        k, base, res = 2 * REFINE_STEPS + 1, np.floor(ch), np.empty((len(ch), 3))
        for y, i in self.by_layer(self.layers(), np.where(step > 0.3, NARROW, 0), 0):    # levels 0 and 1, others
            out = cp.empty((len(i), 3), "f4")
            _common().get_function("refine_tones")((len(i),), (k * k,), (
                y, np.int32(self.n), np.int32(bank.SEG), cp.asarray(base[i].astype("i4")),
                cp.asarray(np.stack([ch[i] - base[i], dr[i], step[i]], 1).astype("f4")),
                np.int32(len(i)), np.int32(REFINE_STEPS), _tone_edge(), out))
            res[i] = out.get()
        return res[:, 0] + base, res[:, 1], res[:, 2]

    def blanks(self, tr, width, drift, layers=None):
        """The tracks to blank in each layer. The local background already removes signals much wider
        than a few channels, so they need not take the narrow ones on top of them along."""
        return [tr] if (layers or len(self.layers())) == 1 else [tr[(width < self.cfg.shallow) | (np.abs(drift) > width / 2)], tr]

    @staticmethod
    def by_layer(layers, width, drift):
        """(array, indices) of the layer that suits each track."""
        broad = (width >= NARROW - 0.01) | (np.abs(drift) > NARROW + 0.2)
        if len(layers) == 1:
            return [(layers[0], np.arange(len(broad)))] if len(broad) else []
        return [(y, i) for y, i in zip(layers, (np.flatnonzero(~broad), np.flatnonzero(broad))) if len(i)]

    def _select(self, ch, dr, wd, rank, score):
        """Strongest member of every group of touching tracks."""
        # Half-width to blank: template, in-row drift, and sinc^2 sidelobes above ~0.3 sigma
        amp = np.maximum(score, 0) / np.sqrt(bank.SEG) * np.sqrt(np.maximum(wd, 1))
        half = wd / 2 + np.abs(dr) / 2 + 1.5 + np.minimum(np.sqrt(0.34 * amp), 2000)
        mid = ch + dr * (bank.SEG - 1) / 2
        o = np.argsort(mid, kind="stable")
        tr = np.empty(len(o), TRACK)
        tr["f0"], tr["slope"], tr["half"], tr["score"] = ch[o], dr[o], half[o], rank[o]
        reach = 2 * half.max() + np.abs(dr).max() * (bank.SEG - 1) + 2
        keep = cp.empty(len(o), "u1")
        _common().get_function("select_tracks")(
            (-(-len(o) // 256),), (256,),
            (cp.asarray(tr.view("f4")), cp.asarray(mid[o].astype("f4")), np.int32(len(o)),
             np.int32(bank.SEG), np.float32(reach), np.float32(1.0), keep))
        k = np.flatnonzero(keep.get())
        return o[k], tr[k]

    def search(self, raw, normalised=False, first=0):
        """Search one chunk; returns a HIT array ordered by significance.

        `first` is the file channel of column 0 (locates the DC channels). Afterwards work[0]
        holds the normalised data with every hit blanked. raw=None: search what `normalise` left.
        """
        if raw is None:
            pass
        elif normalised:
            self.broad = None
            self.work[0][...] = raw
        else:
            self.normalise(raw, first)
        spans, found = None, []
        common = _common()
        for rnd in range(self.cfg.rounds):
            self._decimate()
            ch, dr, wd, st, kind, score, rank = self._candidates(self.cfg.threshold, spans)
            if not len(ch):
                break
            idx, tr = self._select(ch, dr, wd, rank, score)
            rest = np.delete(ch, idx)
            m = len(idx)
            p = np.empty((m, bank.SEG), "f4")
            for y, i in self.by_layer(self.layers(), wd[idx], dr[idx]):
                prof = cp.empty((len(i), bank.SEG), "f4")
                common.get_function("track_profiles")(
                    (-(-prof.size // 256),), (256,),
                    (y, np.int32(self.n), np.int32(bank.SEG), cp.asarray(tr[i].view("f4")),
                     cp.asarray(wd[idx][i].astype("f4")), np.int32(len(i)), prof))
                p[i] = prof.get()
            h = np.empty(m, HIT)
            h["channel"], h["drift"], h["width"] = ch[idx], dr[idx], wd[idx]
            h["snr"], h["sigma"], h["kind"], h["round"] = p.sum(1) / 4, st[idx], kind[idx], rnd
            # effective fraction of rows that carry the power (participation ratio)
            pos = np.maximum(p, 0)
            h["on_fraction"] = pos.sum(1) ** 2 / np.maximum((pos ** 2).sum(1), 1e-9) / bank.SEG
            found.append(h)
            for y, b in zip(self.layers(), self.blanks(tr, wd[idx], dr[idx])):
                if len(b):
                    common.get_function("blank_tracks")((len(b),), (64,), (
                        y, np.int32(self.n), np.int32(bank.SEG), cp.asarray(b.view("f4")), np.int32(len(b))))
            end = tr["f0"] + tr["slope"] * (bank.SEG - 1)
            # Search again wherever a track can meet a blanked one, and around the tracks that were
            # suppressed: what suppressed them may itself be gone now.
            lo, hi = np.minimum(tr["f0"], end) - tr["half"], np.maximum(tr["f0"], end) + tr["half"]
            spans = merged(self.n, np.concatenate([lo - self.reach, rest - self.margin]),
                           np.concatenate([hi + self.reach, rest + self.margin]))
        else:
            warnings.warn(f"stopped after {self.cfg.rounds} search rounds with signals left; "
                          "weak ones next to strong interference may be missing", RuntimeWarning, stacklevel=2)
        self.rounds_used = rnd + 1
        out = np.concatenate(found) if found else np.empty(0, HIT)
        return out[np.argsort(-out["sigma"], kind="stable")]
