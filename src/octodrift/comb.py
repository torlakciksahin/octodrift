"""Search for drifting combs: evenly spaced tones that are too weak to be detected one by one.

Pulsed and modulated transmitters put their power into many equally spaced lines that share one
drift rate. For each drift rate, every position gets a weight that rises steeply with its path sum.
An FFT autocorrelation then holds the product of the weights of all pairs, by distance. Pairs of
teeth lie at multiples of the spacing, so the sum over its first 4, 16 or 64 multiples stands out.
Every candidate is then measured by stacking its teeth.

Cost is one FFT pair per drift path, independent of the number of teeth and phases, whereas folding
every (drift, spacing, phase) directly would take ~10^13 sums per coarse channel.
"""
from functools import lru_cache

import cupy as cp
import numpy as np
from scipy import special

from . import bank, noise
from .cadence import _level_paths
from .search import HERE, _common, _search_module

COMB = np.dtype([("channel", "f8"), ("spacing", "f8"), ("drift", "f8"), ("teeth", "i4"),
                 ("tooth_snr", "f4"), ("snr", "f4"), ("sigma", "f4"), ("pair_sigma", "f4"),
                 ("track", "i4"), ("level", "i4"),            # index of the drift path, and its grid
                 ("other", "f4")])                            # S/N at slightly different spacings
STEEP, LIMIT = 1.4, 4.0  # weight of a path sum z: exp(STEEP * z), with z limited to 0..LIMIT. Steeper weights
                        # are a little more sensitive, but noise then gives many false pairs
POOL = 4                # grid positions per bin
MULTIPLES = (4, 16, 64) # multiples of the spacing over which pairs are added
PAIR_CUT = 5.5          # pair excess that earns a stacking step
TRY = 6                 # strongest pair candidates that are stacked, for every octave of spacing: dense
                        # interference gives strong pairs at all small spacings
OTHER = (-0.031, -0.019, -0.011, 0.013, 0.023, 0.029)     # relative change of the spacing in the check that
OWN = 1.5               # a comb is this many times stronger at its own spacing: clumps add up at any spacing
OWN_CADENCE = 2.0       # the same for the sum of the ON scans, where clumps of interference add up further
BRIGHT = 4.5            # sigma of a channel in the OFF scans above which it is left out of the ON scans
CHUNK = 512             # neighbouring spacings that share one background level


@lru_cache(maxsize=None)
def _module():
    return cp.RawModule(code=(HERE / "comb.cu").read_text())


def _weights(rows, smap):
    """Weights of the bins of path sums stored as (S/N + 4) * 2048, with zero mean and unit variance."""
    nb = rows.shape[1] // POOL
    z = cp.clip((rows[:, :nb * POOL].astype("f4") / 2048 - 4) * (LIMIT / smap.inverse(LIMIT)), 0, LIMIT)
    x = cp.exp(STEEP * z).reshape(-1, nb, POOL).sum(2)
    x -= x.mean(1)[:, None]
    return x / cp.maximum(x.std(1), 1e-6)[:, None]


def _autocorrelation(x):
    nb = x.shape[1]
    return cp.fft.irfft(cp.abs(cp.fft.rfft(x, 2 * nb, axis=1)) ** 2, 2 * nb, axis=1)[:, :nb]


def _planes(y, level, shape):
    """Path sums [path, position] as (S/N + 4) * 2048, their slopes and the score calibration."""
    trials, slope = _level_paths(level)
    fn, tile = _search_module(level == 0, trials, False, planes=True)
    n = y.shape[1]
    npos = 2 * n if level == 0 else n
    plane = cp.empty((len(slope), npos), "u2")
    fn((-(-npos // tile),), ((tile + 47) // 32 * 32,), (
        y, np.int32(n), np.intp(0), np.int32(0), np.float32(0), plane, cp.zeros(1, "u4"), np.uint32(0)))
    g = bank.grid_step(level)
    return plane, slope, noise.linear_map(shape * 1.5 * bank.SEG * max(1.0, g))


def comb_search(residual, pixel_shape, max_drift=8.0, min_spacing=64.0, sigma=4.0, max_combs=40):
    """Combs in a normalised 16-row spectrogram whose individually detectable hits are blanked.

    residual: GPU array (`Searcher.work[0]` after a search), one coarse channel at a time.
    sigma: significance after all trials (4 means one false comb in ~30,000 searches).
    Returns a COMB array; `channel` is the first tooth in the first row, `drift` in channels/row.
    """
    y, found, level = cp.ascontiguousarray(residual), [], 0
    done = 0.0
    while done < max_drift and level < 6:
        if level >= 2:
            z = cp.empty((bank.SEG, y.shape[1] // 2), "f4")
            _common().get_function("decimate")((-(-z.shape[1] // 256),), (256,), (
                y, np.int32(y.shape[1]), np.int32(bank.SEG), z))
            y = z
        g = bank.grid_step(level)
        plane, slope, smap = _planes(y, level, pixel_shape)
        todo = (np.abs(slope) * g >= done) & (np.abs(slope) * g <= max_drift)
        rows, npos = (lambda i, at=None, plane=plane: _pick(plane, i, at)), plane.shape[1]
        trials = todo.sum() * npos ** 2 / 64
        for c in _search_planes(rows, npos, slope, np.flatnonzero(todo), g, level, smap, min_spacing):
            _sharpen(c, rows, npos, np.flatnonzero(np.abs(slope - slope[c["track"]]) < 1.5), slope, level, trials, True)
            c["other"] = _elsewhere(c, rows, npos, level)
            if c["snr"] >= OWN * c["other"]:
                found.append(c)
        done = 4 * g
        level += 1
        del plane
    return _distinct(found, sigma, max_combs)


def _distinct(found, sigma, max_combs):
    out = []
    for c in sorted(found, key=lambda c: -c["sigma"]):
        if c["sigma"] < sigma or len(out) >= max_combs:
            break
        if not any(_related(c, o) for o in out):
            out.append(c)
    return np.array(out, out[0].dtype) if out else np.empty(0, COMB)


def _related(a, b):
    """Same comb seen at a neighbouring drift, or at a multiple or simple fraction of its spacing."""
    dd = abs(a["drift"] - b["drift"])
    if dd > 0.3 + 0.1 * abs(b["drift"]):
        return False
    r = float(a["spacing"] / b["spacing"])
    r = max(r, 1 / r)
    q = next((q for q in range(1, 7) if abs(r * q - round(r * q)) < 0.01), 0)
    if not q:
        return False
    # The teeth must fall on each other too, within the uncertainty of the first tooth.
    step = min(a["spacing"], b["spacing"]) / q
    off = (a["channel"] - b["channel"]) / step
    return abs(off - round(off)) * step < 4 * 2.0 ** (max(a["level"], b["level"]) - 1) + bank.SEG * dd + 4 \
        or step * abs(r * q - round(r * q)) * max(a["teeth"], b["teeth"]) > step / 4      # spacing too uncertain to tell


def _search_planes(rows, npos, slope, paths, g, level, smap, min_spacing):
    """`rows(i)`: path sums of the tracks with indices i, as (S/N + 4) * 2048; `slope`: their drifts."""
    nb = npos // POOL
    low = max(8, int(min_spacing / g / POOL))
    cands, spacings = [], 0
    for b in np.array_split(paths, max(1, len(paths) // 16)) if len(paths) else ():
        r = _autocorrelation(_weights(rows(b), smap))
        for mult in MULTIPLES:
            ns = (nb // (2 * mult) - low) * mult
            if ns <= 0:
                continue
            z = cp.empty((len(b), ns), "f4")
            _module().get_function("lag_sums")((-(-ns // 256), len(b)), (256,), (
                r, np.int32(nb), np.int32(low), np.int32(mult), np.int32(ns), z))
            spacing = low + cp.arange(ns, dtype="f4") / mult
            z /= cp.sqrt(mult * nb - spacing * (mult * (mult + 1) / 2))      # pairs that can exist
            spacings = max(spacings, ns)
            if ns % CHUNK:
                z = cp.pad(z, ((0, 0), (0, -ns % CHUNK)), mode="reflect" if ns >= CHUNK else "wrap")
            z = z.reshape(len(b), -1, CHUNK)
            s = z[:, :, ::7]
            base = cp.median(s, axis=2)
            spread = 1.4826 * cp.median(cp.abs(s - base[:, :, None]), axis=2)
            at = z.argmax(2)
            v = (cp.take_along_axis(z, at[:, :, None], 2)[:, :, 0] - base) / cp.maximum(1.0, spread)
            i, j = cp.nonzero(v > PAIR_CUT)
            if len(i):
                q = (j * CHUNK + at[i, j]).get()
                i, v = i.get(), v[i, j].get()
                q, i, v = q[q < ns], i[q < ns], v[q < ns]
                cands.append(np.stack([v, b[i], low + q / mult, np.full(len(q), mult)], 1))
    trials = max(1, len(paths) * spacings * npos / 8)
    cands = np.concatenate(cands) if cands else np.empty((0, 4))
    cands = cands[np.argsort(-cands[:, 0], kind="stable")]
    octave = np.log2(cands[:, 2]).astype(int)
    keep = np.concatenate([np.flatnonzero(octave == q)[:4096] for q in np.unique(octave)] + [np.empty(0, int)])
    out = []
    seen, tried, top = [], {}, {}
    for v, p, sp, mult, q in ((*cands[i], octave[i]) for i in np.sort(keep)):
        p, mult = int(p), int(mult)
        # one stack per peak: neighbouring drifts and multiples of a stacked comb are skipped
        if tried.get(q, 0) >= TRY or v < 0.35 * top.get(q, 0) or \
                any(abs(slope[p] - slope[a]) < 0.53 and round(sp / b) in ((1,) if weak else range(1, 1 << 20))
                    and abs(sp / b - round(sp / b)) < min(0.02 * sp / b, 0.1) for a, b, weak in seen):
            continue
        tried[q], top[q] = tried.get(q, 0) + 1, max(top.get(q, 0), v)
        row = rows(np.array([p]))[0]
        sp, used, v = _refine(_autocorrelation(_weights(row[None], smap))[0], sp, mult)
        c = _stack(row, sp * POOL, used, npos)
        weak = c is None or _global_sigma(c[3], trials) < 3
        seen.append((p, sp, weak))
        if weak:
            continue
        for q in (2, 3, 5, 7):                   # the pair peak may be a multiple of the spacing
            while c[1] / q >= min_spacing / g:
                d = _stack(row, c[1] / q, c[2] * q, npos)
                if d is None or d[3] < 1.1 * c[3]:
                    break
                c = d
        for q in (2, 3):                         # or a fraction of it, if the spacing is wide
            while (d := _stack(row, c[1] * q, max(1, c[2] // q), npos)) is not None and d[3] > 1.1 * c[3]:
                c = d
        first, spc, run, snr = c
        r = np.zeros(1, COMB)[0]
        r["track"], r["level"] = p, level
        r["channel"] = first / 2 if level == 0 else first * g + g - 0.5
        r["spacing"], r["drift"], r["teeth"] = spc * g, slope[p] * g, run
        r["snr"], r["tooth_snr"], r["pair_sigma"] = snr, snr / run ** 0.5, v
        r["sigma"] = _global_sigma(snr, trials)
        out.append(r)
    return out


def _global_sigma(snr, trials):
    return float(noise.sigma_from_logp(min(special.log_ndtr(-snr) + np.log(trials), -0.7)))


def _refine(r, spacing, mult):
    """Sharpen a spacing (bins) with the autocorrelation `r` at ever larger multiples of it.

    Needs no tooth phase. Returns (spacing in bins, number of multiples used, pair significance).
    """
    nb = len(r)
    best, m = (-1.0, mult, spacing), mult
    centre, err = spacing, 1.0 / mult
    while m <= 0.75 * nb / spacing:
        sp = centre + np.arange(-8, 9) * (err / 8)
        lag = cp.rint(cp.asarray(sp)[:, None] * cp.arange(1, m + 1)).astype("i4")
        ok = lag < nb
        z = (cp.where(ok, r[cp.minimum(lag, nb - 1)], 0).sum(1)
             / cp.sqrt(cp.maximum(cp.where(ok, nb - lag, 0).sum(1), 1))).get()
        i = int(z.argmax())
        if z[i] < 0.8 * best[0]:                 # teeth do not extend this far
            break
        centre = float(sp[i])
        best = max(best, (float(z[i]), m, centre))
        err, m = 1.0 / m, m * 2
    return best[2], best[1], best[0]


def _stack(row, spacing, used, npos):
    """Run of teeth with the largest summed S/N for spacings near `spacing` (positions).

    Returns (first tooth, spacing, teeth, S/N).
    """
    k = int(npos / spacing)
    if k < 6:
        return None
    span = max(1.0 * POOL / used, 2.0 / k)
    grid = spacing + np.arange(-span, span + 1e-9, max(2.0 / k, span / 256))
    at = cp.rint(cp.asarray(grid)[:, None] * cp.arange(k)).astype("i4")
    phases = int(spacing)
    best = cp.zeros(len(grid), "u8")
    _module().get_function("stack_teeth")((-(-phases // 256), len(grid)), (256,), (
        row, np.int32(npos), at, np.int32(k), np.int32(phases), np.int32(6), best))
    i = int(best.argmax())
    phase = int(best[i]) & 0xffffffff
    where = at[i] + phase                       # measure the winner again, tooth by tooth
    z = cp.where(where < npos, row[cp.minimum(where, npos - 1)].astype("f4") / 2048 - 4, 0).get()
    cs, top = np.concatenate([[0.0], np.cumsum(z, dtype="f8")]), (0.0, 0, 6)
    run = k
    while run >= 6:
        v = (cs[run:] - cs[:-run]) / run ** 0.5
        j = int(v.argmax())
        if v[j] > top[0]:
            top = float(v[j]), j, run
        run = min(run - 1, run * 9 // 10)
    snr, first, run = top
    return (phase + first * grid[i], float(grid[i]), run, snr) if snr > 0 else None


# ---- Cadences ----------------------------------------------------------------------------------
CADENCE_COMB = np.dtype(COMB.descr + [("accel", "f8"), ("scan_snr", "f4", (8,)), ("off", "f4"), ("control", "u1"),
                                      ("reason", "u1"), ("background", "i4"), ("group", "i4")])
REASONS = ("", "not drifting", "the same spacing in an OFF scan", "strength jumps between ON scans",
           "as strong at other spacings")
OFF_SIGMA, OFF_RATIO, STEADY = 3.5, 0.1, 0.3


def cadence_combs(plan, resid, clean, pixel_shape, max_drift=8.0, min_spacing=64.0, sigma=4.0, max_combs=40):
    """Combs in the sum of the ON scans of `plan` (cadence._Plan), and what every scan shows of them.

    `resid[s]`: normalised scan s with its detectable hits blanked; `clean[s]`: the same without
    blanking. A comb is rejected if an OFF scan has one of the same spacing at a similar drift,
    whatever its phase. Channels and drifts apply at the start of the reference scan.
    """
    scans, non = [plan.ref] + plan.others, len(plan.ons)
    y, found, done, tracks = {s: resid[s] for s in scans}, [], 0.0, {}
    off = [clean[s] for s in range(len(plan.on)) if not plan.on[s]]
    if off:                         # lines that the OFF scans show too would bury everything else
        z = sum(cp.clip(v, -3, 8).sum(0) for v in off) / (bank.SEG * len(off)) ** 0.5
        z[1:-1] = cp.maximum(z[1:-1], cp.maximum(z[:-2], z[2:]))
        keep = z < max(BRIGHT, float(cp.percentile(z[::7], 60)))
        y = {s: v * keep for s, v in y.items()}
    for level, tb in enumerate(plan.tables):
        if done >= max_drift:
            break
        if level >= 2:
            y = {s: _halve(v) for s, v in y.items()}
        planes = [_planes(y[s], level, pixel_shape)[0] for s in scans]
        g, ncombo, npos = tb["g"], len(tb["dd"]), planes[0].shape[1]
        path, shift = tb["path"], tb["shift"]
        slope = (tb["slope"][:, None] + tb["dd"]).ravel()
        usable = (path >= 0).all(2).get().ravel()
        base = np.abs(np.repeat(tb["slope"], ncombo)) * g
        todo = usable & (base >= done) & (base <= max_drift)
        # Half of the drift and acceleration steps are enough to notice a comb; _sharpen tries the rest.
        coarse = lambda v, odd: np.rint(v / max(np.abs(np.diff(np.unique(v))).min(initial=np.inf), 1e-12)).astype(int) % 2 == odd
        few = coarse(tb["dd"], 1) & coarse(tb["aa"], 0)
        todo = np.flatnonzero(todo & np.tile(few, len(tb["slope"])))
        # Paths that share a slope: one template is enough.
        accel = np.tile(tb["aa"], len(tb["slope"]))
        todo = todo[np.unique(np.round(np.stack([slope[todo], accel[todo]]), 5), axis=1, return_index=True)[1]]

        def rows(i, at=None, planes=planes, path=path, shift=shift, npos=npos, ncombo=ncombo):
            i = np.asarray(i)
            if at is not None:                          # only at some positions of each track
                total = _pick(planes[0], i // ncombo, at).astype("f4")
                for o in range(non - 1):
                    q, x = (v[i // ncombo, i % ncombo, o] for v in (hpath, hshift))
                    where = at + cp.asarray(x)[:, None, None]
                    ok = (where >= 0) & (where < npos)
                    total += cp.where(ok, _pick(planes[o + 1], q, cp.clip(where, 0, npos - 1)), 8192)
                return cp.clip((total - 8192 * non) / non ** 0.5 + 8192, 0, 65535)
            total = cp.empty((len(i), npos), "f4")
            for k, j in enumerate(i):
                total[k] = planes[0][int(j) // ncombo]
                for o in range(non - 1):
                    q, x = (int(v[int(j) // ncombo, int(j) % ncombo, o]) for v in (hpath, hshift))
                    a, b = max(0, -x), min(npos, npos - x)
                    total[k, a:b] += planes[o + 1][q, a + x:b + x]
                    total[k, :a] += 8192
                    total[k, b:] += 8192
            return cp.clip((total - 8192 * non) / non ** 0.5 + 8192, 0, 65535).astype("u2")
        hpath, hshift = path.get(), shift.get()
        smap = noise.linear_map(pixel_shape * 1.5 * bank.SEG * non * max(1.0, g))
        trials = len(todo) * npos ** 2 / 64
        for c in _search_planes(rows, npos, slope, todo, g, level, smap, min_spacing):
            for _ in range(6):                          # climb to the best track
                was, ref = c["track"], tb["slope"][int(c["track"]) // ncombo]
                near = np.flatnonzero(usable & (np.abs(np.repeat(tb["slope"], ncombo) - ref) < 0.35))
                _sharpen(c, rows, npos, near, slope, level, trials)
                if c["track"] == was:
                    break
            c["other"] = _elsewhere(c, rows, npos, level)
            found.append(c)
        tracks[level] = tb["aa"], ncombo, g, tb["slope"]
        done = 4 * g
        del planes, rows
    out = np.zeros(0, CADENCE_COMB)
    # Combs that fail a check must not displace those that pass it.
    own = [c["snr"] >= OWN_CADENCE * c["other"] for c in found]
    best = np.concatenate([_distinct([c for c, o in zip(found, own) if o == q], sigma, max_combs) for q in (True, False)])
    if not len(best):
        return out
    out, own_drift = np.zeros(len(best), CADENCE_COMB), []      # drift of the path within the reference scan
    for name in COMB.names:
        out[name] = best[name]
    for c in out:
        aa, ncombo, g, ref = tracks[int(c["level"])]
        c["accel"] = aa[c["track"] % ncombo] * g
        own_drift.append(ref[c["track"] // ncombo] * g)
    for s in range(len(plan.on)):
        x = clean[s]
        for level in range(int(out["level"].max()) + 1):
            x = _halve(x) if level >= 2 else x
            here = np.flatnonzero(out["level"] == level)
            if len(here):
                plane, slope, _ = _planes(x, level, pixel_shape)
                for i in here:
                    c, t = out[i], plan.epoch[s]
                    # tracks are tied together in the middle row of every scan
                    first = c["channel"] + c["drift"] * t + c["accel"] * t * t / 2 \
                        - (bank.SEG - 1) / 2 * (c["drift"] + c["accel"] * t - own_drift[i])
                    out["scan_snr"][i, s], tail = _seen(plane, slope, level, c, first, c["drift"] + c["accel"] * t, any_phase=not plan.on[s])
                    if not plan.on[s]:
                        out["off"][i] = max(out["off"][i], tail)
    on, off = out["scan_snr"][:, :len(plan.on)][:, plan.on], out["scan_snr"][:, :len(plan.on)][:, ~plan.on]
    times = plan.epoch.min(), plan.epoch.max() + bank.SEG - 1
    d, a = out["drift"], out["accel"]
    turn = np.clip(-d / np.where(a == 0, 1e-12, a), *times)
    at = np.array([d * t + a * t * t / 2 for t in (times[0], turn, times[1])])
    travel = at.max(0) - at.min(0)
    seen = (out["off"] > OFF_SIGMA) & (off.max(1, initial=0) > OFF_RATIO * on.mean(1))
    out["reason"] = np.select([travel < 2, seen, on.min(1) < STEADY * on.max(1),
                               out["snr"] < OWN_CADENCE * out["other"]], [1, 2, 3, 4], 0)
    ok = out["reason"] == 0
    parts = [_distinct(list(out[q]), sigma, max_combs) for q in (ok, ~ok) if q.any()]
    return np.concatenate(parts) if parts else out


def group_combs(combs, fine):
    """Number the combs so that the sections of one comb in neighbouring coarse channels share a `group`."""
    n, name = len(combs), np.arange(len(combs))
    mid = combs["channel"] + combs["spacing"] * (combs["teeth"] - 1) / 2
    for i in np.argsort(mid):
        c = combs[i]
        same = (np.abs(mid - mid[i]) < 1.6 * fine) & (np.abs(combs["drift"] - c["drift"]) < 0.15 + 0.02 * abs(c["drift"])) \
            & (np.abs(combs["spacing"] - c["spacing"]) * np.minimum(combs["teeth"], c["teeth"]) < 8.0 + 2.0 ** c["level"]) \
            & ((combs["reason"] == 0) == (c["reason"] == 0))
        name[np.isin(name, name[same])] = name[same].min()
    combs["group"] = np.unique(name, return_inverse=True)[1].reshape(n)


def _sharpen(c, rows, npos, tries, slope, level, trials, pivot=False):
    """Move comb c to the best of the tracks `tries`.

    pivot: the tracks cross in the middle row, so those of other slopes start elsewhere.
    """
    g = bank.grid_step(level)
    first, sp = (c["channel"] * 2, c["spacing"] * 2) if level == 0 else ((c["channel"] + 0.5) / g - 1, c["spacing"] / g)
    base = cp.asarray(np.rint(first + sp * np.arange(c["teeth"])).astype("i4"))
    old, best = slope[c["track"]], (c["snr"], None)
    for part in np.array_split(tries, -(-len(tries) * c["teeth"] // (1 << 19))):
        move = np.rint(-(bank.SEG - 1) / 2 * (slope[part] - old)).astype("i4") * pivot
        at = base[None, :, None] + cp.asarray(move)[:, None, None] + cp.arange(-3, 4, dtype="i4")
        z = cp.where((at >= 0) & (at < npos), rows(part, cp.clip(at, 0, npos - 1)).astype("f4") / 2048 - 4, 0)
        v = (z.sum(1) / c["teeth"] ** 0.5).get()
        k, q = np.unravel_index(v.argmax(), v.shape)
        if v[k, q] > best[0]:
            best = v[k, q], (part[k], first + move[k] + q - 3)
    if best[1] is not None:
        c["snr"], (c["track"], start) = best
        c["tooth_snr"], c["drift"] = c["snr"] / c["teeth"] ** 0.5, slope[c["track"]] * g
        c["sigma"] = _global_sigma(float(c["snr"]), trials)
        c["channel"] = start / 2 if level == 0 else start * g + g - 0.5
    # The spacing was found on the first track; measure it again on this one.
    d = _stack(rows(np.array([c["track"]]))[0], sp, max(POOL, c["teeth"] // 4), npos)
    if d is not None and d[3] > c["snr"]:
        first, spc, c["teeth"], c["snr"] = d
        c["spacing"], c["channel"] = spc * g, first / 2 if level == 0 else first * g + g - 0.5
        c["tooth_snr"], c["sigma"] = c["snr"] / c["teeth"] ** 0.5, _global_sigma(float(c["snr"]), trials)


def _pick(plane, i, at=None):
    """Rows i of a plane, or only their positions at[row, ...]."""
    i = cp.asarray(i)
    return plane[i] if at is None else plane[i.reshape(-1, *[1] * (at.ndim - 1)), at]


def _offsets(spacing, teeth):
    """Relative changes of a spacing (positions) that take most teeth off the comb; none if it is too short."""
    scale = max(1.0, 14 / (min(np.abs(OTHER)) * spacing * (teeth - 1)))
    return [e * scale for e in OTHER] if scale * max(np.abs(OTHER)) < 0.25 else []


def _elsewhere(c, rows, npos, level):
    """Largest stacked S/N in the region of comb c at spacings slightly different from its own."""
    g = bank.grid_step(level)
    unit, start = (2, c["channel"] * 2) if level == 0 else (1 / g, (c["channel"] + 0.5) / g - 1)
    top = 0.0
    for e in _offsets(c["spacing"] * unit, c["teeth"]):
        sp = c["spacing"] * unit * (1 + e)
        at = cp.asarray(np.rint(start + sp * np.arange(c["teeth"])).astype("i4"))[:, None] + cp.arange(int(sp), dtype="i4")
        ok = (at >= 0) & (at < npos)
        z = cp.clip(rows(np.array([c["track"]]), cp.clip(at, 0, npos - 1)[None])[0].astype("f4") / 2048 - 4, -3, 6)
        top = max(top, float((cp.where(ok, z, 0).sum(0) / cp.sqrt(cp.maximum(ok.sum(0), 1))).max()))
    return top


def _halve(y):
    z = cp.empty((bank.SEG, y.shape[1] // 2), "f4")
    _common().get_function("decimate")((-(-z.shape[1] // 256),), (256,), (
        y, np.int32(y.shape[1]), np.int32(bank.SEG), z))
    return z


def _seen(plane, slope, level, c, channel, drift, any_phase):
    """S/N of the teeth of comb c in one scan, bright teeth limited, and its significance after trials."""
    g = bank.grid_step(level)
    npos = plane.shape[1]
    first = channel * 2 if level == 0 else (channel + 0.5) / g - 1
    sp = c["spacing"] * (2 if level == 0 else 1 / g)
    near = np.flatnonzero(np.abs(slope * g - drift) < (0.35 if any_phase else 0.08) * g + 0.02)
    if not len(near):
        near = np.array([np.abs(slope * g - drift).argmin()])
    rows = [cp.clip(plane[int(p)].astype("f4") / 2048 - 4, -3, 6) for p in near]
    rows = [z - cp.median(z[::17]) for z in rows]

    def best(sp):
        phase = np.arange(int(sp)) if any_phase else np.arange(-3, 4)
        at = cp.asarray(np.rint(first + sp * np.arange(c["teeth"])).astype("i4"))[:, None] + cp.asarray(phase.astype("i4"))
        ok = (at >= 0) & (at < npos)
        norm, at = cp.sqrt(cp.maximum(ok.sum(0), 1)), cp.clip(at, 0, npos - 1)
        return max(float((cp.where(ok, z[at], 0).sum(0) / norm).max()) for z in rows), len(phase)
    snr, phases = best(sp)
    sigma = _global_sigma(snr, max(1.0, len(near) * phases / 3))
    if any_phase and sigma > OFF_SIGMA:         # other interference adds up at any spacing, a comb only at its own
        other = max((best(sp * (1 + e))[0] for e in _offsets(sp, c["teeth"])), default=0.0)
        if snr < 1.25 * other:
            sigma = 0.0
    return snr, sigma
