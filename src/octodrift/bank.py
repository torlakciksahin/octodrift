"""Template bank: the single definition shared by the GPU kernels, the CPU reference and tests.

Geometry
--------
The spectrogram is searched on a hierarchy of frequency grids. Level 0 has half-channel spacing;
level j >= 1 has spacing g = 2**(j-1) channels, made by summing channels in groups of g.

On every level a trial is a *block* b (whole grid steps of drift per time step) plus a *path*
k = 0..T-1 (fractional drift k/(T-1)), a sign, and a 4-tap frequency kernel:

    score = sum_t  sum_i  w[i] * y[t, p + i + sign * (b*t + offset[k][t])] / norm

Slopes 0-4 are searched on level 0 (0-2 channels/step) and slopes 2-4 on each level j >= 1
(2**j to 2**(j+1) channels/step). A tone drifting that fast is already smeared over 2-4 grid
cells in one time step, so the coarser grid loses almost nothing while each drift octave costs
half as much as the previous one: total cost is bounded however high the drift limit is.
"""
from dataclasses import dataclass
import numpy as np

SEG = 16      # rows handled by the fused in-cache kernel
TAPS = 4      # kernel taps cover grid positions -1, 0, 1, 2


def segment_tables(T=SEG):
    """Two-step (radix-4) path tables for 16 rows.

    Path k is built from four 4-row pieces. Returns (piece, start, inner): the piece slope index
    used by path k, the start offset of each piece, and the offsets inside a piece.
    """
    n = T // 4
    inner = np.array([[round(j * u / 3) for u in range(4)] for j in range(4)])
    piece = np.zeros(T, int)
    start = np.zeros((T, n), int)
    for k in range(T):
        s = k / (T - 1)
        piece[k] = min(3, int(np.floor(3 * s + 0.5)))
        for g in range(n):
            want = s * (4 * g + np.arange(4))
            start[k, g] = int(np.floor(np.mean(want - inner[piece[k]]) + 0.5))
    return piece, start, inner


def path_offsets(T):
    """offsets[k, t]: grid offset of path k at row t, for T = 16 * 2**n rows."""
    if T == SEG:
        piece, start, inner = segment_tables()
        return np.array([[start[k, t // 4] + inner[piece[k], t % 4] for t in range(T)]
                         for k in range(T)])
    half = path_offsets(T // 2)
    sub, shift = join_tables(T)
    return np.concatenate([half[sub], half[sub] + shift[:, None]], axis=1)


def join_tables(T):
    """How a T-row path is joined from two T/2-row paths: (sub-path index, second-half shift)."""
    h = T // 2
    s = np.arange(T) / (T - 1)
    sub = np.minimum(h - 1, np.floor(s * (h - 1) + 0.5)).astype(int)
    mean_sub = np.array([path_mean(h, k) for k in range(h)])
    want = s * (h + (h - 1) / 2)
    shift = np.floor(want - mean_sub[sub] + 0.5).astype(int)
    return sub, shift


def path_mean(T, k):
    if T not in _MEANS:
        _MEANS[T] = path_offsets(T).mean(1)
    return _MEANS[T][k]


_MEANS = {}


def tone_kernel(width, phase):
    """Expected per-channel power of a tone smeared over `width` channels, centred at `phase`."""
    tau = (np.arange(256) + 0.5) / 256 - 0.5
    i = np.arange(-1, TAPS - 1)
    return np.mean(np.sinc(i[:, None] - phase - width * tau) ** 2, axis=1)


def box_kernel(width):
    """Box of `width` cells centred at +0.5 cells, averaged over alignment to the grid."""
    x = np.abs(np.arange(-1, TAPS - 1) - 0.5)
    return np.clip(width / 2 - x + 0.5, 0, 1)


@dataclass(frozen=True)
class Trial:
    """One block of T paths sharing sign, block drift and kernel."""
    block: int
    sign: int
    kernel: tuple       # level 0: 8 weights (phase 0 then phase 1/2); otherwise 4. Unit norm.
    width: float        # template width in grid cells (level 0: channels)
    centre: float       # kernel centre in grid positions


def _unit(w):
    return tuple(np.asarray(w) / np.linalg.norm(w))


def level_trials(level, drifting=True, wide=True, max_slope=None):
    """Trials searched on a level. `max_slope` (grid steps per time step) trims fast blocks."""
    out = []
    for block in range(4):
        if max_slope is not None and block > max_slope:
            continue
        kernels = []
        if level == 0:
            if drifting:
                w = 0.25 + 0.5 * block
                kernels.append((_unit(tone_kernel(w, 0.0)) + _unit(tone_kernel(w, 0.5)),
                                max(1.0, w), 0.0))
        elif block >= 2 and drifting:
            w = block + 0.5
            kernels.append((_unit(box_kernel(w)), w, 0.5))
        elif block < 2 and wide:
            kernels += [(_unit(box_kernel(w)), w, 0.5) for w in (2.0, 3.0)]
        out += [Trial(block, s, k, w, c) for k, w, c in kernels for s in (1, -1)]
    return out


# Scout pass: every level is first searched with a few broad templates on the next coarser grid
# (a quarter of the positions-times-drifts or less). SCOUT_OVERLAP is the smallest inner product
# between a fine template and its best scout template (measured in tests/test_bank.py), for
# (level 0, levels >= 1). It sets how far the scout threshold must sit below the real one.
SCOUT_KERNELS = ((0.4, 1.0, 0.4, 0.0), (0.6, 1.0, 0.6, 0.0))
SCOUT_OVERLAP = (0.75, 0.61)


def scout_trials(level, trials):
    """Broad trials on the grid of level + 1 that cover `trials` of `level`."""
    fast = {(t.block + 1) / 2 for t in trials}        # slopes covered, in coarse-grid steps
    slow = {t.block / 2 for t in trials}
    blocks = [b for b in (0, 1) if any(f > b for f in fast) and any(s < b + 1 for s in slow)]
    return [Trial(b, s, _unit(SCOUT_KERNELS[b]), 2.0, 0.0) for b in blocks for s in (1, -1)]


def grid_step(level):
    """Grid spacing in channels."""
    return 0.5 if level == 0 else float(2 ** (level - 1))


def levels_for(max_drift, max_width):
    """Highest level needed for a drift limit (channels/step) and a width limit (channels)."""
    by_drift = 0 if max_drift <= 2 else int(np.floor(np.log2(max_drift)))
    by_width = 0 if max_width < 2 else int(np.floor(np.log2(max_width)))
    return max(by_drift, by_width), by_drift, by_width


def template(level, trial, k, T=SEG, pos=0):
    """Explicit weights W[t, channel] of one unit-norm template, with the channel of column 0."""
    off = trial.sign * (trial.block * np.arange(T) + path_offsets(T)[k]) + pos
    g = grid_step(level)
    rows = []
    for t in range(T):
        d = {}
        for i in range(TAPS):
            if level == 0:
                base, ph = off[t] // 2, off[t] % 2
                d[base + i - 1] = trial.kernel[4 * ph + i]
            else:
                for c in range(int(g)):
                    d[int((off[t] + i - 1) * g) + c] = trial.kernel[i] / np.sqrt(g)
        rows.append(d)
    lo = min(min(r) for r in rows)
    W = np.zeros((T, max(max(r) for r in rows) - lo + 1))
    for t, r in enumerate(rows):
        for c, v in r.items():
            W[t, c - lo] += v
    return W / np.sqrt(T), lo
