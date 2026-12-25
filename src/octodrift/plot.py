"""Pictures of cadence candidates: the scans one below the other, with the predicted track marked."""
from pathlib import Path

import numpy as np

from .io import GpuLoader
from .pipeline import drift_unit

INK, SOFT, BLUE = "#191919", "#666666", "#257de0"


def window(event, epoch, rows, channels, margin=40):
    """First and last channel of a picture that holds the whole track, with room on both sides."""
    t = np.concatenate([e + np.arange(r + 1) for e, r in zip(epoch, rows)])
    at = event["channel"] + event["drift"] * t + event["accel"] * t * t / 2
    side = max(margin, 4 * event["width"], 0.15 * np.ptp(at))
    return max(0, int(at.min() - side)), min(channels, int(at.max() + side) + 1)


def picture(scans, on, event, path, columns=400):
    """Save a waterfall of one event. `scans`: Spectrograms; `on`: which of them are ON scans."""
    from matplotlib.figure import Figure
    s0 = scans[0]
    epoch = np.array([(s.tstart - s0.tstart) * 86400 / s0.tsamp for s in scans])
    epoch -= epoch[np.flatnonzero(on)[np.sum(on) // 2]]    # events give the frequency at the middle ON scan
    a, b = window(event, epoch, [s.rows for s in scans], s0.channels)
    k = max(1, (b - a) // columns)                         # channels per picture column
    n = (b - a) // k
    fig = Figure(figsize=(6.4, 1.5 + 0.95 * len(scans)), dpi=150)
    axes = fig.subplots(len(scans), 1, sharex=True, squeeze=False)[:, 0]
    centre, hz = event["channel"], s0.foff * 1e6
    for i, (s, ax) in enumerate(zip(scans, axes)):
        ld = GpuLoader(s, b - a)
        x = np.asarray(ld.load(a, b).get(), "f8")[:, :n * k].reshape(s.rows, n, k)
        ld.close()
        x[~x.any(axis=(1, 2))] = np.nan                    # dropped rows stay blank
        mid = np.nanmedian(np.where(np.isnan(x), 0, np.where(x > 0, x, np.nan)), axis=(1, 2))[:, None]
        x = x.mean(2) / mid - 1
        x /= 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) + 1e-12
        edge = lambda c: (c - centre) * hz
        ax.imshow(x, aspect="auto", origin="upper", cmap="Greys", vmin=-1, vmax=6, interpolation="nearest",
                  extent=(edge(a), edge(a + n * k), s.rows * s.tsamp / 60, 0))
        t = np.arange(s.rows + 1)
        u = epoch[i] + t
        at = edge(centre + event["drift"] * u + event["accel"] * u * u / 2)
        gap = abs(hz) * max(6 * k, 1.2 * event["width"], 0.02 * (b - a))
        for side in (-gap, gap):                           # beside the track, not on it
            ax.plot(at + side, t * s.tsamp / 60, color=BLUE, lw=1, ls=(0, (4, 3)))
        ax.set_xlim(*sorted((edge(a), edge(a + n * k))))
        ax.set_ylim(s.rows * s.tsamp / 60, 0)
        ax.set_ylabel("ON" if on[i] else "OFF", rotation=0, ha="right", va="center", fontsize=10,
                      color=BLUE if on[i] else SOFT, fontweight="bold" if on[i] else "normal")
        ax.text(1.01, 0.5, f"S/N {event['snr'][i]:.1f}", transform=ax.transAxes, va="center", fontsize=9, color=INK)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9, colors=SOFT)
        for v in ax.spines.values():
            v.set_color("#c2c2c2")
    axes[-1].set_xlabel(f"Hz from {s0.frequency(centre):.6f} MHz", fontsize=10, color=SOFT)
    axes[0].set_title(f"{s0.source}, {s0.frequency(centre):.6f} MHz, {event['drift'] * drift_unit(s0):+.3f} Hz/s, "
                      f"{event['sigma']:.1f} sigma", loc="left", fontsize=10.5, color=INK)
    minutes = s0.rows * s0.tsamp / 60
    fig.text(0.0, 0.005, f"Time runs downwards, {minutes:.1f} minutes per scan. Dashed: either side of the track.",
             fontsize=8.5, color=SOFT)
    fig.savefig(path, bbox_inches="tight")


def pictures(result, on, folder, most=100):
    """One picture for the strongest event of every family of candidates; returns the paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out, seen = [], set()
    good = result.candidates
    if result.pulsed is not None:
        good = np.concatenate([good, result.pulsed[result.pulsed["reason"] == 0]])
    for e in good[np.argsort(-good["sigma"])]:
        family = e["source"] == 2, e["group"]
        if family in seen or len(out) == most:
            continue
        seen.add(family)
        out.append(folder / f"{len(out) + 1:03d}_{result.scans[0].frequency(e['channel']):.6f}MHz.png")
        picture(result.scans, on, e, out[-1])
    return out
