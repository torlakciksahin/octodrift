"""Synthetic Green Bank high-resolution spectrograms with known injected tones."""
import numpy as np

FOFF, TSAMP, FCH1, ROWS = -2.7939677238464355e-06, 18.253611007999982, 8421.38671875, 16
SHAPE = 102.0          # 51 averaged spectra x 2 polarisations
UNIT = abs(FOFF) * 1e6 / TSAMP      # Hz/s per channel/step


def tone(d, phase, F, f0, on=None):
    """Expected power [rows, F] of a unit tone drifting d channels/step from f0 + phase."""
    nsub = max(16, int(16 * abs(d)) + 16)
    tau = (np.arange(nsub) + 0.5) / nsub
    f = np.arange(F)
    P = np.stack([np.mean(np.sinc(f[None] - (f0 + phase + d * (t + tau))[:, None]) ** 2, 0)
                  for t in range(ROWS)])
    return P if on is None else P * np.asarray(on)[:, None]


def noise(channels, rng, gpu=True):
    if gpu:
        import cupy as cp
        g = cp.random.default_rng(int(rng.integers(1 << 62)))
        return (g.standard_gamma(SHAPE, (ROWS, channels), dtype="f4") / SHAPE).get() * 1e9
    return (rng.standard_gamma(SHAPE, (ROWS, channels), dtype="f4") / SHAPE) * np.float32(1e9)


def inject(data, rng, signals):
    """signals: list of (channel at scan start, drift [ch/step], ideal S/N, on-mask or None)."""
    sigma = 1e9 / np.sqrt(SHAPE)
    n = data.shape[1]
    for c, d, snr, on in signals:
        pad = 40
        lo = int(np.floor(min(c, c + d * ROWS))) - pad
        F = int(abs(d) * ROWS) + 2 * pad + 2
        P = tone(d, c - np.floor(c), F, int(np.floor(c)) - lo, on)
        P *= snr / np.linalg.norm(P) * sigma
        # the tone adds to the mean and, through beating with the noise, to the variance
        a, b = max(lo, 0), min(lo + F, n)
        add = P[:, a - lo:b - lo]
        beat = np.sqrt(2 * add / 1e9 / SHAPE) * 1e9 * rng.standard_normal(add.shape)
        data[:, a:b] += (add + beat).astype("f4")
    return data


def write_h5(path, data, compress=True, source="SYNTH", tstart=60000.0):
    import h5py
    kw = {}
    if compress:
        import hdf5plugin
        kw = dict(hdf5plugin.Bitshuffle(nelems=0, cname="lz4"))
    with h5py.File(path, "w") as f:
        f.attrs["CLASS"], f.attrs["VERSION"] = "FILTERBANK", "1.0"
        d = f.create_dataset("data", data=data[:, None, :], chunks=(1, 1, 16384), **kw)
        for k, v in dict(fch1=FCH1, foff=FOFF, tsamp=TSAMP, tstart=tstart, nbits=32,
                         nchans=data.shape[1], nifs=1, source_name=source, telescope_id=6,
                         machine_id=20, data_type=1, src_raj=17.2, src_dej=12.4, az_start=0.0,
                         za_start=0.0).items():
            d.attrs[k] = v
        d.attrs["DIMENSION_LABELS"] = np.array(["time", "feed_id", "frequency"], dtype=h5py.string_dtype())


def grid_signals(channels, count, rng, drift, snr, on=None):
    """`count` well separated tones; `drift` and `snr` are callables of the index."""
    step = channels / count
    return [((i + 0.5) * step + rng.uniform(-0.5, 0.5) + rng.integers(-50, 50), drift(i), snr(i),
             on(i) if on else None) for i in range(count)]


def recovered(hits, signals, tol=6.0):
    """Best S/N found per injected signal (0 if missed); hits are (channel, drift, snr).

    Tools quote the hit frequency at the start, middle or first-row centre of the track, so a hit
    counts if it lies anywhere along the injected track (+-tol channels) and, for tools that
    report it, has a drift within 1 channel/step or 25%.
    """
    h = np.asarray(hits, float).reshape(-1, 3)
    h = h[np.argsort(h[:, 0])]
    out = []
    for c, d, _, _ in signals:
        lo, hi = min(c, c + d * ROWS) - tol, max(c, c + d * ROWS) + tol
        s = h[np.searchsorted(h[:, 0], lo):np.searchsorted(h[:, 0], hi)]
        s = s[np.abs(s[:, 1] - d) < max(1.0, 0.25 * abs(d))]
        out.append(s[:, 2].max() if len(s) else 0.0)
    return np.array(out)
