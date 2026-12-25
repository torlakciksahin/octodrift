"""File-level search: stream a spectrogram through the GPU and collect hits.

Scans of 16 rows are searched directly. Shorter ones are padded (without the burst statistic,
whose calibration assumes 16 rows). Longer ones are searched as 16-row segments whose path sums
are combined along drifting, accelerating tracks. Beyond 128 rows, neighbouring rows are averaged first.
"""
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from . import bank
from .io import GpuLoader, Spectrogram, load_stream


def pixel_shape(spec):
    """Gamma shape of a pixel from the radiometer equation (dual-polarisation total power)."""
    return max(1.0, round(abs(spec.foff) * 1e6 * spec.tsamp)) * 2.0


def drift_unit(spec):
    """Hz/s per channel/step (signed like the channel order)."""
    return spec.foff * 1e6 / spec.tsamp


def search_file(path, max_drift=4.0, threshold=8.0, chunk=None, config=None, spec=None, combs=False, **options):
    """Search a .h5/.fil file. `max_drift` in Hz/s; returns a HIT array (channels, channels/step).

    combs: also search every coarse channel for evenly spaced weak tones and return (hits, combs).
    Extra options go to `octodrift.search.Config` (max_width, burst, rounds, ...).
    """
    import cupy as cp
    from .search import Config, HIT, plan

    own = spec is None
    spec = spec or Spectrogram(path)
    if spec.rows > bank.SEG + 2:
        from .cadence import search_long
        if combs:
            raise ValueError("the comb search needs scans of at most 16 rows")
        return search_long(spec, max_drift, threshold)
    cfg = config or Config(**options)
    shape = pixel_shape(spec) * min(1.0, spec.rows / bank.SEG)
    if spec.rows < bank.SEG:
        cfg = replace(cfg, burst=False)
    elif spec.rows > bank.SEG:
        warnings.warn(f"only the first {bank.SEG} of {spec.rows} rows are searched", RuntimeWarning, stacklevel=2)
    dc = spec.fine if spec.fine % 2 == 0 else 0
    cfg = replace(cfg, max_drift=max_drift / abs(drift_unit(spec)), threshold=threshold,
                  dc_period=dc if options.get("dc_period") is None else options["dc_period"])
    # Whole coarse channels, about 2^22 channels at a time. Files of unknown layout are cut at 2^22.
    n = min(spec.channels, chunk or (spec.fine * max(1, (1 << 22) // spec.fine) if spec.fine <= 1 << 23 else 1 << 22))
    starts = list(range(0, spec.channels, n))
    device, loaders, found, comb = cp.cuda.Device(), {}, [], []

    def read(i):
        """Read block i into host memory."""
        with device:
            if i % 2 not in loaders:
                with load_stream(i % 2, device.id):
                    loaders[i % 2] = GpuLoader(spec, n)
            return loaders[i % 2].prepare(starts[i], min(starts[i] + n, spec.channels))

    def decode(i):
        """Upload and decode block i on a stream of its own, so that this overlaps the searches."""
        with device, load_stream(i % 2, device.id) as stream:
            out = blocks[i].result()()
            stream.synchronize()
            return out

    # Three things overlap: block i is searched, i + 1 decoded and i + 2 read. Blocks i and i + 2
    # share buffers, so i + 2 is read once i is decoded, and decoded once i is searched.
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as decoder:
        blocks = {i: reader.submit(read, i) for i in range(min(2, len(starts)))}
        pending = decoder.submit(decode, 0)
        searcher = plan(n, cfg, shape)
        for i, c0 in enumerate(starts):
            data = pending.result()
            del blocks[i]
            if i + 1 < len(starts):
                pending = decoder.submit(decode, i + 1)
            if i + 2 < len(starts):
                blocks[i + 2] = reader.submit(read, i + 2)
            data = data[:bank.SEG]
            if data.shape[1] < n:
                data = cp.pad(data, ((0, 0), (0, n - data.shape[1])))
            h = searcher.search(data, first=c0)
            h["channel"] += c0
            found.append(h)
            if combs:
                from .comb import comb_search
                span = min(spec.fine, n, 1 << 21)
                for a in range(0, min(n, spec.channels - c0) - span + 1, span):
                    q = comb_search(searcher.work[0][:, a:a + span], shape, min(cfg.max_drift, 26))
                    q["channel"] += c0 + a
                    comb.append(q)
    for loader in loaders.values():
        loader.close()
    if own:
        spec.close()
    h = np.concatenate(found) if found else np.empty(0, HIT)
    h = h[np.argsort(-h["sigma"], kind="stable")]
    return (h, np.concatenate(comb)) if combs else h
