"""End-to-end GPU checks. Skipped without CuPy and a CUDA device."""
import numpy as np
import pytest

import synth

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:
    pytest.skip("no CUDA device", allow_module_level=True)

from octodrift import bank  # noqa: E402
from octodrift.io import GpuLoader, Spectrogram  # noqa: E402
from octodrift.pipeline import search_file  # noqa: E402
from octodrift.search import Config, Searcher  # noqa: E402


def test_every_kernel_score_matches_explicit_sums():
    """Also guards against searches sharing constants through CuPy's source-keyed module cache."""
    n = 1 << 15
    se = Searcher(n, Config(max_drift=26.0, threshold=8))
    se.work[0][...] = cp.asarray(np.random.default_rng(1).standard_normal((16, n)).astype("f4"))
    se._decimate()
    off = bank.path_offsets(16)
    for ln in se.launches:
        for p in (ln, ln.scout):
            if p.pulse:
                continue
            se.count[...] = 0
            se._run(p, 2.0, None)
            c = se._drain()
            y = se.work[abs(p.data)].get()          # SIDE stands for work[1] here
            half = p is ln and ln.level == 0
            for q in c[np.linspace(0, len(c) - 1, 60).astype(int)]:
                tr = p.trials[q["tag"] >> 8]
                at = q["pos"] + tr.sign * (tr.block * np.arange(16) + off[q["tag"] & 255])
                s = 0.0
                for t in range(16):
                    base, ker = (at[t] // 2, tr.kernel[4 * (at[t] % 2):]) if half else (at[t], tr.kernel)
                    s += sum(ker[i] * y[t, base + i - 1] for i in range(4) if 0 <= base + i - 1 < y.shape[1])
                assert q["score"] == pytest.approx(s / 4, abs=1e-4)


@pytest.fixture(scope="module")
def injected(tmp_path_factory):
    rng = np.random.default_rng(5)
    n = 1 << 21
    sig = synth.grid_signals(n, 120, rng, lambda i: rng.uniform(-25, 25) if i % 2 else rng.uniform(-2, 2),
                             lambda i: 14)
    p = tmp_path_factory.mktemp("d") / "x.h5"
    synth.write_h5(p, synth.inject(synth.noise(n, rng), rng, sig))
    return p, sig


def test_gpu_decoder_is_bit_exact(injected):
    sp = Spectrogram(injected[0])
    got = GpuLoader(sp, 1 << 20).load(1 << 20, 1 << 21)
    assert (got.get() == sp.read(1 << 20, 1 << 21)).all()


def test_injected_tones_are_recovered_without_false_hits(injected):
    p, sig = injected
    h = search_file(p, max_drift=4, threshold=8)
    got = synth.recovered(np.c_[h["channel"], h["drift"], h["sigma"]], sig)
    assert (got > 0).mean() > 0.98
    assert len(h) <= len(sig) + 1


def test_scout_changes_nothing(injected):
    p, _ = injected
    a, b = (search_file(p, max_drift=4, threshold=8, scout=s) for s in (True, False))
    assert len(a) == len(b)
    assert np.allclose(np.sort(a["channel"]), np.sort(b["channel"]))


def test_intermittent_tone_needs_the_burst_statistic():
    rng = np.random.default_rng(3)
    n, on = 1 << 20, np.zeros(16)
    on[[2, 9]] = 1
    sig = synth.grid_signals(n, 50, rng, lambda i: rng.uniform(-1, 1), lambda i: 13, lambda i: on)
    d = cp.asarray(synth.inject(synth.noise(n, rng), rng, sig))
    found = []
    for burst in (True, False):
        h = Searcher(n, Config(threshold=7, burst=burst)).search(d)
        found.append((synth.recovered(np.c_[h["channel"], h["drift"], h["sigma"]], sig) > 0).mean())
    assert found[0] > 0.9 and found[1] < 0.1


def test_weak_cadence_signal_is_found_only_jointly(tmp_path):
    from octodrift.cadence import search_cadence
    rng = np.random.default_rng(11)
    n, paths, f0, d, a = 1 << 20, [], 400000.3, -1.3, 4e-4
    gap = 17.6                                    # rows between scan starts
    for i in range(6):
        t = i * gap
        x = synth.noise(n, rng)
        if i % 2 == 0:
            synth.inject(x, rng, [(f0 + d * t + a * t * t / 2, d + a * (t + 8), 5.5, None)])
        synth.inject(x, rng, [(700000.2, 0.0, 40.0, None)])           # interference in every scan
        paths.append(tmp_path / f"{i}.h5")
        synth.write_h5(paths[-1], x, tstart=60000 + t * synth.TSAMP / 86400)
    r = search_cadence(paths, threshold=8.0)
    ev, hits = r.events, r.hits
    assert len(ev) == 1 and ev["reason"][0] == 0 and len(r.control) == 0
    mid = f0 + d * 2 * gap + a * (2 * gap) ** 2 / 2
    assert abs(ev["channel"][0] - mid) < 3 and abs(ev["drift"][0] - (d + a * 2 * gap)) < 0.05
    assert all(len(h) == 0 or np.all(np.abs(h["channel"] - 700000) < 10) for h in hits)


def test_one_pass_gives_the_same_wide_events_as_the_separate_search():
    import octodrift.cadence as cadence
    from octodrift.wide import search_wide
    rng, n, scans = np.random.default_rng(17), 1 << 20, []
    for k in range(6):
        x = synth.noise(n, rng)
        if k % 2 == 0:
            x[:, 500000:504096] *= 1.008
        scans.append(_Scan(k, cp.asarray(x)))
        scans[-1].frequency = lambda c: 1500.0 - 2.7939677e-6 * c
    old, cadence.GpuLoader = cadence.GpuLoader, _Load
    try:
        r = cadence.search_cadence(scans, wide=True)
    finally:
        cadence.GpuLoader = old
    ev, control, _ = search_wide(scans, loader=_Load)
    assert len(ev) and ev["reason"][0] == 0
    assert ev.tobytes() == r.wide.tobytes() and control.tobytes() == r.wide_control.tobytes()


def _structured(rng, n, lo, hi):
    """Noise whose level varies by 12% over about 100 channels between lo and hi, in every row anew."""
    x = synth.noise(n, rng)
    k = (hi - lo) // 100
    bump = np.repeat(rng.standard_normal((16, k)), 100, axis=1)
    x[:, lo:lo + 100 * k] *= 1 + 0.12 * bump
    return x.astype("f4")


def test_local_background_spares_fast_and_wide_signals():
    """The blocks at the edge of a structured region are normalised locally too, though they are quiet."""
    rng, n = np.random.default_rng(41), 1 << 20
    x = _structured(rng, n, 500000, 524000)
    quiet = 500000 // 4096 * 4096 - 2500                        # in the neighbouring block
    sigma = 1e9 / np.sqrt(synth.SHAPE)
    for d, w in ((20.0, 1), (12.0, 1), (0.0, 32), (0.0, 64)):
        y = x.copy()
        if w == 1:
            synth.inject(y, rng, [(quiet - 8 * d, d, 20.0, None)])
        else:
            y[:, quiet:quiet + w] += 20 * sigma / np.sqrt(16 * w)
        se = Searcher(n, Config(max_drift=26, threshold=8))
        h = se.search(cp.asarray(y))
        assert se.broad is not None                             # the local background was used
        at = h["channel"] + h["drift"] * 8
        assert np.any((np.abs(at - quiet - w / 2) < 12 + w / 2) & (h["sigma"] > 13)), (d, w)


def test_background_of_fast_tracks_follows_structure_within_a_block():
    """Humps a few hundred channels wide must not leave fast tracks with a biased background."""
    rng, n = np.random.default_rng(45), 1 << 20
    hump = np.exp(-0.5 * ((np.arange(n) % 1500 - 750) / 200) ** 2)
    x = synth.noise(n, rng) * (1 + 0.15 * hump).astype("f4")
    start, spread = rng.uniform(30000, n - 30000, 20000), {}
    for medium in (0, Config().medium):
        se = Searcher(n, Config(max_drift=26, threshold=8, medium=medium))
        se.normalise(cp.asarray(x))
        y, s = cp.cumsum(se.layers()[-1].astype("f8"), axis=1).get(), 0
        for t in range(16):
            c = (start + 20 * t).astype(int)
            s = s + y[t, c + 20] - y[t, c]
        z = s / (16 * 20) ** 0.5
        spread[medium] = np.abs(np.median(z)), np.diff(np.quantile(z, [0.16, 0.84]))[0] / 2
    bias, sd = spread[Config().medium]
    assert bias < 0.3 and sd < 1.3 and sd < 0.7 * spread[0][1], spread


def test_local_background_ignores_missing_channels():
    rng, n = np.random.default_rng(42), 1 << 20
    for empty in (slice(600000, 601100), slice(151 * 4096, 156 * 4096)):
        x = _structured(rng, n, 100000, 120000)
        x[:, 149 * 4096:151 * 4096] = _structured(rng, 8192, 0, 8192)      # next to the second gap
        x[:, empty] = 0
        se = Searcher(n, Config(threshold=8))
        se.normalise(cp.asarray(x))
        assert se.broad is not None
        for y in se.layers():
            y = y.get()
            for c in (empty.start - 1, empty.start - 8, empty.stop, empty.stop + 8):
                assert abs(y[:, c].mean()) < 1.5
            for part in (y[:, empty.start - 32:empty.start], y[:, empty.stop:empty.stop + 32]):
                assert abs(part.sum()) / (16 * 32) ** 0.5 < 6


def test_carrier_next_to_a_drifting_signal_is_not_taken_for_scatter(tmp_path):
    from octodrift.cadence import search_cadence
    rng, n, paths = np.random.default_rng(43), 1 << 20, []
    for i in range(6):
        t = 17.6 * i
        x = synth.inject(synth.noise(n, rng), rng, [(400060.0, 0.0, 100.0, None), (900000.0, 0.0, 100.0, None)])
        if i % 2 == 0:
            synth.inject(x, rng, [(400000.0 - 35.2 + t, 1.0, 8.0, None)])
        paths.append(tmp_path / f"{i}.h5")
        synth.write_h5(paths[-1], x, tstart=60000 + t * synth.TSAMP / 86400)
    r = search_cadence(paths, control=False)
    assert len(r.candidates) == 1 and r.candidates["sigma"][0] > 11


@pytest.mark.parametrize("rows", [4, 8])
def test_short_cadences_veto_what_the_off_scans_see(rows):
    import octodrift.cadence as cadence
    rng, n, scans = np.random.default_rng(rows), 1 << 20, []
    sky, ground = [20000 + 30000 * i for i in range(16)], [520000 + 30000 * i for i in range(16)]
    for k in range(6):
        full = 9.0 * (16 / rows) ** 0.5
        t = k * 320 / 18.253611
        sig = [(c + 0.8 * t, 0.8, full, None) for c in (sky if k % 2 == 0 else []) + ground]
        scans.append(_Scan(k, cp.asarray(synth.inject(synth.noise(n, rng), rng, sig)[:rows])))
        scans[-1].rows = rows
        scans[-1].frequency = lambda c: 1500.0 - 2.7939677e-6 * c
    old, cadence.GpuLoader = cadence.GpuLoader, _Load
    try:
        r = cadence.search_cadence(scans, control=False)
    finally:
        cadence.GpuLoader = old
    at = r.candidates["channel"]
    assert (at < 510000).sum() >= 14 and (at > 510000).sum() == 0
    assert (r.variable["channel"] > 510000).sum() == 0


def test_comb_in_the_second_coarse_channel(tmp_path):
    rng = np.random.default_rng(6)
    x = np.concatenate([synth.noise(1 << 20, rng), synth.noise(1 << 20, rng)], axis=1)
    synth.inject(x, rng, [((1 << 20) + 1500.2 + 5000.3 * i, -1.1, 3.0, None) for i in range(200)])
    synth.write_h5(tmp_path / "c.h5", x)
    combs = search_file(tmp_path / "c.h5", combs=True)[1]
    assert len(combs) == 1 and abs(combs["spacing"][0] - 5000.3) < 0.01 and combs["channel"][0] > 1 << 20


def test_17_rows(tmp_path):
    rng = np.random.default_rng(17)
    x = synth.inject(synth.noise(1 << 20, rng), rng, [(300000.0, 1.0, 20.0, None)])
    synth.write_h5(tmp_path / "x.h5", np.concatenate([x, synth.noise(1 << 20, rng)[:1]]))
    with pytest.warns(RuntimeWarning, match="first 16"):
        h = search_file(tmp_path / "x.h5")
    assert len(h) == 1


def test_comb_of_undetectable_teeth_is_found(tmp_path):
    from octodrift.pipeline import search_file
    rng = np.random.default_rng(6)
    x = synth.noise(1 << 20, rng)
    synth.inject(x, rng, [(1500.2 + 5000.3 * i, -1.1, 3.0, None) for i in range(200)])
    synth.write_h5(tmp_path / "c.h5", x)
    hits, combs = search_file(tmp_path / "c.h5", combs=True)
    assert len(hits) == 0 and len(combs) == 1
    assert abs(combs["spacing"][0] - 5000.3) < 0.01 and abs(combs["drift"][0] + 1.1) < 0.1
    synth.write_h5(tmp_path / "n.h5", synth.noise(1 << 20, rng))
    assert len(search_file(tmp_path / "n.h5", combs=True)[1]) == 0


def test_command_line(tmp_path):
    from octodrift.cli import main
    rng = np.random.default_rng(8)
    x = synth.inject(synth.noise(1 << 20, rng), rng, [(300000.0, 2.0, 30.0, None)])
    synth.write_h5(tmp_path / "c.h5", x)
    main(["search", str(tmp_path / "c.h5"), "-o", str(tmp_path / "o.csv")])
    rows = (tmp_path / "o.csv").read_text().split()
    assert len(rows) == 2 and "tone" in rows[1]


@pytest.mark.parametrize("rows", [24, 45, 200])
def test_any_number_of_rows(tmp_path, rows):
    """Each tone has the same power in every row; one more shows during ten rows only."""
    rng = np.random.default_rng(rows)
    n = 1 << 20
    x = np.concatenate([synth.noise(n, rng) for _ in range(-(-rows // 16))])[:rows]
    sig = [(20000.0 + 40000 * i, rng.uniform(-0.4, 0.4)) for i in range(24)]
    for a in range(0, rows, 16):
        y = np.zeros((16, n), "f4")
        synth.inject(y, rng, [(c + d * a, d, 12.5 / (rows / 16) ** 0.5, None) for c, d in sig])
        if a == 0 and rows < 128:
            z = np.zeros((16, n), "f4")
            synth.inject(z, rng, [(1000000.0, 0.3, 16 * 1.6 ** 0.5, None)])
            y[3:13] += z[3:13]
        x[a:a + 16] += y[:rows - a]
    synth.write_h5(tmp_path / "x.h5", x)
    h = search_file(tmp_path / "x.h5", threshold=8)
    got = [np.any((np.abs(h["channel"] - c) < 4) & (np.abs(h["drift"] - d) < 0.2)) for c, d in sig]
    assert sum(got) >= 23 and len(h) <= 26
    if rows < 128:
        assert np.any(np.abs(h["channel"] - 1000000) < 5)


def test_cadence_of_15_row_scans(tmp_path):
    from octodrift.cadence import search_cadence
    rng, n, paths = np.random.default_rng(12), 1 << 20, []
    for i in range(6):
        x = synth.noise(n, rng)
        if i % 2 == 0:
            synth.inject(x, rng, [(400000.3 - 1.3 * 17 * i, -1.3, 6.5, None)])
        paths.append(tmp_path / f"{i}.h5")
        synth.write_h5(paths[-1], x[:15], tstart=60000 + 17 * i * synth.TSAMP / 86400)
    r = search_cadence(paths)
    assert len(r.events) == 1 and r.events["reason"][0] == 0 and len(r.control) == 0


@pytest.mark.parametrize("bits", [8, 16])
def test_integer_filterbank_files(tmp_path, bits):
    import struct
    rng, n = np.random.default_rng(bits), 1 << 18
    x = synth.inject(synth.noise(n, rng), rng, [(100000.0, 0.8, 25.0, None)])
    x = np.clip(np.rint(x / x.mean() * 100), 0, 255).astype("u1" if bits == 8 else "u2")
    name = lambda s: struct.pack("<i", len(s)) + s.encode()
    ints = dict(nbits=bits, nchans=n, nifs=1)
    reals = dict(fch1=1500.0, foff=-2.7939677e-6, tsamp=18.253611, tstart=60000.0)
    head = name("HEADER_START") + b"".join(name(k) + struct.pack("<i", v) for k, v in ints.items()) \
        + b"".join(name(k) + struct.pack("<d", v) for k, v in reals.items()) + name("HEADER_END")
    (tmp_path / "x.fil").write_bytes(head + x.tobytes())
    h = search_file(tmp_path / "x.fil")
    assert len(h) == 1 and abs(h["channel"][0] - 100000) < 3


@pytest.mark.parametrize("rows", [8, 64])
def test_short_and_long_scans(tmp_path, rows):
    rng = np.random.default_rng(rows)
    n = 1 << 20
    x = np.concatenate([synth.noise(n, rng) for _ in range(max(1, rows // 16))])[:rows]
    sig = synth.grid_signals(n, 40, rng, lambda i: rng.uniform(-3, 3), lambda i: 13)
    for c, d, s, _ in sig:
        for a in range(0, rows, 16):              # equal S/N in every 16-row piece
            if rows >= 16:
                synth.inject(x[a:a + 16], rng, [(c + d * a, d, s / (rows / 16) ** 0.5, None)])
            else:
                y = np.zeros((16, n), "f4")
                synth.inject(y, rng, [(c, d, s * 2 ** 0.5, None)])
                x += y[:rows]
    synth.write_h5(tmp_path / "x.h5", x)
    h = search_file(tmp_path / "x.h5", threshold=8)
    got = 0
    for c, d, _, _ in sig:
        got += np.any((np.abs(h["channel"] - c) < 4) & (np.abs(h["drift"] - d) < max(0.3, 4.8 / rows)))
    assert got >= 38 and len(h) <= 42


def test_wideband_bursts_do_not_hide_a_tone():
    rng = np.random.default_rng(21)
    n = 1 << 20
    x = synth.noise(n, rng)
    synth.inject(x, rng, [(500000.0, 0.7, 14.0, None)])
    clean = Searcher(n, Config(threshold=8)).search(cp.asarray(x))
    for row, c in ((2, 490000), (5, 495000), (6, 498500), (11, 480000)):        # 15,000-channel bursts
        x[row, c:c + 15000] *= 1.8
    found = {}
    for width in (0, 128):
        h = Searcher(n, Config(threshold=8, flatten=width)).search(cp.asarray(x))
        found[width] = len(h), len(synth.recovered(np.c_[h["channel"], h["drift"], h["sigma"]],
                                                    [(500000.0, 0.7, 14.0, None)]).nonzero()[0])
    assert len(clean) == 1
    assert found[128][1] == 1 and found[128][0] < 0.2 * found[0][0]


def test_flattening_keeps_clean_data_and_wide_signals():
    rng = np.random.default_rng(22)
    n = 1 << 20
    x = synth.noise(n, rng)
    sigma = 1e9 / np.sqrt(synth.SHAPE)
    for i in range(20):                                      # 48 channels wide, S/N 20 in total
        x[:, 25000 + 50000 * i:25048 + 50000 * i] += 20 * sigma / np.sqrt(48 * 16)
    a, b = (Searcher(n, Config(threshold=8, flatten=w)).search(cp.asarray(x)) for w in (0, 128))
    assert len(a) == len(b) == 20
    assert np.allclose(np.sort(a["channel"]), np.sort(b["channel"]), atol=8)


def test_repeated_searches_reuse_gpu_memory(injected):
    pool = cp.get_default_memory_pool()
    for _ in range(3):
        search_file(injected[0])
    before = pool.total_bytes()
    for _ in range(4):
        search_file(injected[0])
    assert pool.total_bytes() <= 1.05 * before


@pytest.mark.parametrize("chunk", [(1, 1, 1 << 18), (1, 1, 1 << 14), (16, 1, 1 << 14)])
def test_padded_windows_of_archive_chunks(tmp_path, chunk):
    """Windows that start and end inside large chunks, as cadence searches read them."""
    import h5py
    import hdf5plugin
    x = np.random.default_rng(5).gamma(102, 1e7, (16, 1, 1 << 20)).astype("f4")
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("data", data=x, chunks=chunk, **hdf5plugin.Bitshuffle(nelems=0, cname="lz4"))
        d.attrs.update(fch1=1500.0, foff=-2.79e-6, tsamp=18.25, tstart=59000.0, nchans=1 << 20, nifs=1)
        f.attrs["CLASS"] = "FILTERBANK"
    spec = Spectrogram(str(path))
    assert spec.packed is not None
    pad = 1 << 15
    ld = GpuLoader(spec, (1 << 18) + 2 * pad)
    for c0, c1 in ((0, 1 << 18), (1 << 18, 1 << 19), (1 << 19, 3 << 18), (1 << 18, 1 << 19)):
        a, b = max(0, c0 - pad), min(1 << 20, c1 + pad)
        assert np.array_equal(ld.load(a, b).get(), x[:, 0, a:b])
    ld.close()
    fresh = Spectrogram(str(path))                                       # first window starts inside a chunk
    ld = GpuLoader(fresh, (1 << 18) + 2 * pad)
    a, b = (1 << 18) - pad, (1 << 19) + pad
    assert np.array_equal(ld.load(a, b).get(), x[:, 0, a:b])
    ld.close()


ON = np.array([1, 0, 1, 0, 1, 0], bool)


def _rows(rng, n, snr, present):
    """Row fluxes of a track of S/N `snr` per scan that is on where `present` says."""
    var = np.full((n, 6, 16), 0.7)
    return rng.standard_normal(var.shape) * 0.7 ** 0.5 + present * snr * 0.7 ** 0.5 / 4, var


def test_switching_keeps_sky_signals_and_rejects_random_switching():
    from octodrift.cadence import CadenceConfig, switching
    rng, n, cut = np.random.default_rng(31), 2000, CadenceConfig().max_switch
    sky = np.zeros((1, 6, 16))
    sky[:, ON] = 1
    fade = np.exp(0.2 * rng.standard_normal((n, 6, 1)))                  # 20% scan-to-scan scatter
    at = np.arange(6)[:, None] * 17.53 + np.arange(16)
    edge = np.arange(5) * 17.53 + 8 + rng.uniform(0, 17.53, (n, 5))
    ground = (at[None, :, :, None] > edge[:, None, None, :]).sum(-1) % 2 == 0
    for snr, allowed in ((5, 0.5), (8, 0.1), (20, 0.05)):
        assert (switching(*_rows(rng, n, snr, sky * fade), ON) > cut).mean() < (0.05 if snr == 5 else 0.01)
        assert (switching(*_rows(rng, n, snr, ground), ON) <= cut).mean() < allowed


def test_switching_ignores_a_line_that_crosses_the_track():
    from octodrift.cadence import switching
    rng, n = np.random.default_rng(33), 2000
    flux, var = _rows(rng, n, 8, ON[:, None] * np.ones((1, 6, 16)))
    flux[np.arange(n), rng.integers(0, 6, n), rng.integers(0, 16, n)] += 10
    lost = [(switching(flux, var, ON, outliers=q) > 0).mean() for q in (0, 0.05)]
    assert lost[1] < 0.02 and lost[1] < lost[0] / 3, lost


class _Scan:
    rows, channels, fine, foff, tsamp, fch1 = 16, 1 << 20, 1 << 20, -2.7939677e-6, 18.253611, 1500.0

    def __init__(self, k, data):
        self.tstart, self.data = 59000 + k * 320 / 86400, data


class _Load:
    def __init__(self, spec, n):
        self.x = spec.data

    def load(self, a, b):
        return self.x[:, a:b]

    def prepare(self, a, b):
        return lambda: self.load(a, b)

    def close(self):
        pass


def _crowd(rng, n, tones, scans=1, drift=24.0):
    """Noise with many overlapping tones of all drifts, so that most tracks touch a stronger one."""
    x = rng.standard_normal((scans, 16, n), dtype="f4")
    r = np.random.default_rng(5)
    for f, d, a in zip(r.uniform(500, n - 500, tones), r.uniform(-drift, drift, tones), r.uniform(1, 4, tones)):
        w = max(1.0, abs(d))
        for k in range(scans):
            for t in range(16):
                lo = int(f + d * (38 * k + t) - w / 2)
                if 0 <= lo and lo + int(w) < n:
                    x[k, t, lo:lo + int(w)] += a / np.sqrt(w)
    return x


def test_later_rounds_match_an_exhaustive_search(monkeypatch):
    from octodrift.search import Config, Searcher
    y = _crowd(cp.random.default_rng(6), 1 << 17, 500)[0]
    cfg = Config(max_drift=26.0, threshold=8.0)
    short = Searcher(1 << 17, cfg).search(y, normalised=True)
    full = Searcher(1 << 17, cfg)
    find = full._candidates
    monkeypatch.setattr(full, "_candidates", lambda sigma, changed=None: find(sigma))
    assert len(short) > 200 and np.array_equal(short, full.search(y, normalised=True))


@pytest.mark.parametrize("max_drift", [26.0, 1.0])
def test_later_cadence_rounds_match_an_exhaustive_search(max_drift):
    from octodrift.cadence import CadenceConfig, CadenceSearcher, TRACK, _common
    n = 1 << 16
    cs = CadenceSearcher(n, np.arange(6) * 19.0, ON, max_drift, 1.6e-3, 102.0, CadenceConfig(threshold=8.0), 0)
    y = dict(zip((0, 2, 4), _crowd(cp.random.default_rng(7), n, 200, 3, 0.9 * max_drift)))
    plan, blanked, last, found = cs.plans[0], None, None, 0
    for _ in range(4):
        part, last = cs._weak(plan, {s: [v] for s, v in y.items()}, 8.0, blanked, last)
        full, _ = cs._weak(plan, {s: [v] for s, v in y.items()}, 8.0)
        assert np.array_equal(*(v[np.lexsort(v.T)] for v in (part, full)))
        k, half = cs._strongest(full[:, 0], full[:, 1], full[:, 3], full[:, 4])
        if not len(k):
            break
        found, c = found + len(k), full[k]
        blanked = c[:, 0], c[:, 1], half
        for s in y:
            t = plan.epoch[s]
            tr = np.empty(len(c), TRACK)
            tr["f0"], tr["slope"] = c[:, 0] + c[:, 1] * t + 0.5 * c[:, 2] * t * t, c[:, 1] + c[:, 2] * t
            tr["half"], tr["score"] = half, 0
            _common().get_function("blank_tracks")((len(c),), (64,), (
                y[s], np.int32(n), np.int32(16), cp.asarray(tr.view("f4")), np.int32(len(c))))
    assert found > 20


def test_switching_allows_leakage_into_the_off_beam_and_missing_rows():
    from octodrift.cadence import switching
    rng = np.random.default_rng(32)
    sky = np.where(ON[:, None], 1.0, 0.03) * np.ones((1, 6, 16))         # 3% of a very bright source
    assert (switching(*_rows(rng, 500, 1000, sky), ON) > 0).mean() < 0.01
    flux, var = _rows(rng, 500, 100, ON[:, None] * np.ones((1, 6, 16)))
    flux[:, :, -1] = var[:, :, -1] = 0                                   # last row of every scan dropped
    assert (switching(flux, var, ON) > 0).mean() < 0.01


def test_picture_covers_the_whole_track():
    from octodrift.cadence import EVENT
    from octodrift.plot import window
    e = np.zeros(1, EVENT)[0]
    e["channel"], e["drift"], e["width"] = 5000, -2.0, 4
    a, b = window(e, np.array([-40.0, -20, 0, 20]), [16] * 4, 1 << 20)
    assert a < 5000 - 2 * 36 and b > 5000 + 2 * 40 and b - a < 500
    assert window(e, np.array([-40.0, -20, 0, 20]), [16] * 4, 5010)[1] == 5010


def test_fading_source_is_told_from_interference_that_switches():
    from octodrift.cadence import switching
    rng, n = np.random.default_rng(47), 2000
    sky = ON[:, None] * np.ones((1, 6, 16)) * np.array([0.3, 0, 1.6, 0, 1.0, 0])[:, None]
    lost = (switching(*_rows(rng, n, 9, sky), ON, own=True) > -3).mean()
    # interference that is on at random times and happens to miss the OFF scans
    a = np.zeros((n, 6, 16))
    for k in np.flatnonzero(ON):
        first, last = rng.integers(0, 9, n), rng.integers(8, 17, n)
        r = np.arange(16)
        a[:, k] = ((r >= first[:, None]) & (r < last[:, None])) * rng.uniform(0.3, 1.6, (n, 1))
    a[np.arange(n), 0, 0] = a[np.arange(n), 4, 15] = 0
    passed = (switching(*_rows(rng, n, 9, a), ON, own=True) < -3).mean()
    assert lost < 0.05 and passed < 0.1, (lost, passed)
    # on from row 12 of the first scan, which no OFF scan precedes; and a first scan next to another ON scan
    a = np.broadcast_to(ON[:, None] * np.ones((6, 16)), (n, 6, 16)).copy()
    a[:, 0, :12] = 0
    assert (switching(*_rows(rng, n, 20, a), ON, own=True) < -3).mean() < 0.1
    x, v = _rows(rng, n, 20, a)
    aab = np.array([True, True, False])
    assert (switching(x[:, [0, 2, 1]], v[:, [0, 2, 1]], aab, own=True) < -0.6).mean() < 0.1


def test_wide_signal_is_not_its_own_noise():
    from octodrift.wide import _local_spread
    rng = np.random.default_rng(46)
    c = rng.standard_normal((9, 1 << 14)) * np.where(np.arange(1 << 14) < 6000, 2.0, 1.0)
    c[:, 10000:10224] += 8                                               # the 3.5 w boxes that touch a signal of w = 64
    sd = _local_spread(cp.asarray(c), 384, 192).get()
    assert np.all(sd[10000:10224] < 1.2) and np.all(sd[1000:5000] > 1.7) and np.all(sd[12000:] < 1.3)


def _wide_cadence(monkeypatch, plant, pattern="ABACAD", channels=1 << 20):
    from octodrift import wide
    monkeypatch.setattr(wide, "pixel_shape", lambda s: 102.0)
    rng, scans = cp.random.default_rng(4), []
    for k, c in enumerate(pattern):
        x = rng.standard_gamma(102.0, (16, channels), dtype="f4") / 102
        x *= 1 + 0.3 * cp.sin(cp.arange(channels) / 3e4)                 # receiver band shape
        plant(x, k, c == pattern[0])
        scans.append(_Scan(k, x))
        scans[-1].channels = channels
    ev, control, _ = wide.search_wide(scans, pattern, loader=_Load)
    return ev[ev["reason"] == 0], None if control is None else control[control["reason"] == 0], ev


def test_wide_search_finds_wide_on_only_signals_and_nothing_else(monkeypatch):
    def plant(x, k, on):
        x[:, 700000:704096] *= 1.02                                      # wide, in every scan
        if on:
            c = 300000 + int(2.0 * 17.53 * k)
            x[:, c:c + 2048] *= 1.006                                    # wide, ON only, 2 channels per row
            x[:, 500000] *= 3                                            # narrow, ON only
    good, control, _ = _wide_cadence(monkeypatch, plant)
    assert len(good) == 1 and len(control) == 0
    assert abs(good["channel"][0] - 301094) < 600 and 1024 <= good["width"][0] <= 4096


@pytest.mark.parametrize("on_gain, off_gain", [(1.0, 1.02), (1.5, 1.45), (1.03, 1.02)])
def test_wide_search_rejects_emission_in_the_off_scans(monkeypatch, on_gain, off_gain):
    def plant(x, k, on):
        x[:, 600000:602048] *= on_gain if on else off_gain
    good, control, _ = _wide_cadence(monkeypatch, plant)
    assert len(good) == 0 and len(control) == (on_gain == 1.0)           # OFF-only emission is the control's signal


def test_bright_wide_signal_across_a_coarse_edge_leaves_the_control_empty(monkeypatch):
    def plant(x, k, on):
        if on:
            c = (1 << 20) - 2000 + int(20 * 17.53 * k)                   # crosses into the next channel
            for row in range(16):
                x[row, c + 20 * row:c + 20 * row + 2048] *= 1.05
    good, control, _ = _wide_cadence(monkeypatch, plant, channels=1 << 21)
    assert len(good) == 1 and len(control) == 0 and good["sigma"][0] > 30


def test_wide_search_without_equal_counts_reports_no_control(monkeypatch):
    def plant(x, k, on):
        if on:
            x[:, 400000:402048] *= 1.02
    good, control, _ = _wide_cadence(monkeypatch, plant, "ABA")
    assert len(good) == 1 and control is None and good["background"][0] == -1


def test_cadence_needs_two_on_scans():
    from octodrift.cadence import search_cadence
    with pytest.raises(ValueError, match="at least two of them ON"):
        search_cadence([_Scan(0, None), _Scan(1, None)])


def test_empty_padding_does_not_disturb_the_data_next_to_it():
    n, pad = 1 << 18, 1 << 15
    x = synth.noise(n, np.random.default_rng(41))
    x[:, :pad] = 0
    se = Searcher(n, Config(threshold=8))
    y = se.normalise(cp.asarray(x)).get()
    assert not y[:, :pad].any()
    assert abs(y[:, pad:pad + 2048].mean()) < 0.03 and abs(y[:, pad:pad + 2048].std() - 1) < 0.05
    assert len(se.search(cp.asarray(x))) == 0


@pytest.mark.parametrize("snr", [9, 60])
def test_tones_get_the_right_drift_position_and_strength(snr):
    """Bright tones too: wide templates look more significant there and used to win with a wrong drift."""
    rng = np.random.default_rng(42)
    n = 1 << 20
    sig = synth.grid_signals(n, 120, rng, lambda i: rng.uniform(-25, 25) if i % 2 else rng.uniform(-6, 6), lambda i: snr)
    h = Searcher(n, Config(max_drift=26, threshold=7)).search(cp.asarray(synth.inject(synth.noise(n, rng), rng, sig)))
    err = []
    for c, d, s, _ in sig:
        q = h[np.abs(h["channel"] + h["drift"] * 7.5 - c - d * 8) < 4 + abs(d)]
        if len(q):
            q = q[np.argmax(q["sigma"])]
            err.append((abs(q["drift"] - d), abs(q["channel"] - c - d / 2)))
    err = np.array(err)
    assert len(err) >= 110
    assert np.median(err[:, 0]) < (0.12 if snr == 9 else 0.05) and np.quantile(err[:, 0], 0.95) < 0.5
    assert np.median(err[:, 1]) < 1.5


@pytest.mark.parametrize("channels, foff, fine", [
    (318230528, -2.8355e-6, 1033216), (64 * 999424, -2.9315e-6, 999424), (64 << 20, -2.7939677e-6, 1 << 20),
    (1 << 18, -2.7939677e-6, 1 << 18), (12345, -2.8e-6, 12345)])
def test_coarse_channel_size_is_recognised(channels, foff, fine):
    s = Spectrogram.__new__(Spectrogram)
    s.header, s.channels, s.foff = {}, channels, foff
    assert s._guess_fine() == fine
    s.header = {"nfpc": 0}
    assert s._guess_fine() == fine


def test_older_channel_layouts_are_searched_in_pieces(tmp_path):
    rng = np.random.default_rng(43)
    fine, n = 1033216, 5 * 1033216
    sig = synth.grid_signals(n, 60, rng, lambda i: rng.uniform(-20, 20), lambda i: 14)
    x = synth.inject(synth.noise(n, rng), rng, sig)
    synth.write_h5(tmp_path / "o.h5", x, compress=False)
    s = Spectrogram(tmp_path / "o.h5")
    s.fine = fine
    h = search_file(tmp_path / "o.h5", spec=s)
    assert (synth.recovered(np.c_[h["channel"], h["drift"], h["sigma"]], sig) > 0).sum() >= 59


def _tone_cadence(seed, signals, more=lambda x, k, t: None, **options):
    """`signals(k)`: (channel at the start of the cadence, drift, S/N) of the tones in scan k.
    `more(x, k, t)` changes the data of scan k, which starts t rows after the first."""
    import octodrift.cadence as cadence
    rng, n, scans = np.random.default_rng(seed), 1 << 20, []
    for k in range(6):
        t = k * 320 / 18.253611
        sig = [(c + d * t, d, s, None) for c, d, s in signals(k)]
        x = synth.inject(synth.noise(n, rng), rng, sig)
        more(x, k, t)
        scans.append(_Scan(k, cp.asarray(x)))
        scans[-1].frequency = lambda c: 1500.0 - 2.7939677e-6 * c
    old, cadence.GpuLoader = cadence.GpuLoader, _Load
    try:
        return cadence.search_cadence(scans, **options)
    finally:
        cadence.GpuLoader = old


def test_signals_that_cross_a_bright_line_are_kept():
    at = 30000.0 + 60000.0 * np.arange(16)                     # where the tone meets the line, in the middle ON scan
    mid = 2 * 320 / 18.253611 + 8                              # rows from the start of the cadence
    def signals(k):
        lines = [(c, 0.0, 20.0) for c in at]
        return lines + ([(c - 1.0 * mid, 1.0, 9.0) for c in at] if k % 2 == 0 else [])
    r = _tone_cadence(31, signals)
    good = r.candidates
    found = (np.abs(good["channel"][:, None] - (at - 8)) < 6).any(0)
    assert found.sum() >= 13 and len(good) == found.sum()


def test_comb_too_faint_for_one_scan_is_found_in_the_sum_of_the_on_scans():
    teeth = 20000 + 4000.3 * np.arange(200)
    r = _tone_cadence(5, lambda k: [(c, 0.9, 1.35) for c in teeth] if k % 2 == 0 else [], combs=True)
    good = r.combs[r.combs["reason"] == 0]
    assert len(good) == 1 and len(r.combs_control) == 0 and len(r.candidates) == 0
    assert abs(good["spacing"][0] - 4000.3) < 0.02 and abs(good["drift"][0] - 0.9) < 0.05


def test_fast_comb_is_found_next_to_a_stronger_one_in_all_scans():
    sky, local = 20000 + 4700.4 * np.arange(160), 21000 + 3333.6 * np.arange(200)
    def signals(k):
        return [(c, 12.5, 1.9) for c in local] + ([(c, 12.3, 1.9) for c in sky] if k % 2 == 0 else [])
    r = _tone_cadence(8, signals, combs=True, max_drift=4.0)
    good = r.combs[r.combs["reason"] == 0]
    assert len(good) == 1 and abs(good["spacing"][0] - 4700.4) < 0.1 and abs(good["drift"][0] - 12.3) < 0.1
    assert np.any(np.abs(r.combs["spacing"][r.combs["reason"] == 2] - 3333.6) < 0.1)


def test_sections_of_a_wide_comb_form_one_group():
    from octodrift.comb import CADENCE_COMB, group_combs
    c = np.zeros(7, CADENCE_COMB)
    c["channel"], c["spacing"], c["teeth"], c["drift"] = np.arange(7) * 1e6 + 500, 5000.3, 150, 1.1
    c["spacing"][5], c["drift"][6] = 4900.0, 2.0
    group_combs(c, 1 << 20)
    assert len(set(c["group"][:5])) == 1 and len(set(c["group"])) == 3


def test_comb_in_all_scans_is_rejected():
    teeth = 20000 + 4000.3 * np.arange(200)
    r = _tone_cadence(6, lambda k: [(c, 0.9, 1.4) for c in teeth], combs=True)
    assert len(r.combs) and np.all(r.combs["reason"] == 2) and np.all(r.combs_control["reason"] == 2)


def test_comb_line_is_rejected_when_the_off_scans_show_the_comb():
    teeth = 71.5 * np.arange(17)
    def signals(k):
        everywhere = [(300000.3 + c, 0.1, 6.0 if k % 2 == 0 else 1.7) for c in teeth]
        return everywhere + ([(700000.3 + c, 0.1, 7.0) for c in teeth] if k % 2 == 0 else [])
    r = _tone_cadence(32, signals)
    at = r.candidates["channel"]
    inner = np.abs(at - 300580) < 6 * 71.5             # the outermost lines have few neighbours to go by
    assert inner.sum() == 0 and (at < 500000).sum() <= 2 and (at > 500000).sum() >= 14
    combed = r.events[r.events["reason"] == 7]
    assert len(combed) > 5 and np.all(np.abs(combed["comb"] / 71.5 - np.rint(combed["comb"] / 71.5)) < 0.02)


def test_comb_check_spares_edges_humps_and_leaking_sky_combs():
    n, teeth = 1 << 20, 71.5 * np.arange(17)
    humps = 200000 + 20000 * np.arange(8)
    bump = np.exp(-0.5 * ((np.arange(2001) - 1000) / 85.0) ** 2) * 0.15 / np.sqrt(synth.SHAPE)
    def signals(k):
        on = k % 2 == 0
        edge = [(400.3, 0.2, 9.0), (n - 500.3, 0.2, 9.0)] if on else []
        return edge + [(c + 0.3, 0.3, 9.0) for c in humps if on] + [(700000.3 + c, 0.1, 60.0 if on else 1.8) for c in teeth]
    def more(x, k, t):
        for c in humps:
            x[:, c - 1000:c + 1001] *= 1 + bump.astype("f4")
    r = _tone_cadence(33, signals, more)
    at = r.candidates["channel"]
    assert (r.events["reason"] == 7).sum() == 0
    assert (np.abs(r.events["channel"][:, None] - humps - 11) < 6).any(0).sum() == 8
    assert (at < 1000).sum() == 1 and (at > n - 1000).sum() == 1 and (np.abs(at - 700580) < 700).sum() >= 15


def test_line_inside_a_wide_signal_does_not_remove_it():
    def more(x, k, t):
        if k % 2 == 0:
            for row in range(16):
                c = 500000 + int(0.2 * (t + row))
                x[row, c - 32:c + 32] *= 1 + 0.4 / np.sqrt(synth.SHAPE)
    r = _tone_cadence(34, lambda k: [(500005.2, 0.0, 20.0)], more)
    assert len(r.events) == 1 and r.events["width"][0] >= 32 and r.events["sigma"][0] > 15


def test_pulsed_signal_is_found_by_adding_the_on_scans():
    rng, at = np.random.default_rng(41), 50000.0 + 100000.0 * np.arange(10)
    mask = np.zeros((6, 10, 16), bool)
    for m in mask.reshape(-1, 16):
        m[rng.choice(16, 2, False)] = True
    def more(x, k, t):
        everywhere = [(1000.0 + 100000.0 * i + 0.5 * t, 0.5, 9.0, mask[k, i]) for i in range(10)]      # in the OFF scans too
        source = [(c + 0.8 * t, 0.8, 9.0, mask[k, i]) for i, c in enumerate(at)] if k % 2 == 0 else []
        synth.inject(x, rng, everywhere + source)
    r = _tone_cadence(42, lambda k: [], more)
    good = r.pulsed[r.pulsed["reason"] == 0]
    found = (np.abs(good["channel"][:, None] - at - 0.8 * 2 * 320 / 18.253611) < 6).any(0)
    assert found.sum() >= 9 and len(good) == found.sum() and len(r.candidates) == 0
    assert (r.pulsed_control["reason"] == 0).sum() == 0
    assert good["duty"].max() < 0.35


def test_quick_pulse_calibration_matches_the_exact_one():
    from octodrift import noise
    from octodrift.cadence import pulse_map
    score = np.linspace(0.5, 6, 23)
    assert np.abs(pulse_map(153.0, 48)(score) - noise.burst_map_exact(153.0, 48)(score)).max() < 0.1


def test_fast_pulsed_signal_that_crosses_carriers_is_kept():
    rng, at, t2 = np.random.default_rng(43), 50000.0 + 100000.0 * np.arange(10), 2 * 320 / 18.253611
    def more(x, k, t):
        # carriers that the tracks meet in the second OFF scan
        synth.inject(x, rng, [(c + 9.0 * (3 * 320 / 18.253611 + 8), 0.0, 40.0, None) for c in at])
        if k % 2 == 0:
            synth.inject(x, rng, [(c + 9.0 * t, 9.0, 10.0, np.isin(np.arange(16), rng.choice(16, 3, False))) for c in at])
    r = _tone_cadence(44, lambda k: [], more)
    good = r.pulsed[r.pulsed["reason"] == 0]
    assert (np.abs(good["channel"][:, None] - at - 9.0 * t2) < 12).any(0).sum() >= 8
    assert (r.pulsed_control["reason"] == 0).sum() == 0 and np.all(good["off"] > -5) and np.any(good["off"] != 0)


def test_blips_in_one_scan_are_not_a_pulsed_signal():
    rng = np.random.default_rng(45)
    def more(x, k, t):
        if k == 2:
            synth.inject(x, rng, [(1000.0 + 2000 * j, 0.0, 30.0, np.arange(16) == rng.integers(16)) for j in range(500)])
    r = _tone_cadence(46, lambda k: [], more)
    assert (r.pulsed["reason"] == 0).sum() == 0
