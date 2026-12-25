"""Command line: `octodrift search FILE` and `octodrift cadence ON OFF ON OFF ON OFF`."""
import argparse
import csv
import sys
import time

import numpy as np


def _write(path, names, rows):
    f = open(path, "w", newline="") if path else sys.stdout
    w = csv.writer(f)
    w.writerow(names)
    w.writerows(rows)
    if path:
        f.close()


def _search(a):
    from .io import Spectrogram
    from .pipeline import drift_unit, search_file
    from .search import KINDS
    sp = Spectrogram(a.file, a.fine)
    t = time.perf_counter()
    h, combs = search_file(a.file, a.max_drift, a.threshold, spec=sp, max_width=a.max_width,
                           burst=not a.no_burst, combs=True) if a.combs else (search_file(
                               a.file, a.max_drift, a.threshold, spec=sp, max_width=a.max_width,
                               burst=not a.no_burst), None)
    dt = time.perf_counter() - t
    u = drift_unit(sp)
    _write(a.output, ["frequency_mhz", "drift_hz_s", "snr", "sigma", "kind", "width_hz", "on_fraction", "channel"],
           [(f"{sp.frequency(x['channel']):.9f}", f"{x['drift'] * u:.6f}", f"{x['snr']:.2f}",
             f"{x['sigma']:.2f}", KINDS[x["kind"]], f"{x['width'] * abs(sp.foff) * 1e6:.2f}",
             f"{x['on_fraction']:.2f}", f"{x['channel']:.1f}") for x in h])
    if combs is not None:
        _write(a.combs, ["first_tooth_mhz", "spacing_hz", "drift_hz_s", "teeth", "snr_per_tooth", "snr", "sigma"],
               [(f"{sp.frequency(c['channel']):.9f}", f"{c['spacing'] * abs(sp.foff) * 1e6:.4f}",
                 f"{c['drift'] * u:.6f}", c["teeth"], f"{c['tooth_snr']:.2f}", f"{c['snr']:.2f}",
                 f"{c['sigma']:.2f}") for c in combs])
    print(f"{sp.source}: {len(h)} hits in {dt:.2f} s "
          f"({sp.rows * sp.channels / dt / 1e6:.0f} Mpixel/s)", file=sys.stderr)


def _cadence(a):
    from .cadence import REASONS, VARIABLE, CadenceConfig, search_cadence
    from .pipeline import drift_unit
    if a.plots:
        import matplotlib.figure  # noqa: F401  (fail now rather than after the search)
    t = time.perf_counter()
    r = search_cadence(a.files, a.pattern, a.max_drift, threshold=a.threshold, control=not a.no_control,
                       wide=a.wide is not None, combs=a.combs is not None)
    dt = time.perf_counter() - t
    s0, n, ev = r.scans[0], len(r.scans), r.events
    good, pulsed = r.candidates, r.events[:0] if r.pulsed is None else r.pulsed
    if a.all:
        ev = np.concatenate([ev, pulsed])
    else:
        ev = np.concatenate([good, *([r.variable] if a.variable else []), pulsed[pulsed["reason"] == 0]])
    u = drift_unit(s0)
    _write(a.output, ["frequency_mhz", "kind", "drift_hz_s", "accel_hz_s2", "sigma", "background", "family", "width_hz",
                      "off_snr", "comb_spacing_hz", "rejected_because"] + [f"snr_{i + 1}" for i in range(n)],
           [(f"{s0.frequency(e['channel']):.9f}", "pulsed" if e["source"] == 2 else "steady", f"{e['drift'] * u:.6f}", f"{e['accel'] * u / s0.tsamp:.3e}",
             f"{e['sigma']:.2f}", "" if e["background"] < 0 else e["background"], e["group"], f"{e['width'] * abs(s0.foff) * 1e6:.2f}",
             f"{e['off']:.2f}", f"{e['comb'] * abs(s0.foff) * 1e6:.2f}" if e["comb_on"] > CadenceConfig.comb_on else "", REASONS[e["reason"]], *(f"{v:.2f}" for v in e["snr"][:n])) for e in ev])
    fam = lambda x: len(set(x["group"][x["reason"] == 0]))
    print(f"{s0.source}: {[len(h) for h in r.hits]} hits per scan -> {len(r.events)} ON-only events -> "
          f"{len(good)} candidates in {fam(r.events)} families, {dt:.1f} s", file=sys.stderr)
    print("Pulsed signals: not searched, because a scan has fewer than 16 rows." if r.pulsed is None else
          f"Pulsed signals: {fam(r.pulsed)} families"
          + (f", {fam(r.pulsed_control)} with ON and OFF swapped." if r.pulsed_control is not None else "."), file=sys.stderr)
    if a.wide is not None:
        _write_wide(a.wide, r.wide, r.wide_control, s0, n, a.all)
    if a.combs is not None:
        _write_combs(a.combs, r, a.all)
    if r.control is None:
        print("No control search: it needs as many OFF as ON scans" + (" and was turned off." if a.no_control else "."),
              file=sys.stderr)
    else:
        some = lambda x: len(set(x["group"][np.isin(x["reason"], VARIABLE)]))
        print(f"Events of varying strength: {some(r.events)} families, {some(r.control)} with ON and OFF swapped.",
              file=sys.stderr)
        print(f"Control with ON and OFF swapped: {fam(r.control)} families. "
              "These cannot come from the target; expect at least about as many false ones above.", file=sys.stderr)
    if a.plots:
        from .plot import pictures
        pattern = a.pattern or "ABACAD"[:n]
        made, total = pictures(r, [c == pattern[0] for c in pattern], a.plots), fam(r.events) + fam(pulsed)
        print(f"{len(made)} pictures in {a.plots}, one per family of candidates"
              + (f" (the strongest {len(made)} of {total})" if len(made) < total else ""), file=sys.stderr)


def _write_combs(path, r, every):
    from .comb import REASONS
    from .pipeline import drift_unit
    s0, n, good = r.scans[0], len(r.scans), r.combs[r.combs["reason"] == 0]
    unit = abs(s0.foff) * 1e6
    _write(path, ["first_tooth_mhz", "spacing_hz", "drift_hz_s", "teeth", "snr_per_tooth", "sigma", "background", "family",
                  "rejected_because"] + [f"snr_{i + 1}" for i in range(n)],
           [(f"{s0.frequency(c['channel']):.9f}", f"{c['spacing'] * unit:.4f}", f"{c['drift'] * drift_unit(s0):.6f}",
             c["teeth"], f"{c['tooth_snr']:.2f}", f"{c['sigma']:.2f}", "" if c["background"] < 0 else c["background"], c["group"],
             REASONS[c["reason"]], *(f"{v:.2f}" for v in c["scan_snr"][:n])) for c in (r.combs if every else good)])
    fam = lambda x: len(set(x["group"][x["reason"] == 0]))
    print(f"Combs: {fam(r.combs)} families" + ("." if r.combs_control is None else f", {fam(r.combs_control)} with ON and OFF swapped."), file=sys.stderr)


def _wide(a):
    from .wide import search_wide
    t = time.perf_counter()
    ev, control, scans = search_wide(a.files, a.pattern, a.max_drift, threshold=a.threshold)
    _write_wide(a.output, ev, control, scans[0], len(scans), a.all)
    print(f"{time.perf_counter() - t:.1f} s", file=sys.stderr)


def _write_wide(path, ev, control, s0, n, every):
    from .pipeline import drift_unit
    from .wide import REASONS
    good, u = ev[ev["reason"] == 0], drift_unit(s0)
    _write(path, ["frequency_mhz", "width_khz", "drift_hz_s", "sigma", "background", "excess", "rejected_because"]
           + [f"snr_{i + 1}" for i in range(n)],
           [(f"{s0.frequency(e['channel']):.6f}", f"{e['width'] * abs(s0.foff) * 1e3:.3f}", f"{e['drift'] * u:.3f}",
             f"{e['sigma']:.2f}", "" if e["background"] < 0 else e["background"], f"{e['excess']:.5f}", REASONS[e["reason"]],
             *(f"{v:.2f}" for v in e["snr"][:n])) for e in (ev if every else good)])
    swapped = ("no control, because it needs as many OFF as ON scans" if control is None
               else f"{(control['reason'] == 0).sum()} with ON and OFF swapped")
    print(f"{s0.source}: {len(good)} wide ON-only candidates of {len(ev)} events, {swapped}",
          file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="octodrift", description=__doc__)
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("search", help="search one .h5 or .fil file")
    s.add_argument("file")
    s.add_argument("--fine", type=int, help="fine channels per coarse channel (default: guessed)")
    s.add_argument("--max-width", type=float, default=64, help="widest signal in channels")
    s.add_argument("--no-burst", action="store_true", help="skip the intermittent-signal statistic")
    s.add_argument("--combs", metavar="CSV", help="also search for combs of weak tones; write them here")
    s.set_defaults(run=_search)
    c = sub.add_parser("cadence", help="joint search of an ON/OFF cadence")
    c.add_argument("files", nargs="+")
    c.add_argument("--pattern", help="e.g. ABACAD; scans labelled like the first are ON")
    c.add_argument("--all", action="store_true", help="also list events rejected as likely interference")
    c.add_argument("--wide", metavar="CSV", help="also search for signals 0.7 to 23 kHz wide; write them here")
    c.add_argument("--combs", metavar="CSV", help="also search for combs of tones too weak to find one by one; write them here")
    c.add_argument("--variable", action="store_true",
                   help="also list ON-only events of varying strength, such as a scintillating source")
    c.add_argument("--plots", metavar="DIR", help="save a picture of each family of candidates, at most the 100 strongest (needs matplotlib)")
    c.add_argument("--no-control", action="store_true", help="skip the search with ON and OFF swapped")
    c.set_defaults(run=_cadence)
    w = sub.add_parser("wide", help="search a cadence for steady signals 0.7 to 23 kHz wide")
    w.add_argument("files", nargs="+")
    w.add_argument("--pattern", help="e.g. ABACAD; scans labelled like the first are ON")
    w.add_argument("--all", action="store_true", help="also list rejected events")
    w.set_defaults(run=_wide)
    for q in (s, c, w):
        q.add_argument("--max-drift", type=float, default=4.0, help="Hz/s (default 4)")
        q.add_argument("--threshold", type=float, default=6.0 if q is w else 8.0,
                       help="Gaussian-equivalent significance (default %(default)s)")
        q.add_argument("-o", "--output", help="CSV file (default: standard output)")
    a = p.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
