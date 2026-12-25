"""Properties of the template bank that the search relies on (no GPU needed)."""
import numpy as np
import pytest

import synth
from octodrift import bank


def test_segment_paths_stay_within_one_step_of_a_line():
    off = bank.path_offsets(16)
    ideal = np.arange(16)[:, None] * np.arange(16) / 15
    assert np.abs(off - ideal).max() <= 1.0


@pytest.mark.parametrize("T", [32, 64, 128])
def test_joined_paths_stay_close_to_a_line(T):
    off = bank.path_offsets(T)
    ideal = np.arange(T)[:, None] * np.arange(T) / (T - 1)
    assert np.abs(off - ideal).max() <= 2.0


@pytest.mark.parametrize("level", [0, 1, 3])
def test_templates_have_unit_norm(level):
    for tr in bank.level_trials(level):
        for k in (0, 7, 15):
            W, _ = bank.template(level, tr, k, pos=1)
            assert np.linalg.norm(W) == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("drift", [0.0, 0.3, 0.8, 1.5, 2.7, 5.5, 11.0, 23.0])
def test_bank_recovers_most_of_the_ideal_snr(drift):
    """Best template keeps >= 85% of the matched-filter S/N for any alignment."""
    level = 0 if drift < 2 else int(np.log2(drift))
    g = bank.grid_step(level)
    for start in np.linspace(0, max(g, 1), 5, endpoint=False) + 0.13:
        F = int(drift * 16) + 160
        P = synth.tone(drift, start % 1, F, 60 + int(start))
        best = 0
        for tr in bank.level_trials(level, wide=False):
            for k in range(16):
                if tr.sign < 0 or abs((tr.block + k / 15) * g - drift) > 0.15 * g:
                    continue
                for pos in range(int(50 / g), int(70 / g) + 1):
                    W, lo = bank.template(level, tr, k, pos=pos)
                    best = max(best, (W * P[:, lo:lo + W.shape[1]]).sum())
        assert best / np.linalg.norm(P) > 0.85


@pytest.mark.parametrize("level", [0, 1, 2])
def test_scout_overlap_bound_holds(level):
    """No fine template may be less similar to the scout bank than SCOUT_OVERLAP says."""
    rng = np.random.default_rng(level)
    g, G = bank.grid_step(level), bank.grid_step(level + 1)
    trials = [t for t in bank.level_trials(level) if t.sign > 0]
    scouts = [t for t in bank.scout_trials(level, trials) if t.sign > 0]
    worst = 1.0
    for _ in range(60):
        tr, k, pos = trials[rng.integers(len(trials))], int(rng.integers(16)), int(rng.integers(8, 16))
        W, lo = bank.template(level, tr, k, pos=pos)
        s, start, best = (tr.block + k / 15) * g / G, pos * g / G, 0.0
        for st in scouts:
            for kk in range(16):
                if abs(st.block + kk / 15 - s) < 0.12:
                    for p in range(int(start) - 1, int(start) + 3):
                        V, vlo = bank.template(level + 1, st, kk, pos=p)
                        a, b = max(lo, vlo), min(lo + W.shape[1], vlo + V.shape[1])
                        best = max(best, (W[:, a - lo:b - lo] * V[:, a - vlo:b - vlo]).sum())
        worst = min(worst, best)
    assert worst >= bank.SCOUT_OVERLAP[min(level, 1)] - 0.01
