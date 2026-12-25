# Results

Everything ran on one desktop computer (RTX 4060 with 8 GB, i5-14400F, Ubuntu 24.04 under WSL2) in December 2026. We ran all tests ourselves, and nobody else has repeated them yet. The scripts that made these numbers are not part of this repository.

The other codes were turboSETI, seticore, bliss, [hyperseti](https://github.com/UCBerkeleySETI/hyperseti) (commit af051f9, 23 December 2026), [seticore2](https://github.com/khouston22/seticore2) (4d6b7fc) and [seti-cookbook](https://github.com/Felbs/seti-cookbook) (9746306). **hyperseti has since gained a new search kernel, which we have not tested.** Its authors report a higher S/N for some slowly drifting tones and much faster searches over many signal widths.

## Speed

Time to search 32 coarse channels (2.15 GB, ±4 Hz/s) with the file already in memory:

| octodrift | hyperseti | turboSETI (GPU) | seticore |
|---:|---:|---:|---:|
| **0.63 s** | 7.9 s | 11.5 s | 15.3 s |

A cadence search tests many more tracks. It takes about 2.2 s per coarse channel for six scans, control included.

## Weak tones in a real cadence

We added 1,120 tones to 28 coarse channels of a real Green Bank L-band cadence full of satellite interference. They had S/N 3 to 14 in each ON scan. The channels were set aside until the search was finished, then searched once.

| Code | Planted tones found | Other candidates |
|---|---:|---:|
| **octodrift**, default threshold | **729** | 4 |
| hyperseti, own cadence search | 335 | 1 |
| hyperseti, clustering | 429 | 45 |

hyperseti was run at several thresholds, and its best result for each method is shown. Clustering ran out of memory at lower thresholds and might do better with more. Its rejection of similar signals was turned off, because the planted tones are all alike.

## Sensitivity in simulated noise

The S/N at which half of the tones are found, with every code set to about the same false-alarm rate. Lower is better, and differences below about 0.3 are not significant.

| Test | octodrift | Best other code |
|---|---:|---:|
| ON/OFF cadence, S/N per scan | **3.8** | 5.9 (hyperseti, hits matched between scans) |
| One scan, tone on for 2 of 16 time steps | **8.3** | 17.2 (seti-cookbook) |
| One scan, steady tone, below 0.6 Hz/s | 6.2–6.6 | 6.3–6.7 (seticore2 or seti-cookbook) |
| One scan, steady tone, 1.2–4 Hz/s | 5.9–6.0 | **5.5–5.8** (hyperseti, its slower "optimal" plan) |

The best other code differs from row to row, so no single one matches octodrift in all of them.

The cadence value of 3.8 becomes 4.1 after the interference checks. At the default threshold, which is stricter, octodrift needs about 5.

![Line chart of cadence signals found against S/N](cadence.png)

*Signals found in simulated ON/OFF cadences. The joint search adds the three ON scans before applying a threshold.*

## A full real cadence

A search of a full 24 GB cadence at 1.5 GHz left no steady narrow candidates, one pulsed and three wide ones. Those four are most likely interference. Of 2,560 weak test tones planted in the same cadence, 76% were found and passed every check.
