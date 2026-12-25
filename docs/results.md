# Results

Everything ran on one desktop computer (RTX 4060 with 8 GB, i5-14400F, Ubuntu 24.04 under WSL2) in December 2026. We ran all tests ourselves, and nobody else has repeated them yet. The scripts that made these numbers are not part of this repository.

The other codes were turboSETI, seticore, bliss, [hyperseti](https://github.com/UCBerkeleySETI/hyperseti) (2967099, 24 December 2026), [seticore2](https://github.com/khouston22/seticore2) (4d6b7fc) and [seti-cookbook](https://github.com/Felbs/seti-cookbook) (9746306). hyperseti was run with its default search kernel and with jetsum, a new optional one. The better result is shown.

## Speed

Time to search 32 coarse channels (2.15 GB, ±4 Hz/s) with the file already in memory:

| octodrift | hyperseti | turboSETI (GPU) | seticore |
|---:|---:|---:|---:|
| **0.63 s** | 6.6 s | 11.5 s | 15.3 s |

A cadence search tests many more tracks. It takes about 2.2 s per coarse channel for six scans, control included.

## Weak tones in a real cadence

We added 1,120 tones to 28 coarse channels of a real Green Bank L-band cadence full of satellite interference. They had S/N 3 to 14 in each ON scan. The channels were set aside until the search was finished, then searched once.

| Code | Planted tones found | Other candidates |
|---|---:|---:|
| **octodrift**, default threshold | **729** | 4 |
| hyperseti, own cadence search | 363 | 1 |
| hyperseti, clustering | 429 | 45 |

hyperseti was run at several thresholds, and its best result for each method is shown. Clustering ran out of memory at lower thresholds, and with jetsum it passed our 10 GB limit, so its result is from the default kernel. It might do better with more memory. Its rejection of similar signals was turned off, because the planted tones are all alike.

## Sensitivity in simulated noise

The S/N at which half of the tones are found, with every code set to about the same false-alarm rate. Lower is better, and differences below about 0.3 are not significant.

| Test | octodrift | Best other code |
|---|---:|---:|
| ON/OFF cadence, S/N per scan | **3.8** | 5.5 (hyperseti, hits matched between scans) |
| One scan, tone on for 2 of 16 time steps | **8.3** | 17.0 (hyperseti) |
| One scan, steady tone, below 0.6 Hz/s | 6.2–6.6 | 6.3–6.7 (seticore2 or seti-cookbook) |
| One scan, steady tone, 1.2–4 Hz/s | 5.9–6.0 | **5.5–5.8** (hyperseti, its slower "optimal" plan) |

The best other code differs from row to row, so no single one matches octodrift in all of them.

The cadence value of 3.8 becomes 4.1 after the interference checks. At the default threshold, which is stricter, octodrift needs about 5.

![Line chart of cadence signals found against S/N](cadence.png)

*Signals found in simulated ON/OFF cadences. The joint search adds the three ON scans before applying a threshold.*

## Slowly drifting steady tones, octodrift against hyperseti

With 1,200 tones per column, small differences can be measured. This is the extra S/N hyperseti needs, each uncertain by about 0.05:

| Drift (Hz/s) | 0–0.08 | 0.08–0.15 | 0.15–0.3 | 0.3–0.6 | 0.6–1.2 | 1.2–2.4 | 2.4–4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default kernel | 0.20 | 0.50 | 1.09 | 0.23 | 0.14 | 0.01 | 0.00 |
| jetsum | 0.21 | 0.36 | 0.22 | 0.03 | 0.11 | 0.00 | 0.02 |

## Wide signals

The added power, in percent of the system noise, at which half of the signals planted in the ON scans of eight real channels are found, with 95% ranges. octodrift was partly tuned on these channels.

| Width | 0.7 kHz | 2.9 kHz | 11.4 kHz | 22.9 kHz |
|---|---:|---:|---:|---:|
| octodrift `--wide` | **0.84** (0.76–0.95) | 0.38 (0.32–0.43) | 0.25 (0.22–0.28) | 0.26 (0.23–0.29) |
| hyperseti, jetsum | 1.18 (1.03–1.47) | 0.44 (0.38–0.54) | 0.30 (0.25–0.40) | 0.27 (0.22–0.34) |

Above 1 kHz the two are equal within the errors. In simulated noise without interference, hyperseti is better there: it finds signals 1.4 to 2.2 times weaker. It needs a wider background estimate than its default for this, or it removes the signals.

## Voyager 1's faint lines

Voyager 1 transmits a carrier with weaker lines at odd multiples of 22.5 kHz on both sides. Each code searched the same six Green Bank scans without being told where the lines are. The table counts ON/OFF candidates: lines that a search finds in the ON scans, either in each one or added together, and not as strongly in an OFF scan.

| Search | ±22.5 kHz | ±67.5 kHz | ±112.5 kHz | ±157.5 kHz |
|---|---:|---:|---:|---:|
| **octodrift**, ON scans added | 2 | 2 | 2 | **1** |
| octodrift, scan by scan | 2 | 2 | 1 | 0 |
| hyperseti, jetsum, boxes of 1 to 128 channels | 2 | 2 | 1 | 0 |
| hyperseti, jetsum, boxes of 1 to 8 channels | 2 | 2 | 0 | 0 |
| seticore, turboSETI (GPU) | 2 | 0 | 0 | 0 |

The line at +157.5 kHz has S/N 4.4, 3.5 and 4.6 in the three ON scans, too weak to find in any one of them. Added together, it reaches 7.0 sigma. It is above the threshold used here, 6.5 sigma, but below the default of 8. At 6.5 sigma, octodrift also reported one candidate that is not a Voyager line, about what noise should give.

hyperseti with its widest boxes also detects both ±112.5 kHz lines in the first and third ON scan taken alone (S/N 7.0 to 7.5, against a threshold of 6.7 for 0.25 false hits per channel). It misses one of them as an ON/OFF candidate because of a hit of S/N 6.6 near that place in an OFF scan.

These lines are expected from the spacecraft. One target with a few lines is an example, not a measurement of sensitivity.

## A full real cadence

A search of a full 24 GB cadence at 1.5 GHz left no steady narrow candidates, one pulsed and three wide ones. Those four are most likely interference. Of 2,560 weak test tones planted in the same cadence, 76% were found and passed every check.
