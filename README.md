<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo.svg" width="440" alt="octodrift">
  </picture>
</p>

<p align="center">GPU search for weak, drifting narrowband signals in radio SETI data</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-257de0" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-257de0" alt="Python 3.10 or later">
  <img src="https://img.shields.io/badge/CUDA-12%20%7C%2013-257de0" alt="CUDA 12 or 13">
</p>

Most searches look for a signal in each scan and then compare the hits. octodrift adds all ON scans of a cadence along the drift track *before* it applies a threshold. That finds signals too weak to detect in any single scan.

<p align="center"><img src="docs/cadence.png" width="640" alt="Signals found in simulated ON/OFF cadences against their S/N, for four searches"></p>

It also finds pulsed signals, signals up to 23 kHz wide, and combs of tones that are each too weak to detect. It reads Breakthrough Listen `.h5` and `.fil` files.

## Results

| | octodrift | Best other code tested |
|---|---:|---:|
| Weak tones found in a real ON/OFF cadence, blind test | **729 of 1,120**, 4 false | 363, 1 false; or 429, 45 false |
| S/N needed per scan in an ON/OFF cadence | **3.8** | 5.5 |
| S/N needed for a tone that is on 2 of 16 time steps | **8.3** | 17.0 |
| S/N needed for a steady tone in one scan, slow drift | 6.2–6.6 | 6.3–6.7 |
| S/N needed for a steady tone in one scan, fast drift | 5.9–6.0 | **5.5–5.8** |
| Power needed for a signal 3 to 23 kHz wide in real ON/OFF data, % of the noise | 0.25–0.38 | 0.27–0.44 |
| Time to search 2.15 GB on an RTX 4060 | **0.63 s** | 6.6 s |

Lower S/N and power are better. These are our own measurements; [conditions and caveats](docs/results.md).

## Install

Needs an NVIDIA GPU with CUDA 12 or 13. Developed on Linux.

```bash
git clone https://github.com/torlakciksahin/octodrift
pip install "./octodrift[cuda12]"
```

## Use

```bash
octodrift search scan.h5 -o hits.csv
octodrift cadence on1.h5 off1.h5 on2.h5 off2.h5 on3.h5 off3.h5 -o events.csv
```

| Option | |
|---|---|
| `--max-drift 4` | Largest drift rate, Hz/s |
| `--threshold 8` | Significance, Gaussian sigma |
| `--combs FILE` | Also search for combs |
| `--wide FILE` | Also search for wide signals (cadence) |
| `--plots DIR` | Save a picture of each candidate (cadence) |
| `--all` | List rejected events and why (cadence) |

```python
from octodrift.cadence import search_cadence

result = search_cadence(paths, pattern="ABACAD")
result.candidates    # events that pass every interference check
result.control       # the same search with ON and OFF swapped
```

The control cannot contain signals from the target, so it shows how many false candidates to expect. To check your installation, [run the Voyager 1 example](docs/voyager.md).

## Limits

- Interference still hides most weak signals in crowded bands.
- The cadence search has been tested on real data from one telescope, the Green Bank Telescope.
- A cadence has two to eight scans, at least two of them ON.
- Natural lines such as hydrogen also pass the wide search.

[How it works](docs/method.md) · [Results in detail](docs/results.md) · [MIT license](LICENSE)
