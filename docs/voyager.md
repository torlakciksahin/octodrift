# Check your installation with Voyager 1

Voyager 1's carrier is very strong, so any search code should find it. This only shows that octodrift runs correctly on your computer.

Breakthrough Listen published six scans of Voyager 1 from the Green Bank Telescope: three on the spacecraft and three pointed away, about 50 MB each.

```bash
base=https://bldata.berkeley.edu/seti_benchmarking/voyager/single_coarse_guppi_59046
for scan in 80036_DIAG_VOYAGER-1_0011 80354_DIAG_VOYAGER-1_OFF_0012 \
            80672_DIAG_VOYAGER-1_0013 80989_DIAG_VOYAGER-1_OFF_0014 \
            81310_DIAG_VOYAGER-1_0015 81628_DIAG_VOYAGER-1_OFF_0016; do
  curl -O ${base}_$scan.rawspec.0000.h5
done
octodrift cadence single_coarse_*.h5 -o events.csv --plots plots
```

The pictures need matplotlib (`pip install matplotlib`). `events.csv` lists 15 candidates. All of them belong to the spacecraft: its carrier at 8419.54 MHz and pairs of lines 22.5, 67.5 and 112.5 kHz either side of it. The control, with ON and OFF swapped, finds none. `plots` holds a picture of each family of candidates.
