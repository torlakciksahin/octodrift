# How it works

A spectrogram has time steps (18.25 s in Green Bank high-resolution data) and frequency channels (2.79 Hz). A transmitter that moves relative to the telescope drifts in frequency. octodrift adds the power along every possible drift track and looks for sums that noise cannot explain.

## Searching one scan

- **Octave grids.** Within one time step, a fast tone spreads its power over several channels. octodrift therefore searches each doubling of drift rate on a grid twice as coarse, with templates shaped like the smeared tone. They keep about 90–99% of the ideal S/N, averaged over drift and position.
- **GPU shared memory.** Decompression, normalisation and the drift sums all run on the GPU. Sums that several tracks have in common are computed once.
- **Scout pass.** A coarser, cheaper search first decides which parts of the band need the full search. In a test with 10,513 detections it lost one.
- **Calibrated significance.** Spectrogram noise follows a gamma distribution, not a Gaussian one. Every score is converted to its true false-alarm probability and quoted as the Gaussian sigma with the same probability.
- **Intermittent signals.** A second score counts only the time steps that stand out, for tones that are on for part of a scan.
- **Interference.** Broadband bursts are brought back to the typical level. Where the background is uneven, narrow signals are compared with their immediate surroundings. Bright tracks are blanked and the area is searched again.

## Searching a cadence

1. Bright tones found in each scan are removed.
2. The ON scans are added along tracks in frequency, drift and drift acceleration. The acceleration range covers 1.5 times what Earth's rotation can cause. With three ON scans, this lowers the S/N needed per scan by up to √3.
3. The OFF scans are measured on the same track.
4. Every event goes through the interference checks below. Rejected events are kept, with the reason.
5. The whole search is repeated with ON and OFF swapped, as a control.

An event is rejected if, for example:

- it is also present in the OFF scans, alone or added together
- it switches on or off *during* a scan, whereas a source on the sky changes only when the telescope moves
- a similar signal lies nearby in an OFF scan
- its strength differs too much between the ON scans, unless the pattern looks like scintillation
- it does not drift
- it belongs to a set of evenly spaced lines that also appears in the OFF scans

The control can be too low. The ON scans share one position on the sky, while the OFF scans usually point at three different ones.

## Other signal types

- **Pulsed** (`octodrift cadence`): the ON scans are added again with the score for intermittent signals. The signal must pulse in every ON scan.
- **Wide** (`octodrift wide`): the ON scans are divided by the mean OFF spectrum, and boxes of 0.7 to 23 kHz are compared with their neighbours. Natural lines such as hydrogen pass this search too.
- **Combs** (`--combs`): an autocorrelation of the drift sums finds evenly spaced tones without having to detect any single one. Combs with 10 tones or fewer are mostly missed.

## Scan lengths

Scans of any length can be searched. Of scans with 17 or 18 time steps, only the first 16 are used. Longer single scans are cut into up to eight segments of 16 steps and added together. Above 128 steps, or 18 per scan in a cadence, neighbouring steps are averaged first, which costs sensitivity to fast drifts. The comb search needs scans of at most 18 steps, and the pulse search at least 16.
