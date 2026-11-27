# PyGLIMPSE

A Python and PyQt6 replacement for the MATLAB GLIMPSE workflow. It takes single-molecule TIRF data from raw movies to fully corrected smFRET histograms.

![python](https://img.shields.io/badge/python-3.9+-blue) ![gui](https://img.shields.io/badge/GUI-PyQt6-41cd52) ![license](https://img.shields.io/badge/license-MIT-green)

PyGLIMPSE handles spot detection, Bayesian colocalization, trace extraction, photophysics (SNR, photon budget, brightness, bleaching, blinking) and the four smFRET correction factors (α, δ, γ, β). It works with single- and dual-channel ALEX data from EMCCD and sCMOS cameras, and has been tested on an Andor iXon and an ONI Nanoimager.

I wrote it for my undergraduate thesis in the Gradinaru Lab (University of Toronto Mississauga), and the lab now uses it in place of the MATLAB tool. I presented it as a poster at CBP 2026.

![GUI](docs/gui_load_tab.png)

## Validated against ground truth

`examples/synthetic_calibration.py` simulates ALEX data with known correction factors. It includes donor-only, acceptor-only and three FRET populations, with shot noise and background noise, and recovers the factors with the same functions the GUI uses.

| factor | true | recovered (95% bootstrap CI) |
|---|---:|---:|
| α (leakage) | 0.070 | 0.070 |
| δ (direct excitation) | 0.050 | 0.051 |
| γ (detection) | 0.800 | 0.797 [0.789, 0.805] |
| β (excitation) | 1.200 | 1.203 [1.196, 1.209] |

![synthetic calibration](docs/synthetic_calibration.png)

`tests/test_fret_corrections.py` turns this into regression tests, run with `python -m pytest tests`.

## Requirements

- Python 3.9 or newer
- PyQt6
- numpy, scipy, scikit-image, matplotlib, tifffile

```
pip install -r requirements.txt
```

## Running it

```
python gui.py
```

You can also import `core.py` directly to script things without the GUI.

## How to use

### Single channel (for example, photophysics of a dye)

1. In Tab 1 (Load), set the mode to Single Channel and pick your camera type. The camera sets the ADU-to-photon conversion, which matters a lot for the photon budget. Load your TIFF and set the frame range and frame rate.
2. In Tab 2 (Detection), adjust the threshold sigma until you pick up real spots and not noise. sCMOS data usually needs 5 to 6 sigma rather than the default 3.5, which is tuned for EMCCD.
3. In Tab 4 (Traces), extract traces from the detected spots.
4. Tab 5 (Photophysics) gives SNR, photon budget, molecular brightness in photons/s, bleach lifetime from an exponential fit, bleach classification and blinking statistics, all with uncertainties.

### Dual channel (smFRET)

1. In Tab 1, set the mode to Dual Channel, load the donor and acceptor TIFFs, and set the DD and AA frame ranges for your ALEX scheme.
2. In Tab 2, detect spots in both channels.
3. In Tab 3 (Colocalization), load bead calibration data in the Calibration sub-tab first if you have it, and compute the registration. Then run colocalization on the main sub-tab. Without beads, it registers each sample automatically.
4. In Tab 4, extract traces from the colocalized pairs.
5. Tab 5 runs photophysics, which is optional but useful for quality control.
6. Tab 6 (FRET) has three parts. Raw E-S shows uncorrected histograms per frame or per molecule. Corrections derives all four factors from two calibration samples, or loads them from JSON or manual entry. Corrected E-S shows the fully corrected histograms.
7. Tab 7 (Filtering) filters by E, S and SNR ranges.
8. Tab 8 (Export) writes everything to CSV, JSON and PNG.

## Camera settings

The ADU-to-photon conversion factor is critical for photon budget calculations.

- For an EMCCD such as the Andor iXon, `ADU/photon = em_gain * QE / preamp`. With the lab's defaults (QE = 0.9, preamp = 2.4), an EM gain of 300 gives 112.5 ADU per photon. The GUI updates this automatically when you change the EM gain.
- For an sCMOS such as the ONI Nanoimager, the factor is typically 0.5 to 2, and the ONI default is 0.49.

Using an EMCCD conversion factor on sCMOS data, or the other way round, puts photon counts off by orders of magnitude.

## Correction factors

The FRET correction pipeline follows Hellenkamp et al. 2018 and Lee et al. 2005.

- alpha is donor leakage into the acceptor channel.
- delta is direct excitation of the acceptor by the donor laser.
- gamma is the detection efficiency ratio, from a linear fit of 1/S against E.
- beta is the excitation efficiency ratio, from the same fit.

Uncertainties on gamma and beta come from bootstrap resampling (2000 iterations, 95% CI).

## Colocalization

Each candidate pair gets a Bayesian posterior probability that compares a Rayleigh model of registration error with an order-statistics corrected Poisson nearest-neighbour model of chance proximity. A Monte Carlo simulation estimates the chance colocalization fraction for the enrichment calculation.

## Photophysics

- SNR is the median pre-bleach signal-to-noise, with a bootstrap uncertainty on the median.
- Photon budget is the total number of detected photons before bleaching, with a bootstrap uncertainty.
- Molecular brightness is the mean pre-bleach emission rate in photons/s (`photon_rate_hz`), reported as a median with a bootstrap 95% CI. Unlike the photon budget, it does not depend on how long the molecule survived, so it compares fluorophores and constructs directly even when illumination windows differ. Dual-channel data report donor plus acceptor. It is plotted as a log10 histogram and as a brightness against survival scatter, since photon budget equals brightness times lifetime.
- Bleach lifetime comes from a monoexponential survival fit, with the uncertainty from the fit covariance on the log-survival curve. With too few events, it falls back to a bootstrap median.
- Bleach classification sorts traces into single-step, multi-step, no bleach or short trace.
- Blinking counts re-emergence events across a threshold at 50% of the median.

## File structure

```
core.py       all algorithms, no GUI dependencies
gui.py        PyQt6 interface with 8 tabs (load, detection, colocalization, traces,
              photophysics, FRET, filtering, export)
examples/     synthetic-data validation of the FRET corrections
tests/        ground-truth regression tests
docs/         screenshots and figures
```

`core.py` can be imported on its own for scripts and notebooks.

```python
from core import load_tiff, detect_spots, extract_trace, compute_single_trace_photophysics

stack = load_tiff("my_data.tif")
spots, filtered = detect_spots(stack.mean(axis=0), threshold_sigma=5.0)
trace = extract_trace(stack, spots[0][0], spots[0][1])
phys = compute_single_trace_photophysics(trace, fps=10, adu_per_photon=0.49)
print(f"Photon budget: {phys['n_photons']:.0f}")
```

## Known issues

- Frame rate is not read from TIFF metadata, because most acquisition software strips it on export. Set it manually.
- Per-frame SNR on sCMOS is low (under 1) for dim single molecules. This is expected, since sCMOS has no EM gain to lift the signal above read noise. The photon budget and bleach time are the meaningful numbers there.
- The blinking count is unreliable when per-frame SNR is below about 2, because noise fluctuations cross the threshold.
- The full ONI field of view (856 by 684) is often cropped in ImageJ before analysis.

## Citation

If you use PyGLIMPSE in a publication, please cite the FRET correction methodology.

- Hellenkamp, B. et al. "Precision and accuracy of single-molecule FRET measurements, a multi-laboratory benchmark study." Nature Methods 15, 669-676 (2018).

A PyGLIMPSE-specific citation will be added once the associated work is published.

## License

MIT License. See [LICENSE](LICENSE) for the full text. You can use, modify and redistribute the code, including commercially, as long as the copyright notice is kept.
