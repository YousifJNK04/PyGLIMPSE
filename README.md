# PyGLIMPSE

**A Python + PyQt6 replacement for the MATLAB GLIMPSE workflow: single-molecule TIRF analysis from raw movies to fully corrected smFRET histograms.**

![python](https://img.shields.io/badge/python-3.9+-blue) ![gui](https://img.shields.io/badge/GUI-PyQt6-41cd52) ![license](https://img.shields.io/badge/license-MIT-green)

PyGLIMPSE handles spot detection, Bayesian colocalization, trace extraction, photophysics (SNR, photon budget, brightness, bleaching, blinking) and the four smFRET correction factors (α, δ, γ, β). It works with single- and dual-channel ALEX data from EMCCD and sCMOS cameras, and has been tested on an Andor iXon and an ONI Nanoimager.

I wrote it for my undergraduate thesis in the Gradinaru Lab (University of Toronto Mississauga), and the lab now uses it in place of the MATLAB tool. I presented it as a poster at CBP 2026.

![GUI](docs/gui_load_tab.png)

## Validated against ground truth

`examples/synthetic_calibration.py` simulates ALEX data with known correction factors. It includes donor-only, acceptor-only and three FRET populations, with shot noise and background noise. It then recovers the factors with the same functions the GUI uses:

| factor | true | recovered (95% bootstrap CI) |
|---|---:|---:|
| α (leakage) | 0.070 | 0.070 |
| δ (direct excitation) | 0.050 | 0.051 |
| γ (detection) | 0.800 | 0.797 [0.789, 0.805] |
| β (excitation) | 1.200 | 1.203 [1.196, 1.209] |

![synthetic calibration](docs/synthetic_calibration.png)

`tests/test_fret_corrections.py` turns this into regression tests (`python -m pytest tests`).

## Requirements

- Python 3.9+
- PyQt6
- numpy, scipy, scikit-image, matplotlib, tifffile

```
pip install -r requirements.txt
```

## Running it

```
python gui.py
```

Or import `core.py` directly if you want to script things without the GUI.

## How to use

### Single-channel (e.g. photophysics of a dye)

1. **Tab 1 (Load):** Set mode to Single Channel. Pick your camera type (this sets the ADU/photon conversion -- matters a lot for photon budget). Load your TIFF. Set the frame range and frame rate.
2. **Tab 2 (Detection):** Adjust threshold sigma until you're picking up real spots and not noise. For sCMOS data you usually need 5-6 sigma, not the default 3.5 which is tuned for EMCCD.
3. **Tab 4 (Traces):** Extract traces from detected spots.
4. **Tab 5 (Photophysics):** Get SNR, photon budget, molecular brightness (photons/s), bleach lifetime (exponential fit), bleach classification, blinking stats. All reported with proper uncertainties.

### Dual-channel (smFRET)

1. **Tab 1:** Set mode to Dual Channel. Load donor and acceptor TIFFs. Set DD and AA frame ranges for your ALEX scheme.
2. **Tab 2:** Detect spots in both channels.
3. **Tab 3 (Colocalization):** If you have bead calibration data, load it in the Calibration sub-tab first and compute the registration. Then run colocalization on the main sub-tab. If you don't have beads it'll do a per-sample registration automatically.
4. **Tab 4:** Extract traces from colocalized pairs.
5. **Tab 5:** Photophysics (optional but useful for QC).
6. **Tab 6 (FRET):**
   - **Raw E-S:** Uncorrected E-S histograms (per-frame or per-molecule).
   - **Corrections:** Load two calibration samples to derive all four correction factors (alpha, delta, gamma, beta). Or load from JSON / enter manually.
   - **Corrected E-S:** Fully corrected histograms.
7. **Tab 7 (Filtering):** Filter by E, S, and SNR ranges.
8. **Tab 8 (Export):** Dump everything to CSV/JSON/PNG.

## Camera settings

The ADU/photon conversion factor is critical for photon budget calculations.

- **EMCCD** (e.g. Andor iXon): `ADU/photon = em_gain * QE / preamp`. With the lab's defaults (QE=0.9, preamp=2.4), an EM gain of 300 gives ADU/photon = 112.5. The GUI auto-syncs ADU/photon when you change the EM gain spinbox.
- **sCMOS** (e.g. ONI Nanoimager): ADU/photon is typically 0.5-2. ONI default is 0.49.

If you leave an EMCCD conversion factor on sCMOS data (or vice versa) your photon counts will be off by orders of magnitude.

## Correction factors

The FRET correction pipeline follows Hellenkamp et al. 2018 / Lee et al. 2005:

- **alpha:** donor leakage into acceptor channel
- **delta:** direct excitation of acceptor by donor laser
- **gamma:** detection efficiency ratio (from 1/S vs E linear fit)
- **beta:** excitation efficiency ratio (from same fit)

gamma and beta uncertainties come from bootstrap resampling (2000 iterations, 95% CI).

## Colocalization

Bayesian probabilistic colocalization. Each pair gets a posterior probability score based on the Rayleigh distribution (registration error model) vs order-statistics corrected Poisson nearest-neighbour (chance model). Monte Carlo simulation estimates the chance colocalization fraction for enrichment calculation.

## Photophysics

- **SNR:** median of pre-bleach signal/noise, uncertainty from bootstrap on the median
- **Photon budget:** total detected photons before bleaching, bootstrap uncertainty
- **Molecular brightness:** mean pre-bleach emission rate in photons/s (`photon_rate_hz`), median with bootstrap 95% CI. Unlike the photon budget this is independent of how long the molecule survived, so it compares fluorophores and constructs directly even when illumination windows differ. Dual-channel reports donor+acceptor. Plotted as a log10 histogram plus a brightness-vs-survival scatter (photon budget = brightness x lifetime).
- **Bleach lifetime:** monoexponential survival fit (tau +/- from linear fit covariance on log-survival curve). Falls back to bootstrap median if too few events for a fit.
- **Bleach classification:** single-step, multi-step, no bleach, or short trace
- **Blinking:** counts re-emergence events above/below 50% median threshold

## File structure

```
core.py       - all algorithms, no GUI dependencies
gui.py        - PyQt6 interface (8 tabs: load, detection, colocalization, traces,
                photophysics, FRET, filtering, export)
examples/     - synthetic-data validation of the FRET corrections
tests/        - ground-truth regression tests
docs/         - screenshots and figures
```

core.py can be imported standalone for scripting/notebooks:

```python
from core import load_tiff, detect_spots, extract_trace, compute_single_trace_photophysics

stack = load_tiff("my_data.tif")
spots, filtered = detect_spots(stack.mean(axis=0), threshold_sigma=5.0)
trace = extract_trace(stack, spots[0][0], spots[0][1])
phys = compute_single_trace_photophysics(trace, fps=10, adu_per_photon=0.49)
print(f"Photon budget: {phys['n_photons']:.0f}")
```

## Known issues / notes

- Frame rate is not auto-detected from TIFF metadata (most acquisition software strips it on export). Set it manually.
- The per-frame SNR on sCMOS will be low (<1) for dim single molecules. This is normal -- sCMOS doesn't have EM gain to amplify signal above read noise. The photon budget and bleach time are the meaningful numbers.
- Blinking count is unreliable when per-frame SNR is below ~2 since noise fluctuations trigger the threshold.
- The original TIFF field of view from ONI (856x684) often gets cropped in ImageJ before analysis.

## Citation

If you use PyGLIMPSE in a publication, please cite the FRET correction methodology:

- Hellenkamp, B. *et al.* "Precision and accuracy of single-molecule FRET measurements - a multi-laboratory benchmark study." *Nature Methods* **15**, 669-676 (2018).

A PyGLIMPSE-specific citation will be added once associated work is published.

## License

MIT License. See [LICENSE](LICENSE) for full text. You are free to use, modify, and redistribute the code, including for commercial purposes, as long as the copyright notice is retained.
