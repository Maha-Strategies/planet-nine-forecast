# Planet Nine Detection Forecast

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20621056.svg)](https://doi.org/10.5281/zenodo.20621056)

A Monte Carlo forecast of the detectability of the hypothesized **Planet Nine**: where, when, and by which instrument an undetected trans-Neptunian super-Earth would most plausibly be found, *if it exists*.

This repository contains the reproducible simulation behind the write-up at
**https://research.mahastrategies.com/papers/planet-nine-forecast**

The archived paper (Revision 2, with embedded figures) is deposited on Zenodo with a permanent DOI:
**https://doi.org/10.5281/zenodo.20621056**

> **Note on scope.** This is a human-directed AI-synthesis project, not original astronomical research. It reproduces — more coarsely — the kind of detectability analysis the field already performs, using published orbit models. It treats the planet's existence as an unproven hypothesis and does not claim to detect or confirm it. Parameter values are drawn from the published literature (see *Sources* below).

## What it does

The script propagates a weighted ensemble of three published orbit models through a Monte Carlo simulation (N = 100,000):

1. Samples orbital elements from each model's reported distributions.
2. Solves Kepler's equation for each sample and projects to geocentric equatorial coordinates using `astropy`.
3. Estimates an r-band apparent magnitude.
4. Applies existing survey null-detection masks and forward-models detection by the Vera C. Rubin Observatory / LSST, Subaru/HSC, and infrared surveys through 2036.

It outputs three figures (in `figures/`): the predicted apparent-magnitude distribution, a sky-position probability heatmap, and a cumulative detection-probability curve versus year.

## Reproducing the results

```bash
pip install -r requirements.txt
python simulation.py
```

The random seed is fixed (`np.random.seed(42)`) and `N = 100000`, so results and figures are deterministic across runs on the same library versions. The three PNGs in `figures/` are the committed output of this script.

## Requirements

See `requirements.txt`. The script depends only on `numpy`, `matplotlib`, and `astropy` (plus the Python standard library). **Note:** `astropy`'s coordinate transforms can change subtly between major versions; if your output differs slightly, check your `astropy` version against the one listed in `requirements.txt`.

## Sources (orbit models)

The parameter ensemble is built from:

- Batygin, K., Adams, F. C., Brown, M. E., & Becker, J. C. (2019). *The Planet Nine Hypothesis.* Physics Reports, 805, 1–53. arXiv:1902.10103.
- Brown, M. E., & Batygin, K. (2021). *The Orbit of Planet Nine.* The Astronomical Journal, 162(5), 219. https://doi.org/10.3847/1538-3881/ac2056 (arXiv:2108.09868).
- Siraj, A., Chyba, C. F., & Tremaine, S. (2025). *Orbit of a Possible Planet X.* The Astrophysical Journal, 978, 139. https://doi.org/10.3847/1538-4357/ad98f6

## Citing this work

If you use this code or the forecast, please cite the archived deposit:

> Maha Rajan, M. (2026). *A Monte Carlo Forecast for the Detection of Planet Nine* (Revision 2). Zenodo. https://doi.org/10.5281/zenodo.20621056

```bibtex
@misc{maharajan2026planetnine,
  author       = {Maha Rajan, Mayone},
  title        = {A Monte Carlo Forecast for the Detection of Planet Nine},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {Revision 2},
  doi          = {10.5281/zenodo.20621056},
  url          = {https://doi.org/10.5281/zenodo.20621056}
}
```

## Attribution

Architect & curator: **Mayone Maha Rajan** (Maha Strategies). AI synthesis instrument: Google Antigravity (agentic model). The human architect curated the inquiry, selected the source models, and is responsible for all claims; the AI instrument assisted with drafting and simulation under that direction.

## License

Released under the MIT License (see `LICENSE`).
