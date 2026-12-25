<h1 align="center">CSDA: Cross-Section Difference Attribution</h1>

<p align="center">
  Roadway Deformation Measurement Based on Cross-Section Difference Attribution
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-Under%20Review-orange" alt="Paper Under Review">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20(code)%20%C2%B7%20CC%20BY%204.0%20(data)-blue" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+">
  <a href="https://spectre4976-ux.github.io/CSDA/"><img src="https://img.shields.io/badge/Project-Page-1849a9" alt="Project Page"></a>
</p>

<p align="center">
  <img src="docs/figures/hero.png" width="100%" alt="CSDA workflow overview from repeated underground mine LiDAR point clouds to difference attribution and station-wise convergence">
</p>

## What is CSDA?

In geometrically degenerate mine roadways, differences between two independently acquired laser point clouds can arise from rock deformation, reference frame drift, axial misalignment, or equipment relocation. Taking only two 3-D point clouds as input across mobile scanning platforms, **CSDA** (Cross-Section Difference Attribution) matches cross sections across epochs using detrended longitudinal variations in width and height, identifies suspected object changes from abrupt profile dispersion and longitudinal continuity, cancels reference frame translation on convergence by summing paired normal displacements of opposing surfaces, separates roof sag from floor heave via masked vertical-drift smoothing when the elevation reference is stable, and reports stationwise empirical error bands alongside four reporting levels.

## Highlights

- **Cross-section matching without transverse rescaling:** 9 m detrended longitudinal width and height variations guide affine-initialized monotonic dynamic time warping (DTW) to align cross sections across epochs while preserving transverse roadway dimensions.
- **Occlusion identification & opposing-surface pairing:** abrupt radial-distance dispersion and longitudinal continuity flag isolated object changes; mirror-symmetric angular bin pairs cancel reference frame translation in two-wall convergence ($C_{\mathrm{LR}}$) and roof-to-floor convergence ($C_{\mathrm{TB}}$), while a coherent $25^\circ$ local angular window preserves localized sidewall bulges.
- **Vertical drift separation:** robust Huber regression at relatively stable cross sections followed by locally weighted quadratic smoothing over a 12 m window estimates smooth vertical drift to separate roof sag ($r$) from floor heave ($h$).
- **Four reporting levels & empirical error bands:** a unilateral gating statistic $B_{\mathrm{split}}$ ($\le 6\text{ cm}$) and roof–floor closure check ($\le 3\text{ cm}$) govern Level-II unilateral reporting, with stationwise empirical error scale $s_{\mathrm{split}}$ (accounting for spatial correlation via $N_{\mathrm{eff}} \approx 6$) defining empirical error bands ($\pm 1.96 s_{\mathrm{split}}$).
- **Evaluated on mine roadway geometry and repeated corridor scans:** benchmarked against primary registration baselines (Standard M3C2, GICP, GRAM rigid and similarity) and tunnel comparison approaches across ten roadway segments (1,429.0 m total 3-D centerline length) from a 4-km, 3.93-billion-point survey of Laohutai Coal Mine, Liaoning, China, and independent repeat scans of a 95.5 m corridor with a Unitree Go2 quadruped robot.

## See it in action

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/figures/gifs/flythrough.gif" width="100%" alt="Underground mine roadway point-cloud flythrough"><br>
      <sub><b>Survey-grade mine point cloud</b> — real roadway geometry with pipes, cables, and supports</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/figures/gifs/three_sources.gif" width="100%" alt="Sources of cross-section difference"><br>
      <sub><b>Difference sources</b> — rock convergence, reference frame drift, and local equipment</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/figures/gifs/axial_alignment.gif" width="100%" alt="Detrended monotone DTW cross-section matching"><br>
      <sub><b>Cross-section matching</b> — detrended monotonic DTW aligns stretched point clouds</sub>
    </td>
    <td align="center">
      <img src="docs/figures/gifs/mirror_pairs.gif" width="100%" alt="Opposing-surface pairing and local angular window"><br>
      <sub><b>Drift cancellation &amp; local bulge</b> — opposing pairs cancel translation; 25° window keeps localized bulges</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/figures/gifs/abstention.gif" width="100%" alt="Continuous rock deformation vs withheld local object"><br>
      <sub><b>Occlusion handling</b> — continuous rock deformation is measured; isolated object changes are withheld</sub>
    </td>
    <td align="center">
      <img src="docs/figures/gifs/corridor_sweep.gif" width="100%" alt="Repeated 95.5 m corridor scans with Unitree Go2"><br>
      <sub><b>Repeated 95.5 m corridor scans</b> — test panels measured; movable obstacle withheld in gray</sub>
    </td>
  </tr>
</table>

Interactive 3-D comparison sliders and the captioned overview video (English and Chinese) are available on the [Project Page](https://spectre4976-ux.github.io/CSDA/) ([HTML source](docs/index.html)).

## Quick start

Every script below runs in seconds with only `numpy` and `matplotlib`:

```sh
git clone https://github.com/spectre4976-ux/CSDA.git
cd CSDA
pip install -r requirements.txt

# One-command verification of Tables I-XII and Figs. 6-10 (10 groups)
python3 scripts/verify_paper_results.py

# Concept demos (synthetic illustrations of each core mechanism)
python3 examples/01_mirror_pair_toy/demo_mirror_pairs.py
python3 examples/02_axial_alignment_toy/demo_axial_alignment.py
python3 examples/03_vertical_drift_toy/demo_vertical_drift.py

# Mine benchmark and repeated corridor scan examples
python3 examples/04_corridor_sections/plot_section_demo.py
python3 examples/05_mine_profiles/plot_mine_example.py
python3 examples/06_corridor_repeat_scans/plot_corridor_example.py
```

### Concept demos (synthetic)

<table>
  <tr>
    <td align="center" width="33%">
      <a href="examples/01_mirror_pair_toy/"><img src="docs/figures/examples/01_mirror_pairs.png" width="100%" alt="Opposing-surface drift cancellation demo"></a><br>
      <sub><a href="examples/01_mirror_pair_toy/"><b>01 · Opposing-surface pairing</b></a><br>Translation cancels; local window recovers bulge; object excluded</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/02_axial_alignment_toy/"><img src="docs/figures/examples/02_axial_alignment.png" width="100%" alt="Detrended DTW cross-section matching demo"></a><br>
      <sub><a href="examples/02_axial_alignment_toy/"><b>02 · Detrended DTW matching</b></a><br>Recovers 4% stretch and isolates a 5 cm convergence zone</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/03_vertical_drift_toy/"><img src="docs/figures/examples/03_vertical_drift.png" width="100%" alt="Masked vertical drift separation demo"></a><br>
      <sub><a href="examples/03_vertical_drift_toy/"><b>03 · Vertical drift separation</b></a><br>Masked smoothing separates floor heave and roof sag</sub>
    </td>
  </tr>
</table>

### Mine benchmark &amp; repeated corridor data

<table>
  <tr>
    <td align="center" width="33%">
      <a href="examples/04_corridor_sections/"><img src="docs/figures/examples/04_corridor_sections.png" width="100%" alt="Measured corridor cross sections"></a><br>
      <sub><a href="examples/04_corridor_sections/"><b>04 · Measured corridor sections</b></a><br>Three corridor cross sections (manuscript Fig. 4c)</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/05_mine_profiles/"><img src="docs/figures/examples/05_mine_profiles.png" width="100%" alt="Mine three-measurand profiles and CSDA datum sharing"></a><br>
      <sub><a href="examples/05_mine_profiles/"><b>05 · Mine three-measurand profiles</b></a><br>Segments 01 &amp; 10 across CSDA datum-sharing stages</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/06_corridor_repeat_scans/"><img src="docs/figures/examples/06_corridor_repeat_scans.png" width="100%" alt="Repeated 95.5 m corridor scans"></a><br>
      <sub><a href="examples/06_corridor_repeat_scans/"><b>06 · Repeated corridor scans</b></a><br>95.5 m corridor profiles, Table XI MADs &amp; out-of-band counts</sub>
    </td>
  </tr>
</table>

## Repository layout

```text
├── examples/          # 3 synthetic concept demos + 3 mine-benchmark and corridor examples
├── data/benchmarks/   # Sanitized benchmark JSON bundles, empirical error arrays, and 8 CSV tables
├── scripts/           # One-command verification suite (Tables I-XII & Figs. 6-10)
├── reviewers/         # Reviewer verification guide, summary tables, and evaluation protocol
└── docs/              # Project website (GitHub Pages) and README figures/GIFs
```

## Data and code availability

This repository distributes the station-level benchmark records, empirical error scale arrays, directly viewable CSV result tables, one-command verification suite (`scripts/verify_paper_results.py`), interactive project page, and six runnable examples supporting Tables I–XII and Figs. 6–10 of the manuscript. Access to the raw mine point clouds is subject to the mine operator's data management requirements. GRAM registration in the comparison experiments was performed using the implementation released by its authors at [github.com/laizhangtu/GRAM](https://github.com/laizhangtu/GRAM) (commit `0675e4a`).

## For reviewers

Instructions for verifying all manuscript tables and figures (Tables I–XII and Figs. 6–10) are collected in [reviewers/README.md](reviewers/README.md).

## License

- **Code:** [MIT License](LICENSE)
- **Benchmark data, figures, and videos:** [CC BY 4.0](LICENSE)
