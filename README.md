<h1 align="center">CSDA: Cross-Section Difference Attribution</h1>

<p align="center">
  Measuring underground roadway deformation from repeated quadruped-robot LiDAR scans
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-Under%20Review-orange" alt="Paper Under Review">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20(code)%20%C2%B7%20CC%20BY%204.0%20(data)-blue" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+">
  <a href="https://spectre4976-ux.github.io/CSDA/"><img src="https://img.shields.io/badge/Project-Page-1849a9" alt="Project Page"></a>
</p>

<p align="center">
  <img src="docs/figures/hero.png" width="100%" alt="CSDA pipeline overview from repeated underground mine LiDAR maps to difference attribution and station-wise wall closure">
</p>

## What is CSDA?

Comparing two independently mapped LiDAR scans of an underground mine roadway is rarely straightforward: registration drifts along long, featureless straight reaches, small trajectory errors shift the cross-section frame, and parked or relocated equipment alters the visible wall. **CSDA** (Cross-Section Difference Attribution) aligns normal cross-section slices along the roadway, separates true wall deformation from frame drift and local objects using opposing mirror-pair geometry and smooth vertical-drift estimation, and withholds stations where visibility or correspondence is insufficient.

## Highlights

- **Axial alignment in repetitive tunnels:** high-pass cross-section width and height features guide monotone DTW alignment without absorbing localized wall convergence.
- **Mirror-pair drift cancellation & local sub-arcs:** opposing angular wall sectors cancel lateral frame drift in their sum while a coherent 25° sub-arc preserves localized bulging.
- **Vertical drift decoupling:** per-section Huber IRLS translation fitting followed by adaptive masked tricube LOESS (`L_drift = 12 m`, `4.8 m` half-window; local quadratic with linear/median fallback under sparse support) on stable stations separates smooth vertical trajectory drift to recover floor heave and roof sag individually.
- **Active abstention:** stations affected by relocated equipment, heavy occlusion, or unreliable alignment are flagged or withheld rather than returning misleading estimates.
- **Evaluated on real underground geometry and live robot scans:** tested on controlled twin epochs resampled from a 4-km survey-grade coal-mine point cloud and on live Unitree Go2 repeat corridor scans.

## See it in action

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/figures/gifs/flythrough.gif" width="100%" alt="Underground mine roadway point-cloud flythrough"><br>
      <sub><b>Survey-grade mine point cloud</b> — real roadway geometry with pipes, cables, and supports</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/figures/gifs/three_sources.gif" width="100%" alt="Three sources of cross-section difference"><br>
      <sub><b>Three difference sources</b> — wall convergence, frame drift, and local equipment</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/figures/gifs/axial_alignment.gif" width="100%" alt="High-pass monotone DTW axial alignment"><br>
      <sub><b>Axial alignment</b> — high-pass monotone DTW realigns stretched scans</sub>
    </td>
    <td align="center">
      <img src="docs/figures/gifs/mirror_pairs.gif" width="100%" alt="Mirror-pair drift cancellation and local sub-arc"><br>
      <sub><b>Drift &amp; local bulge</b> — mirror pairs cancel drift; 25° sub-arc keeps localized bulging</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/figures/gifs/abstention.gif" width="100%" alt="Continuous wall deformation vs withheld local object"><br>
      <sub><b>Active abstention</b> — continuous deformation is measured; local objects are withheld</sub>
    </td>
    <td align="center">
      <img src="docs/figures/gifs/corridor_sweep.gif" width="100%" alt="Live Unitree Go2 corridor repeat scan comparison"><br>
      <sub><b>Live Unitree Go2 corridor</b> — calibrated panels detected; relocated obstacle withheld in gray</sub>
    </td>
  </tr>
</table>

Interactive 3D comparison sliders and the narrated overview video (English and Chinese) are available on the [Project Page](https://spectre4976-ux.github.io/CSDA/) ([HTML source](docs/index.html)).

## Quick start

Every example below runs in a few seconds with only `numpy` and `matplotlib` and saves a PNG figure for inspection:

```sh
git clone https://github.com/spectre4976-ux/CSDA.git
cd CSDA
pip install -r requirements.txt

# Concept demos (synthetic illustrations of each core idea)
python3 examples/01_mirror_pair_toy/demo_mirror_pairs.py
python3 examples/02_axial_alignment_toy/demo_axial_alignment.py
python3 examples/03_vertical_drift_toy/demo_vertical_drift.py

# Mine benchmark and live Unitree Go2 corridor examples
python3 examples/04_corridor_sections/plot_section_demo.py
python3 examples/05_mine_profiles/plot_mine_example.py
python3 examples/06_corridor_repeat_scans/plot_corridor_example.py
```

### Concept demos (synthetic)

<table>
  <tr>
    <td align="center" width="33%">
      <a href="examples/01_mirror_pair_toy/"><img src="docs/figures/examples/01_mirror_pairs.png" width="100%" alt="Mirror-pair drift cancellation demo"></a><br>
      <sub><a href="examples/01_mirror_pair_toy/"><b>01 · Mirror-pair drift cancellation</b></a><br>Drift cancels; sub-arc recovers bulge; object excluded</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/02_axial_alignment_toy/"><img src="docs/figures/examples/02_axial_alignment.png" width="100%" alt="High-pass DTW axial alignment demo"></a><br>
      <sub><a href="examples/02_axial_alignment_toy/"><b>02 · High-pass DTW alignment</b></a><br>Recovers 4% stretch and isolates a 5 cm band</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/03_vertical_drift_toy/"><img src="docs/figures/examples/03_vertical_drift.png" width="100%" alt="Masked LOESS vertical drift demo"></a><br>
      <sub><a href="examples/03_vertical_drift_toy/"><b>03 · Vertical drift separation</b></a><br>Masked LOESS separates heave and sag</sub>
    </td>
  </tr>
</table>

### Mine benchmark &amp; live corridor data

<table>
  <tr>
    <td align="center" width="33%">
      <a href="examples/04_corridor_sections/"><img src="docs/figures/examples/04_corridor_sections.png" width="100%" alt="Measured corridor cross-sections"></a><br>
      <sub><a href="examples/04_corridor_sections/"><b>04 · Measured corridor sections</b></a><br>Three live Go2 cross-sections (manuscript Fig. 4c)</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/05_mine_profiles/"><img src="docs/figures/examples/05_mine_profiles.png" width="100%" alt="Mine twin-epoch 3-channel profiles"></a><br>
      <sub><a href="examples/05_mine_profiles/"><b>05 · Mine 3-channel profiles</b></a><br>Segments 01 &amp; 10 across sharing stages</sub>
    </td>
    <td align="center" width="33%">
      <a href="examples/06_corridor_repeat_scans/"><img src="docs/figures/examples/06_corridor_repeat_scans.png" width="100%" alt="Live Unitree Go2 corridor repeat scans"></a><br>
      <sub><a href="examples/06_corridor_repeat_scans/"><b>06 · Live Go2 repeat scans</b></a><br>95.5 m corridor profile &amp; out-of-band counts</sub>
    </td>
  </tr>
</table>

## Repository layout

```text
├── examples/          # 3 synthetic concept demos + 3 mine-benchmark and Go2 corridor examples
├── data/benchmarks/   # Benchmark JSON records and directly viewable CSV result tables
├── scripts/           # One-command paper verification suite
├── reviewers/         # Verification guide, summary tables, and evaluation rules
└── docs/              # Project website (GitHub Pages) and README figures/GIFs
```

## Release status

- [x] Benchmark records, CSV result tables, and verification suite
- [x] Interactive project page, overview videos, and six runnable visual examples
- [ ] Full CSDA solver and comparison-method scripts *(upon manuscript acceptance)*
- [ ] Corridor repeat-scan point clouds and ten representative mine roadway segment point clouds *(upon manuscript acceptance)*

The complete 4-km survey-grade mine point cloud is subject to mine safety and industrial data governance policies and is available for academic research upon reasonable request.

## For reviewers

Instructions for reproducing and checking all manuscript tables and figures are collected in [reviewers/README.md](reviewers/README.md).

## License

- **Code:** [MIT License](LICENSE)
- **Benchmark data, figures, and videos:** [CC BY 4.0](LICENSE)
