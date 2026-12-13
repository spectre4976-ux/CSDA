<h1 align="center">CSDA: Cross-Sectional Difference Attribution</h1>

<p align="center">
  Cross-Sectional Difference Attribution for Robotic Mine Roadway Deformation Measurement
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

Comparing two independently mapped LiDAR scans of an underground mine roadway is rarely straightforward: registration drifts along long, featureless straight reaches, motion and gait disturbances and trajectory drift shift the cross-section frame, and parked or relocated equipment alters the visible wall. Taking only two 3-D point clouds as input across mobile inspection platforms, **CSDA** (Cross-Sectional Difference Attribution) aligns gravity-constrained cross-section slices along the roadway, separates true rock deformation from frame drift and local objects using mirrored angular sector pairs and masked vertical-drift smoothing, assigns GUM-based single-side measurement uncertainty, and withholds readings when correspondence or wall visibility is insufficient.

## Highlights

- **Axial alignment in repetitive roadways:** 9-m high-pass cross-section width and height features guide affine-initialized monotone DTW alignment without absorbing localized wall convergence.
- **Mirror-pair drift cancellation & local sub-arcs:** opposing angular wall sectors cancel lateral frame drift in their sum while a coherent 25° sub-arc preserves localized bulging.
- **Vertical drift separation:** per-section Huber IRLS translation fitting followed by 12-m deformation-masked LOESS smoothing on stable stations separates smooth vertical trajectory drift to recover floor heave and roof subsidence individually.
- **GUM uncertainty & four-level abstention:** a five-component GUM standard uncertainty $u_{\mathrm{split}}$ (scaling sector dispersion by $N_{\mathrm{eff}} \approx 6$ independent blocks for gait-correlated clumps) and a conservative screening bound $B_{\mathrm{split}}$ with roof–floor closure check govern four reporting levels that flag anomalies or withhold unreliable channels.
- **Evaluated on real underground geometry and live robot scans:** benchmarked against six comparison methods on controlled twin epochs resampled from a 4-km survey-grade coal-mine point cloud (10 segments, 1,422.5 m) and on live Unitree Go2 repeat corridor scans (95.5 m).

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

# One-command verification of Tables I-VII and Figs. 6-10
python3 scripts/verify_paper_results.py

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
├── data/benchmarks/   # Benchmark JSON records, GUM uncertainty arrays, and CSV result tables
├── scripts/           # One-command paper verification suite (Tables I-VII & Figs. 6-10)
├── reviewers/         # Verification guide, summary tables, and evaluation rules
└── docs/              # Project website (GitHub Pages) and README figures/GIFs
```

## Release status

- [x] Evaluation statistics, per-seed 7-method results, GUM uncertainty records, CSV tables, and verification suite
- [x] Interactive project page, overview videos, and six runnable visual examples
- [ ] CSDA core solver source code *(upon manuscript acceptance)*
- [ ] ROS 2 nodes for onboard Go2 point cloud preprocessing and near-field depth completion *(upon manuscript acceptance)*
- [ ] Full evaluation scripts for all seven methods *(upon manuscript acceptance)*
- [ ] Repeat corridor point clouds and ten representative mine roadway segment point clouds approved for release *(upon manuscript acceptance)*

Access to the full 4-km survey-grade Laohutai mine point cloud is governed by mine safety and company data management requirements; requests may be directed to the corresponding author (`panjian@me.neu.edu.cn`).

## For reviewers

Instructions for reproducing and checking all manuscript tables and figures (Tables I–VII and Figs. 6–10) are collected in [reviewers/README.md](reviewers/README.md).

## License

- **Code:** [MIT License](LICENSE)
- **Benchmark data, figures, and videos:** [CC BY 4.0](LICENSE)
