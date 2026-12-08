# Verification guide for reviewers

This folder collects the benchmark verification instructions, result summaries, and evaluation rules corresponding to Tables 2–7 and Figs. 6–10 of the manuscript. During peer review, `scripts/verify_paper_results.py` performs **downstream statistical verification from the precomputed station-level profile arrays and registration bundles** in `data/benchmarks/`; end-to-end raw point-cloud execution will be enabled upon manuscript acceptance when the full solver and point clouds are released.

## One-command verification

Run from the repository root with Python 3.10+ (use standard Python; do not pass `-O`, which disables `assert`):

```sh
pip install -r requirements.txt
python3 scripts/verify_paper_results.py
```

The script checks **8 verification groups** (~9 s total) and prints `PASS` or `FAIL` per group:

1. **Table 2 / Fig. 6** — Go2 wall repeat-scan calibration and non-rigid CPD reference.
2. **Table 3 / Fig. 7a** — Primary mine benchmark accuracy (60 m window & whole interior, own & five-method common stations under unified 3D normal slicing) and all 1,800 per-seed cells in `mine_accuracy_30items.csv`.
3. **Table 3 / Fig. 7b–c** — 513-band known-location and blind detection, Fisher-scoring Probit curves with 2,500 segment-cluster bootstrap CIs, matched-FP recall, M3C2-EP native LoD<sub>95</sub> check, and amplitude recovery.
4. **Table 4** — 30-case 2×2 module-sharing ablation, Level-II vertical-closure filter coverage, and all 480 numeric cells in `mine_sharing_2x2.csv`.
5. **Table 5 / Fig. 8** — Axial alignment, step-penalty, and internal component (`--no-subarc`, `--gauge-no-mask`) ablations, 1–10 cm vertical-drift sweep, Seed-1 single-factor sensitivity, and 50–196 m reach lengths.
6. **Table 6 / Fig. 9** — Live Unitree Go2 95.5 m corridor repeat scans, six spacer-backed panel readings (`corridor_6readings.csv`), vertical zero-deformation RMSE under real SLAM drift, and 378 common out-of-band stations.
7. **Table 7** — Single-thread cold-start offline runtime and peak RSS memory (`runtime_benchmarks.csv`).
8. **Fig. 10 / Section 5.5** — Extreme axial-stretch abstention, partial-wall occlusion alerts, 30-pair simulated equipment-relocation occlusion test, long-wave heave controls, and cross-section shape drift bounds.

## Directly viewable CSV tables

- [`data/benchmarks/mine_accuracy_30items.csv`](../data/benchmarks/mine_accuracy_30items.csv) — Table 3 per-seed and three-seed median RMSE across 10 segments × 3 channels × 5 methods.
- [`data/benchmarks/mine_sharing_2x2.csv`](../data/benchmarks/mine_sharing_2x2.csv) — Table 4 four-method common-station RMSE across all five 2×2 sharing stages.
- [`data/benchmarks/corridor_6readings.csv`](../data/benchmarks/corridor_6readings.csv) — Table 6 six ground-truth calibration-panel readings on the 95.5 m Go2 corridor.
- [`data/benchmarks/runtime_benchmarks.csv`](../data/benchmarks/runtime_benchmarks.csv) — Table 7 single-thread cold-start turnaround and peak memory.

## Summary of benchmark results

| Evaluation | CSDA (vs. Comparison Methods) |
|---|---:|
| Primary mine benchmark (4% stretch, 4 cm isotropic drift), 5 selected segments (own / common5) | 1.31 / 1.35 cm (Std M3C2: 6.05 / 3.86 cm) |
| Primary mine benchmark, all 10 segments, 60 m window (own / common5) | 1.41 / 1.58 cm (Std M3C2: 6.24 / 4.76 cm) |
| Primary mine benchmark, all 10 segments, whole interior (own / common5) | 1.39 / 1.31 cm (Std M3C2: 5.80 / 5.37 cm) |
| Strict lowest-RMSE items, 60 m window / whole interior (own, among all evaluable methods) | 30/30 / 30/30 (SecFit evaluable: 24/30 & 27/30; common5: 23/24 / 25/27; 10-segment paired Wilcoxon p = 0.0020) |
| 2×2 sharing (four-method common): `00` unshared / `10` scale / `10` axial refit | 1.41 vs. Std M3C2 5.59 / 3.62 / 2.68 cm (CSDA strictly lower than all three other methods: 29, 25, 20/30; lower than Std M3C2 at `10` refit: 22/30) |
| 2×2 sharing (four-method common): `01` vertical drift / `11` dual-shared (post-ICP) | 1.41 vs. Std M3C2 4.87 / 1.60 cm (Level-II filtered stations: 1.16 vs. 1.50 cm) |
| 513-band Probit detection amplitude (q<sub>50</sub> / q<sub>95</sub>, 95% CI) | 4.23 [3.24, 5.64] / 15.75 [9.52, 25.83] cm (all 4 peers: >25 / >25 cm) |
| 513-band known-location / blind hits (≥ 3 cm, 342 bands) | 239 (69.9%) / 274 (80.1%; matched-FP 73.4%) |
| Median amplitude recovery (≥ 3 cm / 25 cm bands) | 83.1% / 83.6% (Std M3C2: 87.0% / 67.6%) |
| 1–10 cm vertical-drift sweep (3 segments × 3 seeds) | 1.23–1.49 cm (axial-refit Std M3C2: 1.25–8.95 cm) |
| Live Unitree Go2 95.5 m corridor (6 panel readings, MAE / MedAE) | 6/6 detected, 1.10 / 0.69 cm (Std M3C2 3D-sliced: 0.90 / 0.52 cm; CSDA `--no-subarc`: 2.88 / 2.58 cm) |
| Live Go2 corridor vertical zero-deformation RMSE (heave / sag under 6.6–10.1 cm CSDA-estimated vertical drift, SD 1.76–2.42 cm) | 1.70–1.92 / 0.59–0.77 cm (Std M3C2 own: 3.32–4.43 / 2.56–3.59 cm; 4-method common 144–151 st.: 3.17–3.73 / 2.50–3.50 cm) |
| Corridor out-of-band exceedances (378 common stations, native P95 / fixed 3.0 cm) | 14 / 8 (Std M3C2: 36 / 8; background RMSE 1.38 vs. 1.10 cm) |
| Relocated-object test (30 pairs, zero deformation, out-of-zone horizontal RMSE) | 2.12 cm (Std M3C2: 9.43 cm; net delta ≤ 0.03 cm) |
| Single-thread solver turnaround (88.0 m corridor reach / 189.0 m Seg. 10) | 84.43 s (674.9 MB) / 272.37 s (705.0 MB) |

## Detailed definitions & release schedule

See [DATA_AND_EVALUATION.md](DATA_AND_EVALUATION.md) for the complete file inventory, station-matching rules, threshold definitions, and staged release terms.
