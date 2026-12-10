# Verification guide for reviewers

This folder collects the benchmark verification instructions, result summaries, and evaluation rules corresponding to **Tables I–VII** and **Figs. 6–10** of the manuscript (*Measuring Mine Roadway Deformation With a Quadruped Robot Using Cross-Sectional Difference Attribution*). During peer review, `scripts/verify_paper_results.py` performs **downstream statistical verification from the precomputed station-level profile arrays, GUM uncertainty component arrays, and registration bundles** in `data/benchmarks/`; end-to-end raw point-cloud execution will be enabled upon manuscript acceptance when the full solver, onboard Go2 ROS 2 nodes, and point clouds are released.

## One-command verification

Run from the repository root with Python 3.10+ (use standard Python; do not pass `-O`, which disables `assert`):

```sh
pip install -r requirements.txt
python3 scripts/verify_paper_results.py
```

The script checks **9 verification groups** (~10 s total) and prints `PASS` or `FAIL` per group:

1. **Table I / Fig. 6** — Go2 reference-wall repeat-scan calibration (3 state pairs, 0.25 m spatial correlation length, 1.88 / 0.89 cm error parameters) and non-rigid CPD reference.
2. **Table II / Fig. 7a** — 7-method primary mine benchmark accuracy (60 m window before and after Level II screening, full length, own valid stations & 7-method common stations), three-seed median common-station counts (44–115, medians 93 and 88), valid output coverage (93.4% / 75.3%), local-ICP block-length sweep (10 m / 25 m), translation-locked 2-D section ICP, and all 210 rows in `mine_accuracy_30items.csv`.
3. **Table II / Fig. 7b–c** — 7-method 513-band sidewall convergence ($C_{\mathrm{LR}}$) known-location and blind detection, Probit-fitted 50% / 95% thresholds with 2,500 segment-cluster bootstrap CIs, direction accuracy (99.3% vs. 82.5%–92.1%), matched-FP recall (73.4% and 67.5% at 2.24 / 100 m), M3C2-EP directional detection limit (7.68 cm / 8.70 per 100 m), and amplitude recovery (83.1% / 83.6%).
4. **Table III** — Stationwise GUM 5-component single-side standard uncertainty $u_{\mathrm{split}}$ (Eq. 13) and screening bound $B_{\mathrm{split}}$ (Eq. 12) across all 9 stratified rows and `uncertainty_coverage_table3.csv`, $\pm 1.96 B_{\mathrm{split}}$ exceedance audit (4 of 4,600, all in Segment 02), common-mode vertical drift allocation error (0.36 cm median overall; 0.66 cm median / 2.99 cm P95 in $>3$ cm bands), 10-segment grouped coverage (median 98.3%, IQR 93.7%–100.0%), $N_{\mathrm{eff}} \in [4, 8]$ sensitivity, and per-pair Go2 corridor coverage across all 15 pairs (median 95.1%, IQR 92.7%–96.1%).
5. **Table IV** — Progressive module-sharing ablation on four-method common stations (overall + Standard M3C2 per-channel medians), Level-II closure screening coverage (66.07% / 58.59%), and all 30 rows in `mine_sharing_2x2.csv`.
6. **Table V / Fig. 8** — Axial alignment, raw-width, and step-penalty ablations, nonuniform Gaussian axial slip across 10 segments (0.72 / 0.98 cm vs. 5.12 / 6.86 cm and 4.20 / 5.96 cm), 1–10 cm vertical-drift sweep, Table V parameter sensitivity (1.32–1.66 cm; 2.02 cm at zero step penalty), and 50–196 m segment lengths.
7. **Table VI / Fig. 9** — 7-method live Unitree Go2 95.5 m corridor repeat scans (`corridor_6readings.csv`), 378 common out-of-band stations across all 6 evaluable methods, undeformed roof and floor zero-deformation RMSE under real vertical drift, translation-locked 2-D section ICP check, and all $3 \times 3 = 9$ pre/post corridor pairs (18 panel measurements: CSDA 15/18, 2.52 cm MAE; Standard M3C2 1.49 cm; Local ICP+M3C2 1.30 cm).
8. **Table VII / Section V-D** — Single-thread cold-start offline runtime and SI decimal MB peak memory (`runtime_benchmarks.csv`: 707.7 / 449.3 / 739.2 MB, all below 750 MB) plus Go2 IMU acceleration, body-sway fractions, and near-floor depth completion statistics.
9. **Fig. 10 / Section V-E** — Extreme axial-stretch abstention (11% / 12% / 13%), wall occlusion alerts (61.2%–74.0%), 30-pair relocated-object test across all 7 methods (2.12 vs. 9.43 / 9.99 / 5.38 cm; 27.5% vs. 5.8% abstention; 277 in-zone stations 3.22 vs. 5.39 cm), long-wave heave controls, and trapezoidal section drift bounds.

## Directly viewable CSV tables

- [`data/benchmarks/mine_accuracy_30items.csv`](../data/benchmarks/mine_accuracy_30items.csv) — Table II per-seed and three-seed median RMSE across 10 segments × 3 channels × 7 methods (210 rows, own and common7 stations, before and after Level II screening).
- [`data/benchmarks/uncertainty_coverage_table3.csv`](../data/benchmarks/uncertainty_coverage_table3.csv) — Table III stratified coverage of single-side standard uncertainty $u_{\mathrm{split}}$ and screening bound $B_{\mathrm{split}}$ on mine injection and Go2 corridor data (9 rows).
- [`data/benchmarks/mine_sharing_2x2.csv`](../data/benchmarks/mine_sharing_2x2.csv) — Table IV four-method common-station RMSE across all five module-sharing stages (30 rows).
- [`data/benchmarks/corridor_6readings.csv`](../data/benchmarks/corridor_6readings.csv) — Table VI six ground-truth calibration-panel readings across all 7 methods on the 95.5 m Go2 corridor.
- [`data/benchmarks/runtime_benchmarks.csv`](../data/benchmarks/runtime_benchmarks.csv) — Table VII single-thread cold-start turnaround and peak memory in SI decimal MB (`1 MB = 10^6 bytes`).

## Summary of benchmark results

| Evaluation | CSDA (vs. Comparison Methods) |
|---|---:|
| Table II: All 10 mine segments, 60 m windows, unscreened (own / common7) | 1.41 / 1.58 cm (Local ICP+M3C2: 5.38 / 4.46; 2-D section ICP: 4.97 / 4.38; Std M3C2: 6.24 / 4.76 cm) |
| Table II: All 10 mine segments, 60 m windows, after Level II screening (own / common7) | 1.16 / 1.20 cm (strictly lowest in 30/30 own and 23/24 common7; valid output 93.4% → 75.3%) |
| Table II: Sidewall ($C_{\mathrm{LR}}$) Probit-fitted 50% / 95% thresholds (95% CI) | 4.23 [3.24, 5.64] / 15.75 [9.52, 25.83] cm (2-D section ICP: 22.57 / >25; other five: >25 / >25 cm) |
| Table II: Sidewall ($C_{\mathrm{LR}}$) blind detection ($\ge 3$ cm, 342 bands) | 274 (80.1%; direction accuracy 99.3%; matched-FP 73.4%; 67.5% at 2.24 / 100 m) |
| Table III: Mine $\lvert\mathrm{truth}\rvert > 3$ cm ($n = 731$) coverage at $\pm u_{\mathrm{split}}$ / $\pm 1.96 u_{\mathrm{split}}$ | 71.96% / 93.84% (10-segment median 98.3%, IQR 93.7%–100.0%; full interior $n = 1{,}043$: 95.40%) |
| Table III: Go2 corridor zero-shot coverage at $\pm 1.96 u_{\mathrm{split}}$ (ref. 3 / all 15 pairs) | 93.97% ($n = 812$) / 94.31% ($n = 3{,}850$; per-pair median 95.1%, IQR 92.7%–96.1%) |
| Table III: Screening bound $\pm 1.96 B_{\mathrm{split}}$ on 4,600 mine Level II readings | 99.91% (4,596 / 4,600; all 4 exceedances in tapering Segment 02) |
| Table IV: Progressive sharing (common4): none / axial scale+pos. / both | CSDA 1.41 vs. Std M3C2 5.59 / 2.68 / 1.60 cm (Level II stations: 1.16 vs. 1.50 cm) |
| Table VI: Go2 corridor 3 reference pairs (6 readings, MAE / MedAE) | 6/6 detected, 1.10 / 0.69 cm (Local ICP+M3C2: 0.53 / 0.49; Std M3C2: 0.90 / 0.52; 2-D section ICP: 2.24 / 2.27 cm) |
| Table VI: Go2 corridor all $3 \times 3 = 9$ pre/post pairs (18 panel measurements, detections / MAE) | CSDA 15/18 (9/9 bilateral, 6/9 unilateral), 2.52 cm (Std M3C2: 1.49 cm; Local ICP+M3C2: 1.30 cm) |
| Table VI: Go2 corridor undeformed roof / floor RMSE under real vertical drift | 0.59–0.77 / 1.70–1.92 cm (Std M3C2: 2.56–3.59 / 3.32–4.43 cm) |
| Table VI: Corridor out-of-band exceedances (378 common stations, adaptive / 3 cm) | 14 / 8 (Local ICP+M3C2: 52 / 5; 2-D section ICP: 28 / 6; Std M3C2: 36 / 8; M3C2-EP: 32 / 9; C2C+ICP: 70 / 5) |
| Table VII: Single-thread cold-start turnaround & peak memory (88.0 m / 189.0 m) | 84.43 s (707.7 MB) / 272.37 s (739.2 MB); 1.46–2.40 min / 100 m, all < 750 MB |

## Detailed definitions & release schedule

See [DATA_AND_EVALUATION.md](DATA_AND_EVALUATION.md) for the complete file inventory, station-matching rules, threshold definitions, and staged release terms.
