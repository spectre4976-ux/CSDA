# Verification guide for reviewers

This folder collects the benchmark verification instructions, result summaries, and evaluation rules corresponding to **Tables I–XII** and **Figs. 6–10** of the manuscript (*Roadway Deformation Measurement Based on Cross-Section Difference Attribution*). The verification script `scripts/verify_paper_results.py` recomputes the principal benchmark statistics, cluster bootstrap confidence intervals, detection curves, empirical error scale components, empirical band coverages, equipment relocation metrics, vertical-drift sweeps, and corridor metrics directly from the sanitized station-level profile arrays and CSV tables in `data/benchmarks/`, and cross-checks auxiliary summary records.

## One-command verification

Run from the repository root with Python 3.10+ (use standard Python; do not pass `-O`, which disables `assert`):

```sh
pip install -r requirements.txt
python3 scripts/verify_paper_results.py
```

The script checks **10 verification groups** (~15 s total) and prints `PASS` or `FAIL` per group:

1. **Table I / Fig. 6** — Reference-wall repeat scans under three motion states (registration residual RMS `1.2–1.8 cm`, median difference `-0.1 cm`, pointwise SD `1.4–1.9 cm`, nominal 95% LoD `1.9–2.6 cm`, false alarms `9.3%–16.1%`, horizontal profile RMS `0.8 cm`, and spatial correlation length `0.25 m`).
2. **Table II** — Five-method primary comparison (`CSDA`, `Standard M3C2`, `GICP + M3C2`, `GRAM rigid + M3C2`, `GRAM similarity + M3C2`) at common stations across ten mine segments (`9,733/10,443 = 93.2%` before gating; `7,842 = 75.1%` after Level-II gating), 10,000-resample paired cluster bootstrap 95% CIs, 29/30 lowest-RMSE wins, and all 150 rows in `mine_5methods_30items.csv`.
3. **Table III / Fig. 7** — Seven-configuration extended comparison (`CSDA`, `AppFeat+M3C2`, `PG-Part+Polar`, `Local ICP + M3C2`, `2-D section ICP`, `Standard M3C2`, `M3C2-EP`): own and common-station RMSEs (25/27 wins), valid reading fractions (`93.4% / 75.3%`), 10 m / 25 m Local ICP sweep (`4.9 / 6.3 cm`), 513-zone / 342-zone known-location and blind detection, Probit 50% / 95% amplitudes (`4.2 [3.2, 5.6]` and `15.8 [9.5, 25.8] cm`), false alarms (`4.0` vs. `2.4–2.9` per 100 m; `73.4%` at `~2.7` per 100 m), amplitude recovery (`83.1% / 83.6%`), and all 210 rows in `mine_extended_7configs_30items.csv`.
4. **Tables IV & V** — Roof-to-floor convergence ($C_{\mathrm{TB}}$) output rates (`3,247/3,481 = 93.3%` in 60-m test sections, `2,300 = 66.1%` Level-II separated, `947` convergence-only = `80.2%` of unseparated; `91.7%` / `58.6%` across `8,244` full-segment observations), CSDA RMSE (`1.7 cm` separated vs. `3.0 cm` convergence-only), five-method common-station RMSEs (`3,233` window, `7,468` full-segment, `944` convergence-only; 9/10 segments lowest), and `roof_floor_convergence.csv`.
5. **Tables VI & VII** — Ten-configuration comparison introducing CSDA station-by-station axial correspondence and vertical drift correction (`9,728` readings before and `7,837` after Level-II gating), successive RMSE reductions with 10,000-resample 95% CIs, 20/30 comparison count after both corrections, and `mine_10configs_sharing_30items.csv`.
6. **Section V-C / Fig. 10(c)** — 30-pair equipment relocation experiment recomputed from paired station arrays (`9.4 cm` relocation vs. `9.6 cm` box-free control for Standard M3C2 outside affected regions, vs. `2.1 cm` CSDA in both groups across `6,886` common observations; excluded readings `5.8% -> 27.5%`; `272` common in-zone observations `2.2 -> 3.5 cm`; `18` arrivals flagged, `1` control false flag, `0` departures in original extents and `2` in `±0.75 m` extended extents).
7. **Tables VIII & IX / Section V-E** — Two-wall convergence leave-one-segment-out 95th-percentile band (`3,264` observations = `93.8%`, mean `-0.2 cm`, SD `3.1 cm`, P95 `5.9 cm`, LOO coverage `94.7%` aggregate, `95.0%` whole-wall, `83.8%` local window), Level-II output rates (`4,600/6,962 = 66.1%`, `731/1,308 = 55.9%`, Segment 04 `13/149`), Table VIII empirical error scale components ($s_{\mathrm{split}}$, Eq. 6) and Eq. (5) component consistency verification of $B_{\mathrm{split}}$ using exported case-level `sigma_reg_cm`, Table IX 9-subset empirical band coverages (`98.5%`, `93.8%`, `75.6%`, `94.3%`, `94.0%`, etc.), $N_{\mathrm{eff}} \in [4, 8]$ sensitivity (`92.9%–94.7%`), Segment 02 diagnosis (`74.4%`, interpolation median `0.39 cm`), two LOO-calibrated alternatives (`95.0% / 78.1%` and `94.7% / 81.5%`), and all 30 rows of `empirical_error_scale_and_coverage.csv`.
8. **Table X / Fig. 8** — Cross-section matching ablations (Segment 10 `20.6 -> 1.8 -> 1.3 cm`; Segment 02 `1.2–1.9`, `2.3–4.6`, `5.0–6.5 cm`), 4% axial stretch global scale deviation (`0.2%` median, `0.7%` max) and stationwise longitudinal matching error (`0.08 m` median, `0.39 m` P95 across `2,300` Level-II observations), 1–10 cm vertical drift sweep evaluated via per-trial 3-measurand median then 9-trial median (`1.2` vs. `1.4 cm` at 1 cm; `9.0` vs. `1.2–1.5 cm` at 10 cm; `86.2% -> 57.1%`), Table X Seed-1 own-station parameter sensitivity recomputed directly from `sensitivity_profiles` (`2.8 -> 2.3 cm`; `1.3–1.7 cm`; `2.0 cm` without step penalty), 50–196 m truncation tests on an additional 196 m straight roadway segment from the 4 km survey (`0.7–1.0 cm`), and local Gaussian longitudinal offset (`0.7 / 1.0 cm` vs. `5.1 / 6.9 cm` and `4.2 / 6.0 cm`).
9. **Tables XI & XII / Fig. 9** — Repeated 95.5 m corridor scans: Table XI panel MADs across all 9 pairs (18 measurements), 9 unilateral, 9 bilateral, and 3 fixed-reference pairs (6 measurements) for 6 methods (`corridor_18measurements.csv`), detection counts (`6/6` fixed ref, `9/9` bilateral, `6/9` unilateral), whole-wall-only MAD (`4.0` vs. `3.3 cm`) and per-reference range (`1.1–5.1 cm`), Table XII undeformed roof and floor RMSEs (`1,309` station observations / `2,618` readings across 9 pairs for 5 methods, lower than Standard M3C2 in 18/18 comparisons; `882` readings across 3 fixed-reference pairs for 7 methods; `corridor_roof_floor_rmse.csv`), near-panel roof/floor RMSE (`1.4` vs. `3.0 cm`), and `378` common out-of-band stations (`14` vs. `36` false alarms).
10. **Fig. 10(a)–(b) / Section V-H** — Extreme axial stretch suspension (`11%`, `12%`, `13%`), severe occlusion warnings (`61.2%–74.0%`, retained `32.9%–67.0%`), gradual 15 m floor heave (`5.3 / 11.2 cm` vs. `7.6 / 11.6 cm`), trapezoidal (`-1.0 cm`) and relative roll (`0.5–1.4 cm`) sensitivity, and single-threaded offline runtime and peak memory (`84, 41, 272 s`; `87–144 s per 100 m`; `449–739 MB`, `runtime_benchmarks.csv`).

## Directly viewable CSV tables

- [`data/benchmarks/mine_5methods_30items.csv`](../data/benchmarks/mine_5methods_30items.csv) — Table II per-seed and three-seed median RMSEs across 10 segments × 3 measurands × 5 primary methods (150 rows, before and after Level-II gating).
- [`data/benchmarks/mine_extended_7configs_30items.csv`](../data/benchmarks/mine_extended_7configs_30items.csv) — Table III per-seed and three-seed median RMSEs across 10 segments × 3 measurands × 7 extended configurations (210 rows, own and common7 stations, 60-m test sections and full segments).
- [`data/benchmarks/roof_floor_convergence.csv`](../data/benchmarks/roof_floor_convergence.csv) — Tables IV & V roof-to-floor convergence output counts, Level-II separation rates, and 5-method common-station RMSEs (9 rows).
- [`data/benchmarks/mine_10configs_sharing_30items.csv`](../data/benchmarks/mine_10configs_sharing_30items.csv) — Tables VI & VII per-seed and three-seed median RMSEs across 10 segments × 3 measurands × 10 sharing configurations (300 rows, before and after Level-II gating).
- [`data/benchmarks/empirical_error_scale_and_coverage.csv`](../data/benchmarks/empirical_error_scale_and_coverage.csv) — Tables VIII & IX empirical error scale components ($s_{\mathrm{split}}$) and 9-subset empirical band coverages for $s_{\mathrm{split}}$ and $B_{\mathrm{split}}$ (30 rows).
- [`data/benchmarks/corridor_18measurements.csv`](../data/benchmarks/corridor_18measurements.csv) — Table XI unified-panel-center two-wall convergence measurements across all 9 corridor scan pairs for 6 methods (18 rows).
- [`data/benchmarks/corridor_roof_floor_rmse.csv`](../data/benchmarks/corridor_roof_floor_rmse.csv) — Table XII per-pair undeformed corridor roof and floor displacement RMSEs across 9 scan pairs (5 methods) and 3 fixed-reference pairs (7 methods).
- [`data/benchmarks/runtime_benchmarks.csv`](../data/benchmarks/runtime_benchmarks.csv) — Section V-H single-threaded offline processing times and peak memory (`1 MB = 10^6 bytes`).

## Summary of key benchmark results

| Evaluation | CSDA (vs. Comparison Methods) |
|---|---:|
| Table II: Five-method primary comparison, before / after Level-II gating | 1.4 / 1.2 cm (Std M3C2: 5.6 / 5.2; GICP: 5.6 / 5.7; GRAM rigid: 5.3 / 5.2; GRAM sim.: 6.3 / 5.6 cm; lowest in 29/30) |
| Table III: Seven-configuration extended comparison, 60-m test sections (own / common7) | 1.4 / 1.4 cm unscreened, 1.2 / 1.1 cm after gating (lowest in 25/27 common7 comparisons) |
| Table III: Two-wall convergence Probit 50% / 95% amplitudes (95% CI) | 4.2 [3.2, 5.6] / 15.8 [9.5, 25.8] cm (2-D section ICP: 22.6 / >25; other five: >25 / >25 cm) |
| Table III: Blind detection ($\ge 3\text{ cm}$, 342 zones) & amplitude recovery | 274 (80.1%; 73.4% at ~2.7 false alarms / 100 m); median recovery 83.1% ($\ge 3\text{ cm}$) / 83.6% (25 cm) |
| Tables IV & V: Roof-to-floor convergence output & convergence-only RMSE | 93.3% output (66.1% separated, 80.2% of unseparated measured); convergence-only RMSE 3.0 vs. 10.6–11.0 cm |
| Tables VI & VII: Sharing CSDA axial / axial + vertical with Standard M3C2 | Std M3C2 5.6 → 3.0 → 1.4 cm (after gating: 5.2 → 2.9 → 1.2 cm; diff. from CSDA 0.0 [−0.4, 0.5] cm before gating, 0.0 [−0.3, 0.2] cm after gating) |
| Tables VIII & IX: Empirical error band ($\pm 1.96 s_{\mathrm{split}}$) coverage | Mine Level II: 98.5% ($n=4{,}600$), $>3\text{ cm}$: 93.8% ($n=731$); Corridor: 94.3% ($n=3{,}850$, 15 pairs) |
| Table XI: 95.5 m corridor panel MAD (all 18 / fixed ref. 6 measurements) | 3.3 / 1.1 cm (Std M3C2: 1.9 / 0.9; GICP: 1.8 / 0.9; GRAM rigid: 2.3 / 1.9; Local ICP: 1.8 / 0.5 cm) |
| Table XII: Corridor undeformed roof & floor pooled RMSE (9 pairs, 2,618 readings) | 1.4 cm (roof 0.7, floor 1.9 cm) vs. Std M3C2 3.3 cm, GICP 3.7 cm, GRAM 3.2–3.3 cm (lower in 18/18) |
| Section V-H: Single-threaded offline runtime & peak memory | 41–272 s (87–144 s per 100 m), peak memory 449–739 MB |

## Detailed definitions & availability

See [DATA_AND_EVALUATION.md](DATA_AND_EVALUATION.md) for the complete file inventory, evaluation protocol, and data availability terms.
