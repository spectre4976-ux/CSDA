# Example 05: Underground mine three-measurand profiles and CSDA datum sharing

Run from the repository root:

```sh
python3 examples/05_mine_profiles/plot_mine_example.py --out mine_example_output.png
```

This example loads Seed-1 station profiles from the 60-m test section on Mine Segment 01 (straight haulage roadway) and Segment 10 (tapered conveyor roadway) under 4% axial stretch and 4 cm nominal lateral and vertical drift. It compares prescribed reference profiles against independent CSDA and Standard M3C2 across progressive CSDA correction stages:

- **Uncorrected:** initial rigid registration (`FPFH + trimmed ICP`).
- **+ CSDA axial:** shared cross-section correspondences estimated by CSDA.
- **+ CSDA axial & vertical:** shared cross-section correspondences and vertical drift correction.

The script prints single-trial (`Seed 1`) per-measurand RMSEs (in centimeters) on each series' valid stations and writes a 2 × 3 comparison plot; three-seed common-station medians across all ten configurations are reported in Table VI and `data/benchmarks/mine_10configs_sharing_30items.csv`.
