# Example 05: Underground mine 3-channel profiles (`00` / `10` / `11` sharing stages)

Run from the repository root:

```sh
python3 examples/05_mine_profiles/plot_mine_example.py --out mine_example_output.png
```

This example loads Seed-1 station profiles from the 60 m evaluation window on Mine Segment 01 (straight haulageway) and Segment 10 (tapered conveyor roadway) under 4% axial stretch and 4 cm isotropic lateral/vertical drift. It compares injected truth against autonomous CSDA and Standard M3C2 across three sharing stages (`00`, `10`, `11`):

- `00`: unshared rigid ICP (`FPFH + trimmed ICP`).
- `10`: shared axial scale with unsupervised longitudinal refit.
- `11`: shared axial alignment and vertical drift estimate.

The script prints Seed-1 per-channel RMSE (computed on each curve's own valid stations) in centimeters and writes a 2 × 3 comparison plot; three-seed four-method common-station medians are reported in Table IV and `data/benchmarks/mine_sharing_2x2.csv`.
