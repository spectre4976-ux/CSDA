# Example 06: Repeated 95.5 m corridor scans with the quadruped robot

Run from the repository root:

```sh
python3 examples/06_corridor_repeat_scans/plot_corridor_example.py --out corridor_example_output.png
```

This example loads the corridor repeat-scan profiles along the 95.5 m corridor with spacer-backed test panels protruding 7.4 cm from the wall (7.4 cm unilateral at 34.1 m and 14.8 cm bilateral at 60.7 m) and two movable obstacles. It prints mean absolute differences (MADs) relative to tape-measure reference values across all nine preinstallation–postinstallation scan pairs (18 measurements, Table XI) and the three fixed-reference scan pairs (`b2_c1`, `b2_c2`, `b2_c3`; 6 measurements) for all six Table XI methods, plots the CSDA along-corridor profiles and exceedance counts among 378 common out-of-band station observations, and saves `corridor_example_output.png`. Full per-pair measurements are stored in `data/benchmarks/corridor_18measurements.csv`.
