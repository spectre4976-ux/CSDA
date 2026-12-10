# Example 06: Live Unitree Go2 95.5 m corridor repeat scans

Run from the repository root:

```sh
python3 examples/06_corridor_repeat_scans/plot_corridor_example.py --out corridor_example_output.png
```

This example loads the three reference before–after scan pairs (`b2_c1`, `b2_c2`, `b2_c3`) along the 95.5 m corridor with spacer-backed calibration panels mounted at a 7.4 cm wall standoff (7.4 cm unilateral at 34.1 m and 14.8 cm bilateral at 60.7 m) and two movable obstacles. From the extracted six nearest-center panel readings and the 378 common out-of-band stations across six evaluable methods (Table VI), it recomputes MAE/MedAE and out-of-band exceedances under both adaptive leave-one-out P95 thresholds and a fixed 3.0 cm threshold, and saves `corridor_example_output.png`.
