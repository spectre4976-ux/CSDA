# Example 03: Vertical drift separation with masked LOESS (synthetic concept demo)

Run from the repository root:

```sh
python3 examples/03_vertical_drift_toy/demo_vertical_drift.py
```

This standalone script simulates a 150 m roadway with 6 cm floor heave at 90 m, 3 cm roof sag at 40 m, and a smooth ~4 cm vertical trajectory drift. Because vertical drift enters floor and roof readings with opposite signs, their sum cancels drift and identifies stable stations; a masked local-linear LOESS fit on those stable stations then separates the drift to recover heave and sag individually.

*This is a simplified synthetic illustration of the principle (in the full CSDA solver, per-section 2D translation is estimated via Huber IRLS and smoothed along chainage by masked LOESS with window parameter `L_drift = 12 m`, i.e., `4.8 m` tricube half-window; the full solver will be released upon manuscript acceptance).*
