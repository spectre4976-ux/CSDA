# Example 02: High-pass monotone DTW axial alignment (synthetic concept demo)

Run from the repository root:

```sh
python3 examples/02_axial_alignment_toy/demo_axial_alignment.py
```

This standalone script builds a 200 m synthetic roadway width profile with slow taper, periodic ribs, and five structural landmarks, then stretches Epoch B by 4% and injects a 5 cm wall-convergence band at 120 m. Subtracting a 9 m moving mean removes the slow taper and exposes repeatable structural landmarks so banded monotone DTW recovers the 4% stretch and isolates the true convergence band.

*This is a simplified synthetic illustration of the principle (using a constant 0.25 step penalty without global affine initialization), not the full CSDA solver (which will be released upon manuscript acceptance).*
