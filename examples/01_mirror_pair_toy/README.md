# Example 01: Mirror-pair drift cancellation (synthetic concept demo)

Run from the repository root:

```sh
python3 examples/01_mirror_pair_toy/demo_mirror_pairs.py
```

This standalone script builds a synthetic straight-wall-arch cross-section with 3 cm inward convergence per wall, an 8 cm localized right-wall bulge, a 4 cm lateral frame shift, and a local object on the lower-left wall. Summing opposing mirror-pair normal shifts cancels the lateral frame drift, a 25° contiguous sub-arc recovers the localized bulge, and a wall-median outlier check excludes the object sectors.

*This is a simplified synthetic illustration of the principle, not the full CSDA solver (which will be released upon manuscript acceptance).*
