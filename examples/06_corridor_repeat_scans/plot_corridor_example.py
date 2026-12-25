"""Reproduce repeated 95.5 m corridor scan profiles, Table XI panel MADs, and 378-station out-of-band counts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).with_name("corridor_example_profiles.npz")
FIXED_PAIRS = ("b2_c1", "b2_c2", "b2_c3")
TABLE11_METHODS = (
    ("csda", "CSDA"),
    ("m3c2", "Standard M3C2"),
    ("gicp", "GICP + M3C2"),
    ("rigid", "GRAM rigid + M3C2"),
    ("sim", "GRAM similarity + M3C2"),
    ("locicp", "Local ICP + M3C2"),
)
OOB_METHODS = (
    ("csda", "CSDA"),
    ("m3c2", "Standard M3C2"),
    ("m3c2ep", "M3C2-EP"),
    ("locicp", "Local ICP + M3C2"),
    ("secicp", "2-D section ICP"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("corridor_example_output.png"))
    args = parser.parse_args()

    with np.load(DATA, allow_pickle=False) as d:
        centres = d["band_centres_m"]
        truth = d["band_truth_cm"]
        ref18 = d["panel18_reference_cm"]
        is_unilat = d["panel18_is_unilateral"].astype(bool)
        is_fixed = d["panel18_is_fixed_b2"].astype(bool)

        print("95.5 m corridor panel MADs (cm, Table XI: all 18 / unilateral 9 / bilateral 9 / fixed ref. 6):")
        for key, label in TABLE11_METHODS:
            vals = d[f"panel18_{key}_cm"]
            err = np.abs(vals - ref18)
            print(
                f"  {label:24s} all18={np.mean(err):.1f}  unilat={np.mean(err[is_unilat]):.1f}  "
                f"bilat={np.mean(err[~is_unilat]):.1f}  fixed6={np.mean(err[is_fixed]):.1f}"
            )

        pair_idx = d["common_pair_idx"]
        print("\nOut-of-band exceedances on 378 common stations (fixed reference pairs, adaptive / fixed 3.0 cm):")
        nat_counts, fix_counts = [], []
        for key, label in OOB_METHODS:
            loo = np.array([float(d[f"{p}_{key}_loo_p95_cm"]) for p in FIXED_PAIRS])
            obs = d[f"common_{key}_cm"]
            nat = int(np.sum(obs > loo[pair_idx]))
            fix = int(np.sum(obs > 3.0))
            nat_counts.append(nat)
            fix_counts.append(fix)
            print(f"  {label:18s} adaptive={nat:2d}  fixed_3cm={fix:2d}")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.4), gridspec_kw={"height_ratios": [1.5, 1.0]}, constrained_layout=True)
        styles = (("#1849a9", "-", "Pair 1"), ("#1c7ed6", "--", "Pair 2"), ("#0b7285", ":", "Pair 3"))
        for p, (col, ls, lbl) in zip(FIXED_PAIRS, styles):
            ax1.plot(d[f"{p}_csda_s_m"], d[f"{p}_csda_win_cm"], color=col, linestyle=ls, linewidth=1.3, label=f"CSDA {lbl}")
        mean_loo = float(np.mean([float(d[f"{p}_csda_loo_p95_cm"]) for p in FIXED_PAIRS]))
        ax1.axhline(mean_loo, color="#495057", linestyle="--", linewidth=1.0, label=f"Mean LOO P95 ({mean_loo:.2f} cm)")
        for c, tr, name in zip(centres, truth, ("Unilateral (7.4 cm)", "Bilateral (14.8 cm)")):
            ax1.axvspan(c - 1.25, c + 1.25, color="#ffe3e3", alpha=0.65)
            ax1.hlines(tr, c - 1.25, c + 1.25, color="#c92a2a", linewidth=2.2)
            ax1.text(c, tr + 0.8, name, ha="center", va="bottom", fontsize=8.5, color="#c92a2a")
        ax1.set(xlabel="Corridor chainage (m)", ylabel="|Two-wall convergence| (cm)", xlim=(0, 96), ylim=(0, 19.2))
        ax1.set_title("Repeated corridor scans: CSDA along-corridor profile (fixed reference)", loc="left", fontsize=10.5)
        ax1.legend(frameon=False, ncol=2, loc="upper left", fontsize=8.5)
        ax1.grid(alpha=0.22)
        ax1.spines[["right", "top"]].set_visible(False)

        x = np.arange(len(OOB_METHODS))
        w = 0.34
        ax2.bar(x - w / 2, nat_counts, width=w, color="#1849a9", label="Adaptive LOO P95")
        ax2.bar(x + w / 2, fix_counts, width=w, color="#adb5bd", label="Fixed 3.0 cm")
        for xi, n_val, f_val in zip(x, nat_counts, fix_counts):
            ax2.text(xi - w / 2, n_val + 1.2, str(n_val), ha="center", va="bottom", fontsize=8.5)
            ax2.text(xi + w / 2, f_val + 1.2, str(f_val), ha="center", va="bottom", fontsize=8.5)
        ax2.set_xticks(x, [lbl for _, lbl in OOB_METHODS])
        ax2.set_ylabel("Exceedances (of 378)")
        ax2.set_ylim(0, 62)
        ax2.set_title("Out-of-band exceedances on 378 common stations", loc="left", fontsize=10.5)
        ax2.legend(frameon=False, loc="upper left", fontsize=8.5)
        ax2.grid(axis="y", alpha=0.22)
        ax2.spines[["right", "top"]].set_visible(False)

        fig.savefig(args.out, dpi=180)
        plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
