"""Inspect station-wise three-measurand mine profiles and CSDA datum sharing (Seed 1, Segments 01 and 10)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).with_name("mine_example_profiles.npz")
CHANNELS = (("closure_h", "Two-wall convergence (cm)"), ("heave", "Floor heave (cm)"), ("sag", "Roof sag (cm)"))
SERIES = (
    ("csda", "CSDA (independent)", "#1849a9", "-", 1.8),
    ("m3c2_00", "Std M3C2 (uncorrected)", "#c92a2a", "--", 1.1),
    ("m3c2_10", "Std M3C2 (+ CSDA axial)", "#d9480f", ":", 1.2),
    ("m3c2_11", "Std M3C2 (+ CSDA axial & vertical)", "#2b8a3e", "-.", 1.2),
)


def rmse(pred, truth):
    ok = np.isfinite(pred) & np.isfinite(truth)
    return float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("mine_example_output.png"))
    args = parser.parse_args()

    with np.load(DATA, allow_pickle=False) as d:
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.4), sharex="row", constrained_layout=True)
        for ri, seg in enumerate(("01", "10")):
            s = d[f"seg{seg}_s_m"]
            print(f"Segment {seg} (Seed 1, 60 m window, 4% stretch, 4 cm isotropic drift):")
            for ci, (ch, ylabel) in enumerate(CHANNELS):
                ax = axes[ri, ci]
                truth = d[f"seg{seg}_truth_{ch}_cm"]
                ax.plot(s, truth, color="#495057", linewidth=2.4, alpha=0.45, label="Injected truth")
                scores = []
                for key, label, color, ls, lw in SERIES:
                    y = d[f"seg{seg}_{key}_{ch}_cm"]
                    ax.plot(s, y, color=color, linestyle=ls, linewidth=lw, label=label)
                    scores.append(f"{key}={rmse(y, truth):.2f}")
                print(f"  {ch:10s} RMSE (cm): " + ", ".join(scores))
                if ri == 0:
                    ax.set_title(ylabel, fontsize=10)
                if ci == 0:
                    ax.set_ylabel(f"Seg. {seg} (cm)", fontsize=10)
                if ri == 1:
                    ax.set_xlabel("Chainage within 60 m window (m)", fontsize=9.5)
                ax.grid(alpha=0.22)
                ax.spines[["right", "top"]].set_visible(False)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
        fig.savefig(args.out, dpi=180, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
