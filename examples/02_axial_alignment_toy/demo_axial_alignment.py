"""Synthetic illustration of high-pass monotone DTW axial alignment under 4% stretch."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def roadway_width(s):
    """Synthetic 200 m roadway width with slow taper, periodic ribs, and five landmarks."""
    w = 5.0 - 0.45 * (s / 200.0) + 0.04 * np.sin(2.0 * np.pi * s / 4.0)
    for loc, amp, sig in ((30.0, 0.45, 1.8), (68.0, 0.35, 1.6), (102.0, 0.55, 2.0), (148.0, 0.40, 1.8), (178.0, 0.50, 1.8)):
        w += amp * np.exp(-0.5 * ((s - loc) / sig) ** 2)
    return w


def highpass(y, half_win=9):
    """Subtract a 9 m (2 * half_win + 1 stations at 0.5 m) moving mean."""
    pad = np.pad(y, half_win, mode="edge")
    kernel = np.ones(2 * half_win + 1) / (2 * half_win + 1)
    return y - np.convolve(pad, kernel, mode="valid")


def monotone_dtw(fa, fb, band_frac=0.05, step_penalty=0.25):
    """Banded monotone DTW returning matched Epoch B index for each Epoch A station."""
    n = len(fa)
    band = max(4, int(round(band_frac * n)))
    cost = np.abs(fa[:, None] - fb[None, :])
    cap = 3.0 * float(np.median(cost)) + 1e-6
    cost = np.minimum(cost, cap)
    pen = step_penalty * float(np.median(cost))

    dp = np.full((n, n), np.inf)
    ptr = np.zeros((n, n), dtype=np.int8)
    dp[0, 0] = cost[0, 0]
    for i in range(n):
        j0, j1 = max(0, i - band), min(n - 1, i + band)
        for j in range(j0, j1 + 1):
            if i == 0 and j == 0:
                continue
            best = np.inf
            move = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best, move = dp[i - 1, j - 1], 0
            if i > 0 and dp[i - 1, j] + pen < best:
                best, move = dp[i - 1, j] + pen, 1
            if j > 0 and dp[i, j - 1] + pen < best:
                best, move = dp[i, j - 1] + pen, 2
            dp[i, j] = cost[i, j] + best
            ptr[i, j] = move

    # End near the stretched right boundary within the band
    j_end = int(max(0, n - 1 - band) + np.argmin(dp[n - 1, max(0, n - 1 - band) :]))
    i, j = n - 1, j_end
    path_j = [[] for _ in range(n)]
    while True:
        path_j[i].append(j)
        if i == 0 and j == 0:
            break
        m = ptr[i, j]
        if m == 0:
            i, j = i - 1, j - 1
        elif m == 1:
            i -= 1
        else:
            j -= 1
    return np.array([float(np.mean(js)) for js in path_j])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("axial_alignment_output.png"))
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    s = np.arange(0.0, 200.5, 0.5)
    stretch = 1.04
    truth_conv = 0.05 * np.exp(-0.5 * ((s - 120.0) / 2.0) ** 2)

    w_a = roadway_width(s) + rng.normal(0.0, 0.005, size=len(s))
    s_phys_b = s / stretch
    w_b = roadway_width(s_phys_b) - 0.05 * np.exp(-0.5 * ((s_phys_b - 120.0) / 2.0) ** 2) + rng.normal(0.0, 0.005, size=len(s))

    j_match = monotone_dtw(highpass(w_a), highpass(w_b), band_frac=0.05, step_penalty=0.25)
    s_matched = np.interp(j_match, np.arange(len(s)), s)
    w_b_aligned = np.interp(s_matched, s, w_b)

    # Evaluate on interior overlap where stretched Epoch B covers Epoch A (s <= 190 m)
    mask = (s >= 5.0) & (s <= 190.0)
    diff_naive = (w_a - w_b) * 100.0
    diff_align = (w_a - w_b_aligned) * 100.0
    truth_cm = truth_conv * 100.0

    rmse_naive = float(np.sqrt(np.mean((diff_naive[mask] - truth_cm[mask]) ** 2)))
    rmse_align = float(np.sqrt(np.mean((diff_align[mask] - truth_cm[mask]) ** 2)))
    print(f"Injected stretch: 4.0%, convergence band: 5.0 cm at 120 m")
    print(f"Naive same-chainage RMSE:  {rmse_naive:.2f} cm")
    print(f"High-pass DTW RMSE:        {rmse_align:.2f} cm")

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.2), constrained_layout=True)

    ax = axes[0]
    ax.plot(s, w_a, color="#495057", lw=1.3, label="Epoch A width")
    ax.plot(s, w_b, color="#c92a2a", lw=1.2, alpha=0.85, label="Epoch B (4% stretched + 5 cm band)")
    ax.set(title="(a) Twin-epoch roadway width profiles", xlabel="Chainage (m)", ylabel="Width (m)", xlim=(0, 200))
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    ax = axes[1]
    ax.plot(s[mask], s[mask], ":", color="#868e96", lw=1.1, label="Identity (unaligned)")
    ax.plot(s[mask], stretch * s[mask], "--", color="#2b8a3e", lw=1.4, label="True 1.04× map")
    ax.plot(s[mask], s_matched[mask], color="#1849a9", lw=1.5, label="High-pass DTW path")
    ax.set(title="(b) Axial correspondence path", xlabel="Epoch A chainage (m)", ylabel="Matched Epoch B (m)", xlim=(0, 195))
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    ax = axes[2]
    ax.plot(s[mask], truth_cm[mask], color="#495057", lw=2.6, alpha=0.4, label="Injected truth (5 cm)")
    ax.plot(s[mask], diff_naive[mask], color="#c92a2a", lw=1.0, alpha=0.75, label=f"Naive diff (RMSE {rmse_naive:.2f} cm)")
    ax.plot(s[mask], diff_align[mask], color="#1849a9", lw=1.5, label=f"DTW aligned (RMSE {rmse_align:.2f} cm)")
    ax.set(title="(c) Recovered wall convergence", xlabel="Epoch A chainage (m)", ylabel="Closure (cm)", xlim=(0, 195))
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
