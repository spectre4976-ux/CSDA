"""Synthetic illustration of vertical drift separation via masked local-linear LOESS (toy model)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def masked_huber_loess(s, y, mask, half_win=12.0, n_irls=2):
    """Estimate smooth drift from masked stable stations using local-linear tricube LOESS."""
    xs, ys = s[mask], y[mask]
    w_rob = np.ones_like(ys)

    def eval_at(query, rob_w):
        out = np.empty_like(query)
        for i, q in enumerate(query):
            u = np.abs(xs - q) / half_win
            k = np.where(u < 1.0, (1.0 - u ** 3) ** 3, 0.0) * rob_w
            if np.count_nonzero(k > 0) < 3:
                order = np.argsort(np.abs(xs - q))[:5]
                dmax = max(float(np.max(np.abs(xs[order] - q))), 1e-6)
                k = np.zeros_like(xs)
                k[order] = (1.0 - (np.abs(xs[order] - q) / (1.05 * dmax)) ** 3) ** 3 * rob_w[order]
            dx = xs - q
            s0 = float(np.sum(k))
            s1 = float(np.sum(k * dx))
            s2 = float(np.sum(k * dx * dx))
            t0 = float(np.sum(k * ys))
            t1 = float(np.sum(k * dx * ys))
            det = s0 * s2 - s1 * s1
            out[i] = (s2 * t0 - s1 * t1) / det if det > 1e-12 else t0 / max(s0, 1e-12)
        return out

    for _ in range(n_irls):
        fit_s = eval_at(xs, w_rob)
        res = ys - fit_s
        scale = 1.4826 * float(np.median(np.abs(res))) + 1e-6
        u = np.abs(res) / (1.345 * scale)
        w_rob = np.where(u <= 1.0, 1.0, 1.0 / u)
    return eval_at(s, w_rob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("vertical_drift_output.png"))
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    s = np.arange(0.0, 150.5, 0.5)
    heave_true = 6.0 * np.exp(-0.5 * ((s - 90.0) / 2.0) ** 2)
    sag_true = 3.0 * np.exp(-0.5 * ((s - 40.0) / 2.0) ** 2)
    drift_true = 2.6 * np.sin(2.0 * np.pi * s / 130.0) + 1.4 * np.cos(2.0 * np.pi * s / 70.0) + 0.8 * np.sin(2.0 * np.pi * s / 48.0)

    # Raw floor and roof readings absorb vertical drift with opposite signs (manuscript Eq. (4))
    h0 = heave_true + drift_true + rng.normal(0.0, 0.5, size=len(s))
    r0 = sag_true - drift_true + rng.normal(0.0, 0.5, size=len(s))

    # Total vertical closure cancels drift and identifies stable stations
    closure_v = h0 + r0
    stable = np.abs(closure_v) < 1.5
    drift_est = masked_huber_loess(s, 0.5 * (h0 - r0), stable, half_win=12.0, n_irls=2)

    heave_est = h0 - drift_est
    sag_est = r0 + drift_est

    rmse_h_raw = float(np.sqrt(np.mean((h0 - heave_true) ** 2)))
    rmse_r_raw = float(np.sqrt(np.mean((r0 - sag_true) ** 2)))
    rmse_h_est = float(np.sqrt(np.mean((heave_est - heave_true) ** 2)))
    rmse_r_est = float(np.sqrt(np.mean((sag_est - sag_true) ** 2)))
    print(f"Floor heave RMSE: raw {rmse_h_raw:.2f} cm -> separated {rmse_h_est:.2f} cm")
    print(f"Roof sag RMSE:    raw {rmse_r_raw:.2f} cm -> separated {rmse_r_est:.2f} cm")

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.2), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(s, h0, color="#c92a2a", lw=1.2, label=f"Raw floor h0 (RMSE {rmse_h_raw:.2f} cm)")
    ax.plot(s, r0, color="#1849a9", lw=1.2, label=f"Raw roof r0 (RMSE {rmse_r_raw:.2f} cm)")
    ax.axhline(0, color="#868e96", lw=0.8)
    ax.set(title="(a) Raw floor and roof readings (confounded by opposite-sign drift)", ylabel="Reading (cm)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    ax = axes[1]
    ax.scatter(s[stable], 0.5 * (h0 - r0)[stable], s=10, color="#adb5bd", alpha=0.8, label="Stable stations (|h0+r0| < 1.5 cm)")
    ax.plot(s, drift_true, "--", color="#2b8a3e", lw=1.5, label="True vertical drift g(s)")
    ax.plot(s, drift_est, color="#1849a9", lw=1.8, label="Masked LOESS estimate (toy)")
    ax.set(title="(b) Vertical drift estimated from stable stations", ylabel="Drift (cm)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    ax = axes[2]
    ax.plot(s, heave_true, color="#c92a2a", lw=2.6, alpha=0.35, label="True heave (6 cm)")
    ax.plot(s, sag_true, color="#1849a9", lw=2.6, alpha=0.35, label="True sag (3 cm)")
    ax.plot(s, heave_est, color="#c92a2a", lw=1.4, label=f"Recovered heave (RMSE {rmse_h_est:.2f} cm)")
    ax.plot(s, sag_est, color="#1849a9", lw=1.4, label=f"Recovered sag (RMSE {rmse_r_est:.2f} cm)")
    ax.axhline(0, color="#868e96", lw=0.8)
    ax.set(title="(c) Separated floor heave and roof sag", xlabel="Chainage (m)", ylabel="Deformation (cm)", xlim=(0, 150))
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8.2)
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
