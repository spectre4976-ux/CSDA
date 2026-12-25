"""Synthetic illustration of mirror-pair drift cancellation, local sub-arc recovery, and object exclusion."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def arch_contour(angles_deg, half_w=2.5, wall_h=2.0):
    """Return radial distance and outward unit normal for a straight-wall arch centered at (0, wall_h / 2)."""
    cy = wall_h / 2.0
    ang = np.radians(angles_deg)
    dx, dy = np.cos(ang), np.sin(ang)
    pts = np.zeros((len(angles_deg), 2))
    normals = np.zeros((len(angles_deg), 2))
    for i, (ux, uy) in enumerate(zip(dx, dy)):
        best_t = np.inf
        best_n = (0.0, 0.0)
        # Sidewalls x = +-half_w, y in [0, wall_h]
        for side in (-1.0, 1.0):
            if abs(ux) > 1e-9:
                t = (side * half_w) / ux
                y = cy + t * uy
                if t > 0 and 0.0 <= y <= wall_h and t < best_t:
                    best_t, best_n = t, (side, 0.0)
        # Floor y = 0, x in [-half_w, half_w]
        if uy < -1e-9:
            t = -cy / uy
            x = t * ux
            if t > 0 and abs(x) <= half_w and t < best_t:
                best_t, best_n = t, (0.0, -1.0)
        # Semi-circular arch centered at (0, wall_h) with radius half_w
        b = 2.0 * uy * (cy - wall_h)
        c = (cy - wall_h) ** 2 - half_w ** 2
        disc = b * b - 4.0 * c
        if disc >= 0:
            for t in ((-b + np.sqrt(disc)) / 2.0, (-b - np.sqrt(disc)) / 2.0):
                y = cy + t * uy
                if t > 0 and y >= wall_h - 1e-9 and t < best_t:
                    px, py = t * ux, y
                    best_t = t
                    best_n = (px / half_w, (py - wall_h) / half_w)
        pts[i] = (best_t * ux, cy + best_t * uy)
        normals[i] = best_n
    return pts, normals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("mirror_pairs_output.png"))
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    angles_full = np.arange(-177.5, 180.0, 5.0)
    pts_a, n_a = arch_contour(angles_full)

    # Sidewall pair angles within +-40 deg (16 mirror pairs)
    slot_deg = np.arange(-37.5, 40.0, 5.0)
    right_idx = np.array([int(np.argmin(np.abs(angles_full - a))) for a in slot_deg])
    left_idx = np.array([int(np.argmin(np.abs(((angles_full - (180.0 - a) + 180.0) % 360.0) - 180.0))) for a in slot_deg])

    drift_x = 0.04  # +4 cm lateral frame drift
    uniform_conv = 0.03  # 3 cm inward convergence per wall (6 cm total)
    bulge_r = 0.08 * np.exp(-0.5 * ((slot_deg - 10.0) / 10.0) ** 2)
    obj_slots = np.isin(slot_deg, [-17.5, -12.5, -7.5])
    assert np.allclose(n_a[left_idx[obj_slots]], [-1.0, 0.0]), "Object slots must lie on the lower-left vertical wall"

    # Outward-normal shifts (inward motion is negative)
    shift_rock = n_a[:, 0] * drift_x + rng.normal(0.0, 0.005, size=len(angles_full))
    shift_rock[right_idx] += -uniform_conv - bulge_r
    shift_rock[left_idx] += -uniform_conv
    shift_full = shift_rock.copy()
    shift_full[left_idx[obj_slots]] += -0.40  # local object on lower-left wall

    a_r = shift_full[right_idx]
    a_l = shift_full[left_idx]
    c_pair = -(a_r + a_l)  # positive = inward convergence; lateral drift cancels

    # Wall-median outlier check flags local object sectors
    excluded = (np.abs(a_r - np.median(a_r)) > 0.15) | (np.abs(a_l - np.median(a_l)) > 0.15)
    valid = ~excluded
    whole_med = float(np.median(c_pair[valid]))

    # Best contiguous 5-slot (25 deg) sub-arc among valid pairs
    best_sub, best_slice = -np.inf, None
    for s0 in range(len(slot_deg) - 4):
        sl = slice(s0, s0 + 5)
        if valid[sl].sum() >= 4:
            val = float(np.median(c_pair[sl][valid[sl]]))
            if val > best_sub:
                best_sub, best_slice = val, sl

    print(f"Injected lateral drift:         +{drift_x * 100:.1f} cm (cancels in mirror sum)")
    print(f"True background / peak closure: {2 * uniform_conv * 100:.1f} cm / {(2 * uniform_conv + 0.08) * 100:.1f} cm")
    print(f"Recovered whole-wall / sub-arc: {whole_med * 100:.2f} cm / {best_sub * 100:.2f} cm")
    print(f"Excluded object pairs:          {slot_deg[excluded].tolist()} deg")

    # Exaggerate rock deformation x10 for visual clarity; draw object at true scale
    pts_b_vis = pts_a + 10.0 * shift_rock[:, None] * n_a

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), constrained_layout=True)

    ax = axes[0]
    ax.plot(np.append(pts_a[:, 0], pts_a[0, 0]), np.append(pts_a[:, 1], pts_a[0, 1]),
            "--", color="#868e96", lw=1.4, label="Epoch A")
    ax.plot(np.append(pts_b_vis[:, 0], pts_b_vis[0, 0]), np.append(pts_b_vis[:, 1], pts_b_vis[0, 1]),
            color="#1849a9", lw=1.8, label="Epoch B (×10)")
    ax.add_patch(plt.Rectangle((-2.5, 0.20), 0.42, 0.55, facecolor="#e5dbff", edgecolor="#7048e8", lw=1.5, label="Object"))
    ax.set(title="(a) Cross-section (drift + bulge + object)", xlabel="x (m)", ylabel="z (m)", aspect="equal")
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-0.3, 4.9)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["right", "top"]].set_visible(False)

    ax = axes[1]
    ax.plot(slot_deg, -a_r * 100, "o-", color="#c92a2a", ms=4, lw=1.4, label="Right wall (−a_R)")
    ax.plot(slot_deg, -a_l * 100, "s-", color="#1849a9", ms=4, lw=1.4, label="Left wall (−a_L)")
    ax.axhline(0, color="#868e96", lw=0.8)
    ax.set(title="(b) Single-wall shifts (drift splits signs)", xlabel="Elevation angle (deg)", ylabel="Inward shift (cm)")
    ax.set_ylim(-6, 46)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    ax = axes[2]
    ax.bar(slot_deg[valid], c_pair[valid] * 100, width=3.8, color="#32678b", edgecolor="#1f4663", lw=0.8)
    for ang in slot_deg[excluded]:
        ax.axvspan(ang - 2.5, ang + 2.5, hatch="///", alpha=0.35, color="#b6755b",
                   label="Excluded object" if ang == slot_deg[excluded][0] else None)
    ax.axhline(whole_med * 100, color="#343a40", ls="--", lw=1.3, label=f"Whole-wall {whole_med * 100:.1f} cm")
    lo, hi = slot_deg[best_slice][0] - 2.5, slot_deg[best_slice][-1] + 2.5
    ax.axvspan(lo, hi, color="#f3d9a4", alpha=0.45)
    ax.hlines(best_sub * 100, lo, hi, color="#b84a14", lw=2.6, label=f"25° sub-arc {best_sub * 100:.1f} cm")
    ax.set(title="(c) Mirror-pair closure (drift cancelled)", xlabel="Elevation angle (deg)", ylabel="Pair closure (cm)")
    ax.set_xlim(-42, 42)
    ax.set_ylim(0, 17.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)

    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
