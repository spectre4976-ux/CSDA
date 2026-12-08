"""Reproduce the three mirror-pair corridor cross-section readouts in Fig. 4c."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).with_name("section_demo_data.npz")
NAMES = ("Band 2 flank", "Band 1 unilateral", "Obstacle 2")


def read_sections():
    with np.load(DATA, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def verify(data):
    angles = data["slot_angles_deg"]
    np.testing.assert_array_equal(angles, np.arange(-42.5, 43, 5))
    np.testing.assert_array_equal(data["station_s_m"], [60.2, 34.7, 56.2])
    ap, aq = data["a_p_m"], data["a_q_m"]
    cp = -(ap + aq)
    np.testing.assert_allclose(cp, data["d_pair_m"], rtol=0, atol=1e-12)

    drift = data["t_u_m"][:, None]
    np.testing.assert_allclose(-((ap + drift) + (aq - drift)), cp, atol=1e-12)
    np.testing.assert_allclose(drift[:2, 0] * 100, [-0.3, -4.5], atol=0.05)

    usable = data["primary_mask"] & data["use_grid_pair"] & np.isfinite(cp)
    core = np.arange(3, 15)
    whole = np.array([np.median(row[core][mask[core]]) for row, mask in zip(cp, usable)])
    candidates = []
    for start in range(4, 10):
        slots = np.arange(start, start + 5)
        values = cp[0, slots][usable[0, slots]]
        if len(values) >= 4:
            candidates.append((np.median(values), slots))
    best, window = max(candidates, key=lambda item: item[0])
    np.testing.assert_array_equal(window, data["win_slots"])
    np.testing.assert_equal(angles[window[-1]] - angles[window[0]] + 5, 25)
    np.testing.assert_array_equal(data["object_mask"], [False, False, True])
    np.testing.assert_array_equal(angles[~data["use_grid_pair"][2]], [12.5, 42.5])

    output = np.where(data["object_mask"], np.nan, [best, whole[1], whole[2]])
    np.testing.assert_allclose(whole, data["closure_h_whole_m"], atol=5e-5)
    np.testing.assert_allclose(output, data["closure_h_m"], atol=5e-5)
    np.testing.assert_allclose(output * 100, [13.94, 8.55, np.nan], atol=0.005)
    np.testing.assert_allclose(whole[0] * 100, 9.91, atol=0.005)
    print("PASS  Equal and opposite lateral shifts cancel in all finite pairs.")
    print(f"PASS  Band 2 flank       local sub-arc {best * 100:.2f} cm, whole wall {whole[0] * 100:.2f} cm")
    print(f"PASS  Band 1 unilateral  whole-wall core {whole[1] * 100:.2f} cm")
    print("PASS  Obstacle 2         NaN (withheld), excluded slots +12.5° and +42.5°")
    return cp * 100, whole * 100, output * 100, window


def plot(data, verified, path):
    cp, whole, output, window = verified
    angles = data["slot_angles_deg"]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.5), sharex=True, constrained_layout=True)
    for i, (ax, name) in enumerate(zip(axes, NAMES)):
        good = data["use_grid_pair"][i]
        in_core = (np.arange(18) >= 3) & (np.arange(18) < 15)
        primary = data["primary_mask"][i] & in_core
        colors = np.where(primary, "#32678b", "white")
        ax.bar(angles[good], cp[i, good], width=3.7, color=colors[good], edgecolor="#32678b", linewidth=1, zorder=2)
        ax.axhline(0, linewidth=0.7, color="#555555")
        ax.set_title(f"{name}  ·  {data['station_s_m'][i]:.1f} m", loc="left")
        ax.set_ylabel("Pair closure (cm)")
        ax.grid(axis="y", alpha=0.2)
        if i < 2:
            ax.axhline(whole[i], color="#323232", linestyle="--", label=f"Whole-wall core  {whole[i]:.2f} cm")
        if i == 0:
            left, right = angles[window[[0, -1]]] + [-2.5, 2.5]
            ax.axvspan(left, right, color="#ead4aa", alpha=0.55)
            ax.hlines(output[i], left, right, color="#984a15", linewidth=2.8, label=f"Local sub-arc  {output[i]:.2f} cm")
        if i == 2:
            for j, angle in enumerate(angles[~good]):
                ax.axvspan(angle - 2.5, angle + 2.5, hatch="///", alpha=0.5, color="#b6755b",
                           label="Excluded pair" if j == 0 else None)
            ax.text(0.02, 0.05, "Station reading withheld", transform=ax.transAxes)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1].set(xlabel="Mirror-pair elevation angle (degrees)", xlim=(-46, 46), xticks=np.arange(-45, 46, 15))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("section_demo_output.png"))
    args = parser.parse_args()
    data = read_sections()
    plot(data, verify(data), args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
