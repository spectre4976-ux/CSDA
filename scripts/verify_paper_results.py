"""Verify Tables I-XII and Figs. 6-10 of the IEEE TIM manuscript
(Roadway Deformation Measurement Based on Cross-Section Difference Attribution)
from sanitized benchmark JSON records and CSV tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import metrics_core as mc

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BENCHMARK_DIR", REPO / "data" / "benchmarks"))
SHOWCASE = ("01", "08", "10", "04", "09")
CORRIDOR_FIXED_3 = ("b2_c1", "b2_c2", "b2_c3")


@lru_cache(maxsize=None)
def load_json(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def assert_close(actual, expected, digits: int) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.5 * 10**-digits + 1e-12)


# ---------------------------------------------------------------------------
# Group 1: Table I / Fig. 6 — Repeat-scan reference wall characterization
# ---------------------------------------------------------------------------
def check_table1_wall_calibration() -> None:
    cal = load_json("corridor_and_safeguards")["calibration"]
    expected = [
        (1.2, -0.1, 1.4, 1.9, 9.3),
        (1.4, -0.1, 1.9, 2.3, 16.1),
        (1.8, -0.1, 1.6, 2.6, 9.7),
    ]
    for key, ref in zip(("static-step", "step-fast", "static-fast"), expected):
        r = cal["motion_pairs"][key]
        n = r["valid_n"]
        var = r["distance_sq_sum_m2"] / n - (r["distance_sum_m"] / n) ** 2
        reg = math.sqrt(r["registration_sum_sq_m2"] / r["registration_inliers"])
        vals = [
            100.0 * reg,
            100.0 * float(np.mean(r["distance_middle_m"])),
            100.0 * math.sqrt(var),
            100.0 * float(np.mean(r["lod_middle_m"])),
            100.0 * r["significant_n"] / n,
        ]
        assert_close(vals, ref, 1)

    acf = cal["spatial_correlation"]
    first = int(np.flatnonzero(np.asarray(acf["corr"]) <= math.exp(-1))[0])
    assert_close(acf["r_m"][first], 0.25, 2)
    assert_close([100.0 * cal["point_scatter_m"], 100.0 * cal["waviness_m"]], [1.9, 0.9], 1)

    # Recompute horizontal profile RMS (0.8 cm) and correlation (0.905) directly from the 100-bin profiles
    pa = np.asarray(cal["profile_a_m"], dtype=float)
    pb = np.asarray(cal["profile_b_m"], dtype=float)
    assert pa.size == 100 and pb.size == 100
    rms_cm = 100.0 * float(np.sqrt(np.mean((pb - pa) ** 2)))
    corr = float(np.corrcoef(pa, pb)[0, 1])
    assert_close(rms_cm, 0.8, 1)
    assert_close(corr, 0.905, 3)


# ---------------------------------------------------------------------------
# Group 2: Table II — Five-method primary comparison at common stations
# ---------------------------------------------------------------------------
def check_table2_primary_5methods() -> None:
    prim = load_json("mine_primary_benchmark")
    tb = load_json("tim_comparison_and_error_bands")
    st4 = [c for c in prim["cases"] if c["arm"] == "st4"]
    assert len(st4) == 30

    per_seed = {}
    tot_window_obs = 0
    for c in st4:
        seg, sd = c["segment"], int(c["seed"])
        z = mc.decode_npz(tb["artifacts"], tb["mine_5methods_and_sharing"][f"st4_{seg}_s{sd}"])
        s = mc.physical_axis(c)[0]
        w0, w1 = c["window_m"]
        interior, _, gate, _ = mc.level1_masks(c, c["csda_cm"])
        win = interior & (s >= w0) & (s <= w1)
        tot_window_obs += int(win.sum()) * 3
        v_ax = mc.project_section_centres(z, c, z["sg"])

        vals = {"CSDA": {ch: np.asarray(c["csda_cm"][ch], float) for ch in mc.CHANNELS}}
        for _, mk in mc.PRIMARY_5_KEYS[1:]:
            vals[mk] = {ch: mc.nearest_station(s, v_ax, 100.0 * z[f"{mk}_{ch}"]) for ch in mc.CHANNELS}

        for ch in mc.CHANNELS:
            truth = mc.injected_truth(c, s, ch)
            common = win & np.all([np.isfinite(vals[mk][ch]) for _, mk in mc.PRIMARY_5_KEYS], axis=0)
            for gated in (False, True):
                mask = (common & gate) if (gated and ch != "closure_h") else common
                for lbl, mk in mc.PRIMARY_5_KEYS:
                    e = (vals[mk][ch] - truth)[mask]
                    per_seed[seg, ch, lbl, gated, sd] = (int(e.size), float(np.sqrt(np.mean(e**2))))

    assert tot_window_obs == 10443
    n_before = sum(per_seed[f"{i:02d}", ch, "CSDA", False, sd][0] for i in range(1, 11) for ch in mc.CHANNELS for sd in (1, 2, 3))
    n_after = sum(per_seed[f"{i:02d}", ch, "CSDA", True, sd][0] for i in range(1, 11) for ch in mc.CHANNELS for sd in (1, 2, 3))
    assert n_before == 9733
    assert n_after == 7842
    assert_close([100.0 * n_before / tot_window_obs, 100.0 * n_after / tot_window_obs], [93.2, 75.1], 1)

    def mat_for(gated: bool) -> np.ndarray:
        return np.array([
            [
                [np.median([per_seed[f"{i:02d}", ch, lbl, gated, sd][1] for sd in (1, 2, 3)]) for ch in mc.CHANNELS]
                for i in range(1, 11)
            ]
            for lbl, _ in mc.PRIMARY_5_KEYS
        ])

    m_un = mat_for(False)
    m_l2 = mat_for(True)
    assert int((m_un[0] < m_un[1:].min(axis=0)).sum()) == 29
    assert int((m_l2[0] < m_l2[1:].min(axis=0)).sum()) == 29

    expected_rows = [
        (2.3, 1.3, 1.1, 1.4, 1.2),
        (7.5, 4.1, 6.6, 5.6, 5.2),
        (7.8, 4.2, 6.2, 5.6, 5.7),
        (6.7, 3.6, 5.7, 5.3, 5.2),
        (8.7, 4.3, 4.9, 6.3, 5.6),
    ]
    for idx, exp in enumerate(expected_rows):
        ch_meds = np.median(m_un[idx], axis=0)
        ov_un = float(np.median(m_un[idx]))
        ov_l2 = float(np.median(m_l2[idx]))
        assert_close([ch_meds[0], ch_meds[1], ch_meds[2], ov_un, ov_l2], exp, 1)

    rng = np.random.default_rng(tb["bootstrap_seed_primary"])
    bt = rng.integers(0, 10, size=(tb["bootstrap_resamples_primary"], 10))
    bc = np.median(m_un[0][bt], axis=(1, 2))
    expected_diff_ci = [
        (4.2, 2.5, 8.3),
        (4.2, 2.6, 7.9),
        (3.9, 2.2, 6.1),
        (4.9, 2.6, 6.4),
    ]
    for idx, (ediff, elo, ehi) in enumerate(expected_diff_ci, start=1):
        diff = float(np.median(m_un[idx]) - np.median(m_un[0]))
        lo, hi = np.percentile(np.median(m_un[idx][bt], axis=(1, 2)) - bc, [2.5, 97.5])
        assert_close([diff, lo, hi], [ediff, elo, ehi], 1)

    rows_csv = load_csv("mine_5methods_30items")
    assert len(rows_csv) == 150
    seen_t2 = set()
    for row in rows_csv:
        seg = row["segment"].split()[-1]
        ch, m = row["measurand"], row["method"]
        seen_t2.add((seg, ch, m))
        for gated, pfx in ((False, "before_gating"), (True, "after_gating")):
            vals = []
            for sd in (1, 2, 3):
                nv, rv = per_seed[seg, ch, m, gated, sd]
                assert int(row[f"seed{sd}_{pfx}_n"]) == nv
                assert_close(float(row[f"seed{sd}_{pfx}_rmse_cm"]), rv, 4)
                vals.append(rv)
            assert_close(float(row[f"three_seed_median_{pfx}_rmse_cm"]), float(np.median(vals)), 4)
    assert len(seen_t2) == 150


# ---------------------------------------------------------------------------
# Group 3: Table III / Fig. 7 — Extended 7-configuration comparison & detection
# ---------------------------------------------------------------------------
def check_table3_extended_7configs() -> None:
    prim = load_json("mine_primary_benchmark")
    tb = load_json("tim_comparison_and_error_bands")
    assert len(prim["cases"]) == 120
    st4 = [c for c in prim["cases"] if c["arm"] == "st4"]

    def unpack_ext7(c: dict) -> dict[str, dict]:
        s_csda = mc.physical_axis(c)[0]
        u = mc.decode_npz(prim["artifacts"], c["cells"]["unshared_fair"])
        s_ref = mc.project_section_centres(u, c, u["sg"])
        zn = mc.decode_npz(tb["artifacts"], tb["mine_extended_7configs"][f"{c['arm']}_{c['segment']}_s{c['seed']}"])
        s_nw = mc.project_section_centres(zn, c, zn["sg"])
        out = {"CSDA": {"s": s_csda, **c["csda_cm"]}}
        for m, pfx in mc.EXTENDED_7_NEW_PREFIX.items():
            out[m] = {"s": s_nw, **{ch: 100.0 * zn[f"{pfx}_{ch}"] for ch in mc.CHANNELS}}
        for m, pfx in mc.EXTENDED_7_BASE_PREFIX.items():
            out[m] = {"s": s_ref, **{ch: 100.0 * u[f"{pfx}_{ch}"] for ch in mc.CHANNELS}}
        return out

    rows_un, rows_l2 = [], []
    cov_un = {m: [0, 0] for m in mc.EXTENDED_7}
    cov_l2 = {m: [0, 0] for m in mc.EXTENDED_7}
    for c in st4:
        pr = unpack_ext7(c)
        s_csda = pr["CSDA"]["s"]
        w0, w1 = c["window_m"]
        interior, _, tier2, _ = mc.level1_masks(c, pr["CSDA"])
        wmask = interior & (s_csda >= w0) & (s_csda <= w1)
        pr_l2 = dict(pr)
        pr_l2["CSDA"] = {
            "s": s_csda,
            "closure_h": np.asarray(pr["CSDA"]["closure_h"], float),
            "heave": np.where(tier2, np.asarray(pr["CSDA"]["heave"], float), np.nan),
            "sag": np.where(tier2, np.asarray(pr["CSDA"]["sag"], float), np.nan),
        }
        for ch in mc.CHANNELS:
            for m in mc.EXTENDED_7:
                y1 = mc.nearest_station(s_csda, pr[m]["s"], pr[m][ch])
                y2 = mc.nearest_station(s_csda, pr_l2[m]["s"], pr_l2[m][ch])
                cov_un[m][0] += int((wmask & np.isfinite(y1)).sum())
                cov_un[m][1] += int(wmask.sum())
                cov_l2[m][0] += int((wmask & np.isfinite(y2)).sum())
                cov_l2[m][1] += int(wmask.sum())

        for target, pr_use, doms in (
            (rows_un, pr, (("window", wmask), ("whole", interior & np.isfinite(s_csda)))),
            (rows_l2, pr_l2, (("window", wmask),)),
        ):
            for ch in mc.CHANNELS:
                obs = {m: mc.nearest_station(s_csda, p["s"], p[ch]) for m, p in pr_use.items()}
                truth = mc.injected_truth(c, s_csda, ch)
                for dom, dmask in doms:
                    for sup in ("own", "common7"):
                        smask = dmask.copy()
                        if sup == "common7":
                            smask &= np.logical_and.reduce([np.isfinite(obs[m]) for m in mc.EXTENDED_7])
                        for m in mc.EXTENDED_7:
                            ok = smask & np.isfinite(obs[m])
                            err = (obs[m] - truth)[ok]
                            target.append(dict(
                                domain=dom, support=sup, channel=ch, method=m,
                                segment=c["segment"], seed=int(c["seed"]),
                                n=int(err.size), sse_cm2=float(err @ err),
                            ))

    items_un = mc.summarize_three_seed(rows_un)
    items_l2 = mc.summarize_three_seed(rows_l2)

    s_own = mc.compare_items(items_un, "window", "own", mc.EXTENDED_7, segments=SHOWCASE)
    s_com = mc.compare_items(items_un, "window", "common7", mc.EXTENDED_7, segments=SHOWCASE)
    w_own = mc.compare_items(items_un, "window", "own", mc.EXTENDED_7)
    w_com = mc.compare_items(items_un, "window", "common7", mc.EXTENDED_7)
    l2_own = mc.compare_items(items_l2, "window", "own", mc.EXTENDED_7)
    l2_com = mc.compare_items(items_l2, "window", "common7", mc.EXTENDED_7)
    a_own = mc.compare_items(items_un, "whole", "own", mc.EXTENDED_7)
    a_com = mc.compare_items(items_un, "whole", "common7", mc.EXTENDED_7)

    assert_close([s_own["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.3, 6.4, 6.4, 5.9, 5.3, 6.1, 6.1], 1)
    assert_close([s_com["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.3, 6.4, 7.2, 6.4, 5.3, 6.1, 6.1], 1)
    assert_close([w_own["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.4, 7.8, 5.5, 5.4, 5.0, 6.2, 6.2], 1)
    assert_close([w_com["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.4, 7.3, 5.5, 4.7, 4.7, 5.1, 5.1], 1)
    assert_close([l2_own["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.2, 7.8, 5.5, 5.4, 5.0, 6.2, 6.2], 1)
    assert_close([l2_com["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.1, 7.4, 4.7, 4.4, 4.7, 5.1, 5.1], 1)
    assert_close([a_own["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.4, 9.5, 5.2, 4.7, 4.4, 5.8, 5.8], 1)
    assert_close([a_com["median_rmse_cm"][m] for m in mc.EXTENDED_7], [1.3, 8.3, 4.3, 4.3, 4.1, 5.3, 5.3], 1)
    assert w_com["strict_leads"] == [25, 27]

    assert_close([100.0 * cov_un[m][0] / cov_un[m][1] for m in mc.EXTENDED_7], [93.4, 89.5, 99.4, 99.8, 99.4, 99.8, 99.8], 1)
    assert_close([100.0 * cov_l2[m][0] / cov_l2[m][1] for m in mc.EXTENDED_7], [75.3, 89.5, 99.4, 99.8, 99.4, 99.8, 99.8], 1)

    licp = tb["auxiliary_checks"]["local_icp_block_sweep"]
    assert_close([licp["block_10m_own_rmse_cm"], licp["block_25m_own_rmse_cm"]], [4.9, 6.3], 1)

    # Full column-by-column cross-check of mine_extended_7configs_30items.csv (210 rows, incl. per-seed cols)
    ext_csv = load_csv("mine_extended_7configs_30items")
    assert len(ext_csv) == 210
    seen_t3 = set()
    seed_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"], r["seed"]): r for r in rows_un}
    un_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"]): r["rmse_cm"] for r in items_un}
    l2_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"]): r["rmse_cm"] for r in items_l2}
    for row in ext_csv:
        seg = row["segment"].split()[-1]
        ch, m = row["measurand"], row["method"]
        seen_t3.add((seg, ch, m))
        for sup in ("own", "common7"):
            for sd in (1, 2, 3):
                rec = seed_idx["window", sup, seg, ch, m, sd]
                assert int(row[f"seed{sd}_{sup}_n"]) == rec["n"]
                rv = mc.row_rmse(rec)
                if rv is None:
                    assert row[f"seed{sd}_{sup}_rmse_cm"] == ""
                else:
                    assert_close(float(row[f"seed{sd}_{sup}_rmse_cm"]), rv, 4)
        for col, mp, dom, sup in (
            ("three_seed_window_own_rmse_cm", un_idx, "window", "own"),
            ("three_seed_window_level2_own_rmse_cm", l2_idx, "window", "own"),
            ("three_seed_whole_own_rmse_cm", un_idx, "whole", "own"),
            ("three_seed_window_common7_rmse_cm", un_idx, "window", "common7"),
            ("three_seed_window_level2_common7_rmse_cm", l2_idx, "window", "common7"),
            ("three_seed_whole_common7_rmse_cm", un_idx, "whole", "common7"),
        ):
            v = mp[dom, sup, seg, ch, m]
            if v is None:
                assert row[col] == ""
            else:
                assert_close(float(row[col]), v, 4)
    assert len(seen_t3) == 210

    # Table III lower half: 513-zone detection, Probit, false alarms, amplitude recovery
    profiles = []
    for c in prim["cases"]:
        pr = unpack_ext7(c)
        _, q, s_nat = mc.physical_axis(c)
        q_ord, s_ord = (q[::-1], s_nat[::-1]) if q[-1] < q[0] else (q, s_nat)
        csda_locs = np.interp([b["centre_m"] for b in c["bands"]], q_ord, s_ord, left=np.nan, right=np.nan)
        zn = mc.decode_npz(tb["artifacts"], tb["mine_extended_7configs"][f"{c['arm']}_{c['segment']}_s{c['seed']}"])
        interior_nw = ~np.asarray(zn["edge_mask"], bool)
        for m, p in pr.items():
            locs = csda_locs if m == "CSDA" else [b["centre_m"] for b in c["bands"]]
            signed = np.asarray(p["closure_h"], float)
            if m in mc.EXTENDED_7_NEW_PREFIX:
                signed = np.where(interior_nw, signed, np.nan)
            profiles.append(dict(
                method=m, arm=c["arm"], tag=c["segment"], seed=c["seed"],
                s=np.asarray(c["native_s"] if m == "CSDA" else p["s"], float),
                abs_cm=np.abs(signed),
                bands=[(b["closure_h"], float(x)) for b, x in zip(c["bands"], locs)],
            ))

    rng = np.random.default_rng(prim["bootstrap_seed"])
    known_exp = {
        "CSDA": (256, 239), "AppFeat+M3C2": (59, 53), "PG-Part+Polar": (73, 63),
        "Local ICP + M3C2": (74, 64), "2-D section ICP": (72, 66),
        "Standard M3C2": (59, 51), "M3C2-EP": (57, 50),
    }
    blind_exp = {
        "CSDA": (328, 274), "AppFeat+M3C2": (87, 72), "PG-Part+Polar": (141, 115),
        "Local ICP + M3C2": (146, 117), "2-D section ICP": (157, 128),
        "Standard M3C2": (114, 89), "M3C2-EP": (114, 89),
    }
    fp_exp = {
        "CSDA": 4.0, "AppFeat+M3C2": 2.4, "PG-Part+Polar": 2.6,
        "Local ICP + M3C2": 2.8, "2-D section ICP": 2.9,
        "Standard M3C2": 2.7, "M3C2-EP": 2.7,
    }
    rec_exp = {
        "CSDA": (83.1, 83.6), "AppFeat+M3C2": (90.9, 76.9), "PG-Part+Polar": (89.7, 68.8),
        "Local ICP + M3C2": (86.6, 68.8), "2-D section ICP": (63.7, 46.3),
        "Standard M3C2": (87.0, 67.6), "M3C2-EP": (87.3, 66.7),
    }
    h25_exp = {
        "CSDA": (31, 34), "AppFeat+M3C2": (13, 16), "PG-Part+Polar": (23, 25),
        "Local ICP + M3C2": (21, 23), "2-D section ICP": (23, 25),
        "Standard M3C2": (19, 23), "M3C2-EP": (19, 23),
    }

    def eval_detection_at_pct(m_rows: list[dict], pct: float):
        controls = {}
        for r in m_rows:
            if r["arm"] == "zero":
                w = mc.window_readings(r["s"], r["abs_cm"], r["s"])
                controls[r["tag"], r["seed"]] = w[np.isfinite(w)]
        amps_all, obs_all, khit_all, bhit_all, seg_all, zero_rates = [], [], [], [], [], []
        for r in m_rows:
            peers = [controls[r["tag"], j] for j in (1, 2, 3) if j != r["seed"]]
            thr = float(np.percentile(np.concatenate(peers), pct)) if all(len(x) for x in peers) else np.nan
            s, w = r["s"], mc.window_readings(r["s"], r["abs_cm"], r["s"])
            peaks = mc.event_peaks(s, w, thr) if (np.isfinite(thr) and np.isfinite(w).any()) else []
            if r["arm"] == "zero":
                if np.isfinite(thr) and np.isfinite(w).any():
                    zero_rates.append(100.0 * len(peaks) / float(np.ptp(s)))
                continue
            amps = np.array([a for a, _ in r["bands"]], float)
            centres = np.array([x for _, x in r["bands"]], float)
            obs = mc.window_readings(s, r["abs_cm"], centres)
            khit = (obs > thr).astype(int)
            bhit = []
            for x in centres:
                delta = np.abs(np.asarray(peaks, float) - x)
                if delta.size and np.min(delta) <= 3.0:
                    peaks.pop(int(np.argmin(delta)))
                    bhit.append(1)
                else:
                    bhit.append(0)
            amps_all.append(amps)
            obs_all.append(obs)
            khit_all.append(khit)
            bhit_all.append(np.array(bhit, int))
            seg_all.append(np.full(len(amps), int(r["tag"]) - 1, int))
        return (
            np.concatenate(amps_all), np.concatenate(obs_all),
            np.concatenate(khit_all), np.concatenate(bhit_all),
            np.concatenate(seg_all), float(np.mean(zero_rates)),
        )

    for m in mc.EXTENDED_7:
        m_rows = [r for r in profiles if r["method"] == m]
        amps, obs, khit, bhit, seg, fp_rate = eval_detection_at_pct(m_rows, 95.0)
        ge3 = amps >= 3.0
        b25 = amps == 25.0
        assert (int(khit.sum()), int(khit[ge3].sum())) == known_exp[m], f"{m} known"
        assert (int(bhit.sum()), int(bhit[ge3].sum())) == blind_exp[m], f"{m} blind"
        assert (int(khit[b25].sum()), int(bhit[b25].sum())) == h25_exp[m], f"{m} 25cm"
        assert_close(fp_rate, fp_exp[m], 1)
        ratios = 100.0 * obs / amps
        assert_close([float(np.nanmedian(ratios[ge3])), float(np.nanmedian(ratios[b25]))], rec_exp[m], 1)

        levels, ix = np.unique(amps, return_inverse=True)
        trials = np.zeros((10, len(levels)), int)
        hits = np.zeros_like(trials)
        np.add.at(trials, (seg, ix), 1)
        np.add.at(hits, (seg, ix), khit)
        q = mc.probit_quantiles(levels, hits.sum(axis=0, keepdims=True), trials.sum(axis=0, keepdims=True))[0]
        if m == "CSDA":
            assert_close(q, [4.2, 15.8], 1)
            sample = rng.integers(0, 10, size=(prim["bootstrap_repetitions"], 10))
            ci = np.percentile(mc.probit_quantiles(levels, hits[sample].sum(1), trials[sample].sum(1)), [2.5, 97.5], axis=0).T
            assert_close(ci[0], [3.2, 5.6], 1)
            assert_close(ci[1], [9.5, 25.8], 1)
            assert int((b25 & (~np.isfinite(obs))).sum()) == 5
            assert int(bhit[b25 & (~np.isfinite(obs))].sum()) == 3
            # Recompute matched false-alarm rate (~2.7 / 100 m) directly from CSDA profiles
            mfp = prim["results"]["detection"]["matched_false_positives"]["CSDA"]
            amps_m, _, _, bhit_m, _, fp_m = eval_detection_at_pct(m_rows, float(mfp["percentile"]))
            assert_close(fp_m, 2.7, 1)
            assert int(bhit_m[amps_m >= 3.0].sum()) == 251
            assert_close(100.0 * 251 / 342, 73.4, 1)
            assert_close(float(mfp["actual_zero_fp_per_100m"]), fp_m, 3)
            assert mfp["blind_ge3"] == "251/342 (73.4%)"
        elif m == "2-D section ICP":
            assert_close(q[0], 22.6, 1)
            assert q[1] > 25.0
        else:
            assert q[0] > 25.0
            assert q[1] > 25.0


# ---------------------------------------------------------------------------
# Group 4: Tables IV & V — Roof-to-floor convergence & Level-II separation
# ---------------------------------------------------------------------------
def check_tables4_5_roof_floor_convergence() -> None:
    prim = load_json("mine_primary_benchmark")
    tb = load_json("tim_comparison_and_error_bands")
    st4 = [c for c in prim["cases"] if c["arm"] == "st4"]

    def count_scope(scope: str, sub: str):
        tot = meas = sep = co = miss = 0
        e_co, e_sep = [], []
        for c in st4:
            s = mc.physical_axis(c)[0]
            interior, _, gate, _ = mc.level1_masks(c, c["csda_cm"])
            w0, w1 = c["window_m"]
            m = (interior & (s >= w0) & (s <= w1)) if scope == "window" else interior
            ht = mc.injected_truth(c, s, "heave")
            rt = mc.injected_truth(c, s, "sag")
            large = (np.abs(ht) > 3.0) | (np.abs(rt) > 3.0)
            if sub == "le3":
                m = m & (~large)
            elif sub == "gt3":
                m = m & large
            ctb = 100.0 * np.asarray(c["quality"]["closure_v_m"], float)
            fin = m & np.isfinite(ctb)
            tot += int(m.sum())
            meas += int(fin.sum())
            sep += int((fin & gate).sum())
            co += int((fin & (~gate)).sum())
            miss += int((m & (~np.isfinite(ctb))).sum())
            e_co.append((ctb - (ht + rt))[fin & (~gate)])
            e_sep.append((ctb - (ht + rt))[fin & gate])
        return tot, meas, sep, co, miss, float(np.sqrt(np.mean(np.concatenate(e_co) ** 2))), float(np.sqrt(np.mean(np.concatenate(e_sep) ** 2)))

    t_le = count_scope("window", "le3")
    t_gt = count_scope("window", "gt3")
    t_all = count_scope("window", "all")
    t_full = count_scope("full", "all")
    assert t_le[:5] == (2657, 2482, 1828, 654, 175)
    assert_close(t_le[5], 2.7, 1)
    assert t_gt[:5] == (824, 765, 472, 293, 59)
    assert_close(t_gt[5], 3.6, 1)
    assert t_all[:5] == (3481, 3247, 2300, 947, 234)
    assert_close([t_all[5], t_all[6]], [3.0, 1.7], 1)
    assert_close([100.0 * 3247 / 3481, 100.0 * 2300 / 3481, 100.0 * 947 / (3481 - 2300)], [93.3, 66.1, 80.2], 1)
    assert t_full[0] == 8244
    assert_close([100.0 * t_full[1] / t_full[0], 100.0 * t_full[2] / t_full[0]], [91.7, 58.6], 1)

    def eval_t5(scope: str, only_unsep: bool):
        n_obs = 0
        seg_meds = {lbl: [] for lbl, _ in mc.PRIMARY_5_KEYS}
        per_seg_seed = {lbl: {i: [] for i in range(1, 11)} for lbl, _ in mc.PRIMARY_5_KEYS}
        pooled = {lbl: [] for lbl, _ in mc.PRIMARY_5_KEYS}
        for c in st4:
            seg_i = int(c["segment"])
            seg, sd = c["segment"], int(c["seed"])
            z = mc.decode_npz(tb["artifacts"], tb["mine_5methods_and_sharing"][f"st4_{seg}_s{sd}"])
            s = mc.physical_axis(c)[0]
            interior, _, gate, _ = mc.level1_masks(c, c["csda_cm"])
            w0, w1 = c["window_m"]
            m = (interior & (s >= w0) & (s <= w1)) if scope == "window" else interior
            if only_unsep:
                m = m & (~gate)
            truth = mc.injected_truth(c, s, "heave") + mc.injected_truth(c, s, "sag")
            v_ax = mc.project_section_centres(z, c, z["sg"])
            ctb = {"CSDA": 100.0 * np.asarray(c["quality"]["closure_v_m"], float)}
            for lbl, mk in mc.PRIMARY_5_KEYS[1:]:
                hv = mc.nearest_station(s, v_ax, 100.0 * z[f"{mk}_heave"])
                sgv = mc.nearest_station(s, v_ax, 100.0 * z[f"{mk}_sag"])
                ctb[lbl] = np.where(np.isfinite(hv) & np.isfinite(sgv), hv + sgv, np.nan)
            common = m & np.all([np.isfinite(ctb[lbl]) for lbl, _ in mc.PRIMARY_5_KEYS], axis=0)
            n_obs += int(common.sum())
            for lbl, _ in mc.PRIMARY_5_KEYS:
                e = (ctb[lbl] - truth)[common]
                pooled[lbl].append(e)
                if e.size >= 2:
                    per_seg_seed[lbl][seg_i].append(float(np.sqrt(np.mean(e**2))))
        if only_unsep:
            return n_obs, [float(np.sqrt(np.mean(np.concatenate(pooled[lbl]) ** 2))) for lbl, _ in mc.PRIMARY_5_KEYS], None
        for lbl, _ in mc.PRIMARY_5_KEYS:
            seg_meds[lbl] = [float(np.median(per_seg_seed[lbl][i])) for i in range(1, 11)]
        wins = sum(seg_meds["CSDA"][i] < min(seg_meds[lbl][i] for lbl, _ in mc.PRIMARY_5_KEYS[1:]) for i in range(10))
        return n_obs, [float(np.median(seg_meds[lbl])) for lbl, _ in mc.PRIMARY_5_KEYS], wins

    n_w, v_w, w_wins = eval_t5("window", False)
    n_f, v_f, _ = eval_t5("full", False)
    n_c, v_c, _ = eval_t5("window", True)
    assert n_w == 3233 and w_wins == 9
    assert_close(v_w, [1.8, 7.1, 6.7, 6.7, 7.3], 1)
    assert n_f == 7468
    assert_close(v_f, [1.7, 6.9, 6.7, 8.0, 8.7], 1)
    assert n_c == 944
    assert_close(v_c, [3.0, 10.8, 11.0, 10.8, 10.6], 1)

    # Full cell-by-cell validation of roof_floor_convergence.csv (9 rows)
    t_f_le = count_scope("full", "le3")
    t_f_gt = count_scope("full", "gt3")
    rf_csv = load_csv("roof_floor_convergence")
    assert len(rf_csv) == 9
    t4_by_sub = {r["evaluation_set"]: r for r in rf_csv if r["table"] == "Table_IV"}
    t5_by_sub = {r["evaluation_set"]: r for r in rf_csv if r["table"] == "Table_V"}
    assert len(t4_by_sub) == 6 and len(t5_by_sub) == 3
    for sub_k, stats in (
        ("window_60m:both_le_3cm", t_le),
        ("window_60m:either_gt_3cm", t_gt),
        ("window_60m:all", t_all),
        ("full_segment:both_le_3cm", t_f_le),
        ("full_segment:either_gt_3cm", t_f_gt),
        ("full_segment:all", t_full),
    ):
        row = t4_by_sub[sub_k]
        assert (int(row["total_observations"]), int(row["roof_to_floor_measured"]), int(row["separated_level2"]),
                int(row["convergence_only"]), int(row["missing"])) == stats[:5]
        assert_close([float(row["csda_rmse_cm"]), float(row["csda_separated_rmse_cm"])], [stats[5], stats[6]], 4)
    for sub_k, n_exp, vals_exp in (
        ("60m_test_sections_median_segment_rmse", n_w, v_w),
        ("end_trimmed_full_segments_median_segment_rmse", n_f, v_f),
        ("convergence_only_pooled_station_rmse", n_c, v_c),
    ):
        row = t5_by_sub[sub_k]
        assert int(row["total_observations"]) == n_exp
        assert int(row["roof_to_floor_measured"]) == n_exp
        if sub_k == "convergence_only_pooled_station_rmse":
            assert int(row["convergence_only"]) == n_exp
        else:
            assert row["convergence_only"] == ""
        assert row["separated_level2"] == "" and row["missing"] == "" and row["csda_separated_rmse_cm"] == ""
        got = [float(row[c]) for c in ("csda_rmse_cm", "standard_m3c2_rmse_cm", "gicp_m3c2_rmse_cm", "gram_rigid_m3c2_rmse_cm", "gram_similarity_m3c2_rmse_cm")]
        assert_close(got, vals_exp, 4)


# ---------------------------------------------------------------------------
# Group 5: Tables VI & VII — 10-configuration cross-section matching & z-drift
# ---------------------------------------------------------------------------
def check_tables6_7_sharing_10configs() -> None:
    prim = load_json("mine_primary_benchmark")
    tb = load_json("tim_comparison_and_error_bands")
    st4 = [c for c in prim["cases"] if c["arm"] == "st4"]
    keys10 = [mk for _, _, mk in mc.SHARING_10]
    lbl_to_mk = {(reg, corr): mk for reg, corr, mk in mc.SHARING_10}

    per_seed = {}
    for c in st4:
        seg, sd = c["segment"], int(c["seed"])
        z = mc.decode_npz(tb["artifacts"], tb["mine_5methods_and_sharing"][f"st4_{seg}_s{sd}"])
        s = mc.physical_axis(c)[0]
        w0, w1 = c["window_m"]
        interior, _, gate, _ = mc.level1_masks(c, c["csda_cm"])
        win = interior & (s >= w0) & (s <= w1)
        v_ax = mc.project_section_centres(z, c, z["sg"])

        vals = {"CSDA": {ch: np.asarray(c["csda_cm"][ch], float) for ch in mc.CHANNELS}}
        for mk in keys10:
            if mk == "CSDA":
                continue
            vals[mk] = {ch: mc.nearest_station(s, v_ax, 100.0 * z[f"{mk}_{ch}"]) for ch in mc.CHANNELS}

        for ch in mc.CHANNELS:
            truth = mc.injected_truth(c, s, ch)
            common = win & np.all([np.isfinite(vals[mk][ch]) for mk in keys10], axis=0)
            for gated in (False, True):
                mask = (common & gate) if (gated and ch != "closure_h") else common
                for mk in keys10:
                    e = (vals[mk][ch] - truth)[mask]
                    per_seed[seg, ch, mk, gated, sd] = (int(e.size), float(np.sqrt(np.mean(e**2))))

    n_un = sum(per_seed[f"{i:02d}", ch, "CSDA", False, sd][0] for i in range(1, 11) for ch in mc.CHANNELS for sd in (1, 2, 3))
    n_l2 = sum(per_seed[f"{i:02d}", ch, "CSDA", True, sd][0] for i in range(1, 11) for ch in mc.CHANNELS for sd in (1, 2, 3))
    assert n_un == 9728 and n_l2 == 7837

    def mat_mk(mk: str, gated: bool) -> np.ndarray:
        return np.array([
            [np.median([per_seed[f"{i:02d}", ch, mk, gated, sd][1] for sd in (1, 2, 3)]) for ch in mc.CHANNELS]
            for i in range(1, 11)
        ])

    expected_t6 = [
        ("base",         (7.5, 4.1, 6.6, 5.6, 5.2)),
        ("axial_base",   (2.7, 3.1, 2.7, 3.0, 2.9)),
        ("axial_z_base", (2.1, 1.2, 1.2, 1.4, 1.2)),
        ("gicp",         (7.8, 4.2, 6.2, 5.6, 5.7)),
        ("axial_gicp",   (2.8, 3.4, 2.9, 3.0, 2.8)),
        ("rigid",        (6.7, 3.6, 5.7, 5.1, 5.1)),
        ("axial_rigid",  (2.9, 3.3, 2.8, 2.9, 2.9)),
        ("sim",          (8.7, 4.3, 4.9, 6.3, 5.6)),
        ("axial_sim",    (4.4, 3.9, 4.0, 4.2, 4.0)),
        ("CSDA",         (2.3, 1.3, 1.1, 1.4, 1.2)),
    ]
    for mk, exp in expected_t6:
        mu = mat_mk(mk, False)
        ml = mat_mk(mk, True)
        ch_m = np.median(mu, axis=0)
        assert_close([ch_m[0], ch_m[1], ch_m[2], float(np.median(mu)), float(np.median(ml))], exp, 1)

    assert int((mat_mk("axial_z_base", False) < mat_mk("CSDA", False)).sum()) == 20

    rng = np.random.default_rng(tb["bootstrap_seed_primary"])
    bt = rng.integers(0, 10, size=(tb["bootstrap_resamples_primary"], 10))
    t7_expected = [
        ("base", "axial_base",     (2.6, 1.0, 6.4), (2.4, 1.1, 5.7)),
        ("axial_base", "axial_z_base", (1.5, 0.5, 2.4), (1.7, 0.8, 2.6)),
        ("base", "axial_z_base",   (4.2, 2.3, 8.4), (4.1, 2.8, 7.9)),
        ("axial_z_base", "CSDA",   (0.0, -0.4, 0.5), (0.0, -0.3, 0.2)),
    ]
    for m1, m2, exp_un, exp_l2 in t7_expected:
        for gated, exp in ((False, exp_un), (True, exp_l2)):
            a, b = mat_mk(m1, gated), mat_mk(m2, gated)
            d = float(np.median(a) - np.median(b))
            lo, hi = np.percentile(np.median(a[bt], axis=(1, 2)) - np.median(b[bt], axis=(1, 2)), [2.5, 97.5])
            assert_close([d, lo, hi], exp, 1)

    # Full cell-by-cell validation of mine_10configs_sharing_30items.csv (300 rows)
    sh_csv = load_csv("mine_10configs_sharing_30items")
    assert len(sh_csv) == 300
    seen_t6 = set()
    for row in sh_csv:
        seg = row["segment"].split()[-1]
        ch = row["measurand"]
        mk = lbl_to_mk[row["registration_scheme"], row["csda_correction_applied"]]
        seen_t6.add((seg, ch, mk))
        for gated, pfx in ((False, "before_gating"), (True, "after_gating")):
            vals = []
            for sd in (1, 2, 3):
                nv, rv = per_seed[seg, ch, mk, gated, sd]
                assert int(row[f"seed{sd}_{pfx}_n"]) == nv
                assert_close(float(row[f"seed{sd}_{pfx}_rmse_cm"]), rv, 4)
                vals.append(rv)
            assert_close(float(row[f"three_seed_median_{pfx}_rmse_cm"]), float(np.median(vals)), 4)
    assert len(seen_t6) == 300

    # Cross-check Example 05 NPZ arrays directly against Table VI mine_5methods_and_sharing
    ex05_npz = REPO / "examples" / "05_mine_profiles" / "mine_example_profiles.npz"
    if ex05_npz.exists():
        with np.load(ex05_npz, allow_pickle=False) as ex5:
            for seg in ("01", "10"):
                c = next(x for x in st4 if x["segment"] == seg and int(x["seed"]) == 1)
                s = mc.physical_axis(c)[0]
                w0, w1 = c["window_m"]
                win = mc.level1_masks(c, c["csda_cm"])[0] & (s >= w0) & (s <= w1)
                z5 = mc.decode_npz(tb["artifacts"], tb["mine_5methods_and_sharing"][f"st4_{seg}_s1"])
                v_ax = mc.project_section_centres(z5, c, z5["sg"])
                np.testing.assert_allclose(ex5[f"seg{seg}_s_m"], s[win], rtol=0, atol=1e-12)
                for ch in mc.CHANNELS:
                    np.testing.assert_allclose(ex5[f"seg{seg}_csda_{ch}_cm"], np.asarray(c["csda_cm"][ch], float)[win], rtol=0, atol=1e-12, equal_nan=True)
                    for ek, sk in (("m3c2_00", "base"), ("m3c2_10", "axial_base"), ("m3c2_11", "axial_z_base")):
                        ref = mc.nearest_station(s, v_ax, 100.0 * z5[f"{sk}_{ch}"])[win]
                        np.testing.assert_allclose(ex5[f"seg{seg}_{ek}_{ch}_cm"], ref, rtol=0, atol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# Group 6: Section V-C / Fig. 10c — Equipment relocation (30 paired trials)
# ---------------------------------------------------------------------------
def check_equipment_relocation() -> None:
    d_obj = load_json("object_relocation_paired")
    assert len(d_obj["pairs"]) == 30

    def in_zones(s_arr: np.ndarray, zones: list[list[float]], margin: float) -> np.ndarray:
        m = np.zeros(len(s_arr), dtype=bool)
        for lo, hi in zones:
            m |= np.isfinite(s_arr) & (s_arr >= lo - margin) & (s_arr <= hi + margin)
        return m

    # Recompute directly from the 30 paired station arrays
    arr_hit = ctl_fp = dep_orig = dep_ext = 0
    ctl_ex = ctl_n = rel_ex = rel_n = 0
    m3_out_ctl, m3_out_rel = [], []
    cs_out_ctl, cs_out_rel = [], []
    cs_in_ctl, cs_in_rel = [], []

    for pair in d_obj["pairs"]:
        sim = pair["simulation"]["reloc"]
        zones = sim["zones_m"]
        old_lo, old_hi = zones[0]
        new_lo, new_hi = zones[1]
        grid = np.arange(math.ceil(2.0 * sim["bounds_m"][0]), math.floor(2.0 * sim["bounds_m"][1]) + 1) / 2.0
        inside_g = in_zones(grid, zones, 0.75)

        c_ctl = pair["arms"]["control"]
        c_rel = pair["arms"]["reloc"]
        s_ctl = mc.physical_axis(c_ctl)[0]
        s_rel = mc.physical_axis(c_rel)[0]

        om_ctl = np.asarray(c_ctl["object_mask"], bool)
        om_rel = np.asarray(c_rel["object_mask"], bool)
        arr_hit += int(np.any(om_rel & np.isfinite(s_rel) & (s_rel >= new_lo) & (s_rel <= new_hi)))
        ctl_fp += int(np.any(om_ctl & np.isfinite(s_ctl) & (s_ctl >= new_lo) & (s_ctl <= new_hi)))
        dep_orig += int(np.any(om_rel & np.isfinite(s_rel) & (s_rel >= old_lo) & (s_rel <= old_hi)))
        dep_ext += int(np.any(om_rel & np.isfinite(s_rel) & (s_rel >= old_lo - 0.75) & (s_rel <= old_hi + 0.75)))

        int_ctl = ~np.asarray(c_ctl["quality"]["edge"], bool)
        int_rel = ~np.asarray(c_rel["quality"]["edge"], bool)
        yc_ctl = np.asarray(c_ctl["csda_cm"]["closure_h"], float)
        yc_rel = np.asarray(c_rel["csda_cm"]["closure_h"], float)
        m_in_ctl = int_ctl & in_zones(s_ctl, zones, 0.75)
        m_in_rel = int_rel & in_zones(s_rel, zones, 0.75)
        ctl_ex += int((m_in_ctl & (~np.isfinite(yc_ctl))).sum())
        ctl_n += int(m_in_ctl.sum())
        rel_ex += int((m_in_rel & (~np.isfinite(yc_rel))).sum())
        rel_n += int(m_in_rel.sum())

        data = {}
        for arm_name, c_arm, s_arm, int_arm, yc_arm in (
            ("control", c_ctl, s_ctl, int_ctl, yc_ctl),
            ("reloc", c_rel, s_rel, int_rel, yc_rel),
        ):
            lo_s, hi_s = float(np.nanmin(s_arm[int_arm])), float(np.nanmax(s_arm[int_arm]))
            u = mc.decode_npz(d_obj["artifacts"], c_arm["cells"]["unshared_fair"])
            sr = mc.project_section_centres(u, c_arm, u["sg"])
            ym = 100.0 * np.asarray(u["m3c2_closure_h"], float)
            em = np.isfinite(sr) & (sr >= lo_s) & (sr <= hi_s)
            for m_name, s_src, y_src, ok_src in (
                ("CSDA", s_arm, yc_arm, int_arm & np.isfinite(yc_arm)),
                ("Standard M3C2", sr, ym, em & np.isfinite(ym)),
            ):
                iz = in_zones(s_src, zones, 0.75)
                for reg, keep in (("in", iz), ("out", ~iz)):
                    data[arm_name, m_name, reg] = mc.nearest_station(grid, s_src, np.where(ok_src & keep, y_src, np.nan))

        cout = (~inside_g) & np.logical_and.reduce([np.isfinite(data[a, m, "out"]) for a in ("control", "reloc") for m in ("CSDA", "Standard M3C2")])
        cin = inside_g & np.logical_and.reduce([np.isfinite(data[a, m, "in"]) for a in ("control", "reloc") for m in ("CSDA", "Standard M3C2")])
        m3_out_ctl.append(data["control", "Standard M3C2", "out"][cout])
        m3_out_rel.append(data["reloc", "Standard M3C2", "out"][cout])
        cs_out_ctl.append(data["control", "CSDA", "out"][cout])
        cs_out_rel.append(data["reloc", "CSDA", "out"][cout])
        cs_in_ctl.append(data["control", "CSDA", "in"][cin])
        cs_in_rel.append(data["reloc", "CSDA", "in"][cin])

    assert (arr_hit, ctl_fp, dep_orig, dep_ext) == (18, 1, 0, 2)
    assert_close([100.0 * ctl_ex / ctl_n, 100.0 * rel_ex / rel_n], [5.8, 27.5], 1)

    m3_ctl_v = np.concatenate(m3_out_ctl)
    m3_rel_v = np.concatenate(m3_out_rel)
    cs_ctl_v = np.concatenate(cs_out_ctl)
    cs_rel_v = np.concatenate(cs_out_rel)
    cs_in_c = np.concatenate(cs_in_ctl)
    cs_in_r = np.concatenate(cs_in_rel)
    assert cs_ctl_v.size == 6886
    assert cs_in_c.size == 272
    r_m3_ctl = float(np.sqrt(np.mean(m3_ctl_v ** 2)))
    r_m3_rel = float(np.sqrt(np.mean(m3_rel_v ** 2)))
    r_cs_ctl = float(np.sqrt(np.mean(cs_ctl_v ** 2)))
    r_cs_rel = float(np.sqrt(np.mean(cs_rel_v ** 2)))
    r_in_ctl = float(np.sqrt(np.mean(cs_in_c ** 2)))
    r_in_rel = float(np.sqrt(np.mean(cs_in_r ** 2)))
    assert_close([r_m3_ctl, r_m3_rel], [9.6, 9.4], 1)
    assert r_m3_rel < r_m3_ctl  # relocation outside RMSE (9.4 cm) is below box-free control (9.6 cm)
    assert_close([r_cs_ctl, r_cs_rel], [2.1, 2.1], 1)
    assert_close([r_in_ctl, r_in_rel], [2.2, 3.5], 1)

    ev = d_obj["manuscript_relocation_evaluation"]
    assert ev["common_four_combination_outside_n"] == 6886
    assert ev["common_four_combination_inside_n"] == 272
    assert (ev["arrivals_flagged_of_30"], ev["control_false_flags_of_30"],
            ev["departures_original_extent_of_30"], ev["departures_extended_0p75m_of_30"]) == (18, 1, 0, 2)


# ---------------------------------------------------------------------------
# Group 7: Tables VIII & IX / Section V-E — Empirical error scale & band coverage
# ---------------------------------------------------------------------------
def check_tables8_9_empirical_error_bands() -> None:
    tb = load_json("tim_comparison_and_error_bands")
    mu = mc.decode_npz(tb["artifacts"], tb["empirical_error_arrays"]["mine_level2"])
    cu = mc.decode_npz(tb["artifacts"], tb["empirical_error_arrays"]["corridor_level2"])
    lat = mc.decode_npz(tb["artifacts"], tb["empirical_error_arrays"]["two_wall_loo"])

    assert lat["signed_err_cm"].size == 3264
    assert_close(100.0 * 3264 / 3481, 93.8, 1)
    assert_close(float(np.mean(lat["signed_err_cm"])), -0.2, 1)
    assert_close(float(np.std(lat["signed_err_cm"], ddof=1)), 3.1, 1)
    assert_close(float(np.percentile(lat["abs_err_cm"], 95)), 5.9, 1)
    loo_hits = np.zeros(3264, dtype=bool)
    for seg_i in range(1, 11):
        test_m = lat["segment"] == seg_i
        hw = float(np.quantile(lat["abs_err_cm"][~test_m], 0.95, method="higher"))
        loo_hits[test_m] = lat["abs_err_cm"][test_m] <= hw
    is_loc = lat["is_local_window"].astype(bool)
    assert_close([100.0 * np.mean(loo_hits), 100.0 * np.mean(loo_hits[~is_loc]), 100.0 * np.mean(loo_hits[is_loc])], [94.7, 95.0, 83.8], 1)

    # Eq. (5) B_split numerical component consistency check on published Level-II stations using exported case-level sigma_reg_cm (<=0.01 cm)
    b_recon = mu["f_occ"] * np.sqrt(
        mu["sigma_sec_cm"] ** 2 + mu["sigma_fit_cm"] ** 2 + mu["sigma_int_cm"] ** 2
        + mu["sigma_reg_cm"] ** 2 + mu["sigma_axial_w_cm"] ** 2
    )
    np.testing.assert_allclose(b_recon, mu["b_split_cm"], rtol=0, atol=0.01)
    assert np.all((b_recon <= 6.0) == (mu["b_split_cm"] <= 6.0))

    def calc_s(arr_d: dict[str, np.ndarray], neff: float = 6.0) -> np.ndarray:
        s_one = arr_d["f_occ"] * np.sqrt(
            (np.pi / (2.0 * neff)) * arr_d["sigma_sec_cm"] ** 2
            + arr_d["sigma_fit_cm"] ** 2 + arr_d["sigma_int_cm"] ** 2
            + arr_d["sigma_axial_cm"] ** 2 + arr_d["sigma_clos_cm"] ** 2
        )
        return np.concatenate([s_one, s_one])

    win = mu["in_window"].astype(bool)
    win2 = np.concatenate([win, win])
    seg2 = np.concatenate([mu["segment"], mu["segment"]])
    t2 = np.concatenate([mu["abs_truth_heave_cm"], mu["abs_truth_sag_cm"]])
    e2 = np.concatenate([mu["abs_err_heave_cm"], mu["abs_err_sag_cm"]])
    b2 = np.concatenate([mu["b_split_cm"], mu["b_split_cm"]])
    s6 = calc_s(mu, 6.0)

    sc = calc_s(cu, 6.0)
    r3 = np.concatenate([cu["is_reference_3"].astype(bool), cu["is_reference_3"].astype(bool)])
    ec = np.concatenate([cu["abs_err_heave_cm"], cu["abs_err_sag_cm"]])

    assert int(win2.sum()) == 4600
    assert_close(100.0 * 4600 / 6962, 66.1, 1)
    gt3_m = win2 & (t2 > 3.0)
    assert int(gt3_m.sum()) == 731
    assert_close(100.0 * 731 / 1308, 55.9, 1)
    assert int((gt3_m & (seg2 == 4)).sum()) == 13

    def t8_med_iqr(arr):
        return [float(np.median(arr)), float(np.percentile(arr, 25)), float(np.percentile(arr, 75))]

    comp_specs = [
        ("Sector residual", lambda d: np.sqrt(np.pi / 12.0) * d["sigma_sec_cm"], (1, 1, 1), [(1.2, 0.9, 1.6), (1.1, 0.8, 1.5), (1.1, 0.9, 1.3)]),
        ("Drift fit sigma_fit", lambda d: d["sigma_fit_cm"], (2, 2, 2), [(0.33, 0.29, 0.45), (0.33, 0.29, 0.52), (0.33, 0.26, 0.44)]),
        ("Interpolation sigma_int", lambda d: d["sigma_int_cm"], (2, 1, 2), [(0.00, 0.00, 0.28), (1.1, 0.5, 1.8), (0.00, 0.00, 0.00)]),
        ("Axial coupling sigma_axial", lambda d: d["sigma_axial_cm"], (2, 2, 2), [(0.31, 0.10, 0.77), (0.39, 0.15, 0.99), (0.07, 0.00, 0.44)]),
        ("Roof-to-floor closure sigma_clos", lambda d: d["sigma_clos_cm"], (2, 2, 2), [(0.21, 0.09, 0.38), (0.21, 0.08, 0.45), (0.29, 0.13, 0.55)]),
    ]
    t8_recomp = {}
    for cname, fn, (d1, d2, d3), (e_all, e_gt3, e_cor) in comp_specs:
        vm = np.concatenate([fn(mu), fn(mu)])
        vc = np.concatenate([fn(cu), fn(cu)])
        m1, m2, m3 = t8_med_iqr(vm[win2]), t8_med_iqr(vm[gt3_m]), t8_med_iqr(vc)
        assert_close(m1, e_all, d1)
        assert_close(m2, e_gt3, d2)
        assert_close(m3, e_cor, d3)
        t8_recomp[f"{cname} | Mine, Level II (4,600 readings)"] = (4600, m1)
        t8_recomp[f"{cname} | Unilateral displacement > 3 cm (731 readings)"] = (731, m2)
        t8_recomp[f"{cname} | Undeformed corridor (3,850 readings)"] = (3850, m3)

    for cname, m1, m2, m3, e1, e2_e, e3 in (
        ("Empirical error scale s_split", t8_med_iqr(s6[win2]), t8_med_iqr(s6[gt3_m]), t8_med_iqr(sc), [1.6, 1.2, 2.2], [2.1, 1.6, 2.9], [1.3, 1.1, 1.7]),
        ("Empirical band half-width 1.96 s_split", t8_med_iqr(1.96 * s6[win2]), t8_med_iqr(1.96 * s6[gt3_m]), t8_med_iqr(1.96 * sc), [3.2, 2.4, 4.2], [4.2, 3.2, 5.6], [2.6, 2.1, 3.3]),
    ):
        assert_close(m1, e1, 1)
        assert_close(m2, e2_e, 1)
        assert_close(m3, e3, 1)
        t8_recomp[f"{cname} | Mine, Level II (4,600 readings)"] = (4600, m1)
        t8_recomp[f"{cname} | Unilateral displacement > 3 cm (731 readings)"] = (731, m2)
        t8_recomp[f"{cname} | Undeformed corridor (3,850 readings)"] = (3850, m3)

    # Table IX 9-subset empirical band coverages (1-decimal direct rounding matches manuscript Table IX, incl. 75.6%)
    t9_specs = [
        ("s_split | Mine test sections, all Level-II readings", s6[win2], e2[win2], (4600, 1.6, 1.2, 2.2, 0.31, 1.29, 90.4, 98.5)),
        ("s_split | Unilateral displacement > 3 cm", s6[gt3_m], e2[gt3_m], (731, 2.1, 1.6, 2.9, 0.63, 2.12, 72.0, 93.8)),
        ("s_split | Unilateral displacement <= 3 cm", s6[win2 & (t2 <= 3.0)], e2[win2 & (t2 <= 3.0)], (3869, 1.6, 1.2, 2.0, 0.27, 1.08, 93.9, 99.4)),
        ("s_split | Mine end-trimmed full segments, unilateral > 3 cm", s6[t2 > 3.0], e2[t2 > 3.0], (1043, 2.2, 1.7, 2.8, 0.57, 1.90, 75.6, 95.4)),
        ("s_split | Undeformed corridor, fixed reference (3 pairs)", sc[r3], ec[r3], (812, 1.4, 1.2, 1.7, 0.46, 2.04, 77.7, 94.0)),
        ("s_split | Undeformed corridor, all pairs (15 pairs)", sc, ec, (3850, 1.3, 1.1, 1.7, 0.44, 2.02, 78.0, 94.3)),
        ("B_split | Mine test sections, all Level-II readings", b2[win2], e2[win2], (4600, 4.2, 3.5, 4.9, 0.12, 0.55, 98.9, 99.9)),
        ("B_split | Unilateral displacement > 3 cm", b2[gt3_m], e2[gt3_m], (731, 4.2, 3.7, 5.1, 0.32, 1.05, 94.1, 99.6)),
        ("B_split | Mine end-trimmed full segments, all Level-II readings", b2, e2, (9660, 4.3, 3.6, 5.1, 0.11, 0.46, 99.4, 100.0)),
    ]
    t9_recomp = {}
    for lbl, sc_a, er_a, exp in t9_specs:
        z = er_a / sc_a
        assert sc_a.size == exp[0]
        med_s, q25_s, q75_s = float(np.median(sc_a)), float(np.percentile(sc_a, 25)), float(np.percentile(sc_a, 75))
        zm, zp95 = float(np.median(z)), float(np.percentile(z, 95))
        c1, c196 = 100.0 * float(np.mean(z <= 1.0)), 100.0 * float(np.mean(z <= 1.96))
        assert_close([med_s, q25_s, q75_s], exp[1:4], 1)
        assert_close([zm, zp95], exp[4:6], 2)
        if exp[7] == 100.0:
            assert_close(c1, exp[6], 1)
            assert c196 > 99.9
        else:
            assert_close([c1, c196], exp[6:8], 1)
        t9_recomp[lbl] = (sc_a.size, [med_s, q25_s, q75_s], [zm, zp95], [c1, c196])

    s4, s8 = calc_s(mu, 4.0), calc_s(mu, 8.0)
    assert_close([100.0 * np.mean((e2[gt3_m] / s8[gt3_m]) <= 1.96), 100.0 * np.mean((e2[gt3_m] / s4[gt3_m]) <= 1.96)], [92.9, 94.7], 1)

    seg_covs = {s_i: 100.0 * float(np.mean((e2[gt3_m & (seg2 == s_i)] / s6[gt3_m & (seg2 == s_i)]) <= 1.96)) for s_i in range(1, 11)}
    assert_close(seg_covs[2], 74.4, 1)
    other9 = [v for k, v in seg_covs.items() if k != 2]
    assert_close([min(other9), max(other9)], [91.5, 100.0], 1)
    sint2 = np.concatenate([mu["sigma_int_cm"], mu["sigma_int_cm"]])
    assert_close(float(np.median(sint2[gt3_m & (seg2 == 2)])), 0.39, 2)

    hw_fix = np.zeros(4600)
    hw_emp = np.zeros(4600)
    e_w = e2[win2]
    s_w = s6[win2]
    seg_w = seg2[win2]
    gt3_w = t2[win2] > 3.0
    for s_i in range(1, 11):
        te = seg_w == s_i
        tr = ~te
        hw_fix[te] = float(np.quantile(e_w[tr], 0.95, method="higher"))
        mult = float(np.quantile(e_w[tr] / s_w[tr], 0.95, method="higher"))
        hw_emp[te] = mult * s_w[te]
    assert_close([100.0 * np.mean(e_w <= hw_fix), 100.0 * np.mean(e_w[gt3_w] <= hw_fix[gt3_w])], [95.0, 78.1], 1)
    assert_close([100.0 * np.mean(e_w <= hw_emp), 100.0 * np.mean(e_w[gt3_w] <= hw_emp[gt3_w])], [94.7, 81.5], 1)

    # Full cell-by-cell validation of empirical_error_scale_and_coverage.csv (30 rows)
    emp_csv = load_csv("empirical_error_scale_and_coverage")
    assert len(emp_csv) == 30
    seen_emp = set()
    for row in emp_csv:
        key = row["metric_or_subset"]
        seen_emp.add((row["table"], key))
        if row["table"] == "Table_VIII":
            n_exp, vals_exp = t8_recomp[key]
            assert int(row["readings_n"]) == n_exp
            assert_close([float(row["median_cm"]), float(row["q25_cm"]), float(row["q75_cm"])], vals_exp, 4)
        else:
            assert row["table"] == "Table_IX"
            n_exp, s_exp, z_exp, c_exp = t9_recomp[key]
            assert int(row["readings_n"]) == n_exp
            assert_close([float(row["median_cm"]), float(row["q25_cm"]), float(row["q75_cm"])], s_exp, 4)
            assert_close([float(row["abs_error_over_scale_median"]), float(row["abs_error_over_scale_p95"])], z_exp, 4)
            assert_close([float(row["coverage_1x_pct"]), float(row["coverage_1p96x_pct"])], c_exp, 2)
    assert len(seen_emp) == 30


# ---------------------------------------------------------------------------
# Group 8: Table X / Fig. 8 — Ablations, axial matching audit & sensitivity
# ---------------------------------------------------------------------------
def check_table10_ablation_sensitivity() -> None:
    d_prim = load_json("mine_primary_benchmark")
    d_aux = load_json("corridor_and_safeguards")
    d_vd = load_json("vertical_drift_sweep")
    tb = load_json("tim_comparison_and_error_bands")
    mu = mc.decode_npz(tb["artifacts"], tb["empirical_error_arrays"]["mine_level2"])

    ab = d_aux["ablation_fig8"]
    s10 = ab["panel_a_seg10_stretch_median_rmse_cm"]
    assert_close([s10["noalign"]["4%"], s10["nohp"]["4%"], s10["full"]["4%"]], [20.6, 1.8, 1.3], 1)
    s02 = ab["panel_b_seg02_drift_median_rmse_cm"]
    for key, (lo, hi) in (("full", (1.2, 1.9)), ("nowarp", (2.3, 4.6)), ("alignbare", (5.0, 6.5))):
        vals = list(s02[key].values())
        assert_close([min(vals), max(vals)], [lo, hi], 1)

    # Recompute 4% axial stretch global scale deviation directly from the 30 primary st4 case scales
    st4_scales = np.array([float(c["scale"]) for c in d_prim["cases"] if c["arm"] == "st4"], float)
    assert st4_scales.size == 30
    gse_from_prim = 100.0 * np.abs(1.04 * st4_scales - 1.0)
    gse = np.asarray(mu["global_scale_err_pct"], float)
    assert gse.size == 30 and np.all(gse > 0)
    np.testing.assert_allclose(np.sort(gse_from_prim), np.sort(gse), rtol=0, atol=1e-4)
    assert_close([float(np.median(gse_from_prim)), float(np.max(gse_from_prim))], [0.2, 0.7], 1)
    ax_aud = tb["auxiliary_checks"]["axial_scale_and_matching_audit"]
    assert ax_aud["n_cases"] == 30 and ax_aud["n_level2_observations"] == 2300
    assert_close([ax_aud["stationwise_longitudinal_err_median_m"], ax_aud["stationwise_longitudinal_err_p95_m"]], [0.08, 0.39], 2)

    # Fig. 8c 1-10 cm vertical drift sweep (54 cases on Segments 01, 08, 10 from the 75-case archive)
    assert len(d_vd["cases"]) == 75
    assert len([c for c in d_vd["cases"] if (c["level"] or 1) == 1]) == 30
    csda_1_10, refit_1_10, l2_pcts = [], [], []
    for lv in (1, 2, 4, 6, 8, 10):
        sub = [c for c in d_vd["cases"] if (c["level"] or 1) == lv and c["segment"] in ("01", "08", "10")]
        assert len(sub) == 9
        t1_tot = win_tot = 0
        case_csda, case_refit = [], []
        for c in sub:
            s = mc.physical_axis(c)[0]
            w0, w1 = c["window_m"]
            interior, _, gate, _ = mc.level1_masks(c, c["csda_cm"])
            wmask = interior & (s >= w0) & (s <= w1)
            t1_tot += int((wmask & gate).sum())
            win_tot += int(wmask.sum())
            u_un = mc.decode_npz(d_vd["artifacts"], c["cells"]["unshared_fair"])
            u_rf = mc.decode_npz(d_vd["artifacts"], c["cells"]["axial_refit"])
            u_pz = mc.decode_npz(d_vd["artifacts"], c["cells"]["axial_refit_plus_zdrift"])
            s_un = mc.project_section_centres(u_un, c, u_un["sg"])
            s_rf = mc.project_section_centres(u_rf, c, u_rf["sg"])
            s_pz = mc.project_section_centres(u_pz, c, u_pz["sg"])
            gz = 100.0 * np.asarray(c["gauge_dz_m"], float)
            ch_c, ch_r = [], []
            for ch, sign in zip(mc.CHANNELS, (0, -1, 1)):
                tr = mc.injected_truth(c, s, ch)
                yc = np.asarray(c["csda_cm"][ch], float)
                yun = mc.nearest_station(s, s_un, 100.0 * u_un[f"m3c2_{ch}"])
                yrf = mc.nearest_station(s, s_rf, 100.0 * u_rf[f"m3c2_{ch}"])
                ypz = mc.nearest_station(s, s_pz, 100.0 * u_pz[f"m3c2_{ch}"])
                yout = yrf + sign * gz if sign else yrf
                joint = wmask & np.isfinite(yc) & np.isfinite(yun) & np.isfinite(yrf) & np.isfinite(ypz) & np.isfinite(yout)
                if joint.sum() >= 2:
                    ch_c.append(float(np.sqrt(np.mean((yc[joint] - tr[joint]) ** 2))))
                    ch_r.append(float(np.sqrt(np.mean((yrf[joint] - tr[joint]) ** 2))))
            case_csda.append(float(np.median(ch_c)))
            case_refit.append(float(np.median(ch_r)))
        csda_1_10.append(float(np.median(case_csda)))
        refit_1_10.append(float(np.median(case_refit)))
        l2_pcts.append(100.0 * t1_tot / win_tot)
    assert_close([refit_1_10[0], csda_1_10[0]], [1.2, 1.4], 1)
    assert_close([min(csda_1_10), max(csda_1_10)], [1.2, 1.5], 1)
    assert_close(refit_1_10[-1], 9.0, 1)
    assert_close([l2_pcts[0], l2_pcts[-1]], [86.2, 57.1], 1)

    # Table X individual parameter sweep checks — directly recomputed from Seed-1 sensitivity_profiles
    hp = tb["auxiliary_checks"]["high_pass_two_wall_rmse_cm"]
    assert_close([hp["off"], hp["window_9m"]], [2.8, 2.3], 1)
    s1_cases = {c["segment"]: c for c in d_prim["cases"] if c["arm"] == "st4" and c["seed"] == 1}
    assert len(s1_cases) == 10
    t10 = {}
    t10_cl = {}
    for row in d_prim["results"]["table5"]:
        st = row["setting"]
        profs = d_prim["sensitivity_profiles"][st]
        assert len(profs) == 10
        rmses_30, rmses_cl = [], []
        for seg, prof in profs.items():
            c = s1_cases[seg]
            line = np.asarray(prof["polyline_s_xyz"], float)
            q = (line[:, 1:] - np.asarray(c["sim_frame"]["centre"], float)) @ np.asarray(c["sim_frame"]["axis"], float)
            s_phys = np.interp(prof["native_s"], line[:, 0], q, left=np.nan, right=np.nan)
            w0, w1 = c["window_m"]
            wmask = (~np.asarray(prof["edge"], bool)) & (s_phys >= w0) & (s_phys <= w1)
            for ch in mc.CHANNELS:
                tr = mc.injected_truth(c, s_phys, ch)
                y = np.asarray([np.nan if v is None else v for v in prof["csda_cm"][ch]], float)
                m = wmask & np.isfinite(y)
                assert m.sum() >= 12
                val = float(np.sqrt(np.mean((y[m] - tr[m]) ** 2)))
                rmses_30.append(val)
                if ch == "closure_h":
                    rmses_cl.append(val)
        med30, medcl = float(np.median(rmses_30)), float(np.median(rmses_cl))
        assert np.isclose(med30, row["all30_median_own_rmse_cm"], rtol=0, atol=1e-6)
        assert np.isclose(medcl, row["closure10_median_rmse_cm"], rtol=0, atol=1e-6)
        t10[st] = med30
        t10_cl[st] = medcl
    assert len(t10) == 22
    assert_close([t10_cl["hp_0"], t10_cl["default"]], [2.8, 2.3], 1)
    param_groups = [
        (["default", "station_0.25", "station_0.75", "station_1.00"], (1.3, 1.6)),
        (["default", "hp_0", "hp_5", "hp_13", "hp_15", "hp_17", "hp_21"], (1.4, 1.7)),
        (["default", "band_0.02", "band_0.08", "band_0.12"], (1.4, 1.4)),
        (["default", "warp_0.0", "warp_0.3", "warp_0.9", "warp_1.2"], (1.4, 2.0)),
        (["default", "driftwin_8", "driftwin_12", "driftwin_18", "driftwin_24", "driftwin_30"], (1.3, 1.4)),
    ]
    for keys, (lo, hi) in param_groups:
        vals = [t10[k] for k in keys]
        assert_close([min(vals), max(vals)], [lo, hi], 1)
    assert_close(t10["warp_0.0"], 2.0, 1)

    ladder = d_aux["length_ladder"]
    assert [r["length_m"] for r in ladder[1:]] == [50, 75, 100, 125, 150, 175, 196]
    c50 = [r["median_rmse_cm"] for r in ladder[1:]]
    assert_close([min(c50), max(c50)], [0.7, 1.0], 1)

    fs = tb["auxiliary_checks"]["flatslip"]
    assert_close([fs["median_csda_in_cm"], fs["median_csda_out_cm"]], [0.7, 1.0], 1)
    assert_close([fs["median_m3c2_in_cm"], fs["median_m3c2_out_cm"]], [5.1, 6.9], 1)
    assert_close([fs["median_locicp_in_cm"], fs["median_locicp_out_cm"]], [4.2, 6.0], 1)


# ---------------------------------------------------------------------------
# Group 9: Tables XI & XII / Fig. 9 — Repeated 95.5 m corridor scans
# ---------------------------------------------------------------------------
def check_tables11_12_corridor() -> None:
    d_corr = load_json("corridor_and_safeguards")["corridor"]
    tb = load_json("tim_comparison_and_error_bands")
    assert_close([d_corr["length_m"], d_corr["width_m"]], [95.5, 2.2], 1)

    # Recompute 9-pair corridor detection counts directly from the per-pair records
    all9_pairs = d_corr["all9_pairs_csda"]["pairs"]
    assert len(all9_pairs) == 9
    b1_det = b2_det = fix_det = 0
    for pk, pr in all9_pairs.items():
        d1 = bool(pr["band1_detected"])
        d2 = bool(pr["band2_detected"])
        assert d1 == (float(pr["band1_7_4cm_max_win_cm"]) > float(pr["loo_p95_cm"]))
        assert d2 == (float(pr["band2_14_8cm_max_win_cm"]) > float(pr["loo_p95_cm"]))
        b1_det += int(d1)
        b2_det += int(d2)
        if pk in CORRIDOR_FIXED_3:
            fix_det += int(d1) + int(d2)
    assert (b1_det, b2_det, b1_det + b2_det, fix_det) == (6, 9, 15, 6)

    rows18 = load_csv("corridor_18measurements")
    assert len(rows18) == 18
    assert len({(r["pair"], r["panel_id"]) for r in rows18}) == 18
    for r in rows18:
        if r["panel_id"] == "1":
            assert r["installation_type"] == "unilateral" and float(r["reference_cm"]) == 7.4
        else:
            assert r["panel_id"] == "2" and r["installation_type"] == "bilateral" and float(r["reference_cm"]) == 14.8
        assert (r["is_fixed_reference_b2"] == "true") == r["pair"].startswith("b2_")
    expected_t11 = [
        ("CSDA_cm",                (3.3, 4.3, 2.3, 1.1)),
        ("Standard_M3C2_cm",       (1.9, 3.4, 0.5, 0.9)),
        ("GICP_M3C2_cm",           (1.8, 3.2, 0.4, 0.9)),
        ("GRAM_rigid_M3C2_cm",     (2.3, 4.2, 0.5, 1.9)),
        ("GRAM_similarity_M3C2_cm",(2.4, 4.1, 0.7, 2.0)),
        ("Local_ICP_M3C2_cm",      (1.8, 3.0, 0.5, 0.5)),
    ]
    for col, exp in expected_t11:
        mads = []
        for pred in (
            lambda r: True,
            lambda r: r["installation_type"] == "unilateral",
            lambda r: r["installation_type"] == "bilateral",
            lambda r: r["is_fixed_reference_b2"] == "true",
        ):
            errs = [abs(float(r[col]) - float(r["reference_cm"])) for r in rows18 if pred(r)]
            mads.append(float(np.mean(errs)))
        assert_close(mads, exp, 1)

    whole_mad = float(np.mean([abs(float(r["CSDA_whole_wall_only_cm"]) - float(r["reference_cm"])) for r in rows18]))
    assert_close(whole_mad, 4.0, 1)
    ref_mads = [
        float(np.mean([abs(float(r["CSDA_cm"]) - float(r["reference_cm"])) for r in rows18 if r["pair"].startswith(f"b{k}_")]))
        for k in (1, 2, 3)
    ]
    assert_close([min(ref_mads), max(ref_mads)], [1.1, 5.1], 1)

    rf_rows = load_csv("corridor_roof_floor_rmse")
    assert len(rf_rows) == 132
    assert len({(r["evaluation_group"], r["pair"], r["measurand"], r["method"]) for r in rf_rows}) == 132
    for r in rf_rows:
        n_r = int(r["common_stations_n"])
        assert n_r > 0
        assert_close(float(r["rmse_cm"]), math.sqrt(float(r["sse_cm2"]) / n_r), 3)

    def pooled_rf(group: str, method: str, meas: str | None = None):
        sub = [r for r in rf_rows if r["evaluation_group"] == group and r["method"] == method and (meas is None or r["measurand"] == meas)]
        tot_n = sum(int(r["common_stations_n"]) for r in sub)
        tot_sse = sum(float(r["sse_cm2"]) for r in sub)
        return tot_n, math.sqrt(tot_sse / tot_n)

    n9_sag, _ = pooled_rf("nine_scan_pairs_5methods", "CSDA", "sag")
    n9_all, _ = pooled_rf("nine_scan_pairs_5methods", "CSDA", None)
    assert n9_sag == 1309 and n9_all == 2618

    expected_t12_9 = [
        ("CSDA",                   (0.7, 1.9, 1.4)),
        ("Standard M3C2",          (3.1, 3.6, 3.3)),
        ("GICP + M3C2",            (3.3, 4.1, 3.7)),
        ("GRAM rigid + M3C2",      (3.0, 3.5, 3.3)),
        ("GRAM similarity + M3C2", (3.0, 3.4, 3.2)),
    ]
    for m, exp in expected_t12_9:
        _, r_sag = pooled_rf("nine_scan_pairs_5methods", m, "sag")
        _, r_hv = pooled_rf("nine_scan_pairs_5methods", m, "heave")
        _, r_all = pooled_rf("nine_scan_pairs_5methods", m, None)
        assert_close([r_sag, r_hv, r_all], exp, 1)

    c9 = {(r["pair"], r["measurand"], r["method"]): float(r["rmse_cm"]) for r in rf_rows if r["evaluation_group"] == "nine_scan_pairs_5methods"}
    pairs9 = sorted({r["pair"] for r in rf_rows if r["evaluation_group"] == "nine_scan_pairs_5methods"})
    assert sum(c9[p, ch, "CSDA"] < c9[p, ch, "Standard M3C2"] for p in pairs9 for ch in ("sag", "heave")) == 18

    n3_all, _ = pooled_rf("fixed_reference_3pairs_7methods", "CSDA", None)
    assert n3_all == 882
    expected_t12_3 = [
        ("CSDA", 1.4), ("Standard M3C2", 3.2), ("GICP + M3C2", 3.6),
        ("GRAM rigid + M3C2", 3.1), ("GRAM similarity + M3C2", 3.1),
        ("Local ICP + M3C2", 1.6), ("2-D section ICP", 1.1),
    ]
    for m, exp in expected_t12_3:
        _, r_all = pooled_rf("fixed_reference_3pairs_7methods", m, None)
        assert_close(r_all, exp, 1)

    # Near-panel station observations (27 stations per panel = 54 total = 108 scalar readings)
    np_recs = [r for r in tb["corridor_near_panel_roof_floor"] if r["CSDA_cm"] is not None and r["Standard_M3C2_cm"] is not None]
    p1_st = {(r["pair"], r["station"]) for r in np_recs if r["panel_id"] == 1}
    p2_st = {(r["pair"], r["station"]) for r in np_recs if r["panel_id"] == 2}
    assert len(p1_st) == 27 and len(p2_st) == 27 and len(np_recs) == 108
    c_e = np.array([r["CSDA_cm"] for r in np_recs], float)
    b_e = np.array([r["Standard_M3C2_cm"] for r in np_recs], float)
    assert_close([float(np.sqrt(np.mean(c_e**2))), float(np.sqrt(np.mean(b_e**2)))], [1.4, 3.0], 1)

    common = d_corr["common_station_rows"]
    assert len(common) == 378
    for m, exp_nat in (("CSDA", 14), ("Standard M3C2", 36)):
        p_map = d_corr["pairs_by_method"][m]
        nat = sum(r["window_abs_cm"][m] > p_map[r["pair"]]["loo_p95_cm"] for r in common)
        assert nat == exp_nat


# ---------------------------------------------------------------------------
# Group 10: Fig. 10a-b / Section V-H — Applicability limits & runtime
# ---------------------------------------------------------------------------
def check_applicability_and_runtime() -> None:
    d_aux = load_json("corridor_and_safeguards")
    tb = load_json("tim_comparison_and_error_bands")

    ax = d_aux["axial_abstention"]
    expected_levels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]
    for seg_k, first_abstain in (("seg01", 11), ("seg10", 12), ("seg02", 13)):
        recs_ax = ax[seg_k]
        assert len(recs_ax) == 15
        assert [int(r["injected_stretch_pct"]) for r in recs_ax] == expected_levels
        triggered = []
        for r in recs_ax:
            pct = int(r["injected_stretch_pct"])
            est_s = float(r["estimated_scale"])
            flag = bool(r["global_abstain_triggered"])
            assert flag == (abs(est_s - 1.0) > 0.10)
            assert flag == (pct >= first_abstain)
            if flag:
                triggered.append(pct)
        assert triggered and min(triggered) == first_abstain

    # Fig. 10b severe occlusion warnings: check actual occlusion fractions (61.2%-74.0%) and retained readings (32.9%-67.0%)
    occ = list(d_aux["occlusion"].values())
    alerted = [r for r in occ if r["alert_triggered"]]
    assert len(alerted) == 6
    occ_pcts = [100.0 * float(r["true_occl_frac"]) for r in alerted]
    assert_close([min(occ_pcts), max(occ_pcts)], [61.2, 74.0], 1)
    recs = [float(r["recovery_pct"]) for r in alerted]
    assert_close([min(recs), max(recs)], [32.9, 67.0], 1)

    lw = d_aux["long_wave"]
    assert_close([lw["hv8_01"]["peak_heave_cm"], lw["hv15_01"]["peak_heave_cm"]], [5.3, 11.2], 1)
    assert_close([lw["hv8_01"]["peak_closure_v_cm"], lw["hv15_01"]["peak_closure_v_cm"]], [7.6, 11.6], 1)

    for name, rec in d_aux["profile_shape"].items():
        if name.startswith("Trapezoidal"):
            assert_close(rec["wall_convergence_bias_under_3cm_3cm_drift_cm"], -1.0, 1)
        else:
            assert rec["wall_convergence_bias_under_3cm_3cm_drift_cm"] == 0
    roll = tb["auxiliary_checks"]["roll_edge_deviation_halfwidth_2p6m"]
    assert_close(roll["edge_vertical_deviation_cm_range"], [0.5, 1.4], 1)

    rt = load_csv("runtime_benchmarks")
    assert len(rt) == 3
    for r in rt:
        u_s, a_s, tot_s = float(r["upstream_align_s"]), float(r["section_attribution_s"]), float(r["solver_total_s"])
        L_m, p100 = float(r["effective_length_m"]), float(r["per_100m_s"])
        assert L_m > 0 and float(r["wall_total_s"]) >= tot_s
        assert_close(u_s + a_s, tot_s, 2)
        assert_close(100.0 * tot_s / L_m, p100, 2)
    totals = [float(r["solver_total_s"]) for r in rt]
    per100 = [float(r["per_100m_s"]) for r in rt]
    mems = [float(r["peak_memory_mb"]) for r in rt]
    assert_close(totals, [84.0, 41.0, 272.0], 0)
    assert_close([min(per100), max(per100)], [87.0, 144.0], 0)
    assert_close([min(mems), max(mems)], [449.0, 739.0], 0)


def main() -> int:
    checks = [
        ("Table I / Fig. 6       Reference-wall repeat scans & spatial correlation", check_table1_wall_calibration),
        ("Table II               5-method primary comparison & bootstrap CIs", check_table2_primary_5methods),
        ("Table III / Fig. 7     7-config extended comparison & 513-zone detection", check_table3_extended_7configs),
        ("Tables IV & V          Roof-to-floor convergence & Level-II separation", check_tables4_5_roof_floor_convergence),
        ("Tables VI & VII        10-config CSDA axial/vertical sharing & CIs", check_tables6_7_sharing_10configs),
        ("Sec. V-C / Fig. 10c    30-pair equipment relocation & arrival/departure", check_equipment_relocation),
        ("Tables VIII & IX       Empirical error scale s_split & band coverage", check_tables8_9_empirical_error_bands),
        ("Table X / Fig. 8       Ablations, axial audit, drift sweep & sensitivity", check_table10_ablation_sensitivity),
        ("Tables XI & XII / F9   95.5 m corridor 9-pair panels & roof/floor RMSE", check_tables11_12_corridor),
        ("Fig. 10a-b / Sec. V-H  Applicability limits, drift bounds & runtime", check_applicability_and_runtime),
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=[fn.__name__ for _, fn in checks])
    selected = parser.parse_args().group
    if selected:
        checks = [(title, fn) for title, fn in checks if fn.__name__ == selected]

    failures = 0
    for title, fn in checks:
        try:
            fn()
        except (AssertionError, ArithmeticError, LookupError, ValueError, TypeError, OSError) as exc:
            print(f"FAIL  {title}\n      {exc}")
            failures += 1
        else:
            print(f"PASS  {title}")
    print(f"{len(checks) - failures}/{len(checks)} verification groups passed.")
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
