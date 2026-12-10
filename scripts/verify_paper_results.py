"""Verify Tables I-VII and Figs. 6-10 of the IEEE TIM manuscript from benchmark JSON records and CSV tables."""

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

DATA = Path(os.environ.get("BENCHMARK_DIR", Path(__file__).resolve().parents[1] / "data" / "benchmarks"))
SHOWCASE = ("01", "08", "10", "04", "09")
CORRIDOR_PAIRS = ("b2_c1", "b2_c2", "b2_c3")
CORRIDOR_PAIRS_9 = ("b1_b2", "b1_b3", "b2_b3", "b2_c1", "b2_c2", "b2_c3", "c1_c2", "c1_c3", "c2_c3")


@lru_cache(maxsize=None)
def load_json(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def assert_close(actual, expected, digits: int) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.5 * 10**-digits + 1e-12)


def unpack_primary_profiles(case: dict, artifacts: dict[str, str], tim_bundle: dict) -> dict[str, dict]:
    s_csda = mc.physical_axis(case)[0]
    csda = dict(s=s_csda, **case["csda_cm"])
    u = mc.decode_npz(artifacts, case["cells"]["unshared_fair"])
    assert bool(u["coarse"]) and float(u["fpfh_fitness"]) > 0 and float(u["axial_scale"]) == 1.0
    np.testing.assert_array_equal(u["T1"], u["T2"])
    s_ref = mc.project_section_centres(u, case, u["sg"])
    sf = mc.decode_npz(artifacts, case["secfit"])
    np.testing.assert_array_equal(sf["sg"], u["sg"])
    zn = mc.decode_npz(tim_bundle["artifacts"], tim_bundle["mine_new_methods"][f"{case['arm']}_{case['segment']}_s{case['seed']}"])
    s_nw = mc.project_section_centres(zn, case, zn["sg"])
    out = {"CSDA": csda}
    for m, pfx in mc.NEW_PREFIX.items():
        out[m] = dict(s=s_nw, **{ch: 100.0 * zn[f"{pfx}_{ch}"] for ch in mc.CHANNELS})
    for m, pfx in mc.PREFIX.items():
        out[m] = dict(s=s_ref, **{ch: 100.0 * u[f"{pfx}_{ch}"] for ch in mc.CHANNELS})
    out["SecFit"] = dict(
        s=mc.project_section_centres(u, case, sf["sg"]),
        **{ch: 100.0 * sf[ch] for ch in mc.CHANNELS},
    )
    return out


def score_case_rows(case: dict, profiles: dict[str, dict], sharing: bool = False, level2_screen: bool = False) -> list[dict]:
    s = np.asarray(profiles["CSDA"]["s"], float)
    interior, _, tier2, _ = mc.level1_masks(case, profiles["CSDA"])
    w0, w1 = case["window_m"]
    prof_use = dict(profiles)
    if level2_screen:
        prof_use["CSDA"] = {
            "s": s,
            "closure_h": np.asarray(profiles["CSDA"]["closure_h"], float),
            "heave": np.where(tier2, np.asarray(profiles["CSDA"]["heave"], float), np.nan),
            "sag": np.where(tier2, np.asarray(profiles["CSDA"]["sag"], float), np.nan),
        }
    rows = []
    for ch in mc.CHANNELS:
        obs = {m: mc.nearest_station(s, p["s"], p[ch]) for m, p in prof_use.items()}
        truth = mc.injected_truth(case, s, ch)
        domains = (("window", interior & (s >= w0) & (s <= w1)),) if (sharing or level2_screen) else (
            ("window", interior & (s >= w0) & (s <= w1)),
            ("whole", interior & np.isfinite(s)),
        )
        if sharing:
            scopes = {"own": tuple(prof_use), "common4": mc.FOUR_METHODS, "tier1": mc.FOUR_METHODS}
        else:
            scopes = {"own": tuple(prof_use), "common7": mc.ALL_METHODS}
        for dom, mask in domains:
            for sup, group in scopes.items():
                shared = mask.copy()
                if sup != "own":
                    shared &= np.logical_and.reduce([np.isfinite(obs[m]) for m in group])
                if sup == "tier1":
                    shared &= tier2
                for m in group:
                    if sharing and sup == "own" and m != "CSDA":
                        ss = np.asarray(prof_use[m]["s"], float)
                        yy = np.asarray(prof_use[m][ch], float)
                        ok = (ss >= w0) & (ss <= w1) & np.isfinite(yy)
                        err = (yy - mc.injected_truth(case, ss, ch))[ok]
                    else:
                        ok = shared & np.isfinite(obs[m])
                        err = (obs[m] - truth)[ok]
                    rows.append(dict(
                        domain=dom, support=sup, channel=ch, method=m,
                        segment=case["segment"], seed=case["seed"],
                        n=int(err.size), sse_cm2=float(err @ err),
                    ))
    return rows


def check_calibration() -> None:
    d = load_json("corridor_and_safeguards")
    cal = d["calibration"]
    expected = [
        (1.18, -0.73, 1.38, 1.86, 9.3),
        (1.40, -1.13, 1.91, 2.35, 16.1),
        (1.77, -1.46, 1.61, 2.56, 9.7),
    ]
    for key, ref in zip(("static-step", "step-fast", "static-fast"), expected):
        r = cal["motion_pairs"][key]
        n = r["valid_n"]
        var = r["distance_sq_sum_m2"] / n - (r["distance_sum_m"] / n) ** 2
        reg = math.sqrt(r["registration_sum_sq_m2"] / r["registration_inliers"])
        assert_close(
            [100.0 * reg, 1000.0 * np.mean(r["distance_middle_m"]), 100.0 * math.sqrt(var), 100.0 * np.mean(r["lod_middle_m"])],
            ref[:4],
            2,
        )
        assert_close(100.0 * r["significant_n"] / n, ref[4], 1)
    acf = cal["spatial_correlation"]
    first = int(np.flatnonzero(np.asarray(acf["corr"]) <= math.exp(-1))[0])
    assert_close([acf["r_m"][first], 100.0 * cal["point_scatter_m"], 100.0 * cal["waviness_m"]], [0.25, 1.88, 0.89], 2)
    cpd = d["cpd_reference"]
    assert_close([cpd["beta"], cpd["lmd"], cpd["axial_m"], cpd["stable"]], [8, 8, 2.84, 7.55], 2)
    assert_close(100.0 * cpd["ret"], 39.9, 1)


def check_mine_accuracy() -> None:
    d = load_json("mine_primary_benchmark")
    tb = load_json("tim_7methods_and_uncertainty")
    assert len(d["cases"]) == 120
    st4 = [c for c in d["cases"] if c["arm"] == "st4"]
    assert len(st4) == 30

    rows_un, rows_l2 = [], []
    cov_un = {m: [0, 0] for m in mc.ALL_METHODS}
    cov_l2_csda = [0, 0]
    for c in st4:
        pr = unpack_primary_profiles(c, d["artifacts"], tb)
        s_csda = pr["CSDA"]["s"]
        w0, w1 = c["window_m"]
        interior, _, tier2, _ = mc.level1_masks(c, pr["CSDA"])
        wmask = interior & (s_csda >= w0) & (s_csda <= w1)
        for ch in mc.CHANNELS:
            for m in mc.ALL_METHODS:
                y = mc.nearest_station(s_csda, pr[m]["s"], pr[m][ch])
                cov_un[m][0] += int((wmask & np.isfinite(y)).sum())
                cov_un[m][1] += int(wmask.sum())
            y_csda = np.asarray(pr["CSDA"][ch], float)
            y_l2 = y_csda if ch == "closure_h" else np.where(tier2, y_csda, np.nan)
            cov_l2_csda[0] += int((wmask & np.isfinite(y_l2)).sum())
            cov_l2_csda[1] += int(wmask.sum())
        rows_un.extend(score_case_rows(c, pr, sharing=False, level2_screen=False))
        rows_l2.extend(score_case_rows(c, pr, sharing=False, level2_screen=True))

    items_un = mc.summarize_three_seed(rows_un)
    items_l2 = mc.summarize_three_seed(rows_l2)

    s_own = mc.compare_items(items_un, "window", "own", segments=SHOWCASE)
    s_com = mc.compare_items(items_un, "window", "common7", segments=SHOWCASE)
    w_own = mc.compare_items(items_un, "window", "own")
    w_com = mc.compare_items(items_un, "window", "common7")
    l2_own = mc.compare_items(items_l2, "window", "own")
    l2_com = mc.compare_items(items_l2, "window", "common7")
    a_own = mc.compare_items(items_un, "whole", "own")
    a_com = mc.compare_items(items_un, "whole", "common7")

    assert_close([s_own["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.31, 5.88, 5.26, 6.06, 6.05, 5.24, 5.40], 2)
    assert_close([s_com["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.35, 4.33, 3.16, 3.86, 3.87, 3.24, 4.14], 2)
    assert_close([w_own["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.41, 5.38, 4.97, 6.24, 6.23, 4.64, 8.56], 2)
    assert_close([w_com["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.58, 4.46, 4.38, 4.76, 4.78, 3.77, 4.93], 2)
    assert_close([l2_own["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.16, 5.38, 4.97, 6.24, 6.23, 4.64, 8.56], 2)
    assert_close([l2_com["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.20, 3.50, 3.49, 4.70, 4.72, 3.45, 5.02], 2)
    assert_close([a_own["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.39, 4.70, 4.40, 5.80, 5.81, 4.28, 8.96], 2)
    assert_close([a_com["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.31, 4.21, 3.29, 5.37, 5.36, 3.66, 6.40], 2)

    assert w_own["strict_leads"] == [29, 30] and w_com["strict_leads"] == [22, 24]
    assert l2_own["strict_leads"] == [30, 30] and l2_com["strict_leads"] == [23, 24]

    # Common-station counts across the 24 evaluable combinations (invariant up to min_n = 10)
    eval_un = {(r["segment"], r["channel"]) for r in items_un if r["domain"] == "window" and r["support"] == "common7" and r["method"] == "CSDA" and r["rmse_cm"] is not None}
    eval_l2 = {(r["segment"], r["channel"]) for r in items_l2 if r["domain"] == "window" and r["support"] == "common7" and r["method"] == "CSDA" and r["rmse_cm"] is not None}
    un_c7_n = [r["n"] for r in rows_un if r["domain"] == "window" and r["support"] == "common7" and r["method"] == "CSDA" and (r["segment"], r["channel"]) in eval_un]
    l2_c7_n = [r["n"] for r in rows_l2 if r["domain"] == "window" and r["support"] == "common7" and r["method"] == "CSDA" and (r["segment"], r["channel"]) in eval_l2]
    assert len(eval_un) == 24 and len(eval_l2) == 24 and min(un_c7_n) >= 40 and min(l2_c7_n) >= 10

    # Valid output coverage in 60 m windows
    assert_close([100.0 * cov_un[m][0] / cov_un[m][1] for m in mc.ALL_METHODS], [93.4, 99.8, 99.4, 99.8, 99.8, 99.9, 67.1], 1)
    assert_close(100.0 * cov_l2_csda[0] / cov_l2_csda[1], 75.3, 1)

    # Level-II heave & sag medians after screening
    l2_heave = mc.compare_items(items_l2, "window", "own", channel="heave")
    l2_sag = mc.compare_items(items_l2, "window", "own", channel="sag")
    assert_close([l2_heave["median_rmse_cm"]["CSDA"], l2_sag["median_rmse_cm"]["CSDA"]], [1.09, 0.90], 2)

    # Auxiliary fairness checks (10/25 m local-ICP blocks & translation-locked 2-D section ICP)
    fs = tb["auxiliary_checks"]["fairness_sensitivity"]
    assert_close([fs["local_icp_block_sweep"]["block_10m_own_rmse_cm"], fs["local_icp_block_sweep"]["block_25m_own_rmse_cm"]], [4.88, 6.28], 2)
    assert_close(fs["secicp2d_translation_locked"]["st4_own_rmse_cm"], 5.35, 2)

    # Cross-check all 210 rows in mine_accuracy_30items.csv
    csv_rows = load_csv("mine_accuracy_30items")
    assert len(csv_rows) == 210
    seed_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"], r["seed"]): r for r in rows_un}
    item_un_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"]): r["rmse_cm"] for r in items_un}
    item_l2_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"]): r["rmse_cm"] for r in items_l2}
    for row in csv_rows:
        seg = row["segment"].split()[-1]
        for sup in ("own", "common7"):
            for sd in (1, 2, 3):
                rec = seed_idx["window", sup, seg, row["channel"], row["method"], sd]
                assert int(row[f"seed{sd}_{sup}_n"]) == rec["n"]
                rval = mc.row_rmse(rec)
                if rval is None:
                    assert row[f"seed{sd}_{sup}_cm"] == ""
                else:
                    assert_close(float(row[f"seed{sd}_{sup}_cm"]), rval, 4)
        for col, idx_map, dom, sup in (
            ("three_seed_window_own_cm", item_un_idx, "window", "own"),
            ("three_seed_window_level2_own_cm", item_l2_idx, "window", "own"),
            ("three_seed_whole_own_cm", item_un_idx, "whole", "own"),
            ("three_seed_window_common7_cm", item_un_idx, "window", "common7"),
            ("three_seed_window_level2_common7_cm", item_l2_idx, "window", "common7"),
            ("three_seed_whole_common7_cm", item_un_idx, "whole", "common7"),
        ):
            val = idx_map[dom, sup, seg, row["channel"], row["method"]]
            if val is None:
                assert row[col] == ""
            else:
                assert_close(float(row[col]), val, 3)


def check_mine_detection() -> None:
    d = load_json("mine_primary_benchmark")
    tb = load_json("tim_7methods_and_uncertainty")
    artifacts = d["artifacts"]
    profiles = []
    for c in d["cases"]:
        pr = unpack_primary_profiles(c, artifacts, tb)
        _, q, s_nat = mc.physical_axis(c)
        q_ord, s_ord = (q[::-1], s_nat[::-1]) if q[-1] < q[0] else (q, s_nat)
        csda_locs = np.interp([b["centre_m"] for b in c["bands"]], q_ord, s_ord, left=np.nan, right=np.nan)
        zn = mc.decode_npz(tb["artifacts"], tb["mine_new_methods"][f"{c['arm']}_{c['segment']}_s{c['seed']}"])
        interior_nw = ~np.asarray(zn["edge_mask"], bool)
        for m, p in pr.items():
            locs = csda_locs if m == "CSDA" else [b["centre_m"] for b in c["bands"]]
            signed = np.asarray(p["closure_h"], float)
            if m in mc.NEW_PREFIX:
                signed = np.where(interior_nw, signed, np.nan)
            profiles.append(dict(
                method=m, arm=c["arm"], tag=c["segment"], seed=c["seed"],
                s=np.asarray(c["native_s"] if m == "CSDA" else p["s"], float),
                signed_cm=signed,
                abs_cm=np.abs(signed),
                bands=[(b["closure_h"], float(x)) for b, x in zip(c["bands"], locs)],
            ))

    rng = np.random.default_rng(d["bootstrap_seed"])
    known_expected = {
        "CSDA": (256, 239), "Local ICP+M3C2": (74, 64), "2-D section ICP": (72, 66),
        "Standard M3C2": (59, 51), "M3C2-EP": (57, 50), "C2C+ICP": (49, 43), "SecFit": (27, 24),
    }
    blind_expected = {
        "CSDA": (328, 274), "Local ICP+M3C2": (146, 117), "2-D section ICP": (157, 128),
        "Standard M3C2": (114, 89), "M3C2-EP": (114, 89), "C2C+ICP": (100, 80), "SecFit": (72, 57),
    }
    fp_expected = {
        "CSDA": 4.03, "Local ICP+M3C2": 2.76, "2-D section ICP": 2.94,
        "Standard M3C2": 2.70, "M3C2-EP": 2.73, "C2C+ICP": 2.38, "SecFit": 2.34,
    }
    rec_expected = {
        "CSDA": (83.1, 83.6), "Local ICP+M3C2": (86.6, 68.8), "2-D section ICP": (63.7, 46.3),
        "Standard M3C2": (87.0, 67.6), "M3C2-EP": (87.3, 66.7), "C2C+ICP": (43.5, 32.1), "SecFit": (102.9, 88.5),
    }
    hits25_expected = {
        "CSDA": (31, 34), "Local ICP+M3C2": (21, 23), "2-D section ICP": (23, 25),
        "Standard M3C2": (19, 23), "M3C2-EP": (19, 23), "C2C+ICP": (16, 22), "SecFit": (8, 15),
    }
    thr_expected = {
        "CSDA": 3.29, "Local ICP+M3C2": 14.05, "2-D section ICP": 9.37,
        "Standard M3C2": 16.91, "M3C2-EP": 16.91, "C2C+ICP": 8.78, "SecFit": 21.85,
    }

    for m in mc.ALL_METHODS:
        m_rows = [r for r in profiles if r["method"] == m]
        controls = {}
        for r in m_rows:
            if r["arm"] == "zero":
                w = mc.window_readings(r["s"], r["abs_cm"], r["s"])
                controls[r["tag"], r["seed"]] = w[np.isfinite(w)]

        amps_all, obs_all, khit_all, bhit_all, seg_all = [], [], [], [], []
        zero_rates, thrs = [], []
        for r in m_rows:
            peers = [controls[r["tag"], j] for j in (1, 2, 3) if j != r["seed"]]
            thr = float(np.percentile(np.concatenate(peers), 95)) if all(len(x) for x in peers) else np.nan
            s, w = r["s"], mc.window_readings(r["s"], r["abs_cm"], r["s"])
            peaks = mc.event_peaks(s, w, thr) if (np.isfinite(thr) and np.isfinite(w).any()) else []
            if r["arm"] == "zero":
                if np.isfinite(thr):
                    thrs.append(thr)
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

        amps = np.concatenate(amps_all)
        obs = np.concatenate(obs_all)
        khit = np.concatenate(khit_all)
        bhit = np.concatenate(bhit_all)
        seg = np.concatenate(seg_all)
        ge3 = amps >= 3.0
        b25 = amps == 25.0
        assert (int(khit.sum()), int(khit[ge3].sum())) == known_expected[m], f"{m} known mismatch"
        assert (int(bhit.sum()), int(bhit[ge3].sum())) == blind_expected[m], f"{m} blind mismatch"
        assert (int(khit[b25].sum()), int(bhit[b25].sum())) == hits25_expected[m], f"{m} 25cm mismatch"
        assert_close(float(np.mean(zero_rates)), fp_expected[m], 2)
        assert_close(float(np.median(thrs)), thr_expected[m], 2)
        ratios = 100.0 * obs / amps
        assert_close([float(np.nanmedian(ratios[ge3])), float(np.nanmedian(ratios[b25]))], rec_expected[m], 1)

        levels, ix = np.unique(amps, return_inverse=True)
        trials = np.zeros((10, len(levels)), int)
        hits = np.zeros_like(trials)
        np.add.at(trials, (seg, ix), 1)
        np.add.at(hits, (seg, ix), khit)
        q = mc.probit_quantiles(levels, hits.sum(axis=0, keepdims=True), trials.sum(axis=0, keepdims=True))[0]
        if m == "CSDA":
            assert_close(q, [4.23, 15.75], 2)
            sample = rng.integers(0, 10, size=(d["bootstrap_repetitions"], 10))
            ci = np.percentile(mc.probit_quantiles(levels, hits[sample].sum(1), trials[sample].sum(1)), [2.5, 97.5], axis=0).T
            assert_close(ci[0], [3.24, 5.64], 2)
            assert_close(ci[1], [9.52, 25.83], 2)
        elif m == "2-D section ICP":
            assert_close(q[0], 22.57, 2)
            assert q[1] > 25.0
        else:
            assert q[0] > 25.0 and q[1] > 25.0

    # Direction accuracy, matched-FP recall, and M3C2-EP native directional detection limit
    dir_acc = tb["auxiliary_checks"]["direction_ge3_blind"]
    assert_close(dir_acc["CSDA"]["pct"], 99.3, 1)
    peer_dirs = [v["pct"] for k, v in dir_acc.items() if k != "CSDA"]
    assert_close([min(peer_dirs), max(peer_dirs)], [82.5, 92.1], 1)
    assert d["results"]["detection"]["matched_false_positives"]["CSDA"]["blind_ge3"] == "251/342 (73.4%)"
    fps = tb["auxiliary_checks"]["fp_sweep"]["p97.5"]
    assert_close([fps["zero_fp_per_100m"], fps["blind_ge3cm_pct"]], [2.24, 67.5], 1)
    ep_lod = d["results"]["m3c2ep_native_lod"]
    assert_close([ep_lod["lod95_median_cm"], ep_lod["zero_fp_per_100m_mean"]], [7.68, 8.70], 2)


def check_uncertainty_table3() -> None:
    tb = load_json("tim_7methods_and_uncertainty")
    mu = mc.decode_npz(tb["artifacts"], tb["uncertainty_arrays"]["mine_level2"])
    cu = mc.decode_npz(tb["artifacts"], tb["uncertainty_arrays"]["corridor_level2"])

    # Component medians & Eq. (12) B_split exact component reconstruction on 60 m window Level-II stations
    win = mu["in_window"]
    b_recon = mu["f_occ"] * np.sqrt(
        mu["sigma_sec_cm"] ** 2
        + mu["sigma_fit_cm"] ** 2
        + mu["sigma_int_cm"] ** 2
        + mu["sigma_reg_cm"] ** 2
        + mu["sigma_axial_w_cm"] ** 2
    )
    np.testing.assert_allclose(b_recon, mu["b_split_cm"], rtol=0, atol=1e-4)
    assert_close(float(np.median(mu["sigma_reg_cm"][win])), 3.15, 2)
    assert_close(float(np.median(mu["sigma_sec_cm"][win])), 2.30, 2)
    assert_close(float(np.median(mu["sigma_fit_cm"][win])), 0.33, 2)
    assert_close(float(np.median(mu["sigma_int_cm"][win])), 0.00, 2)
    assert_close(float(np.median(mu["sigma_clos_cm"][win])), 0.21, 2)
    assert_close(float(np.median(mu["sigma_axial_cm"][win])), 0.31, 2)
    assert_close(float(np.percentile(mu["sigma_axial_cm"][win], 95)), 2.58, 2)
    assert_close(float(np.median(mu["sigma_axial_w_cm"][win])), 0.23, 2)
    assert_close(float(np.percentile(mu["sigma_axial_w_cm"][win], 95)), 1.82, 2)
    assert_close(float(np.median(mu["global_scale_err_pct"])), 0.0, 2)

    # Common-mode vertical drift allocation error: 0.5 * |(r - r_true) - (h - h_true)|
    dg = 0.5 * np.abs(mu["signed_err_sag_cm"] - mu["signed_err_heave_cm"])
    in_band = win & ((mu["abs_truth_heave_cm"] > 3.0) | (mu["abs_truth_sag_cm"] > 3.0))
    assert_close([float(np.median(dg[win])), float(np.percentile(dg[win], 95))], [0.36, 1.48], 2)
    assert_close([float(np.median(dg[in_band])), float(np.percentile(dg[in_band], 95))], [0.66, 2.99], 2)

    # Eq. (13) 5-term GUM u_split & Eq. (12) screening bound B_split
    def eval_u(arr_d, neff: float):
        u = arr_d["f_occ"] * np.sqrt(
            (np.pi / (2.0 * neff)) * arr_d["sigma_sec_cm"] ** 2
            + arr_d["sigma_fit_cm"] ** 2
            + arr_d["sigma_int_cm"] ** 2
            + arr_d["sigma_axial_cm"] ** 2
            + arr_d["sigma_clos_cm"] ** 2
        )
        return np.concatenate([u, u])

    u6 = eval_u(mu, 6.0)
    b2 = np.concatenate([mu["b_split_cm"], mu["b_split_cm"]])
    win2 = np.concatenate([win, win])
    seg2 = np.concatenate([mu["segment"], mu["segment"]])
    t2 = np.concatenate([mu["abs_truth_heave_cm"], mu["abs_truth_sag_cm"]])
    e2 = np.concatenate([mu["abs_err_heave_cm"], mu["abs_err_sag_cm"]])

    uc = eval_u(cu, 6.0)
    r3 = np.concatenate([cu["is_reference_3"], cu["is_reference_3"]])
    pid2 = np.concatenate([cu["pair_idx"], cu["pair_idx"]])
    ec = np.concatenate([cu["abs_err_heave_cm"], cu["abs_err_sag_cm"]])

    # Table III 9 rows
    t3_checks = [
        (u6[win2], e2[win2], (4600, 1.65, 1.22, 2.15, 0.313, 1.285, 90.39, 98.54)),
        (u6[win2 & (t2 > 3.0)], e2[win2 & (t2 > 3.0)], (731, 2.14, 1.63, 2.86, 0.634, 2.125, 71.96, 93.84)),
        (u6[win2 & (t2 <= 3.0)], e2[win2 & (t2 <= 3.0)], (3869, 1.55, 1.18, 2.04, 0.274, 1.076, 93.87, 99.43)),
        (u6[t2 > 3.0], e2[t2 > 3.0], (1043, 2.21, 1.71, 2.82, 0.570, 1.899, 75.65, 95.40)),
        (uc[r3], ec[r3], (812, 1.44, 1.21, 1.72, 0.462, 2.039, 77.71, 93.97)),
        (uc, ec, (3850, 1.33, 1.07, 1.70, 0.437, 2.023, 78.03, 94.31)),
        (b2[win2], e2[win2], (4600, 4.15, 3.53, 4.89, 0.121, 0.550, 98.87, 99.91)),
        (b2[win2 & (t2 > 3.0)], e2[win2 & (t2 > 3.0)], (731, 4.18, 3.69, 5.13, 0.318, 1.046, 94.12, 99.59)),
        (b2, e2, (9660, 4.33, 3.57, 5.05, 0.109, 0.461, 99.40, 99.96)),
    ]
    csv_t3 = load_csv("uncertainty_coverage_table3")
    assert len(csv_t3) == 9
    for (sc_arr, err_arr, exp), row in zip(t3_checks, csv_t3):
        z = err_arr / sc_arr
        assert len(sc_arr) == exp[0] == int(row["readings_n"])
        assert_close([np.median(sc_arr), np.percentile(sc_arr, 25), np.percentile(sc_arr, 75)], exp[1:4], 2)
        assert_close([np.median(z), np.percentile(z, 95)], exp[4:6], 3)
        assert_close([100.0 * np.mean(z <= 1.0), 100.0 * np.mean(z <= 1.96)], exp[6:8], 2)
        assert_close([float(row["cov_1x_pct"]), float(row["cov_1p96x_pct"])], exp[6:8], 2)

    # Confirm exactly 4 exceedances of +/-1.96 B_split on 4,600 mine readings, all in Segment 02
    exc_mask = win2 & ((e2 / b2) > 1.96)
    assert int(exc_mask.sum()) == 4 and set(seg2[exc_mask].tolist()) == {2}

    # 10-segment grouped +/-1.96 u_split coverage on |truth| > 3 cm (median 98.3%, IQR 93.7%-100.0%)
    gt3_m = win2 & (t2 > 3.0)
    seg_covs = [100.0 * float(np.mean((e2[gt3_m & (seg2 == s)] / u6[gt3_m & (seg2 == s)]) <= 1.96)) for s in range(1, 11)]
    assert_close([np.median(seg_covs), np.percentile(seg_covs, 25), np.percentile(seg_covs, 75)], [98.3, 93.7, 100.0], 1)

    # N_eff sensitivity in [4, 8]
    u4, u8 = eval_u(mu, 4.0), eval_u(mu, 8.0)
    assert_close([100.0 * np.mean((e2[gt3_m] / u8[gt3_m]) <= 1.96), 100.0 * np.mean((e2[gt3_m] / u4[gt3_m]) <= 1.96)], [92.9, 94.7], 1)
    assert_close([np.median(e2[gt3_m] / u4[gt3_m]), np.median(e2[gt3_m] / u8[gt3_m])], [0.59, 0.66], 2)

    # Per-pair Go2 corridor +/-1.96 u_split coverage across all 15 pairs (median 95.1%, IQR 92.7%-96.1%)
    pair_covs = [100.0 * float(np.mean((ec[pid2 == p] / uc[pid2 == p]) <= 1.96)) for p in range(15)]
    assert_close([np.median(pair_covs), np.percentile(pair_covs, 25), np.percentile(pair_covs, 75)], [95.1, 92.7, 96.1], 1)


def check_sharing_2x2() -> None:
    d = load_json("mine_primary_benchmark")
    st4 = [c for c in d["cases"] if c["arm"] == "st4"]
    arts = d["artifacts"]
    conds = ("unshared_fair", "blind", "axial_refit", "zdrift_only", "axial_refit_plus_zdrift")
    rows_by_cond = {k: [] for k in conds}
    win_n = win_ret = whole_n = whole_ret = 0
    win_pre_max = win_post_max = whole_post_max = 0.0

    for c in st4:
        s_csda = mc.physical_axis(c)[0]
        csda = dict(s=s_csda, **c["csda_cm"])
        interior, pre, tier2, res = mc.level1_masks(c, csda)
        w0, w1 = c["window_m"]
        wmask = interior & (s_csda >= w0) & (s_csda <= w1)
        win_n += int(wmask.sum())
        win_ret += int((wmask & tier2).sum())
        whole_n += int(interior.sum())
        whole_ret += int((interior & tier2).sum())
        if (wmask & pre).any():
            win_pre_max = max(win_pre_max, float(100.0 * np.nanmax(res[wmask & pre])))
        if (wmask & tier2).any():
            win_post_max = max(win_post_max, float(100.0 * np.nanmax(res[wmask & tier2])))
        if (interior & tier2).any():
            whole_post_max = max(whole_post_max, float(100.0 * np.nanmax(res[interior & tier2])))

        for cond in conds:
            z = mc.decode_npz(arts, c["cells"][cond])
            s_ref = mc.project_section_centres(z, c, z["sg"])
            pr = {"CSDA": csda}
            for m, pfx in mc.PREFIX.items():
                pr[m] = dict(s=s_ref, **{ch: 100.0 * z[f"{pfx}_{ch}"] for ch in mc.CHANNELS})
            rows_by_cond[cond].extend(score_case_rows(c, pr, sharing=True))

    assert (win_ret, win_n) == (2300, 3481)
    assert (whole_ret, whole_n) == (4830, 8244)
    assert_close([100.0 * win_ret / win_n, 100.0 * whole_ret / whole_n], [66.07, 58.59], 2)
    assert_close([win_pre_max, win_post_max, whole_post_max], [7.36, 2.94, 3.00], 2)

    expected_t4 = {
        "unshared_fair": (5.59, 5.60, 4.22, (7.49, 4.09, 6.55)),
        "blind": (3.62, 3.70, 3.34, (4.63, 3.55, 3.86)),
        "axial_refit": (2.68, 2.69, 2.33, (2.49, 2.88, 2.57)),
        "zdrift_only": (4.87, 4.87, 4.08, (7.38, 3.07, 5.75)),
        "axial_refit_plus_zdrift": (1.60, 1.60, 1.91, (1.80, 1.41, 1.37)),
    }
    item_maps = {}
    for cond, (e_m3, e_ep, e_c2c, e_m3_ch) in expected_t4.items():
        items = mc.summarize_three_seed(rows_by_cond[cond])
        item_maps[cond] = {(r["segment"], r["channel"], r["method"]): r["rmse_cm"] for r in items if r["support"] == "common4"}
        cmp = mc.compare_items(items, "window", "common4")
        assert_close([cmp["median_rmse_cm"][m] for m in mc.REF_METHODS], [e_m3, e_ep, e_c2c], 2)
        m3_ch = [mc.compare_items(items, "window", "common4", channel=ch)["median_rmse_cm"]["Standard M3C2"] for ch in mc.CHANNELS]
        assert_close(m3_ch, e_m3_ch, 2)
        if cond == "unshared_fair":
            assert_close(cmp["median_rmse_cm"]["CSDA"], 1.41, 2)
            csda_ch = [mc.compare_items(items, "window", "common4", channel=ch)["median_rmse_cm"]["CSDA"] for ch in mc.CHANNELS]
            assert_close(csda_ch, [2.30, 1.27, 1.13], 2)
        if cond == "axial_refit":
            assert cmp["csda_wins"]["Standard M3C2"] == [22, 30]
        if cond == "axial_refit_plus_zdrift":
            t1 = mc.compare_items(items, "window", "tier1")
            assert_close([t1["median_rmse_cm"]["CSDA"], t1["median_rmse_cm"]["Standard M3C2"]], [1.16, 1.50], 2)

    sh_csv = load_csv("mine_sharing_2x2")
    assert len(sh_csv) == 30
    cond_prefix = (
        ("unshared_fair", "00_unshared"),
        ("blind", "10_scale"),
        ("axial_refit", "10_refit"),
        ("zdrift_only", "01_zdrift"),
        ("axial_refit_plus_zdrift", "11_dual"),
    )
    for row in sh_csv:
        seg = row["segment"].split()[-1]
        ch = row["channel"]
        assert_close(float(row["csda_autonomous_cm"]), item_maps["unshared_fair"][seg, ch, "CSDA"], 3)
        for cond, pfx in cond_prefix:
            assert_close(float(row[f"{pfx}_m3c2_cm"]), item_maps[cond][seg, ch, "Standard M3C2"], 3)
            assert_close(float(row[f"{pfx}_m3c2ep_cm"]), item_maps[cond][seg, ch, "M3C2-EP"], 3)
            assert_close(float(row[f"{pfx}_c2c_cm"]), item_maps[cond][seg, ch, "C2C+ICP"], 3)


def check_ablation_sensitivity_vdrift() -> None:
    d_prim = load_json("mine_primary_benchmark")
    d_aux = load_json("corridor_and_safeguards")
    d_vd = load_json("vertical_drift_sweep")
    tb = load_json("tim_7methods_and_uncertainty")

    ab = d_aux["ablation_fig8"]
    s10 = ab["panel_a_seg10_stretch_median_rmse_cm"]
    assert_close([s10["noalign"]["4%"], s10["alignbare"]["4%"], s10["nohp"]["4%"], s10["full"]["4%"]], [20.64, 1.61, 1.80, 1.27], 2)
    s02 = ab["panel_b_seg02_drift_median_rmse_cm"]
    for key, (lo, hi) in (("full", (1.22, 1.88)), ("nowarp", (2.30, 4.57)), ("alignbare", (4.96, 6.52))):
        vals = list(s02[key].values())
        assert_close([min(vals), max(vals)], [lo, hi], 2)

    # Nonuniform Gaussian axial slip across 10 segments
    fs = tb["auxiliary_checks"]["flatslip"]
    assert_close([fs["median_csda_in_cm"], fs["median_csda_out_cm"]], [0.72, 0.98], 2)
    assert_close([fs["median_m3c2_in_cm"], fs["median_m3c2_out_cm"]], [5.12, 6.86], 2)
    assert_close([fs["median_locicp_in_cm"], fs["median_locicp_out_cm"]], [4.20, 5.96], 2)

    # Table V parameter sensitivity
    t5 = {r["setting"]: r for r in d_prim["results"]["table5"]}
    pos = [r for k, r in t5.items() if k != "warp_0.0"]
    assert_close([min(r["all30_median_own_rmse_cm"] for r in pos), max(r["all30_median_own_rmse_cm"] for r in pos)], [1.32, 1.66], 2)
    assert_close(t5["warp_0.0"]["all30_median_own_rmse_cm"], 2.02, 2)

    # Fig. 8c 1-10 cm vertical drift sweep
    assert len(d_vd["cases"]) == 75
    f8c = d_vd["figure8c"]["summary"]
    assert_close([f8c["1"]["all_cm"]["refit"], f8c["1"]["all_cm"]["CSDA"]], [1.25, 1.37], 2)
    csda_2_10 = [f8c[str(l)]["all_cm"]["CSDA"] for l in (2, 4, 6, 8, 10)]
    refit_2_10 = [f8c[str(l)]["all_cm"]["refit"] for l in (2, 4, 6, 8, 10)]
    pre_2_10 = [f8c[str(l)]["all_cm"]["pre_icp"] for l in (2, 4, 6, 8, 10)]
    assert_close([min(csda_2_10), max(csda_2_10)], [1.23, 1.49], 2)
    assert_close([refit_2_10[0], refit_2_10[-1]], [2.49, 8.95], 2)
    assert_close([min(pre_2_10), max(pre_2_10)], [1.19, 2.49], 2)
    assert_close([f8c["1"]["tier1_pct"], f8c["10"]["tier1_pct"]], [86.2, 57.1], 1)

    ladder = d_aux["length_ladder"]
    assert [r["length_m"] for r in ladder] == [25, 50, 75, 100, 125, 150, 175, 196]
    csda_50_196 = [r["median_rmse_cm"] for r in ladder[1:]]
    assert_close([min(csda_50_196), max(csda_50_196)], [0.74, 0.96], 2)


def check_corridor() -> None:
    d = load_json("corridor_and_safeguards")["corridor"]
    tb = load_json("tim_7methods_and_uncertainty")
    assert_close([d["length_m"], d["width_m"]], [95.5, 2.23], 2)
    assert_close(d["pre_installation_p95_cm"]["CSDA"], 1.67, 2)

    # All 7 methods in corridor_6readings.csv (Table VI)
    rows = load_csv("corridor_6readings")
    assert len(rows) == 6
    truth = np.array([float(r["ground_truth_cm"]) for r in rows])
    expected_mae = {
        "CSDA": (1.10, 0.69), "Local ICP+M3C2": (0.53, 0.49), "2-D section ICP": (2.24, 2.27),
        "Standard M3C2": (0.90, 0.52), "M3C2-EP": (0.93, 0.49), "C2C+ICP": (7.72, 7.20), "SecFit": (3.78, 3.91),
    }
    for m, (e_mae, e_med) in expected_mae.items():
        vals = np.array([float(r[m]) for r in rows])
        assert_close([float(np.mean(np.abs(vals - truth))), float(np.median(np.abs(vals - truth)))], [e_mae, e_med], 2)

    ns = d["no_subarc_ablation"]
    assert_close([ns["mae_cm"], ns["medae_cm"]], [2.88, 2.58], 2)

    csda_pairs = d["pairs_by_method"]["CSDA"]
    assert_close([csda_pairs[p]["loo_p95_cm"] for p in CORRIDOR_PAIRS], [3.43, 2.89, 2.68], 2)

    # 378 common out-of-band stations across 6 evaluable methods
    common = d["common_station_rows"]
    assert len(common) == 378
    for m, (e_nat, e_fix) in zip(mc.FOUR_METHODS, [(14, 8), (36, 8), (32, 9), (70, 5)]):
        p_map = d["pairs_by_method"][m]
        nat = sum(r["window_abs_cm"][m] > p_map[r["pair"]]["loo_p95_cm"] for r in common)
        fix = sum(r["window_abs_cm"][m] > 3.0 for r in common)
        assert (nat, fix) == (e_nat, e_fix)

    # Local ICP+M3C2 & 2-D section ICP on 378 common stations and undeformed roof/floor RMSE
    centres = tb["corridor_band_centres_m"]
    for m, pfx, exp_oob, exp_roof, exp_floor in (
        ("Local ICP+M3C2", "locicp", (52, 5), (0.52, 0.64), (2.14, 2.64)),
        ("2-D section ICP", "secicp", (28, 6), (0.38, 0.39), (1.41, 1.97)),
    ):
        profs = {}
        for pr in CORRIDOR_PAIRS_9:
            zc = mc.decode_npz(tb["artifacts"], tb["corridor_new_methods"][pr])
            s = zc["s_aligned"]
            y = 100.0 * zc[f"{pfx}_closure_h"].copy()
            y[(s < s[0] + 3.0) | (s > s[-1] - 3.0)] = np.nan
            profs[pr] = (s, mc.window_readings(s, np.abs(y), s), zc)
        loo_thr, r_rmses, f_rmses = {}, [], []
        for a_p, c_p in zip(CORRIDOR_PAIRS, ("c2_c3", "c1_c3", "c1_c2")):
            _, wc, _ = profs[c_p]
            loo_thr[a_p] = float(np.percentile(wc[np.isfinite(wc)], 95))
            zc = profs[a_p][2]
            keep = ~(zc["edge_mask"] | zc["object_mask"])
            r_rmses.append(float(np.sqrt(np.nanmean((100.0 * zc[f"{pfx}_sag"][keep]) ** 2))))
            f_rmses.append(float(np.sqrt(np.nanmean((100.0 * zc[f"{pfx}_heave"][keep]) ** 2))))
        nat = fix = 0
        for r in common:
            s, w, _ = profs[r["pair"]]
            v = float(w[np.argmin(np.abs(s - float(r["s_m"])))])
            nat += int(v > loo_thr[r["pair"]])
            fix += int(v > 3.0)
        assert (nat, fix) == exp_oob
        assert_close([min(r_rmses), max(r_rmses)], exp_roof, 2)
        assert_close([min(f_rmses), max(f_rmses)], exp_floor, 2)

    vz = d["vertical_zero_deformation"]
    for m, exp_r, exp_f in (
        ("CSDA", (0.59, 0.77), (1.70, 1.92)),
        ("Standard M3C2", (2.56, 3.59), (3.32, 4.43)),
        ("M3C2-EP", (2.57, 3.59), (3.34, 4.48)),
        ("C2C+ICP", (1.12, 1.58), (0.65, 2.68)),
    ):
        rs = [vz[m][p]["sag_rmse_cm"] for p in CORRIDOR_PAIRS]
        fs_v = [vz[m][p]["heave_rmse_cm"] for p in CORRIDOR_PAIRS]
        assert_close([min(rs), max(rs)], exp_r, 2)
        assert_close([min(fs_v), max(fs_v)], exp_f, 2)

    # All 3x3 = 9 corridor pre/post pairs (18 panel measurements) & translation-locked 2-D section ICP check
    all9 = d["all9_pairs_csda"]["summary"]
    assert (all9["band1_7_4cm_detected"], all9["band2_14_8cm_detected"], all9["total_detected_of_18"]) == (6, 9, 15)
    c18 = tb["auxiliary_checks"]["corridor_all18_panel_mae_cm"]
    assert_close([c18["CSDA"], c18["Standard M3C2"], c18["Local ICP+M3C2"]], [2.52, 1.49, 1.30], 2)
    tl = tb["auxiliary_checks"]["fairness_sensitivity"]["secicp2d_translation_locked"]
    assert_close([min(tl["corridor_band1_7_4cm"]), max(tl["corridor_band1_7_4cm"])], [3.58, 4.54], 2)
    assert_close([min(tl["corridor_sag_zero_rmse_cm"]), max(tl["corridor_heave_zero_rmse_cm"])], [2.49, 3.90], 2)


def check_runtime_and_onboard() -> None:
    rows = load_csv("runtime_benchmarks")
    tb = load_json("tim_7methods_and_uncertainty")
    assert len(rows) == 3
    expected = [
        (88.0, 177, 33.72, 50.71, 84.43, 95.94, 707.7),
        (46.5, 94, 16.26, 24.34, 40.60, 87.31, 449.3),
        (189.0, 379, 127.01, 145.36, 272.37, 144.11, 739.2),
    ]
    for row, ref in zip(rows, expected):
        vals = [float(row[k]) for k in (
            "effective_length_m", "n_stations", "upstream_align_s",
            "section_attribution_s", "solver_total_s", "per_100m_s", "peak_memory_mb",
        )]
        assert_close(vals, ref, 2)
        assert_close(vals[2] + vals[3], vals[4], 1)
        assert vals[6] < 750.0

    # Section V-D Go2 IMU, odometry sway, and near-floor depth fill metrics
    g = tb["auxiliary_checks"]["go2_onboard_sensor_summary"]
    assert_close([g["imu_acc_p95_g"], g["imu_acc_p99_g"], g["imu_acc_max_g"]], [2.10, 2.87, 5.34], 2)
    assert_close(g["straight_walk_unsteady_pct_range"], [16.0, 22.0], 1)
    assert_close(g["sharp_turn_stop_unsteady_pct"], 57.2, 1)
    nf_pts = [v["near_floor_0p45m_points"] / 1e4 for v in g["corridor_near_floor_0p45m"].values()]
    nf_pct = [v["near_floor_frac_pct"] for v in g["corridor_near_floor_0p45m"].values()]
    assert_close([min(nf_pts), max(nf_pts)], [4.42, 4.73], 2)
    assert_close([min(nf_pct), max(nf_pct)], [2.36, 2.48], 2)


def check_safeguards() -> None:
    d_aux = load_json("corridor_and_safeguards")
    d_obj = load_json("object_relocation_paired")
    tb = load_json("tim_7methods_and_uncertainty")

    # Fig. 10a axial abstention (seg01 from 11%, seg10 from 12%, seg02 from 13%)
    ax = d_aux["axial_abstention"]
    assert sorted(ax) == ["seg01", "seg02", "seg10"]
    thr_map = {"seg01": 10, "seg02": 12, "seg10": 11}
    for seg_k, group in ax.items():
        assert len(group) == 15
        for r in group:
            assert r["global_abstain_triggered"] == (r["injected_stretch_pct"] > thr_map[seg_k])

    # Fig. 10b wall occlusion (>60% all alerted)
    occ = list(d_aux["occlusion"].values())
    assert len(occ) == 12
    alerted = [r for r in occ if r["alert_triggered"]]
    assert len(alerted) == 6
    recs = [r["recovery_pct"] for r in alerted]
    assert_close([min(recs), max(recs)], [32.9, 67.0], 1)

    # Fig. 10c 30-pair relocated-object test (incl. Local ICP+M3C2 9.99 cm & 2-D section ICP 5.38 cm)
    assert len(d_obj["pairs"]) == 30
    flags = [f for f in d_obj["paired"]["flags"] if f["margin"] == 0.75]
    ctl_act = sum(f["active"] for f in flags if f["arm"] == "control")
    ctl_n = sum(f["n"] for f in flags if f["arm"] == "control")
    obj_act = sum(f["active"] for f in flags if f["arm"] == "reloc")
    obj_n = sum(f["n"] for f in flags if f["arm"] == "reloc")
    assert (ctl_act, ctl_n) == (23, 399) and (obj_act, obj_n) == (110, 400)
    summ = d_obj["paired"]["summary"]
    assert_close(summ["all/0.75/unshared_fair/closure_h/CSDA"]["outside_reloc"]["rmse"], 2.12, 2)
    assert_close(summ["all/0.75/unshared_fair/closure_h/Standard M3C2"]["outside_reloc"]["rmse"], 9.43, 2)
    for ch in mc.CHANNELS:
        assert abs(summ[f"all/0.75/unshared_fair/{ch}/CSDA"]["net"]["rmse"]) <= 0.03
    in_csda = summ["all/0.75/axial_refit/closure_h/CSDA"]["in_common"]
    in_m3c2 = summ["all/0.75/axial_refit/closure_h/Standard M3C2"]["in_common"]
    assert in_csda["n"] == 277 and in_m3c2["n"] == 277
    assert_close([in_m3c2["p95"], in_csda["p95"]], [3.22, 5.39], 2)

    for m, pfx, exp_rmse in (("Local ICP+M3C2", "locicp", 9.99), ("2-D section ICP", "secicp", 5.38)):
        errs = []
        for pair in d_obj["pairs"]:
            tag, sd = pair["segment"], pair["seed"]
            zones = pair["simulation"]["reloc"]["zones_m"]
            c = pair["arms"]["reloc"]
            zn = mc.decode_npz(tb["artifacts"], tb["objmove_new_methods"][f"reloc_{tag}_s{sd}"])
            s_p = mc.project_section_centres(zn, c, zn["sg"])
            interior = ~np.asarray(zn["edge_mask"], bool)
            in_z = np.zeros(len(s_p), dtype=bool)
            for lo, hi in zones:
                in_z |= (s_p >= lo - 0.75) & (s_p <= hi + 0.75)
            y = 100.0 * np.asarray(zn[f"{pfx}_closure_h"], float)
            ok = interior & (~in_z) & np.isfinite(y)
            errs.append(y[ok])
        assert_close(float(np.sqrt(np.mean(np.concatenate(errs) ** 2))), exp_rmse, 2)

    # Long-wave heave & profile-shape drift bounds
    lw = d_aux["long_wave"]
    assert_close([lw["hv8_01"]["peak_heave_cm"], lw["hv15_01"]["peak_heave_cm"]], [5.33, 11.21], 2)
    assert_close([lw["hv8_01"]["peak_closure_v_cm"], lw["hv15_01"]["peak_closure_v_cm"]], [7.59, 11.63], 2)
    for name, rec in d_aux["profile_shape"].items():
        if name.startswith("Trapezoidal"):
            assert_close([rec["wall_convergence_bias_under_3cm_3cm_drift_cm"], rec["analytical_bound_cm"]], [-1.042, 1.473], 3)
        else:
            assert rec["wall_convergence_bias_under_3cm_3cm_drift_cm"] == 0 and rec["analytical_bound_cm"] == 0


def main() -> int:
    checks = [
        ("Table I / Fig. 6      Go2 wall calibration and non-rigid CPD reference", check_calibration),
        ("Table II / Fig. 7a    7-method mine accuracy (own & common7, Level II) & CSV", check_mine_accuracy),
        ("Table II / Fig. 7bc   7-method 513-band C_LR detection, Probit & recovery", check_mine_detection),
        ("Table III             GUM 5-term u_split, B_split, drift-split & CSV", check_uncertainty_table3),
        ("Table IV              Progressive module sharing & Level-II coverage", check_sharing_2x2),
        ("Table V / Fig. 8      Ablations, axial slip, 1-10 cm drift & sensitivity", check_ablation_sensitivity_vdrift),
        ("Table VI / Fig. 9     7-method live Go2 corridor & 378 common stations", check_corridor),
        ("Table VII / Sec. V-D  Single-thread runtime (SI MB) & Go2 onboard stats", check_runtime_and_onboard),
        ("Fig. 10 / Sec. V-E    Scale abstention, occlusion, relocation & bounds", check_safeguards),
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
