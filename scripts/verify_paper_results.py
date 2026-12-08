"""Verify Tables 2-7 and Figs. 6-10 from the benchmark JSON records and CSV files."""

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


@lru_cache(maxsize=None)
def load_json(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def assert_close(actual, expected, digits: int) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.5 * 10**-digits + 1e-12)


def unpack_primary_profiles(case: dict, artifacts: dict[str, str]) -> dict[str, dict]:
    s_csda = mc.physical_axis(case)[0]
    csda = dict(s=s_csda, **case["csda_cm"])
    u = mc.decode_npz(artifacts, case["cells"]["unshared_fair"])
    assert bool(u["coarse"]) and float(u["fpfh_fitness"]) > 0 and float(u["axial_scale"]) == 1.0
    np.testing.assert_array_equal(u["T1"], u["T2"])
    s_ref = mc.project_section_centres(u, case, u["sg"])
    sf = mc.decode_npz(artifacts, case["secfit"])
    np.testing.assert_array_equal(sf["sg"], u["sg"])
    out = {"CSDA": csda}
    for m, pfx in mc.PREFIX.items():
        out[m] = dict(s=s_ref, **{ch: 100.0 * u[f"{pfx}_{ch}"] for ch in mc.CHANNELS})
    out["SecFit"] = dict(
        s=mc.project_section_centres(u, case, sf["sg"]),
        **{ch: 100.0 * sf[ch] for ch in mc.CHANNELS},
    )
    return out


def score_case_rows(case: dict, profiles: dict[str, dict], sharing: bool = False) -> list[dict]:
    s = np.asarray(profiles["CSDA"]["s"], float)
    interior, _, tier1, _ = mc.level1_masks(case, profiles["CSDA"])
    w0, w1 = case["window_m"]
    rows = []
    for ch in mc.CHANNELS:
        obs = {m: mc.nearest_station(s, p["s"], p[ch]) for m, p in profiles.items()}
        truth = mc.injected_truth(case, s, ch)
        domains = (("window", interior & (s >= w0) & (s <= w1)),) if sharing else (
            ("window", interior & (s >= w0) & (s <= w1)),
            ("whole", interior & np.isfinite(s)),
        )
        scopes = {
            "own": tuple(profiles),
            "common4": mc.FOUR_METHODS,
            "pair": mc.PAIR_METHODS,
            "tier1": mc.FOUR_METHODS,
        }
        if not sharing:
            scopes["common5"] = mc.ALL_METHODS
        for dom, mask in domains:
            for sup, group in scopes.items():
                shared = mask.copy()
                if sup != "own":
                    shared &= np.logical_and.reduce([np.isfinite(obs[m]) for m in group])
                if sup == "tier1":
                    shared &= tier1
                for m in group:
                    if sharing and sup == "own" and m != "CSDA":
                        ss = np.asarray(profiles[m]["s"], float)
                        yy = np.asarray(profiles[m][ch], float)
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
    assert len(d["cases"]) == 120
    st4 = [c for c in d["cases"] if c["arm"] == "st4"]
    assert len(st4) == 30
    rows = []
    for c in st4:
        rows.extend(score_case_rows(c, unpack_primary_profiles(c, d["artifacts"]), sharing=False))
    items = mc.summarize_three_seed(rows)

    w_own = mc.compare_items(items, "window", "own")
    w_com = mc.compare_items(items, "window", "common5")
    a_own = mc.compare_items(items, "whole", "own")
    a_com = mc.compare_items(items, "whole", "common5")
    s_own = mc.compare_items(items, "window", "own", segments=SHOWCASE)
    s_com = mc.compare_items(items, "window", "common5", segments=SHOWCASE)

    assert_close([s_own["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.31, 6.05, 6.05, 5.24, 5.39], 2)
    assert_close([s_com["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.35, 3.86, 3.87, 3.24, 4.14], 2)
    assert_close([w_own["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.41, 6.24, 6.23, 4.64, 8.56], 2)
    assert_close([w_com["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.58, 4.76, 4.78, 3.77, 4.93], 2)
    assert_close([a_own["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.39, 5.80, 5.81, 4.28, 8.96], 2)
    assert_close([a_com["median_rmse_cm"][m] for m in mc.ALL_METHODS], [1.31, 5.37, 5.38, 3.80, 7.03], 2)
    assert w_own["strict_leads"] == [30, 30] and w_com["strict_leads"] == [23, 24]
    assert a_own["strict_leads"] == [30, 30] and a_com["strict_leads"] == [25, 27]

    # Cross-check all per-seed and three-seed cells in mine_accuracy_30items.csv
    csv_rows = load_csv("mine_accuracy_30items")
    assert len(csv_rows) == 150
    seed_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"], r["seed"]): r for r in rows}
    item_idx = {(r["domain"], r["support"], r["segment"], r["channel"], r["method"]): r["rmse_cm"] for r in items}
    for row in csv_rows:
        seg = row["segment"].split()[-1]
        for sup in ("own", "common5"):
            for sd in (1, 2, 3):
                rec = seed_idx["window", sup, seg, row["channel"], row["method"], sd]
                assert int(row[f"seed{sd}_{sup}_n"]) == rec["n"]
                rval = mc.row_rmse(rec)
                if rval is None:
                    assert row[f"seed{sd}_{sup}_cm"] == ""
                else:
                    assert_close(float(row[f"seed{sd}_{sup}_cm"]), rval, 4)
        for dom, col_sup in (("window", "own"), ("whole", "own"), ("window", "common5"), ("whole", "common5")):
            col = f"three_seed_{dom}_{col_sup}_cm"
            val = item_idx[dom, col_sup, seg, row["channel"], row["method"]]
            if val is None:
                assert row[col] == ""
            else:
                assert_close(float(row[col]), val, 3)


def check_mine_detection() -> None:
    d = load_json("mine_primary_benchmark")
    artifacts = d["artifacts"]
    profiles = []
    for c in d["cases"]:
        pr = unpack_primary_profiles(c, artifacts)
        _, q, s_nat = mc.physical_axis(c)
        q_ord, s_ord = (q[::-1], s_nat[::-1]) if q[-1] < q[0] else (q, s_nat)
        csda_locs = np.interp([b["centre_m"] for b in c["bands"]], q_ord, s_ord, left=np.nan, right=np.nan)
        for m, p in pr.items():
            locs = csda_locs if m == "CSDA" else [b["centre_m"] for b in c["bands"]]
            profiles.append(dict(
                method=m, arm=c["arm"], tag=c["segment"], seed=c["seed"],
                s=np.asarray(c["native_s"] if m == "CSDA" else p["s"], float),
                signed_cm=np.asarray(p["closure_h"], float),
                abs_cm=np.abs(np.asarray(p["closure_h"], float)),
                bands=[(b["closure_h"], float(x)) for b, x in zip(c["bands"], locs)],
            ))

    rng = np.random.default_rng(d["bootstrap_seed"])
    known_expected = {"CSDA": (256, 239), "Standard M3C2": (59, 51), "M3C2-EP": (57, 50), "C2C+ICP": (49, 43), "SecFit": (27, 24)}
    blind_expected = {"CSDA": (328, 274), "Standard M3C2": (114, 89), "M3C2-EP": (114, 89), "C2C+ICP": (100, 80), "SecFit": (72, 57)}
    fp_expected = {"CSDA": 4.03, "Standard M3C2": 2.70, "M3C2-EP": 2.73, "C2C+ICP": 2.38, "SecFit": 2.34}
    rec_expected = {"CSDA": (83.1, 83.6), "Standard M3C2": (87.0, 67.6), "M3C2-EP": (87.3, 66.7), "C2C+ICP": (43.5, 32.1), "SecFit": (102.9, 88.5)}
    hits25_expected = {"CSDA": (31, 34), "Standard M3C2": (19, 23), "M3C2-EP": (19, 23), "C2C+ICP": (16, 22), "SecFit": (8, 15)}

    for m in mc.ALL_METHODS:
        m_rows = [r for r in profiles if r["method"] == m]
        controls = {}
        for r in m_rows:
            if r["arm"] == "zero":
                w = mc.window_readings(r["s"], r["abs_cm"], r["s"])
                controls[r["tag"], r["seed"]] = w[np.isfinite(w)]

        amps_all, obs_all, khit_all, bhit_all, seg_all = [], [], [], [], []
        zero_rates = []
        dir_ok = dir_tot = 0
        for r in m_rows:
            peers = [controls[r["tag"], j] for j in (1, 2, 3) if j != r["seed"]]
            thr = float(np.percentile(np.concatenate(peers), 95)) if all(len(x) for x in peers) else np.nan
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
                    pk = peaks.pop(int(np.argmin(delta)))
                    bhit.append(1)
                    if m == "CSDA":
                        vals = r["signed_cm"][(np.abs(s - pk) <= 0.75) & np.isfinite(r["signed_cm"])]
                        dir_ok += int(np.median(vals) > 0)
                        dir_tot += 1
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
        assert (int(khit.sum()), int(khit[ge3].sum())) == known_expected[m]
        assert (int(bhit.sum()), int(bhit[ge3].sum())) == blind_expected[m]
        assert (int(khit[b25].sum()), int(bhit[b25].sum())) == hits25_expected[m]
        assert_close(float(np.mean(zero_rates)), fp_expected[m], 2)
        ratios = 100.0 * obs / amps
        assert_close([float(np.nanmedian(ratios[ge3])), float(np.nanmedian(ratios[b25]))], rec_expected[m], 1)

        levels, ix = np.unique(amps, return_inverse=True)
        trials = np.zeros((10, len(levels)), int)
        hits = np.zeros_like(trials)
        np.add.at(trials, (seg, ix), 1)
        np.add.at(hits, (seg, ix), khit)
        q = mc.probit_quantiles(levels, hits.sum(axis=0, keepdims=True), trials.sum(axis=0, keepdims=True))[0]
        if m == "CSDA":
            assert dir_ok == 321 and dir_tot == 328
            assert_close(q, [4.23, 15.75], 2)
            sample = rng.integers(0, 10, size=(d["bootstrap_repetitions"], 10))
            ci = np.percentile(mc.probit_quantiles(levels, hits[sample].sum(1), trials[sample].sum(1)), [2.5, 97.5], axis=0).T
            assert_close(ci[0], [3.24, 5.64], 2)
            assert_close(ci[1], [9.52, 25.83], 2)
        else:
            assert q[0] > 25.0 and q[1] > 25.0

    # Verify matched-FP recall, LOO P95 threshold medians (incl. SecFit 21.85 cm), & M3C2-EP native LoD95_EP
    thr_expected = {
        "CSDA": 3.29, "Standard M3C2": 16.91, "M3C2-EP": 16.91, "C2C+ICP": 8.78, "SecFit": 21.85,
    }
    for m_k, exp_thr in thr_expected.items():
        th_vals = [v for v in d["results"]["detection"]["methods"][m_k]["thresholds_cm"].values() if v is not None and np.isfinite(v)]
        assert_close(float(np.median(th_vals)), exp_thr, 2)
    mfp = d["results"]["detection"]["matched_false_positives"]["CSDA"]
    assert mfp["blind_ge3"] == "251/342 (73.4%)"
    ep_lod = d["results"]["m3c2ep_native_lod"]
    assert_close([ep_lod["lod95_median_cm"], ep_lod["zero_fp_per_100m_mean"]], [7.68, 8.70], 2)
    assert (ep_lod["known_ge3"], ep_lod["blind_ge3"]) == (173, 184)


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
        interior, pre, tier1, res = mc.level1_masks(c, csda)
        w0, w1 = c["window_m"]
        wmask = interior & (s_csda >= w0) & (s_csda <= w1)
        win_n += int(wmask.sum())
        win_ret += int((wmask & tier1).sum())
        whole_n += int(interior.sum())
        whole_ret += int((interior & tier1).sum())
        if (wmask & pre).any():
            win_pre_max = max(win_pre_max, float(100.0 * np.nanmax(res[wmask & pre])))
        if (wmask & tier1).any():
            win_post_max = max(win_post_max, float(100.0 * np.nanmax(res[wmask & tier1])))
        if (interior & tier1).any():
            whole_post_max = max(whole_post_max, float(100.0 * np.nanmax(res[interior & tier1])))

        for cond in conds:
            z = mc.decode_npz(arts, c["cells"][cond])
            s_ref = mc.project_section_centres(z, c, z["sg"])
            pr = {"CSDA": csda}
            for m, pfx in mc.PREFIX.items():
                pr[m] = dict(s=s_ref, **{ch: 100.0 * z[f"{pfx}_{ch}"] for ch in mc.CHANNELS})
            rows_by_cond[cond].extend(score_case_rows(c, pr, sharing=True))

    assert (win_ret, win_n) == (2300, 3481)
    assert (whole_ret, whole_n) == (4830, 8244)
    assert_close([win_pre_max, win_post_max, whole_post_max], [7.36, 2.94, 3.00], 2)

    expected_t4 = {
        "unshared_fair": (5.59, 5.60, 4.22, 29, (10, 9, 10)),
        "blind": (3.62, 3.70, 3.34, 25, (7, 9, 9)),
        "axial_refit": (2.68, 2.69, 2.33, 20, (4, 9, 7)),
        "zdrift_only": (4.87, 4.87, 4.08, 29, (10, 9, 10)),
        "axial_refit_plus_zdrift": (1.60, 1.60, 1.91, 14, (2, 7, 5)),
    }
    item_maps = {}
    for cond, (e_m3, e_ep, e_c2c, e_wins, e_ch_wins) in expected_t4.items():
        items = mc.summarize_three_seed(rows_by_cond[cond])
        item_maps[cond] = {(r["segment"], r["channel"], r["method"]): r["rmse_cm"] for r in items if r["support"] == "common4"}
        cmp = mc.compare_items(items, "window", "common4")
        assert_close([cmp["median_rmse_cm"][m] for m in mc.REF_METHODS], [e_m3, e_ep, e_c2c], 2)
        assert cmp["strict_leads"] == [e_wins, 30]
        # Verify per-channel strict win counts (closure_h, heave, sag) against Table 4!
        ch_wins = tuple(
            sum(
                item_maps[cond][seg, ch, "CSDA"] < min(item_maps[cond][seg, ch, m] for m in mc.REF_METHODS)
                for seg in sorted({r["segment"] for r in items})
            )
            for ch in mc.CHANNELS
        )
        assert ch_wins == e_ch_wins, f"Table 4 {cond} per-channel wins {ch_wins} != {e_ch_wins}"
        if cond == "unshared_fair":
            assert_close(cmp["median_rmse_cm"]["CSDA"], 1.41, 2)
        if cond == "axial_refit":
            assert cmp["csda_wins"]["Standard M3C2"] == [22, 30]
        if cond == "axial_refit_plus_zdrift":
            t1 = mc.compare_items(items, "window", "tier1")
            assert_close([t1["median_rmse_cm"]["CSDA"], t1["median_rmse_cm"]["Standard M3C2"]], [1.16, 1.50], 2)

    # Cross-check all 16 numeric columns (480 values) in mine_sharing_2x2.csv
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

    # Fig. 8a-b ablations
    ab = d_aux["ablation_fig8"]
    s10 = ab["panel_a_seg10_stretch_median_rmse_cm"]
    assert_close([s10["noalign"]["4%"], s10["nohp"]["4%"], s10["full"]["4%"]], [20.64, 1.80, 1.27], 2)
    s02 = ab["panel_b_seg02_drift_median_rmse_cm"]
    for key, (lo, hi) in (("full", (1.22, 1.88)), ("nowarp", (2.30, 4.57)), ("alignbare", (4.96, 6.52))):
        vals = list(s02[key].values())
        assert_close([min(vals), max(vals)], [lo, hi], 2)

    # Table 5 Seed-1 parameter sensitivity
    t5 = {r["setting"]: r for r in d_prim["results"]["table5"]}
    pos = [r for k, r in t5.items() if k != "warp_0.0"]
    assert_close([min(r["all30_median_own_rmse_cm"] for r in pos), max(r["all30_median_own_rmse_cm"] for r in pos)], [1.32, 1.66], 2)
    assert_close([min(r["mean_valid_coverage_pct"] for r in pos), max(r["mean_valid_coverage_pct"] for r in pos)], [91.2, 93.6], 1)
    recs = [r["amp_recovery_ge3cm_pct"] for r in pos if r["amp_recovery_ge3cm_pct"] is not None]
    assert_close([min(recs), max(recs)], [81.7, 87.2], 1)
    assert_close([t5["warp_0.0"]["all30_median_own_rmse_cm"], t5["warp_0.0"]["amp_recovery_ge3cm_pct"]], [2.02, 77.4], 1)
    assert_close([t5["station_0.25"]["amp_recovery_ge3cm_pct"], t5["default"]["amp_recovery_ge3cm_pct"]], [84.0, 84.4], 1)

    # Internal component ablations (Seed-1 st4)
    int_ab = {r["setting"]: r for r in d_prim["results"]["internal_ablations"]}
    assert_close([int_ab["no_subarc"]["all30_median_own_rmse_cm"], int_ab["no_subarc"]["closure10_median_rmse_cm"]], [1.41, 2.32], 2)
    assert_close(int_ab["no_subarc"]["amp_recovery_ge3cm_pct"], 82.9, 1)
    assert_close(int_ab["gauge_nomask"]["all30_median_own_rmse_cm"], 1.31, 2)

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

    # 50-196 m length ladder
    ladder = d_aux["length_ladder"]
    assert [r["length_m"] for r in ladder] == [25, 50, 75, 100, 125, 150, 175, 196]
    csda_50_196 = [r["median_rmse_cm"] for r in ladder[1:]]
    assert_close([min(csda_50_196), max(csda_50_196)], [0.74, 0.96], 2)


def check_corridor() -> None:
    d = load_json("corridor_and_safeguards")["corridor"]
    assert_close([d["length_m"], d["width_m"]], [95.5, 2.23], 2)
    assert_close(d["pre_installation_p95_cm"]["CSDA"], 1.67, 2)

    rows = load_csv("corridor_6readings")
    assert len(rows) == 6
    truth = np.array([float(r["ground_truth_cm"]) for r in rows])
    csda_vals = np.array([float(r["CSDA"]) for r in rows])
    m3c2_vals = np.array([float(r["Standard M3C2"]) for r in rows])
    assert_close(csda_vals, [4.93, 7.95, 7.74, 14.40, 12.77, 13.97], 2)
    assert_close([float(np.mean(np.abs(csda_vals - truth))), float(np.median(np.abs(csda_vals - truth)))], [1.10, 0.69], 2)
    assert_close([float(np.mean(np.abs(m3c2_vals - truth))), float(np.median(np.abs(m3c2_vals - truth)))], [0.90, 0.52], 2)
    ns = d["no_subarc_ablation"]
    assert_close([ns["mae_cm"], ns["medae_cm"]], [2.88, 2.58], 2)

    csda_pairs = d["pairs_by_method"]["CSDA"]
    assert_close([csda_pairs[p]["loo_p95_cm"] for p in CORRIDOR_PAIRS], [3.43, 2.89, 2.68], 2)
    assert sum(v["own_oob_hits"] for v in csda_pairs.values()) == 14
    assert sum(v["own_oob_n"] for v in csda_pairs.values()) == 378

    common = d["common_station_rows"]
    assert len(common) == 378
    for m, (e_nat, e_fix) in zip(mc.FOUR_METHODS, [(14, 8), (36, 8), (32, 9), (70, 5)]):
        p_map = d["pairs_by_method"][m]
        nat = sum(r["window_abs_cm"][m] > p_map[r["pair"]]["loo_p95_cm"] for r in common)
        fix = sum(r["window_abs_cm"][m] > 3.0 for r in common)
        assert (nat, fix) == (e_nat, e_fix)

    bg = d["oob_background_stats"]
    assert_close([bg["CSDA"]["rmse_cm"], bg["Standard M3C2"]["rmse_cm"], bg["M3C2-EP"]["rmse_cm"], bg["C2C+ICP"]["rmse_cm"]], [1.38, 1.10, 1.10, 0.78], 2)
    vz = d["vertical_zero_deformation"]
    csda_h = [vz["CSDA"][p]["heave_rmse_cm"] for p in CORRIDOR_PAIRS]
    csda_s = [vz["CSDA"][p]["sag_rmse_cm"] for p in CORRIDOR_PAIRS]
    m3_h = [vz["Standard M3C2"][p]["heave_rmse_cm"] for p in CORRIDOR_PAIRS]
    m3_s = [vz["Standard M3C2"][p]["sag_rmse_cm"] for p in CORRIDOR_PAIRS]
    assert_close([min(csda_h), max(csda_h), min(csda_s), max(csda_s)], [1.70, 1.92, 0.59, 0.77], 2)
    assert_close([min(m3_h), max(m3_h), min(m3_s), max(m3_s)], [3.32, 4.43, 2.56, 3.59], 2)

    # CSDA12.11 detailed corridor checks: drift SD, 4-method common vertical RMSE, and all 3x3=9 pairs
    vzd = d["vertical_zero_deformation_detail"]
    sds = [vzd[p]["drift_sd_cm"] for p in CORRIDOR_PAIRS]
    assert_close([min(sds), max(sds)], [1.76, 2.42], 2)
    assert [vzd[p]["common4"]["heave"]["n"] for p in CORRIDOR_PAIRS] == [144, 151, 146]
    m3_c4_h = [vzd[p]["common4"]["heave"]["rmse_cm"]["Standard M3C2"] for p in CORRIDOR_PAIRS]
    m3_c4_s = [vzd[p]["common4"]["sag"]["rmse_cm"]["Standard M3C2"] for p in CORRIDOR_PAIRS]
    assert_close([min(m3_c4_h), max(m3_c4_h), min(m3_c4_s), max(m3_c4_s)], [3.17, 3.73, 2.50, 3.50], 2)
    c2c_c4_h = [vzd[p]["common4"]["heave"]["rmse_cm"]["C2C+ICP"] for p in CORRIDOR_PAIRS]
    c2c_c4_s = [vzd[p]["common4"]["sag"]["rmse_cm"]["C2C+ICP"] for p in CORRIDOR_PAIRS]
    assert_close([min(c2c_c4_h), max(c2c_c4_h), min(c2c_c4_s), max(c2c_c4_s)], [0.65, 0.92, 1.02, 1.29], 2)
    all9 = d["all9_pairs_csda"]["summary"]
    assert (all9["band1_7_4cm_detected"], all9["band2_14_8cm_detected"], all9["total_detected_of_18"]) == (6, 9, 15)


def check_runtime() -> None:
    rows = load_csv("runtime_benchmarks")
    assert len(rows) == 3
    expected = [
        (88.0, 177, 33.72, 50.71, 84.43, 95.94, 674.9),
        (46.5, 94, 16.26, 24.34, 40.60, 87.31, 428.5),
        (189.0, 379, 127.01, 145.36, 272.37, 144.11, 705.0),
    ]
    for row, ref in zip(rows, expected):
        vals = [float(row[k]) for k in (
            "effective_length_m", "n_stations", "upstream_align_s",
            "section_attribution_s", "solver_total_s", "per_100m_s", "peak_rss_mb",
        )]
        assert_close(vals, ref, 2)
        assert_close(vals[2] + vals[3], vals[4], 1)


def check_safeguards() -> None:
    d_aux = load_json("corridor_and_safeguards")
    d_obj = load_json("object_relocation_paired")

    # Verify horizontal-channel auxiliary simulation drift metadata (4 cm lat / 1 cm ver; occlusion 0/0/0)
    scfg = d_aux["simulation_drift_configs"]
    for key in ("ablation_fig8_panel_a", "axial_abstention_fig10a", "length_ladder", "object_relocation_paired_fig10c"):
        assert_close([scfg[key]["nominal_drift_lat_m"], scfg[key]["nominal_drift_ver_m"]], [0.04, 0.01], 3)
    assert_close([scfg["occlusion_fig10b"]["stretch_b"], scfg["occlusion_fig10b"]["nominal_drift_lat_m"], scfg["occlusion_fig10b"]["nominal_drift_ver_m"]], [0.0, 0.0, 0.0], 3)

    # Fig. 10a axial abstention (13% and 15% all withheld; seg01 from 11%, seg10 from 12%)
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

    # Fig. 10c 30-pair physical-occlusion relocated-object test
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
        ("Table 2 / Fig. 6    Go2 wall calibration and non-rigid CPD reference", check_calibration),
        ("Table 3 / Fig. 7a   Primary mine benchmark accuracy and CSV match", check_mine_accuracy),
        ("Table 3 / Fig. 7bc  513-band detection, Probit curve and amplitude recovery", check_mine_detection),
        ("Table 4             2x2 module sharing ablation and Level-II coverage", check_sharing_2x2),
        ("Table 5 / Fig. 8    Ablations, 1-10 cm vertical drift, sensitivity and length", check_ablation_sensitivity_vdrift),
        ("Table 6 / Fig. 9    Live Go2 corridor validation and 378 common stations", check_corridor),
        ("Table 7             Single-thread cold-start runtime and peak memory", check_runtime),
        ("Fig. 10 / Sec. 5.5  Scale abstention, occlusion, object relocation and bounds", check_safeguards),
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
