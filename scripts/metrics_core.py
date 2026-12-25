"""Shared numerical helpers for CSDA IEEE TIM benchmark verification."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import zlib
from collections import defaultdict
from statistics import NormalDist

import numpy as np

CHANNELS = ("closure_h", "heave", "sag")

PRIMARY_5 = (
    "CSDA",
    "Standard M3C2",
    "GICP + M3C2",
    "GRAM rigid + M3C2",
    "GRAM similarity + M3C2",
)
PRIMARY_5_KEYS = (
    ("CSDA", "CSDA"),
    ("Standard M3C2", "base"),
    ("GICP + M3C2", "gicp"),
    ("GRAM rigid + M3C2", "rigid"),
    ("GRAM similarity + M3C2", "sim"),
)

EXTENDED_7 = (
    "CSDA",
    "AppFeat+M3C2",
    "PG-Part+Polar",
    "Local ICP + M3C2",
    "2-D section ICP",
    "Standard M3C2",
    "M3C2-EP",
)
EXTENDED_7_NEW_PREFIX = {
    "AppFeat+M3C2": "appfeat",
    "PG-Part+Polar": "pgpart",
    "Local ICP + M3C2": "locicp",
    "2-D section ICP": "secicp",
}
EXTENDED_7_BASE_PREFIX = {
    "Standard M3C2": "m3c2",
    "M3C2-EP": "m3c2ep",
}

SHARING_10 = (
    ("Initial rigid registration", "None", "base"),
    ("Initial rigid registration", "Axial", "axial_base"),
    ("Initial rigid registration", "Axial and vertical", "axial_z_base"),
    ("GICP", "None", "gicp"),
    ("GICP", "Axial", "axial_gicp"),
    ("GRAM rigid", "None", "rigid"),
    ("GRAM rigid", "Axial", "axial_rigid"),
    ("GRAM similarity", "None", "sim"),
    ("GRAM similarity", "Axial", "axial_sim"),
    ("CSDA", "Independent solution", "CSDA"),
)


def finite_median(values) -> float | None:
    arr = np.asarray(values, float)
    valid = arr[np.isfinite(arr)]
    return float(np.median(valid)) if valid.size else None


def decode_npz(artifacts: dict[str, str], token: str) -> dict[str, np.ndarray]:
    """Decode a zlib+base64 NPZ bundle and verify its SHA-256 digest."""
    raw = zlib.decompress(base64.b64decode(artifacts[token]))
    assert hashlib.sha256(raw).hexdigest() == token
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def nearest_station(reference, source, values, tol_m: float = 0.30) -> np.ndarray:
    ref = np.asarray(reference, float)
    src = np.asarray(source, float)
    val = np.asarray(values, float)
    valid = np.isfinite(src)
    if not valid.any():
        return np.full(ref.shape, np.nan)
    ss, vv = src[valid], val[valid]
    idx = np.argmin(np.abs(ref[:, None] - ss[None, :]), axis=1)
    return np.where(np.abs(ref - ss[idx]) < tol_m, vv[idx], np.nan)


def physical_axis(case: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    line = np.asarray(case["polyline_s_xyz"], float)
    ctr = np.asarray(case["sim_frame"]["centre"], float)
    axis = np.asarray(case["sim_frame"]["axis"], float)
    q = (line[:, 1:] - ctr) @ axis
    assert np.isclose(axis @ axis, 1.0) and np.all(np.diff(line[:, 0]) > 0)
    assert np.all(np.diff(q) > 1e-6) or np.all(np.diff(q) < -1e-6)
    s_phys = np.interp(case["native_s"], line[:, 0], q, left=np.nan, right=np.nan)
    return s_phys, q, line[:, 0]


def project_section_centres(z: dict[str, np.ndarray], case: dict, sg: np.ndarray) -> np.ndarray:
    if "section_xyz" in z:
        xyz = np.asarray(z["section_xyz"], float)
    else:
        cu = np.interp(sg, z["sg"], z["cu"])
        cz = np.interp(sg, z["sg"], z["cz"])
        xyz = z["ctr"] + sg[:, None] * z["ea"] + cu[:, None] * z["el"] + cz[:, None] * z["ez"]
    ctr = np.asarray(case["sim_frame"]["centre"], float)
    axis = np.asarray(case["sim_frame"]["axis"], float)
    return (xyz - ctr) @ axis


def injected_truth(case: dict, s: np.ndarray, channel: str) -> np.ndarray:
    s_arr = np.asarray(s, float)
    out = np.zeros_like(s_arr)
    for b in case["bands"]:
        out += b[channel] * np.exp(-0.5 * ((s_arr - b["centre_m"]) / b["sigma_m"]) ** 2)
    return out


def level1_masks(case: dict, csda_profile: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = case["quality"]
    h, sg, v, u = (np.asarray(q[k], float) for k in ("heave_m", "sag_m", "closure_v_m", "split_unc_m"))
    ch = np.asarray(csda_profile["closure_h"], float)
    interior = ~np.asarray(q["edge"], bool)
    pre = interior & np.isfinite(ch) & np.asarray(q["split_coverage"], bool) & ~np.asarray(q["occluded"], bool) & (u <= 0.06)
    residual = np.abs(h + sg - v)
    if "raw_residual_m" in q:
        residual = np.asarray(q["raw_residual_m"], float)
    return interior, pre, pre & (residual <= 0.03), residual


def window_readings(s, y, centres) -> np.ndarray:
    """Return 1.5 m sliding-window medians of |y| requiring at least 3 finite stations."""
    s_arr = np.asarray(s, float)
    y_arr = np.abs(np.asarray(y, float))
    out = np.full(len(centres), np.nan, float)
    for i, x in enumerate(centres):
        vals = y_arr[(np.abs(s_arr - x) <= 0.75) & np.isfinite(y_arr)]
        if vals.size >= 3:
            out[i] = float(np.median(vals))
    return out


def event_peaks(s: np.ndarray, windows: np.ndarray, threshold: float) -> list[float]:
    idx = np.flatnonzero(windows > threshold)
    if not idx.size:
        return []
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    return [float(s[r[np.argmax(windows[r])]]) for r in runs]


def probit_quantiles(amplitudes: np.ndarray, hits: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """Fit grouped binomial probit curves on log amplitude via Fisher scoring."""
    x = np.log(amplitudes)
    frac = hits.sum(axis=1) / trials.sum(axis=1)
    norm = NormalDist()
    a = np.array([norm.inv_cdf(p) for p in np.clip(frac, 1e-12, 1.0 - 1e-12)])[:, None]
    b = np.zeros_like(a)
    erfc = np.vectorize(math.erfc, otypes=[float])
    for _ in range(60):
        eta = a + b * x
        p = np.clip(0.5 * erfc(-eta / math.sqrt(2.0)), 1e-12, 1.0 - 1e-12)
        pdf = np.exp(-0.5 * eta**2) / math.sqrt(2.0 * math.pi)
        fac = pdf / (p * (1.0 - p))
        w = trials * pdf * fac
        res = (hits - trials * p) * fac
        w0, w1, w2 = (np.sum(w * t, axis=1, keepdims=True) for t in (1.0, x, x * x))
        u0, u1 = (np.sum(res * t, axis=1, keepdims=True) for t in (1.0, x))
        det = w0 * w2 - w1 * w1
        ok = det > 1e-12 * w0 * w2
        da = np.divide(w2 * u0 - w1 * u1, det, out=np.zeros_like(det), where=ok)
        db = np.divide(w0 * u1 - w1 * u0, det, out=np.zeros_like(det), where=ok)
        step = np.maximum(1.0, np.max(np.abs(da + db * x), axis=1, keepdims=True))
        a += da / step
        b += db / step
        if max(float(np.max(np.abs(da))), float(np.max(np.abs(db)))) < 1e-10:
            break
    z = np.array([0.0, norm.inv_cdf(0.95)])
    logq = (z - a) / np.where(b > 1e-9, b, np.nan)
    logq[(frac == 0.0) | (frac == 1.0)] = math.log(1e6)
    return np.exp(np.minimum(np.nan_to_num(logq, nan=math.log(1e6)), math.log(1e6)))


def row_rmse(row: dict) -> float | None:
    min_n = 12 if row["support"] == "own" else 2
    return (row["sse_cm2"] / row["n"]) ** 0.5 if row["n"] >= min_n else None


def summarize_three_seed(rows: list[dict]) -> list[dict]:
    buckets: dict[tuple, list[float | None]] = defaultdict(list)
    for r in rows:
        key = (r["domain"], r["support"], r["segment"], r["channel"], r["method"])
        buckets[key].append(row_rmse(r))
    out = []
    for (dom, sup, seg, ch, m), vals in buckets.items():
        assert len(vals) == 3
        med = finite_median(vals) if (sup == "own" or all(v is not None for v in vals)) else None
        out.append(dict(domain=dom, support=sup, segment=seg, channel=ch, method=m, rmse_cm=med))
    return out


def compare_items(
    items: list[dict],
    domain: str,
    support: str,
    methods_order: tuple[str, ...] = EXTENDED_7,
    channel: str | None = None,
    segments=None,
) -> dict:
    sub = [
        r for r in items
        if r["domain"] == domain
        and r["support"] == support
        and (channel is None or r["channel"] == channel)
        and (segments is None or r["segment"] in segments)
    ]
    mat: dict[tuple, dict[str, float | None]] = {}
    for r in sub:
        key = (r["segment"], r["channel"], r.get("seed", 0))
        mat.setdefault(key, {})[r["method"]] = r["rmse_cm"] if "rmse_cm" in r else row_rmse(r)
    methods = [m for m in methods_order if any(m in v for v in mat.values())]
    unrounded = {m: finite_median([v.get(m) for v in mat.values()]) for m in methods}
    rounded_med = {
        m: finite_median([round(v[m], 3) for v in mat.values() if v.get(m) is not None])
        for m in methods
    }
    peers = [m for m in methods if m != "CSDA"]
    wins = {}
    for m in peers:
        pairs = [
            (round(v["CSDA"], 3), round(v[m], 3))
            for v in mat.values()
            if v.get("CSDA") is not None and v.get(m) is not None
        ]
        wins[m] = [sum(a < b for a, b in pairs), len(pairs)]
    strict = [
        round(v["CSDA"], 3) < min(round(v[m], 3) for m in peers if v.get(m) is not None)
        for v in mat.values()
        if v.get("CSDA") is not None and any(v.get(m) is not None for m in peers)
    ]
    return dict(
        median_rmse_cm=rounded_med,
        median_unrounded_cm=unrounded,
        csda_wins=wins,
        strict_leads=[sum(strict), len(strict)],
    )
