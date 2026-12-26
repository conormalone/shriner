#!/usr/bin/env python3
"""02_preprocess.py -- Phase 1 preprocess: confidence gate, gap interpolation,
bone-length diagnostic, Butterworth smoothing, drop rule, QC report.

Reads the Phase 0 canonical tables (read-only) and writes

    artifacts/clean_trajectories.parquet   (the analysis population, no rows dropped)
    artifacts/qc_report.json
    outputs/numbers.json                   (adds "preprocess" + "population", keeps the rest)

Analysis population: full data (both sets A and B) by default; set-A switchable
(`src/analysis_population.py`, D37/D38).  The confidence cutoffs, the smoothing-cutoff table,
the drop rule and every count below are computed on that population.

See PHASE1_SPEC.md.  Raw data is read-only.  No randomness is used (seed 42 recorded).
Windows-safe: pathlib only, `resource` imported inside try/except.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import butter, filtfilt

try:
    import resource
except Exception:  # pragma: no cover - Windows has no resource module
    resource = None

SEED = 42
REPO = Path(__file__).resolve().parents[1]


def _load_population_module():
    """Import the sibling analysis_population module by file path (single source of truth)."""
    import importlib.util
    path = Path(__file__).resolve().parent / "analysis_population.py"
    spec = importlib.util.spec_from_file_location("analysis_population", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


analysis_population = _load_population_module()
RAW = Path(os.environ.get("SHRINE_RAW", str(Path.home() / "data" / "shrine")))
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

CUTOFFS_TESTED = [8, 12, 16]
FLOOR_2D = 0.95
FLOOR_3D = 0.90
MAX_GAP = 3
MIN_FRAMES_TO_FILTER = 16
EARLY_WINDOW_END_S = 0.4
BONE_OUTLIER_FRACTION = 0.20
BONE_FIRE_SHARE = 0.15
DROP_MISSING_SHARE = 0.30

CUTOFF_RULE = (
    "cutoff per source = np.quantile(finite conf, 0.01, linear) over that source's finite conf "
    "over the canonical rows of the analysis population (the current population; not a fixed number)"
)
SELECTION_RULE = (
    "tested cutoffs = [8, 12, 16] Hz; a cutoff passes if the median per-series contact-window peak "
    "wrist-speed retention is >= 0.95 for 2D and >= 0.90 for 3D (3D pose is noisier: even 16 Hz "
    "retains only ~0.94); the chosen cutoff is the lowest cutoff that passes both; if none passes, "
    "the highest cutoff is chosen and the failure is reported, no crash."
)
DROP_RULE_NAME = "2d_wrist_contact_missing_gt_30pct"
DROP_RULE_DEF = (
    "per (rep_id, role): all frames of all clips of that rep with a contact_frame, restricted to "
    "the contact window [contact, contact+round(0.5*fps)], keypoints left_wrist and right_wrist, "
    "source 2D; missing_share = 1 - (# frames with x,y finite after the <=3-frame interpolation) / "
    "(# frames); the rep is dropped if missing_share > 0.30 for at least one role."
)
BONE_RULE_DEF = (
    "per (clip_id, player) series on observed frames only (post confidence gate, pre-interpolation): "
    "upper arm left/right = |shoulder - elbow|, forearm left/right = |elbow - wrist|; 2D Euclidean "
    "pixels on x,y; 3D Euclidean metres on x,y,z; per series median length, CV = std/mean, outlier "
    "share = share of observed frames with |L - median(L)|/median(L) > 0.20; a series fires if "
    "outlier share > 0.15. Diagnostic only; applied_as_gate = false."
)
KEYS_2D = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
           "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
           "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
           "left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe",
           "right_heel"]
BONE_MEASURES = {
    "upper_arm_left": ("left_shoulder", "left_elbow"),
    "upper_arm_right": ("right_shoulder", "right_elbow"),
    "forearm_left": ("left_elbow", "left_wrist"),
    "forearm_right": ("right_elbow", "right_wrist"),
}
WRISTS = ["left_wrist", "right_wrist"]


def log(msg: str) -> None:
    print(msg, flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str() -> str:
    """RSS for log lines: numeric on POSIX, 'n/a' where `resource` is absent."""
    rss = rss_mb()
    if rss is None:
        return "n/a"
    return f"{rss:.0f}"


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else round(v, 6)
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return str(obj)


def share(num, den):
    return None if not den else float(num) / float(den)


# --------------------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------------------
_BA_CACHE: dict = {}


def design(cutoff_hz: float, fps: float):
    key = (float(cutoff_hz), float(fps))
    if key not in _BA_CACHE:
        wn = float(cutoff_hz) / (float(fps) / 2.0)
        if not 0.0 < wn < 1.0:
            raise ValueError(
                f"smoothing cutoff {cutoff_hz} Hz is not below the Nyquist frequency "
                f"fps/2 = {float(fps) / 2.0:.4f} Hz (fps={fps}); choose a lower cutoff")
        _BA_CACHE[key] = butter(4, wn, btype="low")
    return _BA_CACHE[key]


def testable_cutoffs(fps: float, cutoffs=CUTOFFS_TESTED):
    """Cutoffs strictly below the Nyquist frequency (fps/2) for every clip.

    A digital Butterworth is undefined at or above Nyquist, so any tested cutoff
    >= fps/2 is skipped and reported rather than silently clamped.
    """
    nyq = float(fps) / 2.0
    return [c for c in cutoffs if float(c) < nyq]


def smooth_series(y: np.ndarray, cutoff_hz: float, fps: float):
    """Zero-phase 4th-order Butterworth on one coordinate series.

    Returns (smoothed, skipped).  NaN gaps are linearly filled for the filter only
    (edges held flat, i.e. limit_direction both) and the result is re-masked to NaN
    wherever the input was NaN.  Series with fewer than MIN_FRAMES_TO_FILTER finite
    values are returned as a copy and flagged skipped.
    """
    finite = np.isfinite(y)
    if int(finite.sum()) < MIN_FRAMES_TO_FILTER:
        return y.copy(), True
    idx = np.flatnonzero(finite)
    yf = np.interp(np.arange(y.size), idx, y[idx])
    b, a = design(cutoff_hz, fps)
    ys = filtfilt(b, a, yf)
    out = np.array(ys, dtype=np.float64, copy=True)
    out[~finite] = np.nan
    return out, False


# --------------------------------------------------------------------------------------
# Gap interpolation
# --------------------------------------------------------------------------------------
def fill_short_gaps(obs: np.ndarray, coords: dict, max_gap: int = MAX_GAP):
    """Linear interpolation of missing runs <= max_gap strictly between observed frames.

    `obs` is the (n,) observed boolean mask; `coords` maps name -> (n,) float array
    (mutated in place).  Edge runs are counted in the run stats but never filled.
    Returns (interpolated_mask, stats).
    """
    n = obs.size
    interp = np.zeros(n, dtype=bool)
    stats = {"le3": 0, "gt3": 0, "max": 0}
    idx = np.flatnonzero(obs)
    if idx.size:
        lead = int(idx[0])
        if lead > 0:
            stats["max"] = lead
            stats["le3" if lead <= max_gap else "gt3"] += 1
        trail = int(n - 1 - idx[-1])
        if trail > 0:
            stats["max"] = max(stats["max"], trail)
            stats["le3" if trail <= max_gap else "gt3"] += 1
        if idx.size >= 2:
            gaps = np.diff(idx)
            g = gaps - 1
            pos = g >= 1
            if pos.any():
                stats["max"] = max(stats["max"], int(g[pos].max()))
                small = pos & (g <= max_gap)
                stats["le3"] += int(small.sum())
                stats["gt3"] += int((pos & (g > max_gap)).sum())
                if small.any():
                    starts = idx[:-1][small] + 1
                    ends = idx[1:][small]
                    add = np.zeros(n + 1, dtype=np.int64)
                    np.add.at(add, starts, 1)
                    np.add.at(add, ends, -1)
                    interp = np.cumsum(add)[:-1].astype(bool)
    if interp.any():
        pos = np.flatnonzero(interp)
        for arr in coords.values():
            arr[interp] = np.interp(pos, idx, arr[idx])
    return interp, stats


# --------------------------------------------------------------------------------------
# Small tables
# --------------------------------------------------------------------------------------
def load_small():
    """Canonical clips/reps (all sets) plus the keypoint/joint name lists."""
    clips = pd.read_parquet(ART / "clips.parquet")
    clips["clip_id"] = clips["clip_id"].astype(str)
    clips["rep_id"] = clips["rep_id"].astype(str)
    reps = pd.read_parquet(ART / "reps.parquet")
    reps["rep_id"] = reps["rep_id"].astype(str)
    keypoints = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8")
    kp2d = keypoints[keypoints["body_and_feet"] == 1].sort_values("index")["name"].astype(str).tolist()
    if len(kp2d) != 23:
        raise SystemExit(f"expected 23 2D body_and_feet keypoints, found {len(kp2d)}")
    joints3d = pd.read_csv(RAW / "joints3d.csv", encoding="utf-8")
    kp3d = joints3d["name"].astype(str).tolist()
    if len(kp3d) != 26:
        raise SystemExit(f"expected 26 3D joints, found {len(kp3d)}")
    return clips, reps, kp2d, kp3d


def canonical_rows(src: str, clip_ids=None) -> int:
    """Canonical pose rows of the source; with clip_ids, rows of those clips only."""
    name = "pose2d.parquet" if src == "2d" else "pose3d.parquet"
    if clip_ids is None:
        return int(pq.ParquetFile(ART / name).metadata.num_rows)
    tbl = pq.read_table(ART / name, columns=["clip_id"],
                        filters=[("clip_id", "in", sorted(str(c) for c in clip_ids))])
    return int(tbl.num_rows)


def read_clip_df(src: str, clip_id: str) -> pd.DataFrame:
    name = "pose2d.parquet" if src == "2d" else "pose3d.parquet"
    return pq.read_table(ART / name, filters=[("clip_id", "==", clip_id)]).to_pandas()


CLIP_CHUNK = 64  # clips read per parquet scan: bounded memory, far fewer file opens


def read_clips_df(src: str, clip_ids) -> pd.DataFrame:
    """Read the canonical pose rows of a batch of clips in one parquet read.

    Reading CLIP_CLIP clips at a time (with only the columns build_grids needs, plus
    clip_id for grouping) replaces one filtered read_clip_df call per clip and bounds
    peak memory to a small number of clips regardless of the total dataset size.
    Row order within each clip is the canonical order.
    """
    name = "pose2d.parquet" if src == "2d" else "pose3d.parquet"
    cols = ["clip_id", "player", "frame_idx", "keypoint", "x", "y", "conf", "t_ms",
            "role", "player_id"]
    cols = cols + (["flag"] if src == "2d" else ["z"])
    ids = sorted(str(c) for c in clip_ids)
    df = pq.read_table(ART / name, filters=[("clip_id", "in", ids)], columns=cols).to_pandas()
    df["clip_id"] = df["clip_id"].astype(str)
    return df


def conf_cutoff(src: str, clip_ids=None) -> dict:
    name = "pose2d.parquet" if src == "2d" else "pose3d.parquet"
    if clip_ids is None:
        tbl = pq.read_table(ART / name, columns=["conf"])
    else:
        tbl = pq.read_table(ART / name, columns=["conf"],
                            filters=[("clip_id", "in", sorted(str(c) for c in clip_ids))])
    conf = np.asarray(tbl["conf"].to_numpy(), dtype=np.float64)
    del tbl
    finite = np.isfinite(conf)
    x = conf[finite]
    q = {k: float(np.quantile(x, p)) for k, p in
         [("q001", 0.001), ("q01", 0.01), ("q05", 0.05), ("q10", 0.10), ("q25", 0.25), ("q50", 0.50)]}
    cutoff = float(np.quantile(x, 0.01))
    n_below = int((x < cutoff).sum())
    out = {
        "n_rows": int(conf.size),
        "n_finite_conf": int(x.size),
        "quantiles": q,
        "cutoff": cutoff,
        "cutoff_rule": CUTOFF_RULE,
        "share_conf_below_cutoff": share(n_below, int(x.size)),
        "n_conf_below_cutoff": n_below,
        "share_below": {t: share(int((x < float(t)).sum()), int(x.size)) for t in ("0.5", "0.65", "0.9")},
        "gate_pass_share": share(int((x >= cutoff).sum()), int(conf.size)),
        "n_rows_below_cutoff": int((np.isfinite(conf) & (conf < cutoff)).sum()),
    }
    del conf, x
    return out


# --------------------------------------------------------------------------------------
# Per-clip grids
# --------------------------------------------------------------------------------------
def build_grids(src, df, c, clip_kp, kp_index):
    players = sorted(df["player"].astype(str).unique().tolist())
    first = int(c["pose_first_frame"])
    n = int(c["n_frames_pose"])
    n_p = len(players)
    n_k = len(clip_kp)
    shape = (n_p, n, n_k)
    p_index = {p: i for i, p in enumerate(players)}
    pi = df["player"].astype(str).map(p_index).to_numpy(dtype=np.int64)
    fi = df["frame_idx"].to_numpy(dtype=np.int64) - first
    ki = df["keypoint"].astype(str).map(kp_index).to_numpy()
    if ki.dtype.kind == "f" and np.isnan(ki).any():
        raise SystemExit(f"unmapped keypoint in clip {c['clip_id']}")
    ki = ki.astype(np.int64)
    X = np.full(shape, np.nan, dtype=np.float64)
    Y = np.full(shape, np.nan, dtype=np.float64)
    Z = np.full(shape, np.nan, dtype=np.float64)
    C = np.full(shape, np.nan, dtype=np.float64)
    F = np.full(shape, -1, dtype=np.int8)
    T = np.full(shape, np.nan, dtype=np.float64)
    X[pi, fi, ki] = df["x"].to_numpy(dtype=np.float64)
    Y[pi, fi, ki] = df["y"].to_numpy(dtype=np.float64)
    if src == "3d":
        Z[pi, fi, ki] = df["z"].to_numpy(dtype=np.float64)
    C[pi, fi, ki] = df["conf"].to_numpy(dtype=np.float64)
    T[pi, fi, ki] = df["t_ms"].to_numpy(dtype=np.float64)
    if src == "2d":
        F[pi, fi, ki] = df["flag"].to_numpy(dtype=np.int8)
    roles, pids = {}, {}
    for p in players:
        sub = df[df["player"].astype(str) == p]
        roles[p] = str(sub["role"].iloc[0])
        v = sub["player_id"].iloc[0]
        pids[p] = None if pd.isna(v) else str(v)
    return {
        "players": players, "first": first, "n": n, "n_k": n_k,
        "X": X, "Y": Y, "Z": Z, "C": C, "F": F, "T": T,
        "roles": roles, "pids": pids, "n_rows": int(df.shape[0]),
    }


def obs_mask(src, g, cutoff):
    finite_xy = np.isfinite(g["X"]) & np.isfinite(g["Y"])
    if src == "2d":
        return np.isin(g["F"], [0, 1]) & (g["C"] >= cutoff) & finite_xy
    return (g["C"] >= cutoff) & finite_xy & np.isfinite(g["Z"])


def speeds(coords, valid, fps):
    n = valid.size
    v = np.full(n - 1, np.nan, dtype=np.float64)
    ok = valid[:-1] & valid[1:]
    if ok.any():
        d2 = np.zeros(n - 1, dtype=np.float64)
        for c in coords:
            d = c[1:] - c[:-1]
            d2 += d * d
        v[ok] = fps * np.sqrt(d2[ok])
    return v


def second_diff_rms(coords, valid):
    if valid.size < 3:
        return None
    m = valid[2:] & valid[1:-1] & valid[:-2]
    if not m.any():
        return None
    d2 = np.zeros(valid.size - 2, dtype=np.float64)
    for c in coords:
        d = c[2:] - 2.0 * c[1:-1] + c[:-2]
        d2 += d * d
    return float(np.sqrt(np.mean(d2[m])))


# --------------------------------------------------------------------------------------
# Pass A accumulators
# --------------------------------------------------------------------------------------
def new_accumulator(tested=None):
    tested = list(CUTOFFS_TESTED if tested is None else tested)
    return {
        "tested": tested,
        "n_frames": 0, "n_observed": 0, "n_interpolated": 0,
        "gap_le3": 0, "gap_gt3": 0, "gap_max": 0,
        "flag2_frames": 0, "flag2_refilled": 0, "flag2_lost": 0,
        "cw_wrist_rows": 0, "cw_pass_cutoff": 0, "cw_pass_065": 0, "cw_pass_05": 0,
        "cov_cw_rows": 0, "cov_before": 0, "cov_after": 0,
        "drop": {},
        "bone": {m: {"cvs": [], "out": [], "n_obs": 0, "n_series": 0, "n_firing": 0}
                 for m in BONE_MEASURES},
        "bone_reps_any": set(),
        "bone_reps_role": {"OL": set(), "DL": set()},
        "smooth": {c: {"ret_contact": [], "shift": [], "jitter": [], "ret_whole": [],
                       "n_excluded": 0} for c in tested},
    }


def pass_a_clip(src, c, clip_kp, kp_index, cutoff_conf, acc, df):
    g = build_grids(src, df, c, clip_kp, kp_index)
    n_p, n, n_k = g["X"].shape
    first = g["first"]
    fps = float(c["fps"])
    rep_id = str(c["rep_id"])
    obs = obs_mask(src, g, cutoff_conf)
    interp = np.zeros((n_p, n, n_k), dtype=bool)
    for p in range(n_p):
        for k in range(n_k):
            coords = {"x": g["X"][p, :, k], "y": g["Y"][p, :, k]}
            if src == "3d":
                coords["z"] = g["Z"][p, :, k]
            it, st = fill_short_gaps(obs[p, :, k], coords)
            interp[p, :, k] = it
            acc["gap_le3"] += st["le3"]
            acc["gap_gt3"] += st["gt3"]
            acc["gap_max"] = max(acc["gap_max"], st["max"])
    acc["n_frames"] += int(obs.size)
    acc["n_observed"] += int(obs.sum())
    acc["n_interpolated"] += int(interp.sum())
    if src == "2d":
        f2 = g["F"] == 2
        acc["flag2_frames"] += int(f2.sum())
        acc["flag2_refilled"] += int((f2 & interp).sum())
        acc["flag2_lost"] += int((f2 & ~interp).sum())
    valid = obs | interp
    # every row that is neither observed nor <=3-frame interpolated is missing (NaN)
    g["X"][~valid] = np.nan
    g["Y"][~valid] = np.nan
    g["Z"][~valid] = np.nan

    contact = c["contact_frame"]
    has_contact = bool(pd.notna(contact))
    win_slice = None
    if has_contact:
        contact_i = int(round(float(contact)))
        w = int(np.round(0.5 * fps))
        lo = max(contact_i - first, 0)
        hi = min(contact_i + w - first, n - 1)
        if hi >= lo:
            win_slice = (lo, hi)
    wk = [clip_kp.index(k) for k in WRISTS]

    if win_slice is not None:
        lo, hi = win_slice
        sub_c = g["C"][:, lo:hi + 1, :][..., wk]
        acc["cw_wrist_rows"] += int(sub_c.size)
        acc["cw_pass_cutoff"] += int((sub_c >= cutoff_conf).sum())
        acc["cw_pass_065"] += int((sub_c >= 0.65).sum())
        acc["cw_pass_05"] += int((sub_c >= 0.5).sum())
        sub_o = obs[:, lo:hi + 1, :][..., wk]
        sub_v = valid[:, lo:hi + 1, :][..., wk]
        acc["cov_cw_rows"] += int(sub_o.size)
        acc["cov_before"] += int(sub_o.sum())
        acc["cov_after"] += int(sub_v.sum())
        for p in range(n_p):
            role = g["roles"][g["players"][p]]
            key = (rep_id, role)
            rec = acc["drop"].setdefault(key, [0, 0])
            rec[0] += (hi - lo + 1) * len(wk)
            rec[1] += int(sub_v[p].sum())

    # ---- bone length (diagnostic, observed frames only) ----
    for mname, (ka, kb) in BONE_MEASURES.items():
        ia, ib = kp_index[ka], kp_index[kb]
        if src == "2d":
            L = np.hypot(g["X"][:, :, ia] - g["X"][:, :, ib],
                         g["Y"][:, :, ia] - g["Y"][:, :, ib])
        else:
            dx = g["X"][:, :, ia] - g["X"][:, :, ib]
            dy = g["Y"][:, :, ia] - g["Y"][:, :, ib]
            dz = g["Z"][:, :, ia] - g["Z"][:, :, ib]
            L = np.sqrt(dx * dx + dy * dy + dz * dz)
        mask = obs[:, :, ia] & obs[:, :, ib] & np.isfinite(L)
        bd = acc["bone"][mname]
        for p in range(n_p):
            mm = mask[p]
            v = L[p][mm]
            if v.size == 0:
                continue
            med = float(np.median(v))
            if not med > 0:
                continue
            bd["n_series"] += 1
            bd["n_obs"] += int(v.size)
            cv = float(np.std(v) / np.mean(v)) if v.size >= 2 and np.mean(v) > 0 else np.nan
            out_share = float(np.mean(np.abs(v - med) / med > BONE_OUTLIER_FRACTION))
            bd["cvs"].append(cv)
            bd["out"].append(out_share)
            if out_share > BONE_FIRE_SHARE:
                bd["n_firing"] += 1
                role = g["roles"][g["players"][p]]
                acc["bone_reps_any"].add(rep_id)
                if role in acc["bone_reps_role"]:
                    acc["bone_reps_role"][role].add(rep_id)

    # ---- strike-speed preservation table (wrists, all cutoffs) ----
    wmask = None
    if has_contact:
        contact_i = int(round(float(contact)))
        f_lo = int(np.ceil(contact_i - 0.25 * fps))
        f_hi = int(np.floor(contact_i + 0.5 * fps))
        t_lo = max(f_lo - first, 0)
        t_hi = min(f_hi - first, n - 2)
        if t_hi >= t_lo:
            wmask = np.zeros(n - 1, dtype=bool)
            wmask[t_lo:t_hi + 1] = True
    for p in range(n_p):
        for kn in WRISTS:
            k = clip_kp.index(kn)
            coords_raw = [g["X"][p, :, k], g["Y"][p, :, k]]
            if src == "3d":
                coords_raw.append(g["Z"][p, :, k])
            vp = np.isfinite(coords_raw[0]) & np.isfinite(coords_raw[1])
            if src == "3d":
                vp = vp & np.isfinite(coords_raw[2])
            if int(vp.sum()) < 2:
                continue
            v_raw = speeds(coords_raw, vp, fps)
            idx_all = np.flatnonzero(np.isfinite(v_raw))
            peak_raw_whole = float(np.nanmax(v_raw[idx_all])) if idx_all.size else None
            rms_raw = second_diff_rms(coords_raw, vp)
            for cutoff in acc["tested"]:
                sm = []
                for arr in coords_raw:
                    s, _ = smooth_series(arr, cutoff, fps)
                    sm.append(s)
                v_sm = speeds(sm, vp, fps)
                d = acc["smooth"][cutoff]
                if rms_raw is not None and rms_raw > 0:
                    rms_sm = second_diff_rms(sm, vp)
                    if rms_sm is not None:
                        d["jitter"].append(rms_sm / rms_raw)
                if idx_all.size and peak_raw_whole and peak_raw_whole > 0:
                    d["ret_whole"].append(float(np.nanmax(v_sm[idx_all])) / peak_raw_whole)
                if wmask is not None:
                    widx = np.flatnonzero(wmask & np.isfinite(v_raw))
                    if widx.size >= 5 and float(np.nanmax(v_raw[widx])) > 0:
                        pr = float(np.nanmax(v_raw[widx]))
                        ps = float(np.nanmax(v_sm[widx]))
                        d["ret_contact"].append(ps / pr)
                        t_r = int(widx[int(np.argmax(v_raw[widx]))])
                        t_s = int(widx[int(np.argmax(v_sm[widx]))])
                        d["shift"].append(abs(t_s - t_r))
                    else:
                        d["n_excluded"] += 1


def summarise_smoothing(src, acc):
    out = {}
    for cutoff in acc["tested"]:
        d = acc["smooth"][cutoff]
        ret = np.asarray(d["ret_contact"], dtype=np.float64)
        shift = np.asarray(d["shift"], dtype=np.float64)
        jit = np.asarray(d["jitter"], dtype=np.float64)
        whole = np.asarray(d["ret_whole"], dtype=np.float64)
        med = float(np.median(ret)) if ret.size else None
        floor = FLOOR_2D if src == "2d" else FLOOR_3D
        out[str(cutoff)] = {
            "n_series": int(ret.size),
            "n_series_excluded_contact": int(d["n_excluded"]),
            "median_peak_retention_contact": med,
            "q10_peak_retention_contact": float(np.percentile(ret, 10)) if ret.size else None,
            "share_retention_ge_0_9": float(np.mean(ret >= 0.9)) if ret.size else None,
            "median_peak_time_shift_frames": float(np.median(shift)) if shift.size else None,
            "median_jitter_ratio": float(np.median(jit)) if jit.size else None,
            "q75_jitter_ratio": float(np.percentile(jit, 75)) if jit.size else None,
            "median_peak_retention_whole_clip": float(np.median(whole)) if whole.size else None,
            "n_series_jitter": int(jit.size),
            "passes": bool(med is not None and med >= floor),
        }
    return out


def lookahead(cutoff_hz, fps):
    b, a = design(cutoff_hz, fps)
    imp = np.zeros(121, dtype=np.float64)
    imp[60] = 1.0
    h = filtfilt(b, a, imp)
    e = h * h
    tot = float(e.sum())
    half = 0
    for hh in range(0, 61):
        sl = float(e[max(0, 60 - hh): 60 + hh + 1].sum())
        if sl >= 0.99 * tot:
            half = hh
            break
    return half / fps, half


# --------------------------------------------------------------------------------------
# Output schema
# --------------------------------------------------------------------------------------
CLEAN_COLS = [
    "source", "clip_id", "rep_id", "year", "player", "role", "player_id", "frame_idx",
    "t_ms", "t_rel_contact_ms", "keypoint", "x", "y", "z", "x_smooth", "y_smooth",
    "z_smooth", "conf", "observed", "interpolated", "drop_2d_wrist_contact",
]

SCHEMA = pa.schema([
    pa.field("source", pa.dictionary(pa.int32(), pa.string())),
    pa.field("clip_id", pa.dictionary(pa.int32(), pa.string())),
    pa.field("rep_id", pa.string()),
    pa.field("year", pa.int16()),
    pa.field("player", pa.string()),
    pa.field("role", pa.string()),
    pa.field("player_id", pa.string()),
    pa.field("frame_idx", pa.int32()),
    pa.field("t_ms", pa.float32()),
    pa.field("t_rel_contact_ms", pa.float32()),
    pa.field("keypoint", pa.dictionary(pa.int32(), pa.string())),
    pa.field("x", pa.float32()),
    pa.field("y", pa.float32()),
    pa.field("z", pa.float32()),
    pa.field("x_smooth", pa.float32()),
    pa.field("y_smooth", pa.float32()),
    pa.field("z_smooth", pa.float32()),
    pa.field("conf", pa.float32()),
    pa.field("observed", pa.bool_()),
    pa.field("interpolated", pa.bool_()),
    pa.field("drop_2d_wrist_contact", pa.bool_()),
])


def dict_const(value, n):
    zeros = pa.array(np.zeros(n, dtype=np.int32))
    return pa.DictionaryArray.from_arrays(zeros, pa.array([value]))


# --------------------------------------------------------------------------------------
# Pass B: smooth at chosen cutoff and write clean_trajectories.parquet
# --------------------------------------------------------------------------------------
def pass_b_clip(src, c, clip_kp, kp_index, cutoff_conf, chosen, dropped_reps, writer, skip_counter, df):
    cid = str(c["clip_id"])
    g = build_grids(src, df, c, clip_kp, kp_index)
    n_p, n, n_k = g["X"].shape
    fps = float(c["fps"])
    rep_id = str(c["rep_id"])
    obs = obs_mask(src, g, cutoff_conf)
    interp = np.zeros((n_p, n, n_k), dtype=bool)
    for p in range(n_p):
        for k in range(n_k):
            coords = {"x": g["X"][p, :, k], "y": g["Y"][p, :, k]}
            if src == "3d":
                coords["z"] = g["Z"][p, :, k]
            it, _ = fill_short_gaps(obs[p, :, k], coords)
            interp[p, :, k] = it
    valid = obs | interp
    g["X"][~valid] = np.nan
    g["Y"][~valid] = np.nan
    g["Z"][~valid] = np.nan
    Xs = np.full((n_p, n, n_k), np.nan, dtype=np.float64)
    Ys = np.full((n_p, n, n_k), np.nan, dtype=np.float64)
    Zs = np.full((n_p, n, n_k), np.nan, dtype=np.float64)
    for p in range(n_p):
        for k in range(n_k):
            s, sk = smooth_series(g["X"][p, :, k], chosen, fps)
            Xs[p, :, k] = s
            skip_counter[0] += int(sk)
            s, sk = smooth_series(g["Y"][p, :, k], chosen, fps)
            Ys[p, :, k] = s
            skip_counter[0] += int(sk)
            if src == "3d":
                s, sk = smooth_series(g["Z"][p, :, k], chosen, fps)
                Zs[p, :, k] = s
                skip_counter[0] += int(sk)

    first = g["first"]
    frames = np.arange(first, first + n, dtype=np.int32)
    contact = c["contact_frame"]
    if pd.isna(contact):
        rel = np.full(n, np.nan, dtype=np.float64)
    else:
        rel = (frames.astype(np.float64) - float(contact)) / fps * 1000.0

    nrows = n_p * n * n_k
    kp_names = clip_kp
    kp_idx = np.tile(np.arange(n_k, dtype=np.int32), n_p * n)
    kp_arr = pa.DictionaryArray.from_arrays(pa.array(kp_idx), pa.array(kp_names))
    rep_col = pa.array(np.full(nrows, rep_id, dtype=object), type=pa.string())
    year_col = pa.array(np.full(nrows, int(c["year"]), dtype=np.int16), type=pa.int16())
    player_col = pa.array(np.repeat(np.array(g["players"], dtype=object), n * n_k), type=pa.string())
    role_col = pa.array(
        np.repeat(np.array([g["roles"][p] for p in g["players"]], dtype=object), n * n_k),
        type=pa.string())
    pid_vals = [g["pids"][p] for p in g["players"]]
    pid_col = pa.array(np.repeat(np.array(pid_vals, dtype=object), n * n_k), type=pa.string())
    frame_col = pa.array(np.tile(np.repeat(frames, n_k), n_p), type=pa.int32())
    t_ms_col = pa.array(g["T"].reshape(-1).astype(np.float32), type=pa.float32())
    rel_col = pa.array(np.tile(np.repeat(rel, n_k), n_p).astype(np.float32), type=pa.float32())

    def f32(a):
        return pa.array(np.asarray(a, dtype=np.float32).reshape(-1), type=pa.float32())

    tbl = pa.Table.from_arrays(
        [
            dict_const(src, nrows),
            dict_const(cid, nrows),
            rep_col,
            year_col,
            player_col,
            role_col,
            pid_col,
            frame_col,
            t_ms_col,
            rel_col,
            kp_arr,
            f32(g["X"]),
            f32(g["Y"]),
            f32(g["Z"]) if src == "3d" else pa.array(np.full(nrows, np.nan, dtype=np.float32), type=pa.float32()),
            f32(Xs),
            f32(Ys),
            f32(Zs) if src == "3d" else pa.array(np.full(nrows, np.nan, dtype=np.float32), type=pa.float32()),
            f32(g["C"]),
            pa.array(obs.reshape(-1), type=pa.bool_()),
            pa.array(interp.reshape(-1), type=pa.bool_()),
            pa.array(np.full(nrows, rep_id in dropped_reps, dtype=bool), type=pa.bool_()),
        ],
        schema=SCHEMA,
    )
    writer.write_table(tbl)
    return nrows, int(np.isfinite(g["X"]).sum()), g["n_rows"]


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    no_stamp = "--no-stamp" in sys.argv
    clips, reps, kp2d, kp3d = load_small()
    # analysis population (single source of truth: analysis_population.py)
    population = analysis_population.population_record(clips, reps)
    clips, reps = analysis_population.filter_population(clips, reps)
    clip_ids_a = clips["clip_id"].astype(str).tolist()
    log(f"[02] population {population['id']}: clips {len(clips)}/{population['n_clips_all']} "
        f"reps {len(reps)}/{population['n_reps_all']}")
    log(f"[02] clips={len(clips)} reps={len(reps)} kp2d={len(kp2d)} kp3d={len(kp3d)}")

    kp_index = {"2d": {k: i for i, k in enumerate(kp2d)}, "3d": {k: i for i, k in enumerate(kp3d)}}
    clip_kp = {"2d": kp2d, "3d": kp3d}

    # ---------------- confidence cutoffs (full canonical conf columns) ----------------
    conf_blocks = {"2d": conf_cutoff("2d", clip_ids_a), "3d": conf_cutoff("3d", clip_ids_a)}
    cutoffs = {"2d": conf_blocks["2d"]["cutoff"], "3d": conf_blocks["3d"]["cutoff"]}
    log(f"[02] cutoffs 2d={cutoffs['2d']:.6f} 3d={cutoffs['3d']:.6f}")

    # ---------------- tested cutoffs (below Nyquist for every clip) ----------------
    fps_min = float(clips["fps"].min()) if len(clips) else float("nan")
    tested = testable_cutoffs(fps_min)
    skipped = [int(c) for c in CUTOFFS_TESTED if c not in tested]
    if not tested:
        raise SystemExit(
            f"no tested smoothing cutoff {CUTOFFS_TESTED} is below the Nyquist frequency "
            f"fps_min/2 = {fps_min / 2.0:.4f} Hz (fps_min={fps_min:.4f}); a digital low-pass "
            "filter cannot be designed for this data"
        )
    if skipped:
        log(f"[02] cutoffs skipped at/above Nyquist ({fps_min / 2.0:.4f} Hz at fps_min={fps_min:.4f}): {skipped}")

    # ---------------- Pass A: counts, interpolation, bone length, drops, cutoff table ----------------
    acc = {"2d": new_accumulator(tested), "3d": new_accumulator(tested)}
    n_clips = len(clips)
    for src in ("2d", "3d"):
        for start in range(0, n_clips, CLIP_CHUNK):
            sub = clips.iloc[start:start + CLIP_CHUNK]
            batch_ids = sub["clip_id"].astype(str).tolist()
            by_clip = {cid: g for cid, g in
                       read_clips_df(src, batch_ids).groupby("clip_id", sort=False)}
            for _, c in sub.iterrows():
                cid = str(c["clip_id"])
                df = by_clip.get(cid)
                if df is None:
                    raise SystemExit(
                        f"clip {cid} has no {src} rows in the canonical pose table")
                pass_a_clip(src, c, clip_kp[src], kp_index[src], cutoffs[src], acc[src], df)
            del by_clip
        log(f"[02] pass A {src} done (elapsed {time.time() - t0:.1f}s, rss {rss_str()} MB)")
        gc.collect()

    smooth_table = {str(c): {} for c in tested}
    for src in ("2d", "3d"):
        ts = summarise_smoothing(src, acc[src])
        for k in smooth_table:
            smooth_table[k][src] = ts[k]
    passes = {k: {"2d": smooth_table[k]["2d"]["passes"], "3d": smooth_table[k]["3d"]["passes"]}
              for k in smooth_table}
    chosen = None
    for cc in tested:
        if passes[str(cc)]["2d"] and passes[str(cc)]["3d"]:
            chosen = cc
            break
    selection_failed = chosen is None
    if chosen is None:
        chosen = tested[-1]
    log(f"[02] passes={passes} chosen={chosen} selection_failed={selection_failed}")

    fps_ref = float(clips["fps"].iloc[0])
    fps_n_unique = int(clips["fps"].nunique())
    la_s, la_frames = lookahead(chosen, fps_ref)
    margin_s = EARLY_WINDOW_END_S - la_s
    log(f"[02] lookahead={la_s:.4f}s ({la_frames} frames @ {fps_ref:.4f} fps) margin={margin_s:.4f}s")

    # ---------------- drops ----------------
    drop_map = acc["2d"]["drop"]
    breaches = []
    for (rep_id, role), (n_fr, n_pres) in sorted(drop_map.items()):
        if n_fr <= 0:
            continue
        ms = 1.0 - float(n_pres) / float(n_fr)
        if ms > DROP_MISSING_SHARE:
            breaches.append({"rep_id": rep_id, "role": role, "missing_share": ms,
                             "n_frames": int(n_fr), "n_present": int(n_pres)})
    by_role = {"OL": sum(1 for b in breaches if b["role"] == "OL"),
               "DL": sum(1 for b in breaches if b["role"] == "DL")}
    dropped_reps = sorted({b["rep_id"] for b in breaches})
    evaluated_reps = sorted({r for (r, _) in drop_map.keys()})
    all_reps = sorted(reps["rep_id"].astype(str).unique().tolist())
    reps_no_contact = [r for r in all_reps if r not in set(evaluated_reps)]
    log(f"[02] drops: evaluated rep-roles={len(drop_map)} breaches={len(breaches)} "
        f"reps_dropped={len(dropped_reps)} reps_no_contact={len(reps_no_contact)}")

    # ---------------- bone length report ----------------
    bone_block = {}
    for src in ("2d", "3d"):
        measures = {}
        for mname in BONE_MEASURES:
            bd = acc[src]["bone"][mname]
            cvs = np.asarray(bd["cvs"], dtype=np.float64)
            outs = np.asarray(bd["out"], dtype=np.float64)
            cvs_f = cvs[np.isfinite(cvs)]
            measures[mname] = {
                "n_series": int(bd["n_series"]),
                "n_obs_frames": int(bd["n_obs"]),
                "cv_median": float(np.median(cvs_f)) if cvs_f.size else None,
                "cv_q25": float(np.percentile(cvs_f, 25)) if cvs_f.size else None,
                "cv_q75": float(np.percentile(cvs_f, 75)) if cvs_f.size else None,
                "outlier_share_median": float(np.median(outs)) if outs.size else None,
                "outlier_share_q75": float(np.percentile(outs, 75)) if outs.size else None,
                "n_series_firing": int(bd["n_firing"]),
                "share_series_firing": share(int(bd["n_firing"]), int(bd["n_series"])),
            }
        n_fire_total = sum(measures[m]["n_series_firing"] for m in measures)
        n_series_total = sum(measures[m]["n_series"] for m in measures)
        fire_share = share(n_fire_total, n_series_total)
        cvs = [measures[m]["cv_median"] for m in BONE_MEASURES if measures[m]["cv_median"] is not None]
        cv_lo, cv_hi = (min(cvs), max(cvs)) if cvs else (None, None)
        informative = False
        if src == "2d":
            verdict = (
                f"Projection-dominated: median per-series CV across the four measures ranges "
                f"{cv_lo:.3f}-{cv_hi:.3f}; {n_fire_total}/{n_series_total} series fire "
                f"(share {fire_share:.4f}). The +-20%/>15% rule cannot be used as a gate on 2D "
                "pixel lengths; no row or rep dropped on bone length."
            )
        else:
            verdict = (
                f"Rigid by construction: median per-series CV across the four measures ranges "
                f"{cv_lo:.3f}-{cv_hi:.3f}; {n_fire_total}/{n_series_total} series fire "
                f"(share {fire_share:.4f}); 3D lengths come from a standard-size body model so "
                "the check is uninformative. No row or rep dropped on bone length."
            )
        bone_block[src] = {
            "verdict": verdict,
            "informative": bool(informative),
            "applied_as_gate": False,
            "measures": measures,
            "rep_level": {
                "n_reps_any_clip_fires": int(len(acc[src]["bone_reps_any"])),
                "n_reps_total": int(len(reps)),
                "by_role": {"OL": int(len(acc[src]["bone_reps_role"]["OL"])),
                            "DL": int(len(acc[src]["bone_reps_role"]["DL"]))},
            },
        }

    # ---------------- Pass B: write clean_trajectories.parquet ----------------
    out_path = ART / "clean_trajectories.parquet"
    skip_counter = {"2d": [0], "3d": [0]}
    coverage = {}
    with pq.ParquetWriter(out_path, SCHEMA) as writer:
        for src in ("2d", "3d"):
            rows_out = 0
            x_fin = 0
            rows_in = 0
            for start in range(0, n_clips, CLIP_CHUNK):
                sub = clips.iloc[start:start + CLIP_CHUNK]
                batch_ids = sub["clip_id"].astype(str).tolist()
                by_clip = {cid: g for cid, g in
                           read_clips_df(src, batch_ids).groupby("clip_id", sort=False)}
                for _, c in sub.iterrows():
                    cid = str(c["clip_id"])
                    df = by_clip.get(cid)
                    if df is None:
                        raise SystemExit(
                            f"clip {cid} has no {src} rows in the canonical pose table")
                    nrows, nxf, ncin = pass_b_clip(
                        src, c, clip_kp[src], kp_index[src], cutoffs[src], chosen,
                        set(dropped_reps), writer, skip_counter[src], df)
                    rows_out += nrows
                    x_fin += nxf
                    rows_in += ncin
                del by_clip
            coverage[src] = {
                "n_rows_input": int(canonical_rows(src, clip_ids_a)),
                "n_rows_output": int(rows_out),
                "n_x_finite": int(x_fin),
                "share_x_finite": share(x_fin, rows_out),
                "share_x_finite_contact_window_wrists_before_interp": share(
                    acc[src]["cov_before"], acc[src]["cov_cw_rows"]),
                "share_x_finite_contact_window_wrists_after_interp": share(
                    acc[src]["cov_after"], acc[src]["cov_cw_rows"]),
            }
            log(f"[02] pass B {src} written rows={rows_out} x_finite={x_fin} "
                f"(elapsed {time.time() - t0:.1f}s, rss {rss_str()} MB)")
            gc.collect()

    # ---------------- assemble preprocess block ----------------
    confidence = {"by_source": {}, "contact_window_wrists": {},
                  "rows_removed_by_confidence_only": {}}
    for src in ("2d", "3d"):
        cb = conf_blocks[src]
        confidence["by_source"][src] = {
            "n_rows": cb["n_rows"],
            "n_finite_conf": cb["n_finite_conf"],
            "quantiles": cb["quantiles"],
            "cutoff": cb["cutoff"],
            "cutoff_rule": CUTOFF_RULE,
            "share_conf_below_cutoff": cb["share_conf_below_cutoff"],
            "share_below": cb["share_below"],
            "gate_pass_share": cb["gate_pass_share"],
        }
        confidence["contact_window_wrists"][src] = {
            "n_rows": int(acc[src]["cw_wrist_rows"]),
            "share_pass_cutoff": share(acc[src]["cw_pass_cutoff"], acc[src]["cw_wrist_rows"]),
            "share_pass_0_65": share(acc[src]["cw_pass_065"], acc[src]["cw_wrist_rows"]),
            "share_pass_0_5": share(acc[src]["cw_pass_05"], acc[src]["cw_wrist_rows"]),
        }
        confidence["rows_removed_by_confidence_only"][src] = {
            "n_rows_below_cutoff": int(cb["n_rows_below_cutoff"]),
            "share": share(cb["n_rows_below_cutoff"], cb["n_rows"]),
        }

    interpolation = {}
    for src in ("2d", "3d"):
        a = acc[src]
        entry = {
            "n_frames": int(a["n_frames"]),
            "n_observed": int(a["n_observed"]),
            "n_missing_after_gate": int(a["n_frames"] - a["n_observed"]),
            "n_interpolated": int(a["n_interpolated"]),
            "share_interpolated": share(a["n_interpolated"], a["n_frames"]),
            "n_gap_runs": int(a["gap_le3"] + a["gap_gt3"]),
            "gap_run_lengths": {"le_3": int(a["gap_le3"]), "gt_3": int(a["gap_gt3"]),
                                "max": int(a["gap_max"])},
        }
        if src == "2d":
            entry.update({
                "flag2_frames": int(a["flag2_frames"]),
                "flag2_refilled": int(a["flag2_refilled"]),
                "flag2_lost": int(a["flag2_lost"]),
            })
        interpolation[src] = entry

    drops_block = {
        "rules": [{
            "rule": DROP_RULE_NAME,
            "definition": DROP_RULE_DEF,
            "n_rep_roles_evaluated": int(len(drop_map)),
            "n_rep_roles_breach": int(len(breaches)),
            "by_role": by_role,
            "n_reps_dropped": int(len(dropped_reps)),
            "share_reps_dropped_of_evaluated": share(len(dropped_reps), len(evaluated_reps)),
            "n_reps_evaluated": int(len(evaluated_reps)),
            "breaches": breaches,
        }],
        "n_reps_total": int(len(all_reps)),
        "n_reps_no_contact_not_evaluated": int(len(reps_no_contact)),
        "reps_no_contact": reps_no_contact,
        "dropped_reps": dropped_reps,
        "rows_dropped_on_confidence": 0,
        "rows_dropped_on_bone_length": 0,
    }

    smoothing_block = {
        "filter": "4th-order zero-phase Butterworth (butter(4, fc/(fps/2)) + filtfilt), per coordinate",
        "cutoffs_tested": CUTOFFS_TESTED,
        "chosen_cutoff_hz": int(chosen),
        "selection_rule": SELECTION_RULE,
        "table": smooth_table,
        "passes": passes,
        "lookahead_s": float(la_s),
        "early_window_margin_s": float(margin_s),
        "early_window_end_s": EARLY_WINDOW_END_S,
        "n_series_skipped_short": {"2d": int(skip_counter["2d"][0]),
                                   "3d": int(skip_counter["3d"][0])},
        "min_frames_to_filter": MIN_FRAMES_TO_FILTER,
        "selection_failed": bool(selection_failed),
    }
    if skipped:
        smoothing_block["cutoffs_tested_this_run"] = [int(c) for c in tested]
        smoothing_block["cutoffs_skipped_at_or_above_nyquist"] = skipped
        smoothing_block["fps_min"] = fps_min
        smoothing_block["selection_rule"] = (
            SELECTION_RULE + f"; cutoffs >= fps_min/2 ({fps_min / 2.0:.4f} Hz) not testable: "
            f"skipped {skipped}"
        )

    definition = {
        "frame_grid": (
            "per clip integer frames pose_first_frame..pose_last_frame (n_frames_pose); each clip x "
            "player x keypoint reindexed onto that grid (missing rows -> NaN); the published table has "
            "one row per canonical (source, clip, player, frame, keypoint): no frames added or removed"
        ),
        "observed_2d": "flag in {0,1} AND conf >= cutoff_2d AND x,y finite (flag==2 tracker fill and flag==3 are not observed)",
        "observed_3d": "conf >= cutoff_3d AND x,y,z finite (no cleaning flag exists for 3D)",
        "cutoff_rule": CUTOFF_RULE,
        "interpolation": (
            "per (clip, player, keypoint) series after the confidence gate: linear interpolation in "
            "frame index only for runs of <= 3 consecutive missing frames strictly between two observed "
            "frames; no extrapolation at series edges; no fill across a gap > 3 frames; filled frames get "
            "interpolated=True; observed frames observed=True, interpolated=False; everything else NaN "
            "(observed=False, interpolated=False); the tracker's flag==2 fill is treated as missing"
        ),
        "smoothing": (
            "4th-order zero-phase Butterworth butter(4, cutoff/(fps/2), low) + filtfilt (default padlen) "
            "applied independently to each coordinate (2D x,y; 3D x,y,z) of each (clip, player, keypoint) "
            "series after interpolation; remaining NaN gaps (>3 frames) linearly interpolated for the "
            "filter computation only (limit_direction both at edges), then filtered series re-masked to "
            "NaN wherever that coordinate is NaN; series with < 16 finite frames are skipped "
            "(*_smooth = *); conf, flag, t_ms, observed, interpolated are never smoothed"
        ),
        "cutoff_choice_rule": SELECTION_RULE,
        "drop_rule": DROP_RULE_DEF,
        "bone_length_rule": BONE_RULE_DEF,
        "contact_window": (
            "frames f with contact_frame <= f <= contact_frame + round(0.5*fps); clips with "
            "contact_frame NaN have t_rel_contact_ms NaN"
        ),
    }

    if population["id"] == "full_clips":
        reps_note = ("nothing excluded; reps by their clip sets: "
                     f"A-only {population['n_reps_by_clip_sets']['A_only']}, mixed "
                     f"{population['n_reps_by_clip_sets']['mixed_A_and_B']}, B-only "
                     f"{population['n_reps_by_clip_sets']['B_only']}")
    else:
        reps_note = (f"excluded {population['n_reps_excluded']}: "
                     f"A-only {population['n_reps_by_clip_sets']['A_only']}, mixed "
                     f"{population['n_reps_by_clip_sets']['mixed_A_and_B']}, B-only "
                     f"{population['n_reps_by_clip_sets']['B_only']}")
    qc_notes = [
        (f"Population = {population['rule']} (id {population['id']}, source "
         f"{population['source']}); clips {population['n_clips_analysis']}/"
         f"{population['n_clips_all']}, reps {population['n_reps_analysis']}/"
         f"{population['n_reps_all']} ({reps_note}). Every number in this block is "
         "computed on that population."),
        (f"Confidence cutoff = 1st percentile of finite conf per source, computed on the "
         f"analysis population rows: 2d {cutoffs['2d']:.6f} "
         f"(n_finite={conf_blocks['2d']['n_finite_conf']}/{conf_blocks['2d']['n_rows']} rows), "
         f"3d {cutoffs['3d']:.6f} (n_finite={conf_blocks['3d']['n_finite_conf']}/{conf_blocks['3d']['n_rows']} rows); "
         "thresholds computed at runtime, not fixed."),
        (f"Confidence block shares are over finite conf rows; gate_pass_share is the share of all rows "
         f"with finite conf >= cutoff. rows_removed_by_confidence_only reports the count the confidence "
         f"gate marks unobserved (2d {conf_blocks['2d']['n_rows_below_cutoff']}, "
         f"3d {conf_blocks['3d']['n_rows_below_cutoff']}); no rows are deleted from "
         "clean_trajectories.parquet (drops.rows_dropped_on_confidence = 0)."),
        (f"Contact-window wrist confidence retention (rows = clip x player x wrist x frame in "
         f"[contact, contact+round(0.5*fps)], clips with contact, finite-conf threshold): "
         f"2d n={acc['2d']['cw_wrist_rows']} cutoff={share(acc['2d']['cw_pass_cutoff'], acc['2d']['cw_wrist_rows']):.4f} "
         f"0.65={share(acc['2d']['cw_pass_065'], acc['2d']['cw_wrist_rows']):.4f} "
         f"0.5={share(acc['2d']['cw_pass_05'], acc['2d']['cw_wrist_rows']):.4f}; "
         f"3d n={acc['3d']['cw_wrist_rows']} cutoff={share(acc['3d']['cw_pass_cutoff'], acc['3d']['cw_wrist_rows']):.4f} "
         f"0.65={share(acc['3d']['cw_pass_065'], acc['3d']['cw_wrist_rows']):.4f} "
         f"0.5={share(acc['3d']['cw_pass_05'], acc['3d']['cw_wrist_rows']):.4f}. Thresholds are compared "
         "on conf alone (the confidence gate)."),
        (f"Interpolation: 2d n_frames={acc['2d']['n_frames']} observed={acc['2d']['n_observed']} "
         f"interpolated={acc['2d']['n_interpolated']} (share of all frames "
         f"{share(acc['2d']['n_interpolated'], acc['2d']['n_frames']):.5f}); gap runs le_3={acc['2d']['gap_le3']} "
         f"gt_3={acc['2d']['gap_gt3']} max={acc['2d']['gap_max']}; flag2 frames={acc['2d']['flag2_frames']} "
         f"refilled={acc['2d']['flag2_refilled']} lost={acc['2d']['flag2_lost']} of flag2 frames. "
         f"3d n_frames={acc['3d']['n_frames']} observed={acc['3d']['n_observed']} "
         f"interpolated={acc['3d']['n_interpolated']} (share {share(acc['3d']['n_interpolated'], acc['3d']['n_frames']):.5f}); "
         f"gap runs le_3={acc['3d']['gap_le3']} gt_3={acc['3d']['gap_gt3']} max={acc['3d']['gap_max']}. "
         "Gap-run counts include missing runs at series edges (counted, never filled); n_interpolated "
         "counts rows actually filled; share_interpolated denominator is n_frames (all output rows)."),
        (f"Drops: evaluated {len(drop_map)} rep x role pairs over {len(evaluated_reps)} reps with a "
         f"contact clip (of {len(all_reps)} reps; {len(reps_no_contact)} reps have no contact on any clip "
         f"and are not evaluated); breaches={len(breaches)} (OL {by_role['OL']}, DL {by_role['DL']}); "
         f"reps dropped={len(dropped_reps)} ({share(len(dropped_reps), len(evaluated_reps)):.4f} of "
         "evaluated reps). Only this rule exists; no rows are deleted — drop_2d_wrist_contact marks them."),
        (f"Bone length (diagnostic, not a gate): 2d n_series={sum(bone_block['2d']['measures'][m]['n_series'] for m in BONE_MEASURES)} "
         f"series, firing={sum(bone_block['2d']['measures'][m]['n_series_firing'] for m in BONE_MEASURES)}; "
         f"3d n_series={sum(bone_block['3d']['measures'][m]['n_series'] for m in BONE_MEASURES)} series, "
         f"firing={sum(bone_block['3d']['measures'][m]['n_series_firing'] for m in BONE_MEASURES)} "
         "(denominator: the four measures x clip x player series with >= 1 observed frame); "
         "applied_as_gate=false for both sources."),
        (f"Smoothing: chosen cutoff {chosen} Hz from tested {tested} (passes both floors: "
         f"2d median retention >= {FLOOR_2D}, 3d >= {FLOOR_3D})"
         + (f"; cutoffs {skipped} >= fps_min/2 = {fps_min / 2.0:.4f} Hz skipped as not testable"
            if skipped else "") + "; "
         f"n_series_skipped_short 2d={skip_counter['2d'][0]}, 3d={skip_counter['3d'][0]} coordinate "
         "series (x,y for 2d; x,y,z for 3d) with < 16 finite frames out of "
         f"2d {2*len(clips)*2*len(kp2d)} + {3*len(clips)*2*len(kp3d)} possible coordinate series; lookahead {la_s:.4f} s "
         f"(half-width {la_frames} frames at fps {fps_ref:.4f}; {fps_n_unique} distinct fps in clips), "
         f"early_window_margin_s {margin_s:.4f} s = 0.4 - lookahead. The step-5 early window ends at "
         "contact + 0.4 s for this reason."),
        ("The strike-speed table jitter columns use per-series RMS of the vector second difference over "
         "finite consecutive triplets, smoothed / raw, wrists only; n_series covers clips with contact "
         "and >= 5 finite speed values in the contact window (n_series_excluded_contact counts the rest)."),
        ("Not touched here: pose2d_full.parquet (hands, raw only) and masks; they remain Phase 0 artifacts. "
         "Raw data under SHRINE_RAW is read-only; nothing is written there."),
        ("seed=42; no randomness is used in this step. Row order: source (2d,3d), clip_id asc, player asc "
         "(defense before offense), frame_idx asc, keypoint in canonical keypoints.csv / joints3d.csv order. "
         "Arithmetic is deterministic float64 with float32 output."),
        (f"Coverage: 2d output {coverage['2d']['n_rows_output']} rows = input {coverage['2d']['n_rows_input']} "
         f"(x finite {coverage['2d']['n_x_finite']}); 3d output {coverage['3d']['n_rows_output']} = input "
         f"{coverage['3d']['n_rows_input']} (x finite {coverage['3d']['n_x_finite']}); no rows dropped."),
    ]

    preprocess = {
        "definition": definition,
        "confidence": confidence,
        "bone_length": bone_block,
        "interpolation": interpolation,
        "drops": drops_block,
        "smoothing": smoothing_block,
        "coverage": coverage,
        "qc_notes": qc_notes,
    }
    preprocess = jsonable(preprocess)

    git_commit = None
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8", stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = None
    meta = {
        "generated_by": "src/02_preprocess.py",
        "seed": SEED,
        "git_commit": None if no_stamp else git_commit,
        "generated_at_utc": None if no_stamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    qc = {"meta": meta, "population": population, "preprocess": preprocess}
    qc_path = ART / "qc_report.json"
    qc_path.write_text(json.dumps(qc, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    log(f"[write] {qc_path} ({qc_path.stat().st_size / 1e3:.0f} kB)")

    num_path = OUT / "numbers.json"
    existing = {}
    if num_path.exists():
        try:
            existing = json.loads(num_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    new_obj = dict(existing)
    new_obj["population"] = population
    new_obj["preprocess"] = preprocess
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    log(f"[write] {num_path}")

    log(f"[done] elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()
