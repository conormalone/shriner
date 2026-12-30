#!/usr/bin/env python3
"""04_q1_baseline.py -- Phase 3: Q1 static contact baseline (PHASE3_SPEC.md).

Reads (read-only)

    artifacts/features.parquet, outcomes.parquet, reps.parquet, clips.parquet
    artifacts/qc_report.json            (optional: body3d smoothing cutoff)
    outputs/numbers.json                (merged: "q1_baseline" added, prior blocks kept)
    <body3d root>/<clip_id>.npz         (optional per clip; same discovery as 03)

Writes

    artifacts/q1_rows_b3d.parquet, artifacts/q1_rows_n3d.parquet    (analysis rows)
    outputs/q1_thresholds.csv
    outputs/q1_curves.parquet
    outputs/q1_baseline.md
    outputs/q1_baseline_primary.png  (b3d)  outputs/q1_baseline_proxy.png  (n3d)
    outputs/numbers.json               -> numbers["q1_baseline"]

No z-scoring (raw normalised predictors; fixed ridge 1e-6 on slopes only).
Seed 42.  No gates: a small n, a thin cell, a degenerate fit or a one-class
sample produces "not estimable" with a reason and its n, never a crash.
Labels stay PROVISIONAL_P1_v1 (provisional, D14).  Nothing is written to
SHRINE_RAW.  Windows-safe source: pathlib only, `resource` imported inside
try/except, no POSIX-only modules, no shell subprocesses.
"""
from __future__ import annotations

import csv
import gc
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.stats import chi2, spearmanr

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

# --------------------------------------------------------------------------------------
# Constants fixed by PHASE3_SPEC.md
# --------------------------------------------------------------------------------------
TIME_BINS = {0: "contact", 2: "plus_0.25s", 5: "plus_0.50s"}
TIME_BIN_IDS = [0, 2, 5]
TIME_BIN_STRS = ["0", "2", "5"]
ROLES = ["OL", "DL"]
BLOCKS = ["b3d", "n3d"]
N_BINS_QUINTILE = 5
N_BINS_SURFACE = 3
N_BOOT = 500
N_GRID = 201
RIDGE = 1e-6
PROFILE_CI_DELTA = 1.353  # 90% profile-likelihood interval, chi2(1) 90%
MARGINAL_GAIN_FLOOR = 0.01  # 1 percentage point per step
N_HINGE_CANDIDATES = 40
MIN_PLAYER_ROWS_WITHIN = 2
CLIP_CHUNK = 64  # clips read per clean_trajectories scan in the robustness recompute

HEADLINE = {
    "b3d": ["pad_adv", "inside_offset", "pad_level", "hand_width"],
    "n3d": ["trunk_lean", "wrist_elev", "elbow", "knee"],
}
SURFACE_PAIR = {"b3d": ("pad_adv", "inside_offset"), "n3d": ("trunk_lean", "wrist_elev")}
PREDICTOR_LABELS = {
    "wrist_elev": "wrist height",
    "elbow": "elbow angle",
    "trunk_lean": "trunk lean",
    "knee": "knee bend",
    "pad_adv": "pad advantage",
    "inside_offset": "hand inside",
    "pad_level": "pad level",
    "hand_width": "hand width",
}

def _pname(pred):
    return PREDICTOR_LABELS.get(pred, pred)
COVARIATES = {
    "b3d": ["opp_pad_level", "opp_trunk_lean", "opp_knee", "opp_hip", "opp_elbow",
            "opp_wrist_elev", "opp_balance"],
    "n3d": ["opp_trunk_lean", "opp_knee", "opp_hip", "opp_elbow", "opp_wrist_elev",
            "opp_balance"],
}
DEGREE_PREDICTORS = ["trunk_lean", "knee", "hip", "elbow", "punch_asymmetry"]
STEP_UNITS = {p: (3.6 if p in DEGREE_PREDICTORS else 0.02) for p in
              ["pad_adv", "inside_offset", "pad_level", "hand_width", "trunk_lean",
               "wrist_elev", "elbow", "knee", "hip", "punch_asymmetry"]}

# block tables: block columns in the spec's order (derived + opponent covariates)
B3D_DERIVED = ["pad_level", "pad_level_diff", "pad_adv", "inside_offset", "hand_width",
               "hand_pen_left", "hand_pen_right", "trunk_lean", "knee", "hip", "elbow",
               "wrist_elev", "balance",
               "opp_pad_level", "opp_trunk_lean", "opp_knee", "opp_hip", "opp_elbow",
               "opp_wrist_elev", "opp_balance"]
N3D_DERIVED = ["trunk_lean", "knee", "hip", "elbow", "wrist_elev", "punch_asymmetry",
               "balance",
               "opp_trunk_lean", "opp_knee", "opp_hip", "opp_elbow", "opp_wrist_elev",
               "opp_balance"]
BLOCK_COLS = {"b3d": B3D_DERIVED, "n3d": N3D_DERIVED}
OPP_SOURCE = {
    "b3d": ["pad_level", "trunk_lean", "knee", "hip", "elbow", "wrist_elev", "balance"],
    "n3d": ["trunk_lean", "knee", "hip", "elbow", "wrist_elev", "balance"],
}
COMMON_COLS = ["role", "time_bin", "time_label", "rep_id", "year", "player_id", "n_clips",
               "n_clips_body3d", "label_win", "outcome3", "label_mapping_version",
               "drop_2d_wrist_contact"]

MODEL_NAMES_CSV = ["hinge", "hinge_adjusted", "marginal_spline", "marginal_spline_adjusted",
                   "within_player_hinge", "within_player_marginal_spline"]
THRESHOLD_COLS = ["block", "role", "time_bin", "time_label", "predictor", "model", "n_rows",
                  "n_events", "enough", "ci_low", "ci_high", "slope_before", "slope_after",
                  "direction", "status", "reason"]

QC_CHECK_ITEMS = [
    "[CHECK] labels: PROVISIONAL_P1_v1 (D14) — provisional charting outcome, not the analyst "
    "grades (unavailable on this release, D8); binary win = positive vs neutral/negative.",
    "[CHECK] camera-up vertical: camera y is treated as down and camera -y as up; cameras are "
    "assumed level (no calibration exists).",
    "[CHECK] foot-floor pad level: no ground plane exists; pad_level uses the player's own "
    "foot-floor proxy (max camera y over the eight foot keypoints).",
    "[CHECK] torso line: the pose contact detector uses the opponent's torso segment from hip "
    "midpoint to shoulder midpoint.",
    "[CHECK] d rule: d = pooled 5th percentile of the per-frame wrist-to-opponent-torso-line "
    "distances, computed at runtime by 03.",
    "[CHECK] rush axis: horizontal unit vector from the DL shoulder midpoint toward the OL "
    "shoulder midpoint at the window start frame.",
    "[CHECK] passing: the DL hip midpoint crosses the OL hip midpoint plane along the rush axis "
    "by the window end.",
    "[CHECK] separation threshold: sep_threshold_m = pooled q75 of horizontal hip-midpoint "
    "separation over window frames (03).",
    "[CHECK] body3d single-camera scale: body3d depth/size come from one camera and a guessed "
    "lens; absolute metre scale is approximate, so features lean on ratios and per-player "
    "normalisation.",
    "[CHECK] hinge/spline functional form: hinge c profiled over 40 quantile-spaced candidates "
    "(10th-90th percentile) and a 3-knot restricted cubic spline are assumed functional forms, "
    "not tested.",
    "[CHECK] n3d proxies: trunk lean and wrist elevation proxy for 'low' and 'hands inside'; "
    "hand placement inside the opponent's frame is not measured without a shared frame.",
    "[CHECK] fold degeneration: one year in this release (D12) -> leave-one-year-out has one "
    "fold and no held-out year; every Q1 number is in-sample and descriptive.",
]


# --------------------------------------------------------------------------------------
# Import 03 as a module (reused helpers only; no code copied)
# --------------------------------------------------------------------------------------
def load_f03():
    path = Path(__file__).resolve().parent / "03_features.py"
    spec = importlib.util.spec_from_file_location("f03", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f03 = load_f03()


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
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
    """Plain-Python, JSON-safe (non-finite floats -> None, floats rounded to 6 dp)."""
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
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return str(obj)


def share(num, den):
    if not den:
        return None
    return float(num) / float(den)


def _norm_pid(v):
    """Normalise a player_id value to str or None."""
    if v is None:
        return None
    if isinstance(v, float):
        return None if not np.isfinite(v) else str(v)
    try:
        if v is pd.NA or v is pd.NaT:
            return None
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def not_estimable(reason, n_rows=0, n_events=0, status="not_estimable"):
    return {"status": status, "reason": str(reason), "n_rows": int(n_rows),
            "n_events": int(n_events)}


def mean_finite(a, b):
    """Side-mean rule: mean of the finite values; NaN if neither is finite."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    fa = np.isfinite(a)
    fb = np.isfinite(b)
    both = fa & fb
    out = np.full(a.shape, np.nan, dtype=np.float64)
    out[both] = 0.5 * (a[both] + b[both])
    out[fa & ~fb] = a[fa & ~fb]
    out[fb & ~fa] = b[fb & ~fa]
    return out


# --------------------------------------------------------------------------------------
# Data assembly: clip-level derived predictors -> opponent join -> rep aggregation
# --------------------------------------------------------------------------------------
FEATURES_BASE_NEEDED = ["clip_id", "rep_id", "year", "role", "player_id", "bin_index",
                        "has_body3d", "drop_2d_wrist_contact"]
B3D_SRC = ["b3d_pad_level", "b3d_pad_level_diff", "b3d_hand_pen_left", "b3d_hand_pen_right",
           "b3d_hand_width_rel_opp_shoulder", "b3d_trunk_lean", "b3d_knee_flexion_left",
           "b3d_knee_flexion_right", "b3d_hip_flexion_left", "b3d_hip_flexion_right",
           "b3d_elbow_angle_left", "b3d_elbow_angle_right", "b3d_wrist_elev_left",
           "b3d_wrist_elev_right", "b3d_balance_offset"]
N3D_SRC = ["n3d_trunk_lean", "n3d_knee_flexion_left", "n3d_knee_flexion_right",
           "n3d_hip_flexion_left", "n3d_hip_flexion_right", "n3d_elbow_angle_left",
           "n3d_elbow_angle_right", "n3d_wrist_elev_left", "n3d_wrist_elev_right",
           "n3d_punch_asymmetry", "n3d_balance_offset"]
FEATURES_NEEDED = FEATURES_BASE_NEEDED + B3D_SRC + N3D_SRC


def _col_flt(df, name):
    return np.asarray(df[name].to_numpy(dtype=np.float64), dtype=np.float64)


def _outcome_str(v):
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def _to_float(v):
    if v is None:
        return float("nan")
    try:
        if pd.isna(v):
            return float("nan")
    except (TypeError, ValueError):
        pass
    return float(v)


def clip_rows_for_block(features, block):
    """Clip-level derived predictors for one block (one row per clip x role x bin row).

    b3d: rows with has_body3d == True only, computed from the b3d_* columns.
    n3d: all rows, computed from the n3d_* columns.
    """
    if block == "b3d":
        d = features[features["has_body3d"].astype(bool)].copy()
    else:
        d = features.copy()
    n = len(d)
    out = pd.DataFrame(index=np.arange(n))
    out["clip_id"] = d["clip_id"].astype(str).to_numpy()
    out["bin_index"] = d["bin_index"].to_numpy(dtype=np.int64)
    out["rep_id"] = d["rep_id"].astype(str).to_numpy()
    out["role"] = d["role"].astype(str).to_numpy()
    out["year"] = d["year"].to_numpy(dtype=np.int64)
    out["player_id"] = [_norm_pid(v) for v in d["player_id"].to_numpy(dtype=object)]
    out["has_body3d"] = d["has_body3d"].to_numpy(dtype=bool)
    out["drop_2d_wrist_contact"] = d["drop_2d_wrist_contact"].to_numpy(dtype=bool)
    if block == "b3d":
        pen_l = _col_flt(d, "b3d_hand_pen_left")
        pen_r = _col_flt(d, "b3d_hand_pen_right")
        out["pad_level"] = _col_flt(d, "b3d_pad_level")
        out["pad_level_diff"] = _col_flt(d, "b3d_pad_level_diff")
        out["pad_adv"] = -out["pad_level_diff"].to_numpy(dtype=np.float64)
        out["inside_offset"] = 0.5 - mean_finite(np.abs(pen_l), np.abs(pen_r))
        out["hand_width"] = _col_flt(d, "b3d_hand_width_rel_opp_shoulder")
        out["hand_pen_left"] = pen_l
        out["hand_pen_right"] = pen_r
        out["trunk_lean"] = _col_flt(d, "b3d_trunk_lean")
        out["knee"] = mean_finite(_col_flt(d, "b3d_knee_flexion_left"),
                                   _col_flt(d, "b3d_knee_flexion_right"))
        out["hip"] = mean_finite(_col_flt(d, "b3d_hip_flexion_left"),
                                  _col_flt(d, "b3d_hip_flexion_right"))
        out["elbow"] = mean_finite(_col_flt(d, "b3d_elbow_angle_left"),
                                    _col_flt(d, "b3d_elbow_angle_right"))
        out["wrist_elev"] = mean_finite(_col_flt(d, "b3d_wrist_elev_left"),
                                         _col_flt(d, "b3d_wrist_elev_right"))
        out["balance"] = _col_flt(d, "b3d_balance_offset")
    else:
        out["trunk_lean"] = _col_flt(d, "n3d_trunk_lean")
        out["knee"] = mean_finite(_col_flt(d, "n3d_knee_flexion_left"),
                                   _col_flt(d, "n3d_knee_flexion_right"))
        out["hip"] = mean_finite(_col_flt(d, "n3d_hip_flexion_left"),
                                  _col_flt(d, "n3d_hip_flexion_right"))
        out["elbow"] = mean_finite(_col_flt(d, "n3d_elbow_angle_left"),
                                    _col_flt(d, "n3d_elbow_angle_right"))
        out["wrist_elev"] = mean_finite(_col_flt(d, "n3d_wrist_elev_left"),
                                         _col_flt(d, "n3d_wrist_elev_right"))
        out["punch_asymmetry"] = _col_flt(d, "n3d_punch_asymmetry")
        out["balance"] = _col_flt(d, "n3d_balance_offset")
    return out


def join_opponent(out, block):
    """Attach the other role's clip values (same clip_id and bin_index) as opp_* columns."""
    cols = OPP_SOURCE[block]
    opp = out[["clip_id", "bin_index", "role"] + cols].copy()
    opp["role"] = opp["role"].map({"OL": "DL", "DL": "OL"})
    opp = opp.rename(columns={c: "opp_" + c for c in cols})
    key = ["clip_id", "bin_index", "role"]
    n_dup = int(opp.duplicated(subset=key).sum())
    if n_dup:
        log(f"[04] WARNING: {n_dup} duplicate opponent key rows (clip_id, bin_index, role); "
            f"first kept")
        opp = opp.drop_duplicates(subset=key, keep="first")
    base = out.copy()
    base["_row"] = np.arange(len(base))
    merged = base.merge(opp, on=key, how="left", sort=False)
    merged = merged.sort_values("_row").drop(columns=["_row"]).reset_index(drop=True)
    return merged


def aggregate_reps(clip_rows, reps, block):
    """Rep-level aggregation: mean of the finite clip values per (role, rep_id, time_bin).

    Returns (rows_list, n_groups_total, n_groups_dropped_no_value).
    """
    block_cols = BLOCK_COLS[block]
    rep_ids = reps["rep_id"].astype(str).tolist()
    lmv = {rid: _outcome_str(v) for rid, v in
           zip(rep_ids, reps["label_mapping_version"].to_numpy(dtype=object))}
    win_by = {"OL": dict(zip(rep_ids, reps["win_offense"].to_numpy(dtype=np.float64))),
              "DL": dict(zip(rep_ids, reps["win_defense"].to_numpy(dtype=np.float64)))}
    out_by = {"OL": {rid: _outcome_str(v) for rid, v in
                      zip(rep_ids, reps["outcome_offense"].to_numpy(dtype=object))},
              "DL": {rid: _outcome_str(v) for rid, v in
                      zip(rep_ids, reps["outcome_defense"].to_numpy(dtype=object))}}
    df = clip_rows.copy()
    df["time_bin"] = df["bin_index"].astype(np.int64)
    rows = []
    n_groups = 0
    n_dropped = 0
    for (role, tb, rep_id), g in df.groupby(["role", "time_bin", "rep_id"], sort=True):
        n_groups += 1
        vals = g[block_cols].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).any():
            n_dropped += 1
            continue
        gv = g[block_cols].mean(axis=0, skipna=True)
        pid = None
        for v in g["player_id"].to_numpy(dtype=object):
            pid = _norm_pid(v)
            if pid is not None:
                break
        rec = {
            "role": str(role),
            "time_bin": int(tb),
            "time_label": TIME_BINS.get(int(tb), ""),
            "rep_id": str(rep_id),
            "year": int(g["year"].iloc[0]),
            "player_id": pid,
            "n_clips": int(len(g)),
            "n_clips_body3d": int(g["has_body3d"].to_numpy(dtype=bool).sum()),
            "label_win": float(win_by[str(role)].get(str(rep_id), float("nan"))),
            "outcome3": out_by[str(role)].get(str(rep_id), ""),
            "label_mapping_version": lmv.get(str(rep_id), ""),
            "drop_2d_wrist_contact": bool(g["drop_2d_wrist_contact"].to_numpy(dtype=bool).any()),
        }
        for c in block_cols:
            rec[c] = float(gv[c])
        rows.append(rec)
    rows.sort(key=lambda r: (r["role"], r["time_bin"], r["rep_id"]))
    keys = [(r["role"], r["time_bin"], r["rep_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("analysis rows are not unique on (role, time_bin, rep_id)")
    return rows, n_groups, n_dropped


def rows_schema(block):
    fields = [pa.field("role", pa.dictionary(pa.int32(), pa.string())),
              pa.field("time_bin", pa.int16()),
              pa.field("time_label", pa.dictionary(pa.int32(), pa.string())),
              pa.field("rep_id", pa.string()),
              pa.field("year", pa.int16()),
              pa.field("player_id", pa.string()),
              pa.field("n_clips", pa.int8()),
              pa.field("n_clips_body3d", pa.int8()),
              pa.field("label_win", pa.float32()),
              pa.field("outcome3", pa.string()),
              pa.field("label_mapping_version", pa.string()),
              pa.field("drop_2d_wrist_contact", pa.bool_())]
    fields += [pa.field(c, pa.float32()) for c in BLOCK_COLS[block]]
    return pa.schema(fields)


def write_rows_parquet(path, rows, block):
    block_cols = BLOCK_COLS[block]
    schema = rows_schema(block)
    arrays = [
        pa.array([r["role"] for r in rows], type=pa.string()).dictionary_encode(),
        pa.array([r["time_bin"] for r in rows], type=pa.int16()),
        pa.array([r["time_label"] for r in rows], type=pa.string()).dictionary_encode(),
        pa.array([r["rep_id"] for r in rows], type=pa.string()),
        pa.array([r["year"] for r in rows], type=pa.int16()),
        pa.array([r["player_id"] for r in rows], type=pa.string()),
        pa.array([r["n_clips"] for r in rows], type=pa.int8()),
        pa.array([r["n_clips_body3d"] for r in rows], type=pa.int8()),
        pa.array([r["label_win"] for r in rows], type=pa.float32()),
        pa.array([r["outcome3"] for r in rows], type=pa.string()),
        pa.array([r["label_mapping_version"] for r in rows], type=pa.string()),
        pa.array([r["drop_2d_wrist_contact"] for r in rows], type=pa.bool_()),
    ] + [pa.array([r[c] for r in rows], type=pa.float32()) for c in block_cols]
    tbl = pa.Table.from_arrays(arrays, schema=schema)
    pq.write_table(tbl, path)
    return tbl


def build_rows(features, reps, block):
    """Full base path for one block: derive -> opponent join -> rep aggregation."""
    clip_rows = clip_rows_for_block(features, block)
    clip_rows = join_opponent(clip_rows, block)
    rows, n_groups, n_dropped = aggregate_reps(clip_rows, reps, block)
    return rows, {"n_groups": n_groups, "n_dropped_no_block_value": n_dropped}


# --------------------------------------------------------------------------------------
# Models and statistics (exact per PHASE3_SPEC.md)
# --------------------------------------------------------------------------------------
def _finite_xy(x, y, covariates=None):
    """Rows with finite x, finite binary y (0/1) and finite covariates."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y) & ((y == 0.0) | (y == 1.0))
    cov = None
    if covariates is not None:
        cov = np.asarray(covariates, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov.reshape(-1, 1)
        ok = ok & np.isfinite(cov).all(axis=1)
    return x[ok], y[ok], (None if cov is None else cov[ok]), ok


def _basic_estimable(xf, yf, xlabel="x"):
    n = int(xf.size)
    n_events = int(np.sum(yf == 1.0))
    if n < 2:
        return not_estimable(f"n_rows = {n} (< 2)", n, n_events)
    if n_events == 0 or n_events == n:
        return not_estimable(f"one class only (n_events = {n_events} of n_rows = {n})", n, n_events)
    n_distinct = int(np.unique(xf).size)
    if n_distinct < 2:
        return not_estimable(
            f"fewer than 2 distinct {xlabel} values (n_distinct = {n_distinct}, n_rows = {n})",
            n, n_events)
    return None


def fit_logistic(X, y, ridge=RIDGE):
    """Logistic MLE by L-BFGS-B; design [1, X]; tiny fixed ridge on slopes only.

    Minimises sum(log(1+exp(eta)) - y*eta) + ridge*sum(beta[1:]**2), eta = [1, X] @ beta.
    No scaling.  Deterministic.  Returns beta, pure NLL, penalised NLL, converged.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    n = y.size
    if X is None:
        X = np.zeros((n, 0), dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(n, -1) if n else X.reshape(0, 0)
    p = X.shape[1]
    D = np.empty((n, p + 1), dtype=np.float64)
    D[:, 0] = 1.0
    if p:
        D[:, 1:] = X

    def loss_grad(beta):
        eta = np.clip(D @ beta, -500.0, 500.0)
        f = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        if p and ridge:
            f += float(ridge * np.sum(beta[1:] ** 2))
        pr = 1.0 / (1.0 + np.exp(-eta))
        g = D.T @ (pr - y)
        if p and ridge:
            g[1:] += 2.0 * ridge * beta[1:]
        return f, g

    res = minimize(loss_grad, np.zeros(p + 1, dtype=np.float64), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
    beta = np.asarray(res.x, dtype=np.float64)
    eta = np.clip(D @ beta, -500.0, 500.0)
    nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    nll_pen = float(nll + (ridge * np.sum(beta[1:] ** 2) if (p and ridge) else 0.0))
    return {"beta": beta, "nll": nll, "nll_penalized": nll_pen,
            "converged": bool(res.success)}


def spline_knots(x):
    """3 knots at the 10th/50th/90th percentiles; unique sorted, None if < 2 distinct."""
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    k = np.quantile(x, [0.10, 0.50, 0.90], method="linear")
    u = np.unique(k)
    if u.size < 2:
        return None
    return u


def rcs_basis(x, knots):
    """Harrell restricted cubic spline basis: [x, u_1, ..., u_{k-2}] (k-1 columns)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    t = np.asarray(knots, dtype=np.float64).ravel()
    k = t.size
    cols = [x]
    if k >= 3:
        den = t[k - 1] - t[k - 2]
        span = t[k - 1] - t[0]
        xk_1 = np.maximum(x - t[k - 2], 0.0) ** 3
        xk = np.maximum(x - t[k - 1], 0.0) ** 3
        for j in range(1, k - 1):  # 1-based j = 1..k-2
            u = (np.maximum(x - t[j - 1], 0.0) ** 3
                 - xk_1 * ((t[k - 1] - t[j - 1]) / den)
                 + xk * ((t[k - 2] - t[j - 1]) / den)) / (span ** 2)
            cols.append(u)
    return np.column_stack(cols)


def _design(B, cov):
    if cov is None:
        return B
    return np.column_stack([B, cov])


def fit_spline(x, y, covariates=None, knots=None):
    """Logistic fit on [rcs basis, covariates]; in-sample AUC is descriptive."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    xf, yf, covf, ok = _finite_xy(xa, y, covariates)
    n, n_events = int(xf.size), int(np.sum(yf == 1.0))
    chk = _basic_estimable(xf, yf)
    if chk:
        return chk
    if knots is None:
        knots = spline_knots(xf)
    if knots is None:
        return not_estimable("degenerate_knots: fewer than 2 distinct knots at q10/q50/q90",
                             n, n_events)
    knots = np.asarray(knots, dtype=np.float64).ravel()
    B = rcs_basis(xf, knots)
    D = _design(B, covf)
    fit = fit_logistic(D, yf)
    beta = fit["beta"]
    Dfull = np.column_stack([np.ones(D.shape[0]), D])
    eta = np.clip(Dfull @ beta, -500.0, 500.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    auc, auc_reason = f03.mw_auc(p, yf.astype(int))
    return {"status": "ok", "reason": None, "n_rows": n, "n_events": n_events,
            "knots": [float(k) for k in knots],
            "beta": [float(b) for b in beta],
            "nll": float(fit["nll"]), "converged": bool(fit["converged"]),
            "auc": (None if auc is None else float(auc)),
            "auc_label": "in-sample (descriptive)", "auc_reason": auc_reason,
            "n_covariates": 0 if covf is None else int(covf.shape[1]),
            "covariate_means": (None if covf is None
                                else [float(v) for v in covf.mean(axis=0)])}


def curve(x, knots, beta, covariate_values=None, grid=None):
    """Fitted p at the grid (201 points when supplied); covariates at fixed values."""
    if grid is None:
        grid = np.asarray(x, dtype=np.float64).ravel()
    grid = np.asarray(grid, dtype=np.float64).ravel()
    B = rcs_basis(grid, knots)
    cv = None if covariate_values is None else np.asarray(covariate_values, dtype=np.float64).ravel()
    D = np.ones((grid.size, 1 + B.shape[1] + (0 if cv is None else cv.size)), dtype=np.float64)
    D[:, 1:1 + B.shape[1]] = B
    if cv is not None and cv.size:
        D[:, 1 + B.shape[1]:] = cv[None, :]
    eta = np.clip(D @ np.asarray(beta, dtype=np.float64).ravel(), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-eta))


def _norm_pid_array(player_ids, n):
    if player_ids is None:
        return None
    arr = np.asarray(player_ids, dtype=object).ravel()
    if arr.size != n:
        return None
    return np.array([_norm_pid(v) for v in arr], dtype=object)


def _boot_win_rate(y, pids, n_boot=N_BOOT, seed=SEED):
    """Player-clustered bootstrap of a win rate (percentile 5/95).  Returns (lo, hi, ok, reason)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(y) & ((y == 0.0) | (y == 1.0))
    if pids is not None:
        ok = ok & np.array([p is not None for p in pids], dtype=bool)
    if not ok.any():
        return None, None, 0, "no resolved player_id for clustering"
    yv = y[ok]
    pv = np.asarray([p for p, k in zip(pids, ok) if k], dtype=object)
    uniq, inv = np.unique(pv.astype(str), return_inverse=True)
    npl = uniq.size
    cnt = np.bincount(inv, minlength=npl).astype(np.float64)
    s = np.bincount(inv, weights=yv, minlength=npl)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(n_boot)):
        d = rng.integers(0, npl, size=npl)
        w = np.bincount(d, minlength=npl).astype(np.float64)
        den = float((cnt * w).sum())
        if den <= 0:
            continue
        out.append(float((s * w).sum() / den))
    if not out:
        return None, None, 0, "bootstrap replicates had empty denominators"
    lo, hi = np.percentile(np.asarray(out, dtype=np.float64), [5, 95])
    return float(lo), float(hi), int(len(out)), None


def quantile_bins(x, y=None, player_ids=None, n_bins=N_BINS_QUINTILE, n_boot=N_BOOT, seed=SEED):
    """Rank-based equal-count bins of x with win rates and player-clustered CIs."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    n_in = xa.size
    ya = None if y is None else np.asarray(y, dtype=np.float64).ravel()
    pids = _norm_pid_array(player_ids, n_in)
    ok = np.isfinite(xa)
    xs = xa[ok]
    n = int(xs.size)
    ys = None if ya is None else ya[ok]
    ps = None if pids is None else pids[ok]
    if n == 0:
        return {"status": "not_estimable", "reason": "n = 0 rows with finite x",
                "n_rows": 0, "n_events": 0, "n_bins": 0, "bins_used": 0,
                "n_bins_requested": int(n_bins), "bins": []}
    n_distinct = int(np.unique(xs).size)
    bins_used = int(min(int(n_bins), n_distinct))
    order = np.argsort(xs, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    b = (rank * bins_used) // n
    bins = []
    for k in range(bins_used):
        idx = np.flatnonzero(b == k)
        xb = xs[idx]
        yb = None if ys is None else ys[idx]
        pb = None if ps is None else ps[idx]
        n_b = int(idx.size)
        if yb is None:
            n_win = None
            n_events = 0
            wr = None
        else:
            lab = np.isfinite(yb) & ((yb == 0.0) | (yb == 1.0))
            n_events = int(lab.sum())
            n_win = int(np.sum(yb[lab] == 1.0)) if n_events else None
            wr = (float(n_win) / float(n_events)) if (n_events and n_win is not None) else None
        n_players = 0 if pb is None else int(len(set(p for p in pb if p is not None)))
        ci_low = ci_high = None
        ci_reason = None
        if yb is not None and n_events > 0:
            if pb is None or n_players == 0:
                ci_reason = "no resolved player_id for clustering"
            else:
                ci_low, ci_high, _nb_ok, ci_reason = _boot_win_rate(yb, pb, n_boot=n_boot, seed=seed)
        else:
            ci_reason = "win_rate undefined (n_events = 0)"
        bins.append({"bin": int(k), "n": n_b, "n_win": n_win, "n_events": int(n_events),
                     "win_rate": wr, "min": float(xb.min()), "max": float(xb.max()),
                     "n_players": n_players, "ci_low": ci_low, "ci_high": ci_high,
                     "ci_reason": ci_reason})
    return {"status": "ok", "reason": None, "n_rows": n,
            "n_events": (int(np.sum((ys == 1.0) & np.isfinite(ys))) if ys is not None else 0),
            "n_bins": bins_used, "bins_used": bins_used, "n_bins_requested": int(n_bins),
            "bins_used_reason": (None if bins_used == int(n_bins)
                                 else f"n_distinct = {n_distinct} < n_bins = {int(n_bins)}; "
                                      f"{bins_used} bins used"),
            "bins": bins}


def surface_2d(x1, x2, y=None, n_bins=N_BINS_SURFACE):
    """Terciles of x1 x terciles of x2 on rows where both are finite; 9 cells."""
    a = np.asarray(x1, dtype=np.float64).ravel()
    b = np.asarray(x2, dtype=np.float64).ravel()
    ya = None if y is None else np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a = a[ok]
    b = b[ok]
    yy = None if ya is None else ya[ok]
    n = int(a.size)
    out = {"status": "ok", "reason": None, "n_rows": n, "n_cells": 0, "n_empty_cells": 0,
           "cells": [], "n_rows_with_label": 0}
    if n == 0:
        out["status"] = "not_estimable"
        out["reason"] = "n = 0 rows with both predictors finite"
        return out
    d1 = int(np.unique(a).size)
    d2 = int(np.unique(b).size)
    nb1 = int(min(int(n_bins), d1))
    nb2 = int(min(int(n_bins), d2))

    def _rank_bins(v, nb):
        order = np.argsort(v, kind="stable")
        rank = np.empty(v.size, dtype=np.int64)
        rank[order] = np.arange(v.size, dtype=np.int64)
        return (rank * nb) // v.size

    b1 = _rank_bins(a, nb1)
    b2 = _rank_bins(b, nb2)
    for j in range(nb2):
        for i in range(nb1):
            idx = np.flatnonzero((b1 == i) & (b2 == j))
            n_c = int(idx.size)
            n_win = None
            n_events = 0
            wr = None
            if yy is not None and n_c:
                yc = yy[idx]
                lab = np.isfinite(yc) & ((yc == 0.0) | (yc == 1.0))
                n_events = int(lab.sum())
                n_win = int(np.sum(yc[lab] == 1.0)) if n_events else None
                wr = (float(n_win) / float(n_events)) if n_events else None
            out["cells"].append({
                "i": int(i), "j": int(j), "n": n_c, "n_win": n_win, "n_events": int(n_events),
                "win_rate": wr,
                "x1_min": (float(a[idx].min()) if n_c else None),
                "x1_max": (float(a[idx].max()) if n_c else None),
                "x2_min": (float(b[idx].min()) if n_c else None),
                "x2_max": (float(b[idx].max()) if n_c else None)})
    out["n_cells"] = int(nb1 * nb2)
    out["n_empty_cells"] = int(sum(1 for c in out["cells"] if c["n"] == 0))
    out["n_bins_x1"] = nb1
    out["n_bins_x2"] = nb2
    out["n_rows_with_label"] = (int(np.sum(np.isfinite(yy) & ((yy == 0.0) | (yy == 1.0))))
                               if yy is not None else 0)
    out["note"] = "no CI per cell (n small); descriptive"
    return out


def _direction_word(d):
    if d is None or not np.isfinite(d):
        return None
    if d > 0:
        return "increasing"
    if d < 0:
        return "decreasing"
    return "flat"


def hinge_fit(x, y, covariates=None, ridge=RIDGE):
    """Change-point / hinge model: logit p = a + b1*x + b2*max(0, x - c)."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    xf, yf, covf, _ = _finite_xy(xa, y, covariates)
    n, n_events = int(xf.size), int(np.sum(yf == 1.0))
    chk = _basic_estimable(xf, yf)
    if chk:
        d = dict(chk)
        d.update({"enough": None, "breakpoint": None, "ci_low": None, "ci_high": None,
                  "slope_before": None, "slope_after": None, "direction": None,
                  "n_candidates": 0, "converged": None, "nll_min": None})
        return d
    qs = np.quantile(xf, np.linspace(0.10, 0.90, N_HINGE_CANDIDATES), method="linear")
    xmin, xmax = float(xf.min()), float(xf.max())
    cand = []
    for c in sorted(set(float(v) for v in qs)):
        if xmin < c < xmax:
            cand.append(c)
    if len(cand) < 2:
        d = not_estimable(
            f"fewer than 2 breakpoint candidates (n_candidates = {len(cand)}; "
            f"x range {xmin:.6f}..{xmax:.6f}, n_rows = {n})", n, n_events)
        d.update({"enough": None, "breakpoint": None, "ci_low": None, "ci_high": None,
                  "slope_before": None, "slope_after": None, "direction": None,
                  "n_candidates": len(cand), "converged": None, "nll_min": None})
        return d
    nlls = []
    for c in cand:
        D = np.column_stack([xf, np.maximum(0.0, xf - c)]
                            + ([] if covf is None else [covf]))
        nlls.append(float(fit_logistic(D, yf, ridge=ridge)["nll"]))
    nlls = np.asarray(nlls, dtype=np.float64)
    nll_min = float(nlls.min())
    idx = int(np.flatnonzero(nlls == nll_min)[0])  # ties -> smallest c (cand sorted asc)
    c_hat = float(cand[idx])
    within = np.flatnonzero(nlls <= nll_min + PROFILE_CI_DELTA)
    ci_lo = float(cand[int(within[0])])
    ci_hi = float(cand[int(within[-1])])
    D = np.column_stack([xf, np.maximum(0.0, xf - c_hat)]
                        + ([] if covf is None else [covf]))
    fit = fit_logistic(D, yf, ridge=ridge)
    beta = fit["beta"]
    a0, b1, b2 = float(beta[0]), float(beta[1]), float(beta[2])
    slope_before = b1
    slope_after = b1 + b2
    q25, q75 = np.quantile(xf, [0.25, 0.75], method="linear")

    def _p(v):
        eta = a0 + b1 * v + b2 * np.maximum(0.0, v - c_hat)
        return 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))

    central = float(_p(float(q75)) - _p(float(q25)))
    # analysis_plan.md: "If the central 50% slope of the predictor is <= 0, the direction is
    # reported and the threshold is 'not applicable' -- the hypothesis is not inverted."
    # Applied to the hinge as well as the marginal-gain point (PM ruling, D28).
    if central <= 0:
        status = "not_applicable_direction"
        enough = None
        reason = (f"central slope p(q75) - p(q25) = {central:.6f} <= 0 "
                  f"(direction: {_direction_word(central)}); the threshold is not applicable")
    elif b2 < 0:
        status = "ok"
        enough = c_hat
        reason = None
    else:
        status = "no_saturation"
        enough = None
        reason = "slope after the break is not lower than before (b2 >= 0)"
    return {"status": status, "reason": reason, "n_rows": n, "n_events": n_events,
            "enough": enough, "breakpoint": c_hat, "ci_low": ci_lo, "ci_high": ci_hi,
            "slope_before": slope_before, "slope_after": slope_after,
            "b1": b1, "b2": b2, "central_slope": central,
            "direction": _direction_word(central),
            "n_candidates": len(cand), "nll_min": nll_min,
            "converged": bool(fit["converged"]),
            "beta": [float(v) for v in beta]}


def _mg_core(xf, yf, covf, knots, step):
    """Fit the 3-knot spline and locate the marginal-gain point (no bootstrap)."""
    B = rcs_basis(xf, knots)
    D = _design(B, covf)
    fit = fit_logistic(D, yf)
    beta = fit["beta"]
    cm = None if covf is None else covf.mean(axis=0)
    grid = np.linspace(float(xf.min()), float(xf.max()), N_GRID)
    p = curve(None, knots, beta, cm, grid)
    g = np.diff(p) * step / np.diff(grid)
    q25, q75 = np.quantile(xf, [0.25, 0.75], method="linear")
    pq = curve(None, knots, beta, cm, np.array([q25, q75], dtype=np.float64))
    central = float(pq[1] - pq[0])
    direction = _direction_word(central)
    out = {"direction": direction, "central_slope": central, "beta": beta, "fit": fit,
           "grid": grid, "p": p, "g": g,
           "gain_max": float(np.max(g)), "x_at_gain_max": float(grid[int(np.argmax(g))]),
           "x_min": float(xf.min()), "x_max": float(xf.max())}
    if direction != "increasing":
        out.update({"status": "not_applicable_direction", "enough": None,
                    "reason": f"central slope p(q75) - p(q25) = {central:.6f} <= 0 "
                              f"(direction: {direction})"})
        return out
    bad = np.flatnonzero(g >= MARGINAL_GAIN_FLOOR)
    i = 0 if bad.size == 0 else int(bad[-1]) + 1
    if i > N_GRID - 2:
        out.update({"status": "not_reached", "enough": None,
                    "reason": "marginal gain never falls below 0.01 per step within the observed "
                              f"range (g at the last interval = {float(g[-1]):.6f})"})
    else:
        out.update({"status": "ok", "enough": float(grid[i]), "reason": None})
        if float(np.max(g)) < MARGINAL_GAIN_FLOOR:
            out["note"] = (
                f"marginal gain never reaches {MARGINAL_GAIN_FLOOR} per step anywhere in the "
                f"observed range (gain_max = {float(np.max(g)):.6f}); enough is the left edge of "
                "the grid by the definition's wording, and the criterion is already satisfied "
                "at the minimum (reported, not hidden)")
    return out


def marginal_gain(x, y, player_ids=None, covariates=None, knots=None, predictor=None,
                  n_boot=N_BOOT, seed=SEED):
    """Marginal-gain point of the spline curve; player-clustered bootstrap CI of enough."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    xf, yf, covf, ok = _finite_xy(xa, y, covariates)
    n, n_events = int(xf.size), int(np.sum(yf == 1.0))
    pids_all = _norm_pid_array(player_ids, xa.size)
    base = {"enough": None, "ci_low": None, "ci_high": None, "direction": None,
            "n_boot": 0, "n_boot_ok": 0, "gain_max": None, "x_at_gain_max": None,
            "central_slope": None, "step": float(STEP_UNITS.get(predictor, 0.02)),
            "n_players": 0, "ci_reason": None}
    chk = _basic_estimable(xf, yf)
    if chk:
        d = dict(chk)
        d.update(base)
        d["ci_reason"] = "not estimable"
        return d
    if knots is None:
        knots = spline_knots(xf)
    if knots is None:
        d = not_estimable("degenerate_knots: fewer than 2 distinct knots at q10/q50/q90",
                          n, n_events)
        d.update(base)
        d["ci_reason"] = "not estimable"
        return d
    knots = np.asarray(knots, dtype=np.float64).ravel()
    step = float(STEP_UNITS.get(predictor, 0.02))
    info = _mg_core(xf, yf, covf, knots, step)
    out = {"status": info["status"], "reason": info["reason"], "n_rows": n,
           "n_events": n_events, "enough": info["enough"], "direction": info["direction"],
           "central_slope": info["central_slope"], "gain_max": info["gain_max"],
           "x_at_gain_max": info["x_at_gain_max"], "x_min": info["x_min"],
           "x_max": info["x_max"], "step": step,
           "knots": [float(v) for v in knots],
           "beta": [float(v) for v in info["beta"]],
           "nll": float(info["fit"]["nll"]),
           "converged": bool(info["fit"]["converged"]),
           "n_covariates": 0 if covf is None else int(covf.shape[1]),
           "covariate_means": (None if covf is None
                               else [float(v) for v in covf.mean(axis=0)]),
           "ci_low": None, "ci_high": None, "n_boot": 0, "n_boot_ok": 0,
           "ci_reason": None, "n_players": 0}
    if info.get("note"):
        out["note"] = info["note"]
    pids_f = None if pids_all is None else pids_all[ok]
    uniq = [] if pids_f is None else sorted(set(p for p in pids_f if p is not None))
    out["n_players"] = int(len(uniq))
    if info["status"] == "ok":
        if len(uniq) == 0:
            out["ci_reason"] = "no resolved player_id for clustering"
        elif int(n_boot) <= 0:
            out["ci_reason"] = "bootstrap CI not computed for this run (n_boot = 0)"
        else:
            idx_by = [np.flatnonzero(pids_f == u) for u in uniq]
            rng = np.random.default_rng(seed)
            vals = []
            for _ in range(int(n_boot)):
                draws = rng.integers(0, len(uniq), size=len(uniq))
                sel = np.concatenate([idx_by[d] for d in draws])
                xs = xf[sel]
                ys = yf[sel]
                cs = None if covf is None else covf[sel]
                if xs.size < 2 or int(np.unique(xs).size) < 2:
                    continue
                if int(np.sum(ys == 1.0)) in (0, int(ys.size)):
                    continue
                try:
                    bi = _mg_core(xs, ys, cs, knots, step)
                except Exception:
                    continue
                if bi["status"] == "ok" and bi["enough"] is not None:
                    vals.append(float(bi["enough"]))
            out["n_boot"] = int(n_boot)
            out["n_boot_ok"] = int(len(vals))
            if vals:
                lo, hi = np.percentile(np.asarray(vals, dtype=np.float64), [5, 95])
                out["ci_low"] = float(lo)
                out["ci_high"] = float(hi)
            else:
                out["ci_reason"] = "no bootstrap replicate produced an ok enough value"
    else:
        out["ci_reason"] = "no bootstrap CI: status is not ok"
    return out


# --------------------------------------------------------------------------------------
# Compensation, within-player, validation
# --------------------------------------------------------------------------------------
def _boot_rate_diff(y, good, bad, pids, n_boot=N_BOOT, seed=SEED):
    """Player-clustered bootstrap CI of rate(good) - rate(bad)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    good = np.asarray(good, dtype=bool).ravel()
    bad = np.asarray(bad, dtype=bool).ravel()
    ok = (good | bad) & np.isfinite(y) & ((y == 0.0) | (y == 1.0))
    if pids is not None:
        ok = ok & np.array([p is not None for p in pids], dtype=bool)
    if not ok.any():
        return None, None, 0, "no resolved player_id for clustering"
    pv = np.asarray([p for p, k in zip(pids, ok) if k], dtype=object).astype(str)
    uniq, inv = np.unique(pv, return_inverse=True)
    npl = uniq.size
    yk = y[ok]
    gk = good[ok].astype(np.float64)
    bk = bad[ok].astype(np.float64)
    cg = np.bincount(inv, weights=gk, minlength=npl)
    sg = np.bincount(inv, weights=gk * yk, minlength=npl)
    cb = np.bincount(inv, weights=bk, minlength=npl)
    sb = np.bincount(inv, weights=bk * yk, minlength=npl)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(n_boot)):
        d = rng.integers(0, npl, size=npl)
        w = np.bincount(d, minlength=npl).astype(np.float64)
        dg = float((cg * w).sum())
        db = float((cb * w).sum())
        if dg <= 0 or db <= 0:
            continue
        out.append(float((sg * w).sum() / dg - (sb * w).sum() / db))
    if not out:
        return None, None, 0, "bootstrap replicates had an empty cell"
    lo, hi = np.percentile(np.asarray(out, dtype=np.float64), [5, 95])
    return float(lo), float(hi), int(len(out)), None


def _rate(y):
    """(n_win, n_events, win_rate) for a binary label vector."""
    y = np.asarray(y, dtype=np.float64).ravel()
    lab = np.isfinite(y) & ((y == 0.0) | (y == 1.0))
    ne = int(lab.sum())
    nw = int(np.sum(y[lab] == 1.0)) if ne else None
    return nw, ne, ((float(nw) / float(ne)) if ne else None)


def compensation_analysis(block, x1, x2, y, player_ids, covariates, trunk_lean=None):
    """Interaction LRT, good-low vs bad-low 2x2 contrast, b3d-only folding split."""
    a = np.asarray(x1, dtype=np.float64).ravel()
    b = np.asarray(x2, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    n_in = a.size
    pids = _norm_pid_array(player_ids, n_in)
    cov = None if covariates is None else np.asarray(covariates, dtype=np.float64)
    if cov is not None and cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    tl = None if trunk_lean is None else np.asarray(trunk_lean, dtype=np.float64).ravel()
    out = {"x1": SURFACE_PAIR[block][0], "x2": SURFACE_PAIR[block][1],
           "interaction": None, "good_bad_low": None, "folding_split": None}

    # ---- interaction model ----
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(yv) & ((yv == 0.0) | (yv == 1.0))
    if cov is not None:
        ok = ok & np.isfinite(cov).all(axis=1)
    n = int(ok.sum())
    n_events = int(np.sum(yv[ok] == 1.0))
    inter = {"status": "not_estimable", "reason": None, "n_rows": n, "n_events": n_events,
             "beta_int": None, "stat": None, "p": None, "nll_0": None, "nll_1": None,
             "converged": None}
    if n < 2:
        inter["reason"] = f"n_rows = {n} (< 2)"
    elif n_events == 0 or n_events == n:
        inter["reason"] = f"one class only (n_events = {n_events} of n_rows = {n})"
    elif int(np.unique(a[ok]).size) < 2:
        inter["reason"] = f"fewer than 2 distinct x1 values (n_rows = {n})"
    elif int(np.unique(b[ok]).size) < 2:
        inter["reason"] = f"fewer than 2 distinct x2 values (n_rows = {n})"
    else:
        x1c = a[ok] - float(np.mean(a[ok]))
        x2c = b[ok] - float(np.mean(b[ok]))
        extra = [] if cov is None else [cov[ok]]
        D0 = np.column_stack([x1c, x2c] + extra)
        D1 = np.column_stack([x1c, x2c, x1c * x2c] + extra)
        f0 = fit_logistic(D0, yv[ok])
        f1 = fit_logistic(D1, yv[ok])
        stat = 2.0 * (float(f0["nll"]) - float(f1["nll"]))
        p = float(chi2.sf(stat, 1)) if np.isfinite(stat) else None
        inter = {"status": "ok", "reason": None, "n_rows": n, "n_events": n_events,
                 "beta_int": float(f1["beta"][3]), "stat": float(stat), "p": p,
                 "nll_0": float(f0["nll"]), "nll_1": float(f1["nll"]),
                 "converged": bool(f1["converged"]), "converged_0": bool(f0["converged"]),
                 "df": 1}
        if np.isfinite(stat) and stat < 0:
            inter["note"] = "negative LRT statistic (model 1 NLL above model 0): statistic kept as computed"
    out["interaction"] = inter

    # ---- good low vs bad low ----
    ok2 = np.isfinite(a) & np.isfinite(b) & np.isfinite(yv) & ((yv == 0.0) | (yv == 1.0))
    n2 = int(ok2.sum())
    gb = {"status": "not_estimable", "reason": None, "n_rows": n2,
          "n_events": int(np.sum(yv[ok2] == 1.0)), "median_x1": None, "median_x2": None,
          "cells": [],
          "contrast": {"definition": "win_rate(low1 & low2) - win_rate(low1 & not low2)",
                       "diff": None, "ci_low": None, "ci_high": None, "n_boot_ok": 0,
                       "n_boot": 0, "n_good": 0, "n_bad": 0, "ci_reason": None}}
    if n2 == 0:
        gb["reason"] = "n = 0 labelled rows with both predictors finite"
    else:
        m1 = float(np.median(a[ok2]))
        m2 = float(np.median(b[ok2]))
        gb["median_x1"] = m1
        gb["median_x2"] = m2
        low1 = a[ok2] > m1
        low2 = b[ok2] > m2
        yv2 = yv[ok2]
        pv2 = None if pids is None else pids[ok2]
        for l1 in (False, True):
            for l2 in (False, True):
                sel = (low1 == l1) & (low2 == l2)
                nw, ne, wr = _rate(yv2[sel])
                gb["cells"].append({"low1": bool(l1), "low2": bool(l2), "n": int(sel.sum()),
                                    "n_win": nw, "n_events": ne, "win_rate": wr})
        good = low1 & low2
        bad = low1 & ~low2
        n_good = int(good.sum())
        n_bad = int(bad.sum())
        con = gb["contrast"]
        con["n_good"] = n_good
        con["n_bad"] = n_bad
        nw_g, ne_g, wr_g = _rate(yv2[good])
        nw_b, ne_b, wr_b = _rate(yv2[bad])
        con["good_win_rate"] = wr_g
        con["bad_win_rate"] = wr_b
        con["n_good_events"] = ne_g
        con["n_bad_events"] = ne_b
        if wr_g is None or wr_b is None:
            con["ci_reason"] = "a cell has n_events = 0"
            gb["status"] = "ok" if (n_good + n_bad) > 0 else "not_estimable"
            gb["reason"] = None
        else:
            gb["status"] = "ok"
            con["diff"] = float(wr_g - wr_b)
            if pv2 is None or all(p is None for p in pv2):
                con["ci_reason"] = "no resolved player_id for clustering"
            else:
                lo, hi, nb_ok, ci_reason = _boot_rate_diff(yv2, good, bad, pv2)
                con["ci_low"] = lo
                con["ci_high"] = hi
                con["n_boot"] = int(N_BOOT)
                con["n_boot_ok"] = int(nb_ok)
                con["ci_reason"] = ci_reason
    out["good_bad_low"] = gb

    # ---- folding split (b3d only) ----
    if block != "b3d":
        out["folding_split"] = {
            "applicable": False,
            "note": "secondary folding split is b3d only (trunk_lean folding proxy; n3d has no "
                    "shared frame) [CHECK]"}
    else:
        fs = {"applicable": True, "note": "[CHECK] trunk_lean as folding proxy; split at its "
                                            "median within low1", "n_rows": 0,
              "median_trunk_lean": None, "cells": [], "reason": None}
        if tl is None:
            fs["reason"] = "trunk_lean column not available"
        else:
            ok3 = ok2 & np.isfinite(tl)
            if n2 == 0:
                fs["reason"] = "n = 0 labelled rows with both predictors finite"
            else:
                low1_all = a[ok3] > gb["median_x1"]
                tl3 = tl[ok3]
                yv3 = yv[ok3]
                nsel = int(low1_all.sum())
                fs["n_rows"] = nsel
                if nsel == 0:
                    fs["reason"] = "n = 0 labelled rows with low1 true and trunk_lean finite"
                else:
                    mt = float(np.median(tl3[low1_all]))
                    fs["median_trunk_lean"] = mt
                    above = tl3[low1_all] > mt
                    for label, sel in (("trunk_lean_above_median", above),
                                       ("trunk_lean_at_or_below_median", ~above)):
                        nw, ne, wr = _rate(yv3[low1_all][sel])
                        fs["cells"].append({"group": label, "n": int(sel.sum()),
                                            "n_win": nw, "n_events": ne, "win_rate": wr,
                                            "n_players": (0 if pids is None else int(len(set(
                                                p for p in pids[ok3][low1_all][sel]
                                                if p is not None))))})
        out["folding_split"] = fs
    return out


def within_player_analysis(x, y, player_ids, predictor):
    """Within-player version: x demeaned over players with >= 2 labelled reps; unadjusted."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    pids = _norm_pid_array(player_ids, xa.size)
    if pids is None:
        pids = np.array([None] * xa.size, dtype=object)
    ok = np.isfinite(xa) & np.isfinite(yv) & ((yv == 0.0) | (yv == 1.0))
    has_pid = np.array([p is not None for p in pids], dtype=bool)
    n_rows_with_label = int(ok.sum())
    n_excluded = int(np.sum(ok & ~has_pid))
    ok2 = ok & has_pid
    xs = xa[ok2]
    ys = yv[ok2]
    ps = pids[ok2]
    uq, inv = np.unique(ps.astype(str), return_inverse=True)
    cnt = np.bincount(inv)
    keep_player = cnt >= MIN_PLAYER_ROWS_WITHIN
    n_players = int(np.sum(keep_player))
    sel = keep_player[inv]
    xs = xs[sel]
    ys = ys[sel]
    ps = ps[sel]
    inv = inv[sel]
    n_rows = int(xs.size)
    n_events = int(np.sum(ys == 1.0))
    base = {"status": "ok", "reason": None, "n_players": n_players, "n_rows": n_rows,
            "n_events": n_events, "n_rows_with_label": n_rows_with_label,
            "n_rows_excluded_no_player_id": n_excluded,
            "n_players_with_variation": 0, "hinge": None, "marginal_spline": None}
    if n_players < 2:
        base["status"] = "not_estimable"
        base["reason"] = "fewer than 2 players with >=2 labelled reps"
        base["hinge"] = not_estimable(base["reason"], n_rows, n_events)
        base["marginal_spline"] = not_estimable(base["reason"], n_rows, n_events)
        return base
    # keep only the qualifying players' inverse indices
    uniq_keep, inv2 = np.unique(inv, return_inverse=True)
    sums = np.bincount(inv2, weights=xs)
    counts = np.bincount(inv2)
    x_dm = xs - (sums / np.maximum(counts, 1))[inv2]
    n_var = 0
    for k in range(uniq_keep.size):
        v = x_dm[inv2 == k]
        if v.size and np.any(np.abs(v) > 0):
            n_var += 1
    base["n_players_with_variation"] = int(n_var)
    base["hinge"] = hinge_fit(x_dm, ys)
    base["marginal_spline"] = marginal_gain(x_dm, ys, player_ids=ps, predictor=predictor)
    return base


def spearman_with_reason(x, y):
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3:
        return {"n": n, "rho": None, "reason": f"n = {n} (< 3) pairs with both finite"}
    if int(np.unique(a[ok]).size) < 2 or int(np.unique(b[ok]).size) < 2:
        return {"n": n, "rho": None,
                "reason": f"constant values (no rank variance, n = {n})"}
    try:
        r = spearmanr(a[ok], b[ok])
        rho = float(r.statistic) if hasattr(r, "statistic") else float(r[0])
    except Exception as exc:
        return {"n": n, "rho": None, "reason": f"spearman failed: {exc}"}
    if not np.isfinite(rho):
        return {"n": n, "rho": None, "reason": f"spearman returned non-finite rho (n = {n})"}
    return {"n": n, "rho": rho, "reason": None}


def objective_validation(features, outcomes, block):
    """Clip-level Spearman of the predictor vs the objective outcomes (has_body3d rows)."""
    clip_rows = clip_rows_for_block(features, block)
    clip_rows = clip_rows[clip_rows["has_body3d"].to_numpy(dtype=bool)].copy()
    oc = outcomes.copy()
    oc["clip_id"] = oc["clip_id"].astype(str)
    keep = ["clip_id", "pair_displacement_m", "rusher_passing_m", "time_to_separation_s"]
    for c in keep[1:]:
        if c not in oc.columns:
            oc[c] = np.nan
    oc = oc[keep].drop_duplicates(subset=["clip_id"], keep="first")
    m = clip_rows.merge(oc, on="clip_id", how="left", sort=False)
    res = {}
    for role in ROLES:
        res[role] = {}
        for tb in TIME_BIN_IDS:
            sub = m[(m["role"] == role) & (m["bin_index"] == tb)]
            entry = {}
            for pred in HEADLINE[block]:
                xv = sub[pred].to_numpy(dtype=np.float64) if len(sub) else np.zeros(0)
                pe = {}
                for oname in ("pair_displacement_m", "rusher_passing_m", "time_to_separation_s"):
                    yv = (sub[oname].to_numpy(dtype=np.float64) if len(sub)
                          else np.zeros(0))
                    pe[oname] = spearman_with_reason(xv, yv)
                entry[pred] = pe
            res[role][str(tb)] = entry
    return res




def analyse_all(frames):
    analysis = {}
    curves = []
    for block in BLOCKS:
        df = frames[block]
        analysis[block] = {}
        for role in ROLES:
            analysis[block][role] = {}
            for tb in TIME_BIN_IDS:
                cell = run_cell(df, block, role, tb)
                analysis[block][role][str(tb)] = cell
                curves.extend(cell["curves"])
    return analysis, curves


def definitions(cutoff_hz, cutoff_source):
    return {
        "analysis_unit": (
            "one (rep, role) at one measurement time: the rep's clip rows for that role at the "
            "Phase 2 bin are averaged with the mean of the finite values per column (equal weight "
            "per clip) so a rep contributes once; predictors are raw normalised values (no "
            "z-scoring; fixed ridge 1e-6 on slopes only); label_win is the charting binary win "
            "(positive vs neutral/negative) of that role (OL: win_offense, DL: win_defense), "
            "PROVISIONAL_P1_v1; missing labels stay NaN and are counted."),
        "measurement_times": (
            "Phase 2 ~100 ms bins: time_bin 0 = [0,100) ms ('contact'), 2 = [200,300) ms "
            "('plus_0.25s'), 5 = [500,600) ms ('plus_0.50s')."),
        "blocks": (
            "b3d = shared camera frame from body3d (rows with has_body3d only); n3d = NVIDIA "
            "pose3d within-player (all clips). Opponent covariates are the other role's clip "
            "values at the same clip_id and bin_index (missing opponent row/NaN -> NaN, no drop)."),
        "predictors_b3d": ("pad_adv = -pad_level_diff; inside_offset = 0.5 - mean(|hand_pen_left|, "
                            "|hand_pen_right|); pad_level; hand_width = hand_width_rel_opp_shoulder"),
        "predictors_n3d": "trunk_lean; wrist_elev; elbow; knee (side means where left/right exist)",
        "covariates_b3d": ", ".join(COVARIATES["b3d"]),
        "covariates_n3d": ", ".join(COVARIATES["n3d"]),
        "quantile_bins": (
            "rank-based equal-count bins of the predictor over rows with finite x (stable argsort; "
            "bin = (rank * n_bins) // n, bin 0 = lowest; n_bins = min(5, n_distinct), stated in "
            "bins_used_reason); per bin n, n_win, n_events, win_rate, min, max, n_players and a "
            "player-clustered bootstrap CI (B = 500, seed 42, percentile 5/95; rows with no "
            "resolved player_id are excluded from the bootstrap and counted; no CI with reason "
            "when no resolved player_id)."),
        "surface": (
            "terciles (rank-based, n_bins = min(3, n_distinct)) of the surface pair — b3d "
            "(pad_adv, inside_offset), n3d (trunk_lean, wrist_elev) — on rows where both are "
            "finite; cells indexed (i = x1 tercile, j = x2 tercile); per cell n, n_win, n_events, "
            "win_rate and axis min/max; empty cells counted; no CI per cell (descriptive)."),
        "spline": (
            "Harrell restricted cubic spline with 3 knots at the 10th/50th/90th percentiles "
            "(linear interpolation; duplicate knots collapsed; fewer than 2 distinct knots -> "
            "not estimable), basis [x, u1]; logistic MLE (design [1, basis, covariates], ridge "
            "1e-6 on slopes only); unadjusted and covariate-adjusted (complete-case rows) fits; "
            "in-sample AUC of the fitted curve reported as descriptive."),
        "hinge": (
            "logit p = a + b1*x + b2*max(0, x - c); candidates c = 40 quantile-spaced points "
            "(10th-90th percentile, unique, strictly inside the observed range); enough = c "
            "minimising the pure NLL (ties -> smallest c); 90% profile-likelihood interval = "
            "min/max candidate with NLL <= NLL_min + 1.353; the same direction rule as the "
            "marginal-gain point is applied (analysis_plan.md): central slope p(q75) - p(q25) "
            "<= 0 (from the hinge fit) -> status not_applicable_direction, enough null, "
            "breakpoint/slopes/CI kept; else b2 < 0 -> status ok; b2 >= 0 -> no_saturation "
            "(enough null, breakpoint, slopes and CI kept); fewer than 2 candidates -> not "
            "estimable; slopes in logit units per x unit."),
        "marginal_gain": (
            "from the 3-knot spline p(x) on a 201-point grid over the observed range, per-step "
            "gain g(x) = (p(x+step) - p(x)) * step / dx; direction = p(q75) - p(q25) of the "
            "fitted spline (<= 0 -> not_applicable_direction with direction decreasing/flat); "
            "else enough = the smallest grid x such that g < 0.01 for all later grid intervals "
            "(else not_reached); if the gain never reaches 0.01 anywhere in the range the "
            "definition returns the left edge of the grid and a note says so (reported, not "
            "hidden); player-clustered bootstrap CI of enough (B = 500, seed 42: "
            "players drawn with replacement from the distinct non-null player_id values of the "
            "fitting sample, a player drawn twice contributes twice; refit with the same knots; "
            "replicates whose fit fails or whose status is not ok are failures; percentile "
            "5/95); no resolved player_id -> CI null with a reason (point estimate still "
            "reported). For the adjusted model the curve holds covariates at their sample means."),
        "step_units": (
            "step = 0.02 for dimensionless predictors; 3.6 for degree predictors "
            "(0.02 x 180): trunk_lean, knee, hip, elbow, punch_asymmetry."),
        "compensation": (
            "interaction model: centred x1c = x1 - mean(x1), x2c = x2 - mean(x2), design "
            "[x1c, x2c, x1c*x2c, covariates] versus the model without the product; LRT stat = "
            "2*(nll0 - nll1), df = 1, p = chi2.sf(stat, 1); beta_int, stat, p, n_rows, "
            "n_events, converged reported."),
        "good_low_bad_low": (
            "median splits of x1 and x2 on the labelled rows with both finite: low1 = x1 > "
            "median(x1), low2 = x2 > median(x2) (b3d: pad advantage above median = lower than "
            "the opponent; n3d: trunk lean above median = more bent = the 'low' side); 4 cells "
            "(low1 x low2) with n, n_win, n_events, win_rate; contrast good_low (low1 & low2) "
            "minus bad_low (low1 & not low2) win rate with a player-clustered bootstrap CI "
            "(B = 500); n_good, n_bad, n_boot_ok reported. b3d only, secondary: within low1, "
            "split by trunk_lean median (folding proxy, [CHECK]); elsewhere not applicable."),
        "within_player": (
            "rows with a resolved player_id whose player has >= 2 labelled rows with finite x "
            "in that role x time sample; x_dm = x - mean(x over the player's rows); unadjusted "
            "hinge and marginal-gain fits on x_dm (the spline uses its own knots on the "
            "demeaned values); n_players, n_rows, n_events, n_players_with_variation and "
            "n_rows_excluded_no_player_id reported; fewer than 2 qualifiers -> not estimable."),
        "folds": (
            "leave-one-year-out (D12); this release has one year (2026), so there is one fold "
            "and no held-out year: every Q1 number is in-sample and descriptive."),
        "uncertainty": (
            "player-clustered bootstrap, B = 500, seed 42, percentile 5/95; frames and reps are "
            "never treated as independent; no frame-level p-values; rows with no resolved "
            "player_id are excluded from the bootstrap and counted."),
        "robustness": (
            "headline unadjusted hinge and marginal-gain re-estimated at all three times and "
            "both roles under: base (recompute from source), alternative contact anchor (pose "
            "detector at pooled d quantiles 0.025/0.10, b3d only), smoothing at 8/16 Hz, "
            "alternative normalisers (b3d only), hand centroid (b3d only), Gaussian jitter at "
            "the observed noise (sigma = J/sqrt(6), 10 replicates) and dropping the 2D-flag "
            "rows; variants that do not apply to n3d are recorded with applicable=false and a "
            "note. Variant marginal-gain and hinge dicts are point estimates (bootstrap CIs "
            "are computed for the headline models only; n_boot = 0 in the variants)."),
        "validation": (
            "analyst grades are unavailable on this release (D8), so the Q1 predictors are "
            "validated against the charting labels (PROVISIONAL_P1_v1, provisional) and the "
            "objective pose outcomes: label AUC (Mann-Whitney, tie-average ranks) of raw x and "
            "in-sample AUC of the unadjusted spline; clip-level Spearman rank correlation of "
            "the predictor with pair_displacement_m, rusher_passing_m, time_to_separation_s "
            "(features rows at the bin joined to outcomes.parquet on clip_id, rows with "
            "has_body3d). Descriptive, not tuned."),
        "no_gating": (
            "no arbitrary gates: a small n, thin coverage, a degenerate fit or a one-class "
            "sample produce status = not_estimable with a reason and its n_rows/n_events and "
            "the run continues; only a missing/unreadable required input or a missing required "
            "column stops the run."),
        "labels_provisional": (
            "labels are PROVISIONAL_P1_v1 (D14), provisional; the mapping is not redone here; "
            "outcome3 (positive/neutral/negative) is carried alongside the binary win label; "
            "analyst grades are not available (D8)."),
    }




# --------------------------------------------------------------------------------------
# Per-cell driver
# --------------------------------------------------------------------------------------
def rows_to_frame(rows, block):
    cols = COMMON_COLS + BLOCK_COLS[block]
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})
    return pd.DataFrame(rows)[cols].copy()


def run_cell(df, block, role, time_bin):
    """All Q1 analyses for one (block, role, time_bin) cell."""
    if len(df):
        sub = df[(df["role"] == role) & (df["time_bin"] == time_bin)].reset_index(drop=True)
    else:
        sub = df
    n = len(sub)
    y = sub["label_win"].to_numpy(dtype=np.float64) if n else np.zeros(0, dtype=np.float64)
    pids = ([_norm_pid(v) for v in sub["player_id"].to_numpy(dtype=object)] if n else [])
    cov_names = COVARIATES[block]
    cov = (sub[cov_names].to_numpy(dtype=np.float64) if n
           else np.zeros((0, len(cov_names)), dtype=np.float64))
    cell = {"n_rows": int(n), "models": {}, "quintiles": {}, "surfaces": None,
            "compensation": None, "label_auc": {}, "curves": []}
    for pred in HEADLINE[block]:
        x = sub[pred].to_numpy(dtype=np.float64) if n else np.zeros(0, dtype=np.float64)
        cell["quintiles"][pred] = quantile_bins(x, y, pids)
        spl = fit_spline(x, y)
        spl_adj = fit_spline(x, y, covariates=cov)
        h = hinge_fit(x, y)
        h_adj = hinge_fit(x, y, covariates=cov)
        mg = marginal_gain(x, y, player_ids=pids, predictor=pred)
        mg_adj = marginal_gain(x, y, player_ids=pids, covariates=cov, predictor=pred)
        wp = within_player_analysis(x, y, pids, pred)
        cell["models"][pred] = {"hinge": h, "hinge_adjusted": h_adj,
                                 "marginal_spline": mg,
                                 "marginal_spline_adjusted": mg_adj,
                                 "spline": spl, "spline_adjusted": spl_adj,
                                 "within_player": wp}
        # validation: label AUC (raw x and unadjusted spline, in-sample, descriptive)
        lab_ok = np.isfinite(y) & np.isfinite(x)
        n_lab = int(lab_ok.sum())
        n_ev = int(np.sum(y[lab_ok] == 1.0))
        if n_lab == 0:
            auc_raw, r_raw = None, "n = 0 rows with finite x and label"
        else:
            auc_raw, r_raw = f03.mw_auc(x[lab_ok], y[lab_ok].astype(int))
        auc_spl = spl.get("auc") if spl.get("status") == "ok" else None
        r_spl = (spl.get("auc_reason") if spl.get("status") == "ok" else spl.get("reason"))
        cell["label_auc"][pred] = {
            "n": n_lab, "n_events": n_ev, "auc_raw": auc_raw, "auc_spline": auc_spl,
            "reason": ((r_raw if auc_raw is None else None)
                       or (r_spl if auc_spl is None else None)),
            "reason_raw": r_raw, "reason_spline": r_spl}
        # 201-point curves for the marginal models that produced a curve
        for mname, mdict in (("marginal_spline", mg),
                             ("marginal_spline_adjusted", mg_adj),
                             ("within_player_marginal_spline", wp.get("marginal_spline"))):
            if not mdict or mdict.get("status") not in (
                    "ok", "not_reached", "not_applicable_direction"):
                continue
            grid = np.linspace(float(mdict["x_min"]), float(mdict["x_max"]), N_GRID)
            p = curve(None, mdict["knots"], mdict["beta"], mdict.get("covariate_means"), grid)
            cell["curves"].append({
                "block": block, "role": role, "time_bin": int(time_bin), "predictor": pred,
                "model": mname, "x": [float(v) for v in grid],
                "p": [float(v) for v in p]})
    x1n, x2n = SURFACE_PAIR[block]
    a = sub[x1n].to_numpy(dtype=np.float64) if n else np.zeros(0, dtype=np.float64)
    b = sub[x2n].to_numpy(dtype=np.float64) if n else np.zeros(0, dtype=np.float64)
    cell["surfaces"] = surface_2d(a, b, y, n_bins=N_BINS_SURFACE)
    tl = sub["trunk_lean"].to_numpy(dtype=np.float64) if (block == "b3d" and n) else None
    cell["compensation"] = compensation_analysis(block, a, b, y, pids, cov, trunk_lean=tl)
    return cell


def coverage_cell(df, role, time_bin):
    if len(df):
        sub = df[(df["role"] == role) & (df["time_bin"] == time_bin)]
    else:
        sub = df
    n = int(len(sub))
    if n:
        y = sub["label_win"].to_numpy(dtype=np.float64)
        lab = np.isfinite(y) & ((y == 0.0) | (y == 1.0))
        n_lab = int(lab.sum())
        n_ev = int(np.sum(y[lab] == 1.0))
        pids = [_norm_pid(v) for v in sub["player_id"].to_numpy(dtype=object)]
        n_players = int(len(set(p for p in pids if p is not None)))
        n_clips = int(sub["n_clips"].to_numpy(dtype=np.int64).sum())
        n_clips_body3d = int(sub["n_clips_body3d"].to_numpy(dtype=np.int64).sum())
    else:
        n_lab = n_ev = n_players = n_clips = n_clips_body3d = 0
    return {"n_rows": n, "n_rows_with_label": n_lab, "n_events": n_ev,
            "n_players": n_players, "n_clips": n_clips,
            "n_clips_body3d": n_clips_body3d}


# --------------------------------------------------------------------------------------
# Thresholds CSV rows
# --------------------------------------------------------------------------------------
def _r6(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(f) else round(f, 6)


def threshold_rows(block, role, time_bin, predictor, models):
    tl = TIME_BINS[time_bin]
    rows = []
    wp = models.get("within_player") or {}
    for mname in MODEL_NAMES_CSV:
        if mname == "hinge":
            d = models.get("hinge") or {}
            hinge_like = True
        elif mname == "hinge_adjusted":
            d = models.get("hinge_adjusted") or {}
            hinge_like = True
        elif mname == "marginal_spline":
            d = models.get("marginal_spline") or {}
            hinge_like = False
        elif mname == "marginal_spline_adjusted":
            d = models.get("marginal_spline_adjusted") or {}
            hinge_like = False
        elif mname == "within_player_hinge":
            d = wp.get("hinge") or {}
            hinge_like = True
        else:
            d = wp.get("marginal_spline") or {}
            hinge_like = False
        rows.append({
            "block": block, "role": role, "time_bin": int(time_bin), "time_label": tl,
            "predictor": predictor, "model": mname,
            "n_rows": (None if d.get("n_rows") is None else int(d.get("n_rows"))),
            "n_events": (None if d.get("n_events") is None else int(d.get("n_events"))),
            "enough": _r6(d.get("enough")),
            "ci_low": _r6(d.get("ci_low")), "ci_high": _r6(d.get("ci_high")),
            "slope_before": (_r6(d.get("slope_before")) if hinge_like else None),
            "slope_after": (_r6(d.get("slope_after")) if hinge_like else None),
            "direction": (d.get("direction") or None),
            "status": (d.get("status") or "not_estimable"),
            "reason": (d.get("reason") or None),
        })
    return rows


def write_thresholds_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=THRESHOLD_COLS)
        w.writeheader()
        for r in rows:
            out = {}
            for c in THRESHOLD_COLS:
                v = r.get(c)
                if v is None:
                    out[c] = ""
                elif isinstance(v, float):
                    out[c] = f"{v:.6f}"
                else:
                    out[c] = v
            w.writerow(out)


CURVES_SCHEMA = pa.schema([
    pa.field("block", pa.string()), pa.field("role", pa.string()),
    pa.field("time_bin", pa.int16()), pa.field("predictor", pa.string()),
    pa.field("model", pa.string()), pa.field("x", pa.float64()), pa.field("p", pa.float64()),
])


def write_curves_parquet(path, curve_objs):
    block_l, role_l, tb_l, pred_l, model_l, x_l, p_l = [], [], [], [], [], [], []
    for c in curve_objs:
        for x, p in zip(c["x"], c["p"]):
            block_l.append(c["block"])
            role_l.append(c["role"])
            tb_l.append(int(c["time_bin"]))
            pred_l.append(c["predictor"])
            model_l.append(c["model"])
            x_l.append(float(x))
            p_l.append(float(p))
    tbl = pa.Table.from_arrays([
        pa.array(block_l, type=pa.string()), pa.array(role_l, type=pa.string()),
        pa.array(tb_l, type=pa.int16()), pa.array(pred_l, type=pa.string()),
        pa.array(model_l, type=pa.string()),
        pa.array(np.asarray(x_l, dtype=np.float64), type=pa.float64()),
        pa.array(np.asarray(p_l, dtype=np.float64), type=pa.float64()),
    ], schema=CURVES_SCHEMA)
    pq.write_table(tbl, path)
    return len(block_l)


# --------------------------------------------------------------------------------------
# Markdown results summary
# --------------------------------------------------------------------------------------
def _f(v, nd=4):
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _esc(s):
    return "" if s is None else str(s).replace("|", "\\|").replace("\n", " ")


def write_md(path, obj):
    L = []
    a = L.append
    meta = obj.get("meta") or {}
    inp = obj.get("inputs") or {}
    covg = obj.get("coverage") or {}
    a("# Q1 static contact baseline — Phase 3 (generated results summary)")
    a("")
    a("Generated by `src/04_q1_baseline.py` from the Phase 2 artifacts; do not hand-edit.")
    a("")
    a("## What was run and on which inputs")
    a("")
    a(f"- Script `{meta.get('generated_by')}`; seed {meta.get('seed')}; git commit "
      f"`{meta.get('git_commit') or 'none'}`; generated at (UTC) "
      f"`{meta.get('generated_at_utc') or 'none'}`.")
    a(f"- clips {inp.get('n_clips')}, reps {inp.get('n_reps')}, feature rows "
      f"{inp.get('features_rows')}, years {inp.get('years')} (n_years = {inp.get('n_years')}).")
    pop = obj.get("population") or {}
    if pop:
        cs = pop.get("n_reps_by_clip_sets") or {}
        br = pop.get("by_role") or {}
        a(f"- analysis population: `{pop.get('id')}` — {pop.get('rule')}.")
        if pop.get('id') == "full_clips":
            a(f"- clips in the analysis population {pop.get('n_clips_analysis')}/"
              f"{pop.get('n_clips_all')} all; reps {pop.get('n_reps_analysis')}/"
              f"{pop.get('n_reps_all')} all (nothing excluded); reps by their clip sets: "
              f"A-only {cs.get('A_only')}, mixed A and B {cs.get('mixed_A_and_B')}, B-only "
              f"{cs.get('B_only')}.")
        else:
            a(f"- clips in the analysis population {pop.get('n_clips_analysis')}/"
              f"{pop.get('n_clips_all')} all (excluded {pop.get('n_clips_excluded')}); reps "
              f"{pop.get('n_reps_analysis')}/{pop.get('n_reps_all')} all (excluded "
              f"{pop.get('n_reps_excluded')}: A-only {cs.get('A_only')}, mixed A and B "
              f"{cs.get('mixed_A_and_B')}, B-only {cs.get('B_only')}; mixed reps keep their A clip "
              f"and lose their B clip: {pop.get('n_reps_kept_with_B_clip_dropped')} reps / "
              f"{pop.get('n_clips_excluded_from_mixed_reps')} clips).")
        for role in ROLES:
            d = br.get(role) or {}
            a(f"- {role} labelled reps: {d.get('labelled_analysis')}/{d.get('n_reps_analysis')} "
              f"in the analysis population (labelled all sets {d.get('labelled_all')}/"
              f"{d.get('n_reps_all')}, dropped {d.get('labelled_excluded')}; share labelled "
              f"{d.get('share_labelled_analysis')}).")
        a("- dropped by period: " + "; ".join(
            f"{p}: reps out {d.get('n_reps_excluded')}/{d.get('n_reps_all')}, clips A "
            f"{d.get('n_clips_A')}/{d.get('n_clips_all')}, labelled OL in "
            f"{(d.get('by_role') or {}).get('OL', {}).get('labelled_analysis')}/"
            f"{(d.get('by_role') or {}).get('OL', {}).get('labelled_all')}, labelled DL in "
            f"{(d.get('by_role') or {}).get('DL', {}).get('labelled_analysis')}/"
            f"{(d.get('by_role') or {}).get('DL', {}).get('labelled_all')}"
            for p, d in (pop.get("by_period") or {}).items()) + ".")
    a(f"- label mapping `{inp.get('label_mapping_version')}` — labels are PROVISIONAL "
      f"(provisional, D14). Labelled reps: OL {inp.get('n_reps_label_ol')}/{inp.get('n_reps')}, "
      f"DL {inp.get('n_reps_label_dl')}/{inp.get('n_reps')}.")
    b3 = inp.get("body3d") or {}
    a(f"- body3d root `{b3.get('root')}`: {b3.get('n_clips_with_body3d')}/"
      f"{b3.get('n_clips_total')} clips have body3d.")
    fo = inp.get("folds") or {}
    a(f"- folds: scheme `{fo.get('scheme')}`, n_folds = {fo.get('n_folds')}, status "
      f"`{fo.get('status')}` — {fo.get('reason')}")
    a("")
    a("## Coverage (analysis rows)")
    a("")
    a("| block | role | time_bin | time_label | n_rows | n_rows_with_label | n_events | "
      "n_players | n_clips | n_clips_body3d |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                c = ((covg.get(block) or {}).get("by_role_time") or {}).get(role, {}).get(tb) or {}
                a(f"| {block} | {role} | {tb} | {TIME_BINS[int(tb)]} | {c.get('n_rows')} | "
                  f"{c.get('n_rows_with_label')} | {c.get('n_events')} | {c.get('n_players')} | "
                  f"{c.get('n_clips')} | {c.get('n_clips_body3d')} |")
    gd = covg.get("groups_dropped_no_block_value") or {}
    a("")
    a(f"Total rows: b3d {((covg.get('b3d') or {}).get('n_rows'))}, "
      f"n3d {((covg.get('n3d') or {}).get('n_rows'))}. Groups dropped because no block value was "
      f"finite: b3d {gd.get('b3d')}, n3d {gd.get('n3d')}.")
    a("")
    a("## Definition of 'enough' (as implemented)")
    a("")
    dfn = obj.get("definition") or {}
    for key in ("hinge", "marginal_gain", "step_units", "quantile_bins", "surface", "spline",
                "compensation", "good_low_bad_low", "within_player", "uncertainty", "folds",
                "validation", "no_gating", "labels_provisional"):
        a(f"- **{key}**: {dfn.get(key)}")
    a("")

    # ---- enough tables ----
    a("## 'Enough' values (per block x role x time)")
    a("")
    models = obj.get("models") or {}
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                c = ((covg.get(block) or {}).get("by_role_time") or {}).get(role, {}).get(tb) or {}
                a(f"### {block} {role} {TIME_BINS[int(tb)]} (time_bin {tb}) — n_rows="
                  f"{c.get('n_rows')}, n_events={c.get('n_events')}")
                a("")
                a("| predictor | model | n_rows | n_events | enough | ci_low | ci_high | "
                  "slope_before | slope_after | direction | status | reason |")
                a("|---|---|---|---|---|---|---|---|---|---|---|---|")
                cellm = ((models.get(block) or {}).get(role) or {}).get(tb) or {}
                for pred in HEADLINE[block]:
                    pm = cellm.get(pred) or {}
                    wp = pm.get("within_player") or {}
                    for mname in MODEL_NAMES_CSV:
                        if mname in ("hinge", "hinge_adjusted", "marginal_spline",
                                     "marginal_spline_adjusted"):
                            d = pm.get(mname) or {}
                        else:
                            d = wp.get("hinge" if mname == "within_player_hinge"
                                       else "marginal_spline") or {}
                        a(f"| {pred} | {mname} | {d.get('n_rows')} | {d.get('n_events')} | "
                          f"{_f(d.get('enough'))} | {_f(d.get('ci_low'))} | {_f(d.get('ci_high'))} | "
                          f"{_f(d.get('slope_before'), 3)} | {_f(d.get('slope_after'), 3)} | "
                          f"{d.get('direction') or ''} | {d.get('status')} | {_esc(d.get('reason'))} |")
                a("")

    # ---- quintiles ----
    a("## Quintile win rates")
    a("")
    quintiles = obj.get("quintiles") or {}
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                for pred in HEADLINE[block]:
                    qb = (((quintiles.get(block) or {}).get(role) or {}).get(tb) or {}).get(pred) or {}
                    a(f"**{block} {role} {TIME_BINS[int(tb)]} — {pred}** "
                      f"(n_rows={qb.get('n_rows')}, n_events={qb.get('n_events')}, "
                      f"n_bins={qb.get('n_bins')}, requested={qb.get('n_bins_requested')}; "
                      f"{qb.get('status')}{('; ' + str(qb.get('reason'))) if qb.get('reason') else ''})")
                    a("")
                    if not qb.get("bins"):
                        a("no bins (n = 0 rows with finite x)")
                        a("")
                        continue
                    a("| bin | n | n_win | n_events | win_rate | ci_low | ci_high | min | max | n_players |")
                    a("|---|---|---|---|---|---|---|---|---|---|")
                    for b in qb["bins"]:
                        a(f"| {b.get('bin')} | {b.get('n')} | {b.get('n_win')} | {b.get('n_events')} | "
                          f"{_f(b.get('win_rate'))} | {_f(b.get('ci_low'))} | {_f(b.get('ci_high'))} | "
                          f"{_f(b.get('min'), 3)} | {_f(b.get('max'), 3)} | {b.get('n_players')} |")
                    a("")

    # ---- surfaces ----
    a("## 2D surfaces")
    a("")
    surfaces = obj.get("surfaces") or {}
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                sf = ((surfaces.get(block) or {}).get(role) or {}).get(tb) or {}
                a(f"**{block} {role} {TIME_BINS[int(tb)]} — {sf.get('x1')} (i) x {sf.get('x2')} (j)** "
                  f"(n_rows={sf.get('n_rows')}, n_cells={sf.get('n_cells')}, "
                  f"n_empty_cells={sf.get('n_empty_cells')}; {sf.get('status')}"
                  f"{('; ' + str(sf.get('reason'))) if sf.get('reason') else ''})")
                a("")
                if not sf.get("cells"):
                    a("no cells")
                    a("")
                    continue
                a("| i | j | n | n_win | n_events | win_rate | x1_min | x1_max | x2_min | x2_max |")
                a("|---|---|---|---|---|---|---|---|---|---|")
                for c in sf["cells"]:
                    a(f"| {c.get('i')} | {c.get('j')} | {c.get('n')} | {c.get('n_win')} | "
                      f"{c.get('n_events')} | {_f(c.get('win_rate'))} | {_f(c.get('x1_min'), 3)} | "
                      f"{_f(c.get('x1_max'), 3)} | {_f(c.get('x2_min'), 3)} | {_f(c.get('x2_max'), 3)} |")
                a("")

    # ---- compensation ----
    a("## Compensation")
    a("")
    comp = obj.get("compensation") or {}
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                cc = ((comp.get(block) or {}).get(role) or {}).get(tb) or {}
                it = cc.get("interaction") or {}
                gb = cc.get("good_bad_low") or {}
                con = gb.get("contrast") or {}
                fs = cc.get("folding_split") or {}
                a(f"**{block} {role} {TIME_BINS[int(tb)]} — {cc.get('x1')} x {cc.get('x2')}**")
                a("")
                a(f"- interaction: status {it.get('status')}, beta_int {_f(it.get('beta_int'))}, "
                  f"LRT stat {_f(it.get('stat'), 3)}, df 1, p {_f(it.get('p'), 4)}; n_rows "
                  f"{it.get('n_rows')}, n_events {it.get('n_events')}, converged {it.get('converged')}"
                  f"{('; ' + str(it.get('reason'))) if it.get('reason') else ''}")
                a(f"- good vs bad low (medians x1 {_f(gb.get('median_x1'), 3)}, x2 "
                  f"{_f(gb.get('median_x2'), 3)}): cells "
                  + "; ".join(f"low1={c.get('low1')}/low2={c.get('low2')} n={c.get('n')} "
                              f"win_rate={_f(c.get('win_rate'))}" for c in (gb.get("cells") or []))
                  + f"; contrast diff {_f(con.get('diff'))} CI [{_f(con.get('ci_low'))}, "
                    f"{_f(con.get('ci_high'))}] n_boot_ok {con.get('n_boot_ok')}/{con.get('n_boot')}, "
                    f"n_good {con.get('n_good')}, n_bad {con.get('n_bad')}"
                    + (f"; {con.get('ci_reason')}" if con.get("ci_reason") else ""))
                if fs.get("applicable"):
                    a(f"- folding split (b3d only): n_rows {fs.get('n_rows')}, median trunk_lean "
                      f"{_f(fs.get('median_trunk_lean'), 3)}; "
                      + "; ".join(f"{c.get('group')} n={c.get('n')} "
                                  f"win_rate={_f(c.get('win_rate'))}" for c in (fs.get("cells") or []))
                      + (f"; {fs.get('reason')}" if fs.get("reason") else ""))
                else:
                    a(f"- folding split: not applicable — {fs.get('note')}")
                a("")

    # ---- within-player ----
    a("## Within-player version")
    a("")
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                cellm = ((models.get(block) or {}).get(role) or {}).get(tb) or {}
                for pred in HEADLINE[block]:
                    wp = ((cellm.get(pred) or {}).get("within_player")) or {}
                    a(f"**{block} {role} {TIME_BINS[int(tb)]} — {pred}**: status {wp.get('status')}; "
                      f"n_players {wp.get('n_players')}, n_rows {wp.get('n_rows')}, n_events "
                      f"{wp.get('n_events')}, n_players_with_variation "
                      f"{wp.get('n_players_with_variation')}, rows excluded (no player_id) "
                      f"{wp.get('n_rows_excluded_no_player_id')}"
                      f"{('; ' + str(wp.get('reason'))) if wp.get('reason') else ''}")
                    if wp.get("status") == "ok":
                        for nm in ("hinge", "marginal_spline"):
                            d = wp.get(nm) or {}
                            a(f"  - {nm}: status {d.get('status')}, enough {_f(d.get('enough'))} "
                              f"CI [{_f(d.get('ci_low'))}, {_f(d.get('ci_high'))}], n_rows "
                              f"{d.get('n_rows')}, n_events {d.get('n_events')}"
                              f"{('; ' + str(d.get('reason'))) if d.get('reason') else ''}")
                a("")

    # ---- robustness ----
    a("## Robustness")
    a("")
    rob = obj.get("robustness") or {}
    if not rob:
        a("robustness block is empty in this run (0 variants recorded).")
    else:
        a("Unadjusted hinge and marginal-gain re-estimated per variant (no bootstrap CI in the "
          "variants; the variant models are point estimates).  For `jitter_noise` the columns "
          "`enough`/`ci_low`/`ci_high` hold the median and 5th/95th percentile over the "
          "successful replicates and `n_ok` the count of 10.")
        a("")
        a("| variant | block | role | time_bin | predictor | model | n_rows | n_events | "
          "n_ok | enough_or_median | q05 | q95 | status | reason |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for vname, vv in rob.items():
            for block, br in (vv.get("block") or {}).items():
                if not isinstance(br, dict) or br.get("applicable") is False:
                    a(f"| {vname} | {block} | - | - | - | - | - | - | - | - | - | - | "
                      f"not_applicable | {_esc(br.get('note') if isinstance(br, dict) else br)} |")
                    continue
                for role, tr in br.items():
                    for tb, pr in (tr or {}).items():
                        for pred, mm in (pr or {}).items():
                            for mname in ("hinge", "marginal_spline"):
                                d = mm.get(mname) or {}
                                en = d.get("enough") if d.get("enough") is not None else \
                                    d.get("median_enough")
                                a(f"| {vname} | {block} | {role} | {tb} | {pred} | {mname} | "
                                  f"{d.get('n_rows')} | {d.get('n_events')} | {d.get('n_ok')} | "
                                  f"{_f(en)} | {_f(d.get('q05_enough'))} | "
                                  f"{_f(d.get('q95_enough'))} | {d.get('status')} | "
                                  f"{_esc(d.get('reason'))} |")
        a("")
        a("Variant parameters: " + "; ".join(
            f"{k}: {v}" for k, v in (
                ("d_base_q05", (rob.get("anchor_pose_dq025") or {}).get("d_base")),
                ("d_dq025", (rob.get("anchor_pose_dq025") or {}).get("d_value")),
                ("d_dq10", (rob.get("anchor_pose_dq10") or {}).get("d_value")),
                ("J_b3d", (rob.get("jitter_noise") or {}).get("J_b3d")),
                ("sigma_b3d", (rob.get("jitter_noise") or {}).get("sigma_b3d")),
                ("J_n3d", (rob.get("jitter_noise") or {}).get("J_n3d")),
                ("sigma_n3d", (rob.get("jitter_noise") or {}).get("sigma_n3d")),
                ("wrist_fallback_frames", (rob.get("hand_centroid") or {}).get(
                    "n_wrist_fallback_frames")),
                ("rows_removed_b3d", ((rob.get("drop_flag_excluded") or {}).get(
                    "n_rows_removed") or {}).get("b3d")),
                ("rows_removed_n3d", ((rob.get("drop_flag_excluded") or {}).get(
                    "n_rows_removed") or {}).get("n3d")),
                ("pose_anchor_ok_dq025", (rob.get("anchor_pose_dq025") or {}).get(
                    "n_pose_anchor_ok")),
                ("pose_anchor_none_dq025", (rob.get("anchor_pose_dq025") or {}).get(
                    "n_pose_anchor_none")),
                ("pose_anchor_ok_dq10", (rob.get("anchor_pose_dq10") or {}).get(
                    "n_pose_anchor_ok")),
                ("pose_anchor_none_dq10", (rob.get("anchor_pose_dq10") or {}).get(
                    "n_pose_anchor_none")))) + ".")
    a("")

    # ---- validation ----
    a("## Validation")
    a("")
    val = obj.get("validation") or {}
    la = val.get("label_auc") or {}
    a("### Label AUC (charting labels, PROVISIONAL_P1_v1)")
    a("")
    a("| block | role | time_bin | predictor | n | n_events | auc_raw | auc_spline | reason |")
    a("|---|---|---|---|---|---|---|---|---|")
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                for pred in HEADLINE[block]:
                    d = (((la.get(block) or {}).get(role) or {}).get(tb) or {}).get(pred) or {}
                    a(f"| {block} | {role} | {tb} | {pred} | {d.get('n')} | {d.get('n_events')} | "
                      f"{_f(d.get('auc_raw'), 3)} | {_f(d.get('auc_spline'), 3)} | "
                      f"{_esc(d.get('reason'))} |")
    a("")
    a("### Objective outcomes (clip-level Spearman, has_body3d rows)")
    a("")
    ob = val.get("objective") or {}
    a("| block | role | time_bin | predictor | outcome | n | rho | reason |")
    a("|---|---|---|---|---|---|---|---|")
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                for pred in HEADLINE[block]:
                    pe = (((ob.get(block) or {}).get(role) or {}).get(tb) or {}).get(pred) or {}
                    for oname in ("pair_displacement_m", "rusher_passing_m", "time_to_separation_s"):
                        d = pe.get(oname) or {}
                        a(f"| {block} | {role} | {tb} | {pred} | {oname} | {d.get('n')} | "
                          f"{_f(d.get('rho'), 3)} | {_esc(d.get('reason'))} |")
    a("")

    # ---- reported caveats: CIs that exclude the point, flat-curve left-edge thresholds ----
    a("## Reported caveats (not hidden, not 'fixed')")
    a("")
    a("A bootstrap percentile interval need not contain the point when the replicate distribution "
      "is skewed or sparse; every marginal-gain `ok` row whose CI excludes its point, and every "
      "`ok` row whose curve never reaches the 1 percentage-point floor, is listed here.")
    a("")
    n_cav = 0
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                cellm = ((models.get(block) or {}).get(role) or {}).get(tb) or {}
                for pred in HEADLINE[block]:
                    pm = cellm.get(pred) or {}
                    for mname in ("marginal_spline", "marginal_spline_adjusted"):
                        d = pm.get(mname) or {}
                        if d.get("status") != "ok":
                            continue
                        msg = []
                        if d.get("note"):
                            msg.append(str(d["note"]))
                        if (d.get("ci_low") is not None and d.get("enough") is not None
                                and not (float(d["ci_low"]) <= float(d["enough"])
                                         <= float(d["ci_high"]))):
                            msg.append(
                                f"percentile CI [{d.get('ci_low')}, {d.get('ci_high')}] "
                                f"(n_boot_ok {d.get('n_boot_ok')}/{d.get('n_boot')}) does not "
                                f"contain the point {d.get('enough')}")
                        if msg:
                            n_cav += 1
                            a(f"- {block} {role} {TIME_BINS[int(tb)]} {pred} {mname}: "
                              + "; ".join(msg))
    if n_cav == 0:
        a("no caveats in this run")
    a("")

    # ---- not estimable ----
    a("## What is not estimable and why")
    a("")
    n_na = 0
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_STRS:
                cellm = ((models.get(block) or {}).get(role) or {}).get(tb) or {}
                for pred in HEADLINE[block]:
                    pm = cellm.get(pred) or {}
                    wp = pm.get("within_player") or {}
                    for mname in MODEL_NAMES_CSV:
                        if mname in ("hinge", "hinge_adjusted", "marginal_spline",
                                     "marginal_spline_adjusted"):
                            d = pm.get(mname) or {}
                        else:
                            d = wp.get("hinge" if mname == "within_player_hinge"
                                       else "marginal_spline") or {}
                        if d.get("status") == "not_estimable":
                            n_na += 1
                            a(f"- {block} {role} {TIME_BINS[int(tb)]} {pred} {mname}: "
                              f"n_rows={d.get('n_rows')}, n_events={d.get('n_events')} — "
                              f"{d.get('reason')}")
    if n_na == 0:
        a("no model returned status not_estimable in this run")
    a("")
    a("## [CHECK] items carried")
    a("")
    for item in QC_CHECK_ITEMS:
        a(f"- {item}")
    a("")
    a("## Files written by this script")
    a("")
    for rel in ("artifacts/q1_rows_b3d.parquet", "artifacts/q1_rows_n3d.parquet",
                "outputs/q1_thresholds.csv", "outputs/q1_curves.parquet",
                "outputs/q1_baseline.md", "outputs/q1_baseline_primary.png",
                "outputs/q1_baseline_proxy.png", "outputs/numbers.json (block q1_baseline)"):
        a(f"- `{rel}`")
    a("")
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _panel_na(ax, reason, title):
    import textwrap
    ax.text(0.5, 0.5,
            "not estimable: " + textwrap.fill(str(reason or "unknown reason"), 44),
            ha="center", va="center", fontsize=8, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def make_plot(block, analysis_block, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x1n, x2n = SURFACE_PAIR[block]
    fig, axes = plt.subplots(len(ROLES), 4, figsize=(19, 9), squeeze=False)
    for ri, role in enumerate(ROLES):
        cell = (analysis_block.get(role) or {}).get("0") or {}
        for pi, pred in enumerate((x1n, x2n)):
            ax = axes[ri][pi]
            qb = (cell.get("quintiles") or {}).get(pred) or {}
            title = (f"{block} {role} {TIME_BINS[0]}: win rate by {_pname(pred)}\n"
                     f"n_rows={qb.get('n_rows', 0)} n_events={qb.get('n_events')}")
            if qb.get("status") != "ok" or not qb.get("bins"):
                _panel_na(ax, qb.get("reason") or "no bins", title)
                continue
            bins = qb["bins"]
            xs = np.arange(len(bins), dtype=np.float64)
            hs = np.array([b["win_rate"] if b["win_rate"] is not None else np.nan
                           for b in bins], dtype=np.float64)
            lo = np.array([b["ci_low"] if b["ci_low"] is not None else np.nan
                           for b in bins], dtype=np.float64)
            hi = np.array([b["ci_high"] if b["ci_high"] is not None else np.nan
                           for b in bins], dtype=np.float64)
            ax.bar(xs, hs, color="tab:blue", alpha=0.75)
            okbar = np.isfinite(hs) & np.isfinite(lo) & np.isfinite(hi)
            if okbar.any():
                ax.errorbar(xs[okbar], hs[okbar],
                            yerr=np.vstack([np.maximum(hs[okbar] - lo[okbar], 0.0),
                                            np.maximum(hi[okbar] - hs[okbar], 0.0)]),
                            fmt="none", ecolor="black", capsize=3, lw=1.0)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{b['bin']}\nn={b['n']}" for b in bins], fontsize=7)
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("win rate", fontsize=8)
            ax.set_title(title, fontsize=9)

        ax = axes[ri][2]
        sf = cell.get("surfaces") or {}
        stitle = (f"{block} {role} {TIME_BINS[0]}: surface {_pname(x1n)} (x) x {_pname(x2n)} (y)\n"
                  f"n_rows={sf.get('n_rows', 0)} cells={sf.get('n_cells', 0)} "
                  f"empty={sf.get('n_empty_cells', 0)}")
        if sf.get("status") != "ok" or not sf.get("cells"):
            _panel_na(ax, sf.get("reason") or "no surface", stitle)
        else:
            nb1 = int(sf.get("n_bins_x1") or 3)
            nb2 = int(sf.get("n_bins_x2") or 3)
            arr = np.full((nb2, nb1), np.nan, dtype=np.float64)
            txt = [["" for _ in range(nb1)] for _ in range(nb2)]
            for c in sf["cells"]:
                i = int(c["i"])
                j = int(c["j"])
                if c.get("win_rate") is not None:
                    arr[j, i] = float(c["win_rate"])
                    txt[j][i] = f"n={c.get('n')}\n{float(c['win_rate']):.2f}"
                else:
                    txt[j][i] = f"n={c.get('n')}\n-"
            im = ax.imshow(arr, origin="lower", vmin=0.0, vmax=1.0, cmap="RdYlGn",
                           aspect="auto")
            for j in range(nb2):
                for i in range(nb1):
                    ax.text(i, j, txt[j][i], ha="center", va="center", fontsize=7)
            ax.set_xticks(range(nb1))
            ax.set_xticklabels([f"i={i}" for i in range(nb1)], fontsize=7)
            ax.set_yticks(range(nb2))
            ax.set_yticklabels([f"j={j}" for j in range(nb2)], fontsize=7)
            ax.set_xlabel(f"{_pname(x1n)} tercile (i)", fontsize=8)
            ax.set_ylabel(f"{_pname(x2n)} tercile (j)", fontsize=8)
            ax.set_title(stitle, fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax = axes[ri][3]
        cv = None
        for c in (cell.get("curves") or []):
            if c.get("predictor") == x1n and c.get("model") == "marginal_spline":
                cv = c
        mg = ((cell.get("models") or {}).get(x1n) or {}).get("marginal_spline") or {}
        ctitle = (f"{block} {role} {TIME_BINS[0]}: spline curve — {_pname(x1n)}\n"
                  f"n_rows={mg.get('n_rows')} n_events={mg.get('n_events')}")
        if cv is None:
            _panel_na(ax, mg.get("reason") or "curve not available", ctitle)
        else:
            gx = np.asarray(cv["x"], dtype=np.float64)
            gp = np.asarray(cv["p"], dtype=np.float64)
            ax.plot(gx, gp, color="tab:blue", lw=1.6)
            ax.set_ylim(0.0, 1.05)
            ax.set_xlabel(_pname(x1n), fontsize=8)
            ax.set_ylabel("p(win)", fontsize=8)
            if mg.get("status") == "ok" and mg.get("enough") is not None:
                e = float(mg["enough"])
                pe = float(np.interp(e, gx, gp))
                ax.axvline(e, color="tab:red", ls="--", lw=1.1)
                ax.plot([e], [pe], "o", color="tab:red", ms=5)
                step = float(mg.get("step") or 0.0)
                e2 = min(e + step, float(gx.max()))
                ax.plot([e, e2], [pe, pe], color="tab:red", lw=2.0, alpha=0.6)

            else:
                ax.text(0.5, 0.5, f"{mg.get('status')}: {mg.get('reason')}", fontsize=7,
                        ha="center", va="center", transform=ax.transAxes)
            ax.set_title(ctitle, fontsize=9)
    fig.suptitle(f"Q1 static contact baseline — block {block} (contact, time_bin 0)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Robustness: variant recomputation from source (PHASE3_SPEC.md, "Robustness")
# --------------------------------------------------------------------------------------
VARIANT_NAMES = ["base", "smoothing_8hz", "smoothing_16hz", "anchor_pose_dq025",
                 "anchor_pose_dq10", "norm_alt", "hand_centroid", "jitter_noise",
                 "drop_flag_excluded"]
JITTER_REPS = 10
B3D_ONLY_VARIANTS = ("anchor_pose_dq025", "anchor_pose_dq10", "norm_alt", "hand_centroid")
HAND_KP_PATTERN = (r"^(left|right)_(thumb|index|middle|ring|pinky)_"
                   r"(tip|first_joint|second_joint|third_joint)$")
CLEAN_COLS_RECOMP = ["source", "player", "keypoint", "frame_idx", "x", "y", "z",
                     "player_id", "drop_2d_wrist_contact"]
N3D_SRC_BASE = [c[4:] for c in N3D_SRC]
BLOCK_SRC = {"b3d": B3D_SRC, "n3d": N3D_SRC}
TIME_BIN_STR_IDS = [str(t) for t in TIME_BIN_IDS]


def _agg_map():
    return {r["column"]: r["aggregation"] for r in f03.FEATURE_REGISTRY()}


def _rms_second_diff(s):
    """RMS of the second difference of a series over its finite values (None if too short)."""
    s = np.asarray(s, dtype=np.float64)
    if s.size < 4:
        return None
    d = np.diff(s, n=2)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    return float(np.sqrt(np.mean(d * d)))


def _clip_meta_from_clips(clips):
    recs = {}
    for _, c in clips.iterrows():
        cid = str(c["clip_id"])
        recs[cid] = {
            "clip_id": cid, "rep_id": str(c["rep_id"]), "year": int(c["year"]),
            "fps": float(c["fps"]), "first": int(c["pose_first_frame"]),
            "last": int(c["pose_last_frame"]), "n": int(c["n_frames_pose"]),
            "rep_end_frame": (None if pd.isna(c["rep_end_frame"])
                              else float(c["rep_end_frame"])),
            "contact_supplied": (None if pd.isna(c["contact_frame"])
                                 else int(c["contact_frame"])),
        }
    return recs


def _bin_positions(meta, contact_frame, bins_keep=TIME_BIN_IDS):
    """Grid positions per measurement bin for one clip at one anchor (03's windowing rules)."""
    if contact_frame is None:
        return None
    f_start, f_end = f03.clip_window({"fps": meta["fps"], "contact_frame": contact_frame,
                                      "first": meta["first"], "last": meta["last"],
                                      "rep_end_frame": meta["rep_end_frame"]})
    if f_start is None:
        return None
    frames = np.arange(int(f_start), int(f_end) + 1)
    bi = f03.bin_index_array(frames, contact_frame, meta["fps"])
    pos = frames - meta["first"]
    out = []
    for k in bins_keep:
        gi = np.flatnonzero(bi == k)
        if gi.size:
            out.append((int(k), pos[gi]))
    return out


def _clip_bin_rows(meta, contact_frame, arrays, cols, agg,
                   has_body3d, drop_flag, player_ids, bins_keep=TIME_BIN_IDS):
    """Per (role, bin) clip-level feature rows for one clip, in the base path's row shape."""
    binned = _bin_positions(meta, contact_frame, bins_keep)
    rows = []
    if binned is None:
        return rows
    for k, gpos in binned:
        for p, role in ((1, "DL"), (0, "OL")):
            rec = {"clip_id": meta["clip_id"], "bin_index": int(k), "rep_id": meta["rep_id"],
                   "role": role, "year": meta["year"],
                   "player_id": player_ids.get(role), "has_body3d": bool(has_body3d),
                   "drop_2d_wrist_contact": bool(drop_flag)}
            for col in cols:
                arr = arrays.get(col)
                v = np.nan
                if arr is not None:
                    v = f03.point_in_bin_agg(arr[p][gpos].reshape(1, -1),
                                             agg.get(col, "mean"))[0]
                rec[col] = float(v)
            rows.append(rec)
    return rows


def _b3d_jp(P, names):
    idx = {k: names.index(k) for k in f03.REQUIRED_B3D_KP}
    return [{k: P[p, :, i, :] for k, i in idx.items()} for p in (0, 1)]


def _b3d_delta(P, names):
    """Per-frame wrist-to-opponent-torso-line distance, min over wrists and both players."""
    jp = _b3d_jp(P, names)
    d = []
    for p in (0, 1):
        o = 1 - p
        A = 0.5 * (jp[o]["left_hip"] + jp[o]["right_hip"])
        B = 0.5 * (jp[o]["left_shoulder"] + jp[o]["right_shoulder"])
        dl = f03.point_seg_dist(jp[p]["left_wrist"], A, B)
        dr = f03.point_seg_dist(jp[p]["right_wrist"], A, B)
        d.append(f03.nanmin2(dl, dr))
    return f03.nanmin2(d[0], d[1])


def _b3d_perframe(P, names, fps, variant, counters):
    """Per-frame b3d_* source arrays for one clip from the smoothed (2, n, nkp, 3) array."""
    jp = _b3d_jp(P, names)
    if variant == "hand_centroid":
        for p in (0, 1):
            for side in ("left", "right"):
                kids = [i for i, nm in enumerate(names)
                        if re.match(HAND_KP_PATTERN, nm) and nm.startswith(side + "_")]
                wr = jp[p][side + "_wrist"]
                if not kids:
                    counters["hand_centroid_wrist_fallback_frames"] += int(wr.shape[0])
                    continue
                pts = P[p][:, kids, :]
                fin = np.isfinite(pts).all(axis=-1)
                cnt = fin.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    cent = (np.where(fin[..., None], pts, 0.0).sum(axis=1)
                            / np.maximum(cnt, 1)[:, None])
                use_wrist = cnt == 0
                counters["hand_centroid_wrist_fallback_frames"] += int(use_wrist.sum())
                jp[p][side + "_wrist"] = np.where(use_wrist[:, None], wr, cent)
    wf = [f03.within_features(jp[p], fps) for p in (0, 1)]
    ex = [f03.b3d_extra_features(jp[p], jp[1 - p], fps) for p in (0, 1)]
    out = {}

    def put(base, arrs):
        out["b3d_" + base] = np.stack(arrs, axis=0)

    for base in ("elbow_angle_left", "elbow_angle_right", "punch_asymmetry",
                 "wrist_elev_left", "wrist_elev_right", "wrist_speed_left",
                 "wrist_speed_right", "knee_flexion_left", "knee_flexion_right",
                 "hip_flexion_left", "hip_flexion_right", "trunk_lean", "balance_offset"):
        put(base, [wf[p][base] for p in (0, 1)])
    for base in ("hand_width_rel_opp_shoulder", "hand_pen_left", "hand_pen_right",
                 "pad_level"):
        put(base, [ex[p][base] for p in (0, 1)])
    if variant == "norm_alt":
        pl, pen_l, pen_r = [], [], []
        for p in (0, 1):
            j_s, j_o = jp[p], jp[1 - p]
            sm_s = 0.5 * (j_s["left_shoulder"] + j_s["right_shoulder"])
            sw_s = f03.vec_norm(j_s["left_shoulder"] - j_s["right_shoulder"])
            feet = np.stack([j_s[k][:, 1] for k in f03.FOOT_KEYS], axis=0)
            fin = np.isfinite(feet)
            cnt = fin.sum(axis=0)
            ffy = np.where(cnt > 0, np.where(fin, feet, -np.inf).max(axis=0), np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                pl.append((ffy - sm_s[:, 1]) / sw_s)
            sm_o = 0.5 * (j_o["left_shoulder"] + j_o["right_shoulder"])
            hm_o = 0.5 * (j_o["left_hip"] + j_o["right_hip"])
            tll_o = (f03.vec_norm(sm_o - hm_o)
                     + 0.5 * (f03.vec_norm(j_o["left_hip"] - j_o["left_ankle"])
                              + f03.vec_norm(j_o["right_hip"] - j_o["right_ankle"])))
            xo, _, _ = f03.body_frame(j_o["left_shoulder"], j_o["right_shoulder"])
            with np.errstate(invalid="ignore", divide="ignore"):
                pen_l.append(f03.dot_rows(j_s["left_wrist"] - sm_o, xo) / tll_o)
                pen_r.append(f03.dot_rows(j_s["right_wrist"] - sm_o, xo) / tll_o)
        put("pad_level", pl)
        put("hand_pen_left", pen_l)
        put("hand_pen_right", pen_r)
    out["b3d_pad_level_diff"] = np.stack(
        [out["b3d_pad_level"][0] - out["b3d_pad_level"][1],
         out["b3d_pad_level"][1] - out["b3d_pad_level"][0]], axis=0)
    return out


def _n3d_perframe(arr3, fps):
    """Per-frame n3d_* source arrays from a smoothed (2, n, 13, 3) joint array."""
    idx = {k: i for i, k in enumerate(f03.REQUIRED_N3D_JOINTS)}
    out = {}
    for p in (0, 1):
        jp = {k: arr3[p, :, i, :] for k, i in idx.items()}
        wf = f03.within_features(jp, fps)
        for base in f03.BASE_ORDER:
            out.setdefault("n3d_" + base,
                           np.full((2, arr3.shape[1]), np.nan, dtype=np.float64))[p] = wf[base]
    return out


def _variant_rows_for_clip(meta, df, has_b3d, b3d_root, b3d_names, cutoff_hz,
                           anchors, counters, sigma_b3d, sigma_n3d, clip_rank,
                           variants, want_jitter=True):
    """Clip-level feature rows for one clip, per variant and per jitter replicate.

    Returns (rows, jit): rows[variant]["b3d"|"n3d"] lists; jit["b3d"|"n3d"] is the concatenated
    replicate rows (replicate order inside each clip).
    """
    agg = _agg_map()
    cid = meta["clip_id"]
    fps, first, n = meta["fps"], meta["first"], meta["n"]
    n3d_cols = ["n3d_" + b for b in N3D_SRC_BASE]
    b3d_cols = list(B3D_SRC)
    rows = {v: {"b3d": [], "n3d": []} for v in variants}
    jit = {"b3d": [], "n3d": []}
    dflag = counters["drop_flag"][cid]
    pids = counters["player_ids"][cid]
    anc = anchors[cid]

    def n3d_rows(anchor, arrays):
        return _clip_bin_rows(meta, anchor, arrays, n3d_cols, agg, has_b3d, dflag, pids)

    def b3d_rows(anchor, arrays):
        return _clip_bin_rows(meta, anchor, arrays, b3d_cols, agg, True, dflag, pids)

    # ---- n3d: re-smooth raw 3D from clean_trajectories ----
    arr3_raw, _ = f03.clip_grid(df, first, n, f03.REQUIRED_N3D_JOINTS, "3d", ["x", "y", "z"])
    arr3_base = f03.smooth_b3d(arr3_raw, fps, cutoff_hz, [0])
    if "base" in variants:
        rows["base"]["n3d"].extend(n3d_rows(anc["std"], _n3d_perframe(arr3_base, fps)))
    for vname, hz in (("smoothing_8hz", 8.0), ("smoothing_16hz", 16.0)):
        if vname in variants:
            a = f03.smooth_b3d(arr3_raw, fps, hz, [0])
            rows[vname]["n3d"].extend(n3d_rows(anc["std"], _n3d_perframe(a, fps)))
    if want_jitter and "jitter_noise" in variants and sigma_n3d is not None:
        for ri in range(JITTER_REPS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, ri, clip_rank]))
            noisy = arr3_base + rng.normal(0.0, sigma_n3d, size=arr3_base.shape)
            jit["n3d"].extend(n3d_rows(anc["std"], _n3d_perframe(noisy, fps)))

    # ---- b3d: load + smooth the body3d clip ----
    if has_b3d and b3d_root is not None and b3d_names is not None:
        P_raw, _nm, _no, _k2, _lut = f03.load_b3d_clip(
            Path(b3d_root) / f"{cid}.npz", b3d_names, first, n)
        P_base = f03.smooth_b3d(P_raw, fps, cutoff_hz, [0])
        frames = {"base": _b3d_perframe(P_base, b3d_names, fps, "base", counters)}
        for vname, hz in (("smoothing_8hz", 8.0), ("smoothing_16hz", 16.0)):
            if vname in variants:
                Pv = f03.smooth_b3d(P_raw, fps, hz, [0])
                frames[vname] = _b3d_perframe(Pv, b3d_names, fps, "base", counters)
        if "base" in variants:
            rows["base"]["b3d"].extend(b3d_rows(anc["std"], frames["base"]))
        for vname in ("smoothing_8hz", "smoothing_16hz"):
            if vname in variants:
                rows[vname]["b3d"].extend(b3d_rows(anc["std"], frames[vname]))
        for vname, akey in (("anchor_pose_dq025", "dq025"), ("anchor_pose_dq10", "dq10")):
            if vname in variants:
                rows[vname]["b3d"].extend(b3d_rows(anc[akey], frames["base"]))
        for vname in ("norm_alt", "hand_centroid"):
            if vname in variants:
                rows[vname]["b3d"].extend(b3d_rows(
                    anc["std"], _b3d_perframe(P_base, b3d_names, fps, vname, counters)))
        if want_jitter and "jitter_noise" in variants and sigma_b3d is not None:
            for ri in range(JITTER_REPS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, ri, clip_rank]))
                noisy = P_base + rng.normal(0.0, sigma_b3d, size=P_base.shape)
                jit["b3d"].extend(b3d_rows(
                    anc["std"], _b3d_perframe(noisy, b3d_names, fps, "base", counters)))
    return rows, jit


def _variant_fit_rows(clip_feature_df, reps, block):
    """Clip-level feature rows -> derived columns -> opponent join -> rep rows -> frame."""
    if clip_feature_df is None or len(clip_feature_df) == 0:
        return pd.DataFrame(columns=COMMON_COLS + BLOCK_COLS[block])
    clip_rows = clip_rows_for_block(clip_feature_df, block)
    clip_rows = join_opponent(clip_rows, block)
    rrows, _ng, _nd = aggregate_reps(clip_rows, reps, block)
    return rows_to_frame(rrows, block)


def _variant_model_block(frame, block, n_boot=0):
    out = {}
    for role in ROLES:
        out[role] = {}
        for tb in TIME_BIN_IDS:
            sub = (frame[(frame["role"] == role) & (frame["time_bin"] == tb)].reset_index(drop=True)
                   if len(frame) else frame)
            n = int(len(sub))
            y = (sub["label_win"].to_numpy(dtype=np.float64) if n
                 else np.zeros(0, dtype=np.float64))
            out[role][str(tb)] = {}
            for pred in HEADLINE[block]:
                x = sub[pred].to_numpy(dtype=np.float64) if n else np.zeros(0)
                h = hinge_fit(x, y)
                mg = marginal_gain(x, y, predictor=pred, n_boot=n_boot)
                out[role][str(tb)][pred] = {
                    "n_rows": n, "n_events": int(np.sum(np.isfinite(y) & (y == 1.0))),
                    "hinge": h, "marginal_spline": mg}
    return out


def _jitter_summary(per_rep, base_block_model):
    """Reduce replicate model dicts to median/q05/q95 of enough and n_ok of JITTER_REPS."""
    out = {}
    for role in ROLES:
        out[role] = {}
        for tb in TIME_BIN_STR_IDS:
            out[role][tb] = {}
            for pred in base_block_model[role][tb]:
                entry = {}
                for mname in ("hinge", "marginal_spline"):
                    vals = []
                    for rep in per_rep:
                        d = (((rep.get(role) or {}).get(tb) or {}).get(pred) or {}).get(mname) or {}
                        if d.get("status") == "ok" and d.get("enough") is not None:
                            vals.append(float(d["enough"]))
                    base_d = ((base_block_model[role][tb].get(pred) or {}).get(mname)) or {}
                    if vals:
                        q05, med, q95 = np.percentile(np.asarray(vals, dtype=np.float64),
                                                      [5, 50, 95])
                    else:
                        q05 = med = q95 = None
                    entry[mname] = {
                        "status": ("ok" if vals else "not_estimable"),
                        "n_rows": base_d.get("n_rows"), "n_events": base_d.get("n_events"),
                        "n_ok": int(len(vals)), "n_replicates": JITTER_REPS,
                        "median_enough": (None if med is None else float(med)),
                        "q05_enough": (None if q05 is None else float(q05)),
                        "q95_enough": (None if q95 is None else float(q95)),
                        "reason": (None if vals else
                                   f"0/{JITTER_REPS} replicates produced an ok enough value"),
                        "base_enough": base_d.get("enough"),
                        "base_status": base_d.get("status")}
                out[role][tb][pred] = {
                    "n_rows": base_block_model[role][tb][pred].get("n_rows"),
                    "n_events": base_block_model[role][tb][pred].get("n_events"),
                    "hinge": entry["hinge"], "marginal_spline": entry["marginal_spline"]}
    return out


def _split_jitter(jit_by_block):
    """Split per-clip jitter rows (appended replicate by replicate inside each clip) into
    per-replicate clip-feature tables."""
    out = {"b3d": [], "n3d": []}
    for block in BLOCKS:
        rows = jit_by_block.get(block) or []
        if not rows:
            out[block] = []
            continue
        df = pd.DataFrame(rows)
        repl = np.empty(len(df), dtype=np.int64)
        for cid, idx in df.groupby("clip_id", sort=False).indices.items():
            nn = len(idx)
            per = nn // JITTER_REPS
            if per * JITTER_REPS != nn:
                raise RuntimeError(f"jitter rows for clip {cid} are not divisible by "
                                   f"{JITTER_REPS} (n = {nn})")
            for ri in range(JITTER_REPS):
                repl[idx[ri * per:(ri + 1) * per]] = ri
        for ri in range(JITTER_REPS):
            out[block].append(df.loc[repl == ri].reset_index(drop=True))
    return out


def _iter_clip_dfs(clean_path, cids, chunk=CLIP_CHUNK):
    """Yield (cid, df) for each clip, reading clean_trajectories in chunks.

    Replaces one filtered parquet read per clip with one read per chunk of clips,
    bounding peak memory to `chunk` clips while preserving each clip's rows and
    row order exactly.
    """
    cols = CLEAN_COLS_RECOMP + ["clip_id"]
    for start in range(0, len(cids), chunk):
        batch = cids[start:start + chunk]
        df_batch = pq.read_table(clean_path, filters=[("clip_id", "in", sorted(batch))],
                                 columns=cols).to_pandas()
        df_batch["clip_id"] = df_batch["clip_id"].astype(str)
        by = {cid: g for cid, g in df_batch.groupby("clip_id", sort=False)}
        for cid in batch:
            yield cid, by.get(cid)
        del by, df_batch


def _recompute_frames(variants, clip_ids, clean_path, clips, b3d_root, b3d_names,
                      cutoff_hz, with_jitter=True):
    """Recompute clip-level feature rows for the requested variants, one pass over clips."""
    metas = _clip_meta_from_clips(clips)
    cids = sorted(metas) if clip_ids is None else sorted(str(c) for c in clip_ids
                                                         if str(c) in metas)
    variants = list(variants)
    need_jitter = bool(with_jitter and "jitter_noise" in variants)
    drop_flag, player_ids, has_b3d_map = {}, {}, {}
    for cid, df in _iter_clip_dfs(clean_path, cids):
        drop_flag[cid] = bool(df["drop_2d_wrist_contact"].astype(bool).any()) if len(df) else False
        ids = {}
        d3 = df[df["source"].astype(str) == "3d"] if len(df) else df
        for role, pl in (("OL", "offense"), ("DL", "defense")):
            v = None
            if len(d3):
                vv = d3.loc[d3["player"].astype(str) == pl, "player_id"].dropna()
                v = str(vv.iloc[0]) if len(vv) else None
            ids[role] = v
        player_ids[cid] = ids
        has_b3d_map[cid] = bool(b3d_root is not None and (Path(b3d_root) / f"{cid}.npz").is_file())
        del df
    counters = {"hand_centroid_wrist_fallback_frames": 0, "drop_flag": drop_flag,
                "player_ids": player_ids,
                "pose_anchor_ok": {v: 0 for v in B3D_ONLY_VARIANTS},
                "pose_anchor_none": {v: 0 for v in B3D_ONLY_VARIANTS},
                "n_clips_body3d": int(sum(1 for c in cids if has_b3d_map[c]))}

    # ---- pass 1: pooled delta (pose anchor) and jitter sigma (base series) ----
    deltas, rms_b3d, rms_n3d = {}, [], []
    for cid, df in _iter_clip_dfs(clean_path, cids):
        meta = metas[cid]
        arr3_raw, _ = f03.clip_grid(df, meta["first"], meta["n"], f03.REQUIRED_N3D_JOINTS,
                                    "3d", ["x", "y", "z"])
        a3 = f03.smooth_b3d(arr3_raw, meta["fps"], cutoff_hz, [0])
        if need_jitter:
            for p in (0, 1):
                for k in range(a3.shape[2]):
                    for cc in range(3):
                        v = _rms_second_diff(a3[p, :, k, cc])
                        if v is not None:
                            rms_n3d.append(v)
        if has_b3d_map[cid]:
            P_raw, _nm, _no, _k2, _lut = f03.load_b3d_clip(
                Path(b3d_root) / f"{cid}.npz", b3d_names, meta["first"], meta["n"])
            P_base = f03.smooth_b3d(P_raw, meta["fps"], cutoff_hz, [0])
            deltas[cid] = _b3d_delta(P_base, b3d_names)
            if need_jitter:
                for p in (0, 1):
                    for k in range(P_base.shape[2]):
                        for cc in range(3):
                            v = _rms_second_diff(P_base[p, :, k, cc])
                            if v is not None:
                                rms_b3d.append(v)
        del df
    pooled = (np.concatenate([v[np.isfinite(v)] for v in deltas.values()])
              if deltas else np.zeros(0))
    d_q = {key: (float(np.quantile(pooled, q, method="linear")) if pooled.size else None)
           for key, q in (("std", 0.05), ("dq025", 0.025), ("dq10", 0.10))}

    anchors = {}
    for cid in cids:
        a = {"std": metas[cid]["contact_supplied"], "dq025": None, "dq10": None}
        if has_b3d_map[cid] and cid in deltas:
            dlt = deltas[cid]
            pose = {}
            for key in ("std", "dq025", "dq10"):
                dval = d_q[key]
                if dval is None:
                    pose[key] = None
                    continue
                cond = np.isfinite(dlt) & (dlt <= dval)
                pos = f03.first_run_start(cond, f03.CONTACT_RUN)
                pose[key] = None if pos is None else int(metas[cid]["first"] + pos)
            if a["std"] is None:
                a["std"] = pose["std"]
            a["dq025"] = pose["dq025"]
            a["dq10"] = pose["dq10"]
        anchors[cid] = a
    for vname in ("anchor_pose_dq025", "anchor_pose_dq10"):
        if vname in variants:
            akey = "dq025" if vname.endswith("dq025") else "dq10"
            for cid in cids:
                if not has_b3d_map[cid]:
                    continue
                if anchors[cid][akey] is None:
                    counters["pose_anchor_none"][vname] += 1
                else:
                    counters["pose_anchor_ok"][vname] += 1

    J_b3d = float(np.median(np.asarray(rms_b3d, dtype=np.float64))) if rms_b3d else None
    J_n3d = float(np.median(np.asarray(rms_n3d, dtype=np.float64))) if rms_n3d else None
    sigma_b3d = (J_b3d / float(np.sqrt(6.0))) if J_b3d is not None else None
    sigma_n3d = (J_n3d / float(np.sqrt(6.0))) if J_n3d is not None else None

    # ---- pass 2: per-clip variant rows ----
    rows_by_variant = {v: {"b3d": [], "n3d": []} for v in variants}
    jit_by_block = {"b3d": [], "n3d": []}
    all_sorted = sorted(metas)
    for cid, df in _iter_clip_dfs(clean_path, cids):
        meta = metas[cid]
        cr, jit = _variant_rows_for_clip(
            meta, df, has_b3d_map[cid], b3d_root, b3d_names, cutoff_hz, anchors, counters,
            sigma_b3d, sigma_n3d, all_sorted.index(cid), variants, want_jitter=need_jitter)
        for v in variants:
            for b in BLOCKS:
                rows_by_variant[v][b].extend(cr[v][b])
        for b in BLOCKS:
            jit_by_block[b].extend(jit[b])
        del df

    info = {"d_quantile": d_q, "J_b3d": J_b3d, "J_n3d": J_n3d,
            "sigma_b3d": sigma_b3d, "sigma_n3d": sigma_n3d,
            "counters": counters, "has_b3d": has_b3d_map, "meta": metas}
    return rows_by_variant, jit_by_block, info


def _cutoff_hz():
    qc_path = ART / "qc_report.json"
    if qc_path.is_file():
        try:
            qc = json.loads(qc_path.read_text(encoding="utf-8"))
            return float(qc["preprocess"]["smoothing"]["chosen_cutoff_hz"])
        except Exception:
            pass
    return float(f03.DEFAULT_CUTOFF_HZ)


def recompute_rows(variant="base", clip_ids=None, clean_path=None):
    """Recompute analysis rows from source for one robustness variant (PM-facing entry point).

    Returns {"variant", "clip_ids", "clip_features": {block: DataFrame},
             "rows": {block: rep-level DataFrame}, "info": {...}}.
    """
    clean_path = Path(clean_path) if clean_path is not None else (ART / "clean_trajectories.parquet")
    clips = pd.read_parquet(ART / "clips.parquet")
    reps = pd.read_parquet(ART / "reps.parquet")
    clips, reps = analysis_population.filter_population(clips, reps)
    b3d_root, _tried = f03.resolve_body3d_root()
    b3d_names, _src = f03.resolve_b3d_names(b3d_root)
    cutoff = _cutoff_hz()
    want_jit = variant == "jitter_noise"
    rows_by_variant, _jit, info = _recompute_frames(
        [variant] + ([] if want_jit else []), clip_ids, clean_path, clips, b3d_root, b3d_names,
        cutoff, with_jitter=want_jit)
    out = {"variant": variant,
           "clip_ids": None if clip_ids is None else [str(c) for c in clip_ids],
           "clip_features": {}, "rows": {}, "info": info}
    for block in BLOCKS:
        cf = pd.DataFrame(rows_by_variant[variant][block])
        out["clip_features"][block] = cf
        out["rows"][block] = _variant_fit_rows(cf, reps, block)
    return out


def run_robustness(reps, clips, b3d_root, b3d_names, cutoff_hz, base_frames):
    """All robustness variants -> the numbers.json["robustness"] block."""
    t0 = time.time()
    clean_path = ART / "clean_trajectories.parquet"
    # A smoothing cutoff at/above Nyquist (fps_min/2) is undefined for a digital Butterworth:
    # such a variant is reported as not applicable (with fps_min and Nyquist) and not run.
    fps_min = float(clips["fps"].min()) if len(clips) else float("nan")
    nyquist = fps_min / 2.0
    variant_cutoffs = {"smoothing_8hz": 8.0, "smoothing_16hz": 16.0}
    not_testable = [v for v in VARIANT_NAMES
                    if v in variant_cutoffs and not (variant_cutoffs[v] < nyquist)]
    if not_testable:
        log(f"[04] robustness variants not testable at fps_min/2 = {nyquist:.4f} Hz "
            f"(fps_min={fps_min:.4f}): {not_testable}")
    run_variants = [v for v in VARIANT_NAMES if v not in not_testable]
    rows_by_variant, jit_by_block, info = _recompute_frames(
        run_variants, None, clean_path, clips, b3d_root, b3d_names, cutoff_hz, with_jitter=True)
    log(f"[04] robustness: recomputed {len(run_variants)} variants from source in "
        f"{time.time() - t0:.1f}s (clips {len(info['meta'])}, body3d "
        f"{info['counters']['n_clips_body3d']}); J_b3d={info['J_b3d']} J_n3d={info['J_n3d']}")
    counters = info["counters"]
    notes_common = {
        "base": "recompute from source with the base settings; must reproduce the base rows",
        "smoothing_8hz": "smoothing cutoff 8 Hz instead of the Phase 1 cutoff (b3d smooth_b3d; "
                         "n3d re-smoothed from raw x,y,z with the Phase 1 rules)",
        "smoothing_16hz": "smoothing cutoff 16 Hz instead of the Phase 1 cutoff (b3d smooth_b3d; "
                          "n3d re-smoothed from raw x,y,z with the Phase 1 rules)",
        "anchor_pose_dq025": "contact anchor from the pose detector at d = pooled q0.025 of "
                             "delta_clip, for every body3d clip (supplied anchors ignored)",
        "anchor_pose_dq10": "contact anchor from the pose detector at d = pooled q0.10 of "
                            "delta_clip, for every body3d clip (supplied anchors ignored)",
        "norm_alt": "alternative normalisers (pad level / own shoulder width; penetration / "
                    "opponent torso+leg length)",
        "hand_centroid": "wrist replaced by the mean of the finite 20 finger keypoints of that "
                         "side (falls back to the wrist; counted)",
        "jitter_noise": f"Gaussian noise on the smoothed per-frame positions, {JITTER_REPS} "
                        "replicates, sigma = J/sqrt(6), seed sequence [42, replicate, clip_rank]",
        "drop_flag_excluded": "drop the analysis rows flagged drop_2d_wrist_contact == True, refit",
    }
    rob = {}
    for v in VARIANT_NAMES:
        if v in not_testable:
            note = (f"smoothing cutoff {variant_cutoffs[v]:.0f} Hz is at/above the Nyquist "
                    f"frequency fps_min/2 = {nyquist:.4f} Hz (fps_min = {fps_min:.4f}): a digital "
                    "Butterworth filter is undefined there, so this variant was not run")
            rob[v] = {"applicable": False, "note": note,
                      "block": {b: {"applicable": False, "note": note} for b in BLOCKS}}
            continue
        entry = {"applicable": True, "note": notes_common[v], "block": {}}
        if v == "jitter_noise":
            entry.update({"sigma_b3d": info["sigma_b3d"], "sigma_n3d": info["sigma_n3d"],
                          "J_b3d": info["J_b3d"], "J_n3d": info["J_n3d"],
                          "n_replicates": JITTER_REPS})
            per_rep = _split_jitter(jit_by_block)
            for block in BLOCKS:
                base_model = _variant_model_block(base_frames[block], block, n_boot=0)
                reps_models = [_variant_model_block(_variant_fit_rows(rep_df, reps, block),
                                                    block, n_boot=0)
                               for rep_df in per_rep[block]]
                entry["block"][block] = _jitter_summary(reps_models, base_model)
            rob[v] = entry
            continue
        for block in BLOCKS:
            if block == "n3d" and v in B3D_ONLY_VARIANTS:
                entry["block"]["n3d"] = {
                    "applicable": False,
                    "note": ("no shared body3d frame / no hand keypoints: variant does not apply "
                             "to the n3d (within-player) block")}
                continue
            if v == "drop_flag_excluded":
                fr = base_frames[block]
                if len(fr):
                    n_before = len(fr)
                    fr = fr[~fr["drop_2d_wrist_contact"].to_numpy(dtype=bool)].reset_index(drop=True)
                    entry.setdefault("n_rows_removed", {})[block] = int(n_before - len(fr))
                else:
                    entry.setdefault("n_rows_removed", {})[block] = 0
            else:
                fr = _variant_fit_rows(pd.DataFrame(rows_by_variant[v][block]), reps, block)
            entry["block"][block] = _variant_model_block(fr, block, n_boot=0)
        if v in B3D_ONLY_VARIANTS:
            akey = ("dq025" if v.endswith("dq025") else
                    "dq10" if v.endswith("dq10") else None)
            if akey:
                entry["d_value"] = info["d_quantile"][akey]
                entry["d_base"] = info["d_quantile"]["std"]
                entry["n_clips_body3d"] = counters["n_clips_body3d"]
                entry["n_pose_anchor_ok"] = counters["pose_anchor_ok"][v]
                entry["n_pose_anchor_none"] = counters["pose_anchor_none"][v]
            if v == "hand_centroid":
                entry["n_wrist_fallback_frames"] = counters[
                    "hand_centroid_wrist_fallback_frames"]
        rob[v] = entry
    log(f"[04] robustness done in {time.time() - t0:.1f}s")
    return rob, info


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    no_stamp = "--no-stamp" in sys.argv

    num_path = OUT / "numbers.json"
    p_rows_b3d = ART / "q1_rows_b3d.parquet"
    p_rows_n3d = ART / "q1_rows_n3d.parquet"
    p_thr = OUT / "q1_thresholds.csv"
    p_curves = OUT / "q1_curves.parquet"
    p_md = OUT / "q1_baseline.md"
    p_png_b3d = OUT / "q1_baseline_primary.png"
    p_png_n3d = OUT / "q1_baseline_proxy.png"

    required = {
        "features.parquet": ART / "features.parquet",
        "outcomes.parquet": ART / "outcomes.parquet",
        "reps.parquet": ART / "reps.parquet",
        "clips.parquet": ART / "clips.parquet",
        "clean_trajectories.parquet": ART / "clean_trajectories.parquet",
    }
    log(f"[04] artifacts dir: {ART} "
        f"(SHRINE_ARTIFACTS={'set' if os.environ.get('SHRINE_ARTIFACTS') else 'default'})")
    for name, p in required.items():
        log(f"[04] required input: {p}  exists={p.is_file()}")
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing required Phase 2 artifact(s): " + ", ".join(missing) +
            f". Set SHRINE_ARTIFACTS to the artifacts folder (currently {ART}). "
            "Run the Phase 0-2 notebooks first.")
    qc_path = ART / "qc_report.json"
    for name, p in (("outputs/numbers.json", num_path), ("artifacts/qc_report.json", qc_path)):
        log(f"[04] optional input: {p}  exists={p.is_file()}")

    cutoff_hz = None
    cutoff_source = None
    if qc_path.is_file():
        try:
            qc = json.loads(qc_path.read_text(encoding="utf-8"))
            cutoff_hz = float(qc["preprocess"]["smoothing"]["chosen_cutoff_hz"])
            cutoff_source = "qc_report.json:preprocess.smoothing.chosen_cutoff_hz"
        except Exception as exc:
            log(f"[04] qc_report.json present at {qc_path} but cutoff could not be read ({exc}); "
                f"fallback {f03.DEFAULT_CUTOFF_HZ} Hz")
    else:
        log(f"[04] qc_report.json not found at {qc_path}; fallback {f03.DEFAULT_CUTOFF_HZ} Hz")
    if cutoff_hz is None:
        cutoff_hz = float(f03.DEFAULT_CUTOFF_HZ)
        cutoff_source = "fallback_default_12"
    log(f"[04] body3d smoothing cutoff for phase-3 variants = {cutoff_hz} Hz ({cutoff_source})")

    features = pd.read_parquet(required["features.parquet"])
    reps = pd.read_parquet(required["reps.parquet"])
    clips = pd.read_parquet(required["clips.parquet"])
    outcomes = pd.read_parquet(required["outcomes.parquet"])
    miss_cols = [c for c in FEATURES_NEEDED if c not in features.columns]
    if miss_cols:
        raise RuntimeError(
            f"features.parquet at {required['features.parquet']} is missing required columns: "
            f"{miss_cols}. Set SHRINE_ARTIFACTS (currently {ART}).")
    reps_need = ["rep_id", "win_offense", "win_defense", "outcome_offense", "outcome_defense",
                 "label_mapping_version"]
    miss_reps = [c for c in reps_need if c not in reps.columns]
    if miss_reps:
        raise RuntimeError(
            f"reps.parquet at {required['reps.parquet']} is missing required columns: {miss_reps}. "
            f"Set SHRINE_ARTIFACTS (currently {ART}).")
    miss_clips = [c for c in ["clip_id"] if c not in clips.columns]
    if miss_clips:
        raise RuntimeError(f"clips.parquet at {required['clips.parquet']} is missing columns: "
                           f"{miss_clips}")
    outcomes_need = ["clip_id", "pair_displacement_m", "rusher_passing_m",
                     "time_to_separation_s"]
    miss_out = [c for c in outcomes_need if c not in outcomes.columns]
    if miss_out:
        raise RuntimeError(f"outcomes.parquet at {required['outcomes.parquet']} is missing "
                           f"required columns: {miss_out}. Set SHRINE_ARTIFACTS (currently {ART}).")
    log(f"[04] canonical clips={len(clips)} reps={len(reps)} features_rows={len(features)} "
        f"outcomes={len(outcomes)}")
    # analysis population (single source of truth: analysis_population.py)
    population = analysis_population.population_record(
        pd.read_parquet(required["clips.parquet"]), pd.read_parquet(required["reps.parquet"]))
    clips, reps = analysis_population.filter_population(clips, reps)
    clip_ids_a = set(clips["clip_id"].astype(str).tolist())
    n_features_all = int(len(features))
    n_outcomes_all = int(len(outcomes))
    features = features[features["clip_id"].astype(str).isin(clip_ids_a)].reset_index(drop=True)
    outcomes = outcomes[outcomes["clip_id"].astype(str).isin(clip_ids_a)].reset_index(drop=True)
    log(f"[04] population {population['id']}: clips {len(clips)}/{population['n_clips_all']} "
        f"reps {len(reps)}/{population['n_reps_all']}; features joined "
        f"{len(features)}/{n_features_all} rows, outcomes joined "
        f"{len(outcomes)}/{n_outcomes_all} rows (rows of non-A clips are never read)")

    b3d_root, b3d_tried = f03.resolve_body3d_root()
    b3d_names, kp_src = f03.resolve_b3d_names(b3d_root)
    if b3d_root is None:
        log("[04] no body3d root found: b3d block coverage 0/n, everything else runs")
    else:
        log(f"[04] body3d root: {b3d_root}  keypoint names: {kp_src} "
            f"(n={len(b3d_names) if b3d_names else 0})")

    feats = features[features["bin_index"].isin(TIME_BIN_IDS)].copy()
    log(f"[04] features rows at bins {TIME_BIN_IDS}: {len(feats)} of {len(features)} "
        f"(clips {feats['clip_id'].nunique() if len(feats) else 0})")

    rows_by_block = {}
    frames = {}
    group_info = {}
    for block in BLOCKS:
        rows, info = build_rows(feats, reps, block)
        rows_by_block[block] = rows
        frames[block] = rows_to_frame(rows, block)
        group_info[block] = info
        log(f"[04] {block} analysis rows: {len(rows)} (groups {info['n_groups']}, dropped no "
            f"block value {info['n_dropped_no_block_value']})")
    write_rows_parquet(p_rows_b3d, rows_by_block["b3d"], "b3d")
    write_rows_parquet(p_rows_n3d, rows_by_block["n3d"], "n3d")
    log(f"[write] {p_rows_b3d} ({len(rows_by_block['b3d'])} rows)")
    log(f"[write] {p_rows_n3d} ({len(rows_by_block['n3d'])} rows)")
    gc.collect()

    analysis, curves = analyse_all(frames)
    log(f"[04] analysis done: {len(curves)} curves; elapsed {time.time() - t0:.1f}s")

    objective = {block: objective_validation(feats, outcomes, block) for block in BLOCKS}
    robustness, rob_info = run_robustness(reps, clips, b3d_root, b3d_names, float(cutoff_hz),
                                          frames)

    # ---------------- coverage ----------------
    coverage = {}
    for block in BLOCKS:
        brt = {}
        for role in ROLES:
            brt[role] = {}
            for tb in TIME_BIN_IDS:
                brt[role][str(tb)] = coverage_cell(frames[block], role, tb)
        coverage[block] = {"n_rows": int(len(rows_by_block[block])), "by_role_time": brt}
    coverage["groups_dropped_no_block_value"] = {
        b: int(group_info[b]["n_dropped_no_block_value"]) for b in BLOCKS}

    # ---------------- thresholds + curves files ----------------
    thr_rows = []
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_IDS:
                cell = analysis[block][role][str(tb)]
                for pred in HEADLINE[block]:
                    thr_rows.extend(threshold_rows(block, role, tb, pred,
                                                   cell["models"].get(pred) or {}))
    write_thresholds_csv(p_thr, thr_rows)
    log(f"[write] {p_thr} ({len(thr_rows)} rows)")
    n_curve_pts = write_curves_parquet(p_curves, curves)
    log(f"[write] {p_curves} ({n_curve_pts} rows over {len(curves)} curves)")

    # ---------------- numbers block ----------------
    models_obj = {}
    surfaces_obj = {}
    quintiles_obj = {}
    comp_obj = {}
    label_auc_obj = {}
    for block in BLOCKS:
        models_obj[block] = {}
        surfaces_obj[block] = {}
        quintiles_obj[block] = {}
        comp_obj[block] = {}
        label_auc_obj[block] = {}
        for role in ROLES:
            models_obj[block][role] = {}
            surfaces_obj[block][role] = {}
            quintiles_obj[block][role] = {}
            comp_obj[block][role] = {}
            label_auc_obj[block][role] = {}
            for tb in TIME_BIN_STRS:
                cell = analysis[block][role][tb]
                models_obj[block][role][tb] = cell["models"]
                surfaces_obj[block][role][tb] = cell["surfaces"]
                quintiles_obj[block][role][tb] = cell["quintiles"]
                comp_obj[block][role][tb] = cell["compensation"]
                label_auc_obj[block][role][tb] = cell["label_auc"]

    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = None
    meta = {"generated_by": "src/04_q1_baseline.py", "seed": SEED,
            "git_commit": None if no_stamp else git_commit,
            "generated_at_utc": (None if no_stamp
                                 else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))}

    years = sorted(int(v) for v in pd.unique(features["year"]))
    lmv_vals = [str(v) for v in pd.unique(reps["label_mapping_version"].astype(str))
                if str(v) not in ("None", "nan", "")]
    label_version = "|".join(lmv_vals) if lmv_vals else "unknown"
    n_label_ol = int(reps["win_offense"].notna().sum())
    n_label_dl = int(reps["win_defense"].notna().sum())
    n_years = len(years)
    folds = {
        "scheme": "leave_one_year_out",
        "n_folds": int(n_years),
        "status": ("not_estimable" if n_years < 2 else "ok"),
        "reason": ("one year in this release (" + ", ".join(str(y) for y in years) +
                   "): leave-one-year-out has a single fold and no held-out year; every Q1 "
                   "number is in-sample and descriptive (D12)"
                   if n_years < 2 else None),
    }
    clips_b3d = int(features.loc[features["has_body3d"].astype(bool), "clip_id"].nunique())
    inputs = {
        "n_clips": int(len(clips)),
        "n_reps": int(len(reps)),
        "features_rows": int(len(features)),
        "n_years": int(n_years),
        "years": years,
        "label_mapping_version": label_version,
        "n_reps_label_ol": n_label_ol,
        "n_reps_label_dl": n_label_dl,
        "folds": folds,
        "body3d": {"root": (None if b3d_root is None else str(b3d_root)),
                   "n_clips_with_body3d": clips_b3d,
                   "n_clips_total": int(len(clips))},
    }

    # ---------------- qc notes (every one with its denominator) ----------------
    qc_notes = []
    qc_notes.append(
        f"inputs: clips {len(clips)}, reps {len(reps)}, features rows {len(features)} "
        f"(bins 0/2/5: {len(feats)} rows, {feats['clip_id'].nunique() if len(feats) else 0} clips); "
        f"years {years}; labelled reps OL {n_label_ol}/{len(reps)}, DL {n_label_dl}/{len(reps)}; "
        f"label mapping {label_version} (PROVISIONAL, D14).")
    qc_notes.append(
        f"body3d coverage: {clips_b3d}/{len(clips)} clips have body3d in features.parquet; root "
        f"{None if b3d_root is None else str(b3d_root)}; candidates tried: "
        + ", ".join(f"{c['path']} exists={c['exists']}" for c in b3d_tried) +
        "; keypoint names source " + str(kp_src) + ".")
    for block in BLOCKS:
        qc_notes.append(
            f"{block} analysis rows: {len(rows_by_block[block])} rows from "
            f"{group_info[block]['n_groups']} (role, rep, time_bin) groups; "
            f"{group_info[block]['n_dropped_no_block_value']} groups dropped because no {block} "
            f"predictor/covariate value was finite.")
    # model status counts
    status_counts = {}
    n_knots_collapsed = 0
    n_spline_fits = 0
    for block in BLOCKS:
        for role in ROLES:
            for tb in TIME_BIN_IDS:
                cellm = analysis[block][role][str(tb)]["models"]
                for pred in HEADLINE[block]:
                    pm = cellm.get(pred) or {}
                    wp = pm.get("within_player") or {}
                    for mname in MODEL_NAMES_CSV:
                        if mname in ("hinge", "hinge_adjusted", "marginal_spline",
                                     "marginal_spline_adjusted"):
                            d = pm.get(mname) or {}
                        else:
                            d = wp.get("hinge" if mname == "within_player_hinge"
                                       else "marginal_spline") or {}
                        st = d.get("status") or "missing"
                        status_counts.setdefault(mname, {})
                        status_counts[mname][st] = status_counts[mname].get(st, 0) + 1
                    for sm_name in ("spline", "spline_adjusted"):
                        sd = pm.get(sm_name) or {}
                        if sd.get("status") == "ok":
                            n_spline_fits += 1
                            if len(sd.get("knots") or []) < 3:
                                n_knots_collapsed += 1
    n_cells_total = len(BLOCKS) * len(ROLES) * len(TIME_BIN_IDS) * len(HEADLINE["b3d"])
    qc_notes.append(
        "model status counts over " + str(n_cells_total) + " (block x role x time x predictor) "
        "cells per model: " + "; ".join(
            f"{m}: " + ", ".join(f"{k} {v}/{n_cells_total}" for k, v in sorted(status_counts.get(m, {}).items()))
            for m in MODEL_NAMES_CSV) + ".")
    n_ok_points = sum(1 for b in BLOCKS for r in ROLES for t in TIME_BIN_STRS for p in HEADLINE[b]
                      if (analysis[b][r][t]["models"].get(p, {}).get("marginal_spline") or {})
                      .get("status") == "ok")
    n_boot_reported = sum(1 for b in BLOCKS for r in ROLES for t in TIME_BIN_STRS for p in HEADLINE[b]
                          if ((analysis[b][r][t]["models"].get(p, {}).get("marginal_spline") or {})
                              .get("ci_low") is not None))
    qc_notes.append(
        f"marginal-gain bootstrap: B = {N_BOOT}, seed {SEED}, player-clustered; point status ok in "
        f"{n_ok_points}/{n_cells_total} unadjusted marginal models, bootstrap CI present in "
        f"{n_boot_reported}/{n_ok_points} of those; rows with no resolved player_id are excluded "
        f"from the bootstrap and counted per model (n_players in each model dict).")
    n_mg_ok = 0
    n_ci_out = 0
    n_flat = 0
    for b in BLOCKS:
        for r in ROLES:
            for t in TIME_BIN_STRS:
                for p in HEADLINE[b]:
                    pm = analysis[b][r][t]["models"].get(p, {})
                    for mn in ("marginal_spline", "marginal_spline_adjusted"):
                        d = pm.get(mn) or {}
                        if d.get("status") != "ok":
                            continue
                        n_mg_ok += 1
                        if d.get("note"):
                            n_flat += 1
                        if (d.get("ci_low") is not None and d.get("enough") is not None
                                and not (float(d["ci_low"]) <= float(d["enough"])
                                         <= float(d["ci_high"]))):
                            n_ci_out += 1
    qc_notes.append(
        f"reported caveats: of {n_mg_ok} marginal-gain models with status ok (unadjusted + "
        f"adjusted), {n_ci_out}/{n_mg_ok} have a percentile CI that excludes the point and "
        f"{n_flat}/{n_mg_ok} have gain_max below the 0.01 floor (enough is then the grid's left "
        f"edge, noted in the model dict and in q1_baseline.md); none is hidden or adjusted.")
    qc_notes.append(
        f"spline knots: {n_spline_fits} spline fits with status ok; {n_knots_collapsed}/"
        f"{n_spline_fits} had fewer than 3 distinct knots at q10/q50/q90 and used the collapsed "
        f"knot set (basis reduced to [x]).")
    qc_notes.append(
        "no z-scoring: predictors are raw normalised values over all " + str(len(features)) +
        " feature rows (38 unscaled feature columns); the only penalisation is the fixed ridge "
        f"{RIDGE} on slopes, identical for every slope (n slopes = every fit in the 48 model "
        "cells); no fitted scaling anywhere.")
    n_hinge_cand = sum(1 for b in BLOCKS for r in ROLES for t in TIME_BIN_STRS for p in HEADLINE[b]
                       if (analysis[b][r][t]["models"].get(p, {}).get("hinge") or {})
                       .get("n_candidates", 0) >= 2)
    n_adj_cand = sum(1 for b in BLOCKS for r in ROLES for t in TIME_BIN_STRS for p in HEADLINE[b]
                     if (analysis[b][r][t]["models"].get(p, {}).get("hinge_adjusted") or {})
                     .get("n_candidates", 0) >= 2)
    qc_notes.append(
        "hinge profile interval: 90% (NLL <= NLL_min + 1.353) over the "
        f"{N_HINGE_CANDIDATES} quantile-spaced candidates (10th-90th percentile, unique, strictly "
        f"inside the observed range); fits with at least 2 candidates: unadjusted "
        f"{n_hinge_cand}/48 cells, adjusted {n_adj_cand}/48 cells.")
    qc_notes.append(
        "compensation good/bad low: median splits of the labelled sample with both predictors "
        "finite (median_x1, median_x2 in each cell dict); applied in 12 block x role x time cells "
        "(4 cells each); the b3d folding split uses the median trunk_lean of the low1 rows [CHECK].")
    n_la_entries = sum(1 for b in BLOCKS for r in ROLES for t in TIME_BIN_STRS for p in HEADLINE[b])
    qc_notes.append(
        "validation: analyst grades are unavailable on this release (D8); label AUC uses the "
        "PROVISIONAL_P1_v1 charting label and the objective block is the clip-level Spearman "
        "join on outcomes.parquet restricted to has_body3d rows; entries: "
        f"{n_la_entries} label-AUC (block x role x time x predictor), "
        f"{n_la_entries * 3} objective (3 outcomes each), n and reason per entry.")
    qc_notes.append(
        "folds: leave-one-year-out with " + str(n_years) + " year(s) -> n_folds = " + str(n_years) +
        "; status " + folds["status"] + "; no out-of-sample claim in Q1 (D12).")
    qc_notes.append(
        f"robustness: {len(robustness)} variants recomputed from source; "
        + "; ".join(
            f"{k} = {robustness[k].get('applicable')}"
            + (f" (n3d not applicable: {robustness[k]['block']['n3d'].get('note')})"
               if isinstance(robustness[k].get('block', {}).get('n3d'), dict)
               and robustness[k]['block']['n3d'].get('applicable') is False else "")
            for k in robustness)
        + f"; clips processed {len(rob_info['meta'])}, body3d clips "
          f"{rob_info['counters']['n_clips_body3d']}; J_b3d {rob_info['J_b3d']} "
          f"sigma_b3d {rob_info['sigma_b3d']} (median over the base smoothed keypoint series), "
          f"J_n3d {rob_info['J_n3d']} sigma_n3d {rob_info['sigma_n3d']}; "
          f"wrist fallback frames {rob_info['counters']['hand_centroid_wrist_fallback_frames']}.")
    qc_notes.append(
        "seed 42; determinism: numpy/scipy only, no randomness outside the seeded player-clustered "
        "bootstraps (fresh default_rng(42) per call; 0 unseeded draws) and the ridge-stabilised "
        "L-BFGS-B fits; outputs deterministic across reruns.")

    obj = {
        "meta": meta,
        "population": population,
        "inputs": inputs,
        "definition": definitions(cutoff_hz, cutoff_source),
        "coverage": coverage,
        "models": models_obj,
        "surfaces": surfaces_obj,
        "quintiles": quintiles_obj,
        "compensation": comp_obj,
        "validation": {"label_auc": label_auc_obj, "objective": objective},
        "robustness": robustness,
        "thresholds": thr_rows,
        "static_baseline": {
            "description": ("contact-time static features (pad advantage, inside offset, pad level, "
                            "hand width in the shared body3d frame; trunk lean, wrist elevation, "
                            "elbow, knee in the within-player n3d block) and their 'enough' "
                            "thresholds at contact, +0.25 s and +0.50 s — the static contact "
                            "baseline that step 5's coupled model must beat out of sample."),
            "blocks": list(BLOCKS),
            "times": {"0": "contact", "2": "+0.25 s", "5": "+0.50 s"},
            "predictors": {"b3d": list(HEADLINE["b3d"]), "n3d": list(HEADLINE["n3d"])},
            "thresholds_csv": "outputs/q1_thresholds.csv",
            "curves_parquet": "outputs/q1_curves.parquet",
            "note": ("in-sample and descriptive: one year -> one fold, no held-out year (D12); "
                     "labels PROVISIONAL_P1_v1 (D14); b3d needs body3d and is not estimable "
                     "where coverage is thin, reported never faked."),
        },
        "qc_notes": qc_notes,
    }
    obj = jsonable(obj)

    # ---------------- md + figures ----------------
    write_md(p_md, obj)
    log(f"[write] {p_md}")
    make_plot("b3d", analysis["b3d"], p_png_b3d)
    make_plot("n3d", analysis["n3d"], p_png_n3d)
    log(f"[write] {p_png_b3d}")
    log(f"[write] {p_png_n3d}")

    # ---------------- merge numbers.json ----------------
    existing = {}
    if num_path.exists():
        try:
            existing = json.loads(num_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log(f"[04] outputs/numbers.json at {num_path} could not be read ({exc}); "
                f"writing the q1_baseline block only")
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
    else:
        log(f"[04] outputs/numbers.json not found at {num_path}: creating it with the "
            f"q1_baseline block only")
    new_obj = dict(existing)
    new_obj["population"] = population
    new_obj["q1_baseline"] = obj
    num_path.parent.mkdir(parents=True, exist_ok=True)
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    log(f"[write] {num_path} (keys: {sorted(new_obj.keys())})")

    log(f"[04] thresholds rows {len(thr_rows)}; rows b3d {len(rows_by_block['b3d'])} "
        f"n3d {len(rows_by_block['n3d'])}; curves {len(curves)}; robustness "
        f"{len(robustness)} variants")
    log(f"[done] elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()

