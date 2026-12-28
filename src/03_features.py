#!/usr/bin/env python3
"""03_features.py -- Phase 2 features: contact-anchored ~100 ms bins from the
body3d shared camera frame (inter-player block, b3d_*) and NVIDIA pose3d
(within-player block, n3d_*), plus objective pose-based outcomes.

Reads (read-only)

    artifacts/clean_trajectories.parquet
    artifacts/clips.parquet
    artifacts/reps.parquet
    artifacts/qc_report.json            (optional: smoothing cutoff; fallback 12 Hz)
    <body3d root>/<clip_id>.npz         (optional per clip; defaults to <raw>/body3d; coverage reported)

Writes

    artifacts/features.parquet
    artifacts/outcomes.parquet
    outputs/numbers.json                (merges "features", keeps meta/label_mapping/audit/preprocess)
    outputs/contact_check_plot.png
    feature_definitions.md              (REPO root, or SHRINE_OUTPUTS when that env var is set;
                                         generated from the in-code registry)

See PHASE2_SPEC.md.  No z-scoring here (later phases fit z-scorers per role
inside training folds only).  Seeds: 42 (only the contact-check plot uses
randomness).  Nothing is written to SHRINE_RAW.  Windows-safe: pathlib only,
`resource` imported inside try/except.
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

PRE_S = 0.25
POST_CAP_S = 3.0
BIN_MS = 100.0
MAX_GAP = 3
MIN_FRAMES_TO_FILTER = 16
CLIP_CHUNK = 64  # clips read per clean_trajectories scan: bounded memory, few file opens
D_QUANTILE = 0.05
SEP_QUANTILE = 0.75
CONTACT_RUN = 5
PLOT_MAX_CLIPS = 25
DEFAULT_CUTOFF_HZ = 12.0

PLAYERS = ["offense", "defense"]  # axis 0 of the per-frame arrays; body3d player index 0 = offense
ROLE_BY_PLAYER = {"offense": "OL", "defense": "DL"}

BODY3D_CANDIDATES_AFTER_ENV = None  # filled in resolve_body3d_root()

BUILTIN_B3D_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_big_toe_tip", "left_small_toe_tip",
    "left_heel", "right_big_toe_tip", "right_small_toe_tip", "right_heel",
    "right_thumb_tip", "right_thumb_first_joint", "right_thumb_second_joint",
    "right_thumb_third_joint", "right_index_tip", "right_index_first_joint",
    "right_index_second_joint", "right_index_third_joint", "right_middle_tip",
    "right_middle_first_joint", "right_middle_second_joint", "right_middle_third_joint",
    "right_ring_tip", "right_ring_first_joint", "right_ring_second_joint",
    "right_ring_third_joint", "right_pinky_tip", "right_pinky_first_joint",
    "right_pinky_second_joint", "right_pinky_third_joint", "right_wrist",
    "left_thumb_tip", "left_thumb_first_joint", "left_thumb_second_joint",
    "left_thumb_third_joint", "left_index_tip", "left_index_first_joint",
    "left_index_second_joint", "left_index_third_joint", "left_middle_tip",
    "left_middle_first_joint", "left_middle_second_joint", "left_middle_third_joint",
    "left_ring_tip", "left_ring_first_joint", "left_ring_second_joint",
    "left_ring_third_joint", "left_pinky_tip", "left_pinky_first_joint",
    "left_pinky_second_joint", "left_pinky_third_joint", "left_wrist",
    "left_olecranon", "right_olecranon", "left_cubital_fossa", "right_cubital_fossa",
    "left_acromion", "right_acromion", "neck",
]

REQUIRED_B3D_KP = [
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel", "left_big_toe_tip",
    "right_big_toe_tip", "left_small_toe_tip", "right_small_toe_tip",
]
FOOT_KEYS = ["left_ankle", "right_ankle", "left_heel", "right_heel",
             "left_big_toe_tip", "right_big_toe_tip", "left_small_toe_tip",
             "right_small_toe_tip"]
REQUIRED_N3D_JOINTS = [
    "pelvis", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]
IDENTITY_KP = ["nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"]

# --------------------------------------------------------------------------------------
# Feature registry (in-code; feature_definitions.md is generated from this so it cannot drift)
# --------------------------------------------------------------------------------------
BASE_ORDER = [
    "elbow_angle_left", "elbow_angle_right", "elbow_angvel_left", "elbow_angvel_right",
    "punch_asymmetry", "wrist_elev_left", "wrist_elev_right", "wrist_speed_left",
    "wrist_speed_right", "wrist_speed", "knee_flexion_left", "knee_flexion_right",
    "hip_flexion_left", "hip_flexion_right", "trunk_lean", "balance_offset",
]
BASE_META = {
    "elbow_angle_left": ("mean", "deg",
                         "angle at left elbow between left shoulder and left wrist (180 = straight arm)"),
    "elbow_angle_right": ("mean", "deg",
                          "angle at right elbow between right shoulder and right wrist"),
    "elbow_angvel_left": ("max", "deg/s",
                          "|d(elbow_angle_left)/dt| from forward differences at the clip fps"),
    "elbow_angvel_right": ("max", "deg/s",
                           "|d(elbow_angle_right)/dt| from forward differences at the clip fps"),
    "punch_asymmetry": ("mean", "deg", "|elbow_angle_left - elbow_angle_right|"),
    "wrist_elev_left": ("mean", "1",
                        "((left_wrist - own shoulder_mid) . own body-frame y) / own shoulder width"),
    "wrist_elev_right": ("mean", "1",
                         "((right_wrist - own shoulder_mid) . own body-frame y) / own shoulder width"),
    "wrist_speed_left": ("max", "m/s", "|d(left_wrist)/dt| from forward differences at the clip fps"),
    "wrist_speed_right": ("max", "m/s", "|d(right_wrist)/dt| from forward differences at the clip fps"),
    "wrist_speed": ("max", "m/s", "max(wrist_speed_left, wrist_speed_right) per frame, then max in bin"),
    "knee_flexion_left": ("mean", "deg", "angle at left knee between left hip and left ankle (180 = straight leg)"),
    "knee_flexion_right": ("mean", "deg", "angle at right knee between right hip and right ankle"),
    "hip_flexion_left": ("mean", "deg", "angle at left hip between left shoulder and left knee"),
    "hip_flexion_right": ("mean", "deg", "angle at right hip between right shoulder and right knee"),
    "trunk_lean": ("mean", "deg", "angle between (shoulder_mid - hip_mid) and camera up (0,-1,0)"),
    "balance_offset": ("mean", "1",
                       "horizontal (x,z) distance |hip_mid - ankle_mid| / own (torso_len + leg_len)"),
}
B3D_EXTRA_ORDER = [
    "hand_width_rel_opp_shoulder", "hand_pen_left", "hand_pen_right", "pad_level",
    "pad_level_diff", "closing_speed",
]
B3D_EXTRA_META = {
    "hand_width_rel_opp_shoulder": ("mean", "1",
                                    "|left_wrist - right_wrist| / opponent 3D shoulder width"),
    "hand_pen_left": ("mean", "1",
                      "left wrist lateral coordinate in the opponent's body frame: ((left_wrist - "
                      "opponent shoulder_mid) . opponent x) / opponent shoulder width; 0 = opponent "
                      "midline, +0.5 = opponent's left shoulder, -0.5 = his right"),
    "hand_pen_right": ("mean", "1",
                       "same for the right wrist in the opponent's body frame"),
    "pad_level": ("mean", "1",
                  "(foot_floor_y - shoulder_mid_y) / own (torso_len + leg_len); foot_floor_y = max "
                  "camera y (down) over left_ankle, right_ankle, left_heel, right_heel, "
                  "left_big_toe_tip, right_big_toe_tip, left_small_toe_tip, right_small_toe_tip"),
    "pad_level_diff": ("mean", "1", "pad_level_self - pad_level_opponent (OL row = OL - DL, DL row = DL - OL)"),
    "closing_speed": ("max", "m/s",
                      "-d(shoulder_mid distance between the two players)/dt, positive = approaching"),
}

B3D_ORDER = (["hand_width_rel_opp_shoulder", "hand_pen_left", "hand_pen_right"] +
             ["elbow_angle_left", "elbow_angle_right", "elbow_angvel_left", "elbow_angvel_right",
              "punch_asymmetry", "pad_level", "pad_level_diff", "wrist_elev_left",
              "wrist_elev_right", "wrist_speed_left", "wrist_speed_right", "wrist_speed",
              "closing_speed", "knee_flexion_left", "knee_flexion_right", "hip_flexion_left",
              "hip_flexion_right", "trunk_lean", "balance_offset"])

B3D_COLS = ["b3d_" + b for b in B3D_ORDER]
N3D_COLS = ["n3d_" + b for b in BASE_ORDER]


def B3D_META(base):
    return B3D_EXTRA_META.get(base) or BASE_META[base]


def FEATURE_REGISTRY():
    """Ordered list of dicts: column, block, aggregation, units, definition."""
    reg = []
    for base in B3D_ORDER:
        agg, units, definition = B3D_META(base)
        reg.append({"column": "b3d_" + base, "block": "b3d", "aggregation": agg,
                    "units": units,
                    "definition": definition + " (body3d shared camera frame, keypoints_3d + camera_t)"})
    for base in BASE_ORDER:
        agg, units, definition = BASE_META[base]
        reg.append({"column": "n3d_" + base, "block": "n3d", "aggregation": agg,
                    "units": units,
                    "definition": definition + " (NVIDIA pose3d, pelvis-relative, own-player only)"})
    return reg


FEATURES_BASE_COLS = [
    "clip_id", "rep_id", "year", "period", "camera", "set", "player", "role", "player_id",
    "bin_index", "t_bin_start_ms", "t_bin_end_ms", "n_frames", "has_body3d", "anchor_source",
    "contact_frame", "drop_2d_wrist_contact",
]
FEATURES_COLS = FEATURES_BASE_COLS + B3D_COLS + N3D_COLS

FEATURES_SCHEMA = pa.schema(
    [pa.field("clip_id", pa.dictionary(pa.int32(), pa.string())),
     pa.field("rep_id", pa.string()),
     pa.field("year", pa.int16()),
     pa.field("period", pa.dictionary(pa.int32(), pa.string())),
     pa.field("camera", pa.dictionary(pa.int32(), pa.string())),
     pa.field("set", pa.dictionary(pa.int32(), pa.string())),
     pa.field("player", pa.string()),
     pa.field("role", pa.string()),
     pa.field("player_id", pa.string())]
    + [pa.field("bin_index", pa.int16()),
       pa.field("t_bin_start_ms", pa.float32()),
       pa.field("t_bin_end_ms", pa.float32()),
       pa.field("n_frames", pa.int16()),
       pa.field("has_body3d", pa.bool_()),
       pa.field("anchor_source", pa.dictionary(pa.int32(), pa.string())),
       pa.field("contact_frame", pa.int32()),
       pa.field("drop_2d_wrist_contact", pa.bool_())]
    + [pa.field(c, pa.float32()) for c in B3D_COLS]
    + [pa.field(c, pa.float32()) for c in N3D_COLS]
)

OUTCOMES_COLS = [
    "clip_id", "rep_id", "year", "set", "anchor_source", "contact_frame", "f_start", "f_end",
    "rush_axis_x", "rush_axis_z", "pair_displacement_m", "rusher_passing_m", "rusher_passed",
    "sep_threshold_m", "sep_max_m", "time_to_separation_s", "separation_censored", "win_ol",
    "win_dl", "outcome_ol", "outcome_dl", "label_mapping_version",
]

OUTCOMES_SCHEMA = pa.schema([
    pa.field("clip_id", pa.dictionary(pa.int32(), pa.string())),
    pa.field("rep_id", pa.string()),
    pa.field("year", pa.int16()),
    pa.field("set", pa.dictionary(pa.int32(), pa.string())),
    pa.field("anchor_source", pa.dictionary(pa.int32(), pa.string())),
    pa.field("contact_frame", pa.int32()),
    pa.field("f_start", pa.int32()),
    pa.field("f_end", pa.int32()),
    pa.field("rush_axis_x", pa.float32()),
    pa.field("rush_axis_z", pa.float32()),
    pa.field("pair_displacement_m", pa.float32()),
    pa.field("rusher_passing_m", pa.float32()),
    pa.field("rusher_passed", pa.bool_()),
    pa.field("sep_threshold_m", pa.float32()),
    pa.field("sep_max_m", pa.float32()),
    pa.field("time_to_separation_s", pa.float32()),
    pa.field("separation_censored", pa.bool_()),
    pa.field("win_ol", pa.float32()),
    pa.field("win_dl", pa.float32()),
    pa.field("outcome_ol", pa.string()),
    pa.field("outcome_dl", pa.string()),
    pa.field("label_mapping_version", pa.string()),
])

CHECK_ITEMS = [
    "[CHECK] camera-up vertical: camera y is treated as down and camera -y as up; cameras are "
    "assumed level (no calibration exists).",
    "[CHECK] foot-floor pad level: no ground plane exists in the data; pad_level uses the "
    "player's own foot-floor proxy (max camera y over the eight foot keypoints).",
    "[CHECK] torso line: the pose-based contact detector uses the opponent's torso segment from "
    "hip midpoint to shoulder midpoint (the brief wording also allows the shoulder line).",
    "[CHECK] d rule: d = pooled 5th percentile of the per-frame wrist-to-opponent-torso-line "
    "distances, computed at runtime.",
    "[CHECK] contact anchor: supplied clips.contact_frame where present, else the pose-based "
    "detector on body3d clips, else no anchor (no bin rows).",
    "[CHECK] rush axis: horizontal unit vector from the DL shoulder midpoint toward the OL "
    "shoulder midpoint at the window start frame.",
    "[CHECK] passing: the DL hip midpoint crosses the OL hip midpoint plane along the rush axis "
    "by the window end.",
    "[CHECK] labels: provisional PROVISIONAL_P1_v1; outcome/grade agreement is reported, not used "
    "to tune anything.",
    "[CHECK] body3d single-camera scale: body3d depth/size come from one camera and a guessed lens "
    "(README); absolute metre scale is approximate, so features lean on ratios and per-player "
    "normalisation and outcomes report metres as-is.",
]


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
    if not den:
        return None
    return float(num) / float(den)


# --------------------------------------------------------------------------------------
# Smoothing (identical rules to Phase 1)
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


def smooth_series(y: np.ndarray, cutoff_hz: float, fps: float):
    """Zero-phase 4th-order Butterworth on one coordinate series (Phase 1 rules).

    NaN gaps are linearly interpolated for the filter only and the filtered
    result is re-masked to NaN wherever the input was NaN.  Series with fewer
    than MIN_FRAMES_TO_FILTER finite values are returned as a copy and flagged.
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


def fill_short_gaps(obs: np.ndarray, coords: dict, max_gap: int = MAX_GAP):
    """Linear interpolation of missing runs <= max_gap strictly between observed frames."""
    n = obs.size
    interp = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(obs)
    if idx.size >= 2:
        gaps = np.diff(idx)
        small = (gaps >= 2) & (gaps <= max_gap + 1)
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
    return interp


# --------------------------------------------------------------------------------------
# Geometry helpers (all on (n, 3) arrays)
# --------------------------------------------------------------------------------------
def vec_norm(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def unit(v):
    nrm = vec_norm(v)
    out = np.full(np.shape(v), np.nan, dtype=np.float64)
    ok = np.isfinite(nrm) & (nrm > 0)
    out[ok] = v[ok] / nrm[ok, None]
    return out


def angle_at(a, b, c):
    """Angle in degrees at joint b between (a - b) and (c - b); NaN if a vector is zero/NaN."""
    u = a - b
    w = c - b
    nu = vec_norm(u)
    nw = vec_norm(w)
    num = np.sum(u * w, axis=-1)
    den = nu * nw
    with np.errstate(invalid="ignore", divide="ignore"):
        cosv = np.where(den > 0, num / den, np.nan)
    cosv = np.clip(cosv, -1.0, 1.0)
    return np.degrees(np.arccos(cosv))


def angle_to_up(v):
    """Angle in degrees between v and camera up (0, -1, 0)."""
    nv = vec_norm(v)
    dot = -v[..., 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        cosv = np.where(nv > 0, dot / nv, np.nan)
    cosv = np.clip(cosv, -1.0, 1.0)
    return np.degrees(np.arccos(cosv))


def body_frame(lsh, rsh):
    """x = unit(left_shoulder - right_shoulder); y = unit(camera up orthogonalised against x);
    z = x cross y.  All NaN where the shoulder line is undefined."""
    x = unit(lsh - rsh)
    u = np.zeros_like(x)
    u[:, 1] = -1.0
    dot = np.sum(u * x, axis=-1, keepdims=True)
    y = unit(u - dot * x)
    z = np.cross(x, y)
    return x, y, z


def dot_rows(a, b):
    return np.sum(a * b, axis=-1)


def fwd_speed(P, fps):
    """v(t) = fps * |P(t+1) - P(t)| assigned to frame t; last frame NaN."""
    n = P.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return out
    d = P[1:] - P[:-1]
    out[:-1] = fps * vec_norm(d)
    return out


def fwd_abs_diff(theta, fps):
    """|dtheta/dt| = fps * |theta(t+1) - theta(t)| assigned to frame t; last frame NaN."""
    n = theta.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return out
    out[:-1] = fps * np.abs(theta[1:] - theta[:-1])
    return out


def nanmax2(a, b):
    """Row-wise max ignoring NaN; NaN only where both are NaN."""
    both = np.isfinite(a) & np.isfinite(b)
    out = np.where(both, np.maximum(a, b), np.where(np.isfinite(a), a, b))
    return out


def nanmin2(a, b):
    both = np.isfinite(a) & np.isfinite(b)
    return np.where(both, np.minimum(a, b), np.where(np.isfinite(a), a, b))


def point_seg_dist(P, A, B):
    """Euclidean distance from point P to segment [A, B] (all (n,3)); NaN where undefined."""
    AB = B - A
    denom = np.sum(AB * AB, axis=-1)
    num = np.sum((P - A) * AB, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(denom > 0, num / denom, np.nan)
    t = np.clip(t, 0.0, 1.0)
    closest = A + t[:, None] * AB
    return vec_norm(P - closest)


def first_run_start(cond, run=CONTACT_RUN):
    """First index i with cond[i:i+run] all True, else None."""
    cond = np.asarray(cond, dtype=bool)
    n = cond.size
    if n < run:
        return None
    c = np.concatenate(([False], cond, [False]))
    starts = np.flatnonzero(~c[:-1] & c[1:])
    ends = np.flatnonzero(c[:-1] & ~c[1:])
    for s, e in zip(starts, ends):
        if int(e - s) >= run:
            return int(s)
    return None


def point_in_bin_agg(seg, agg):
    """Aggregate a (2, m) array over the finite values of each row.

    mean -> mean of finite values; max -> max of finite values; all-NaN -> NaN.
    """
    finite = np.isfinite(seg)
    cnt = finite.sum(axis=1)
    if agg == "mean":
        s = np.where(finite, seg, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return np.where(cnt > 0, np.where(finite, seg, -np.inf).max(axis=1), np.nan)


# --------------------------------------------------------------------------------------
# Per-player / inter-player per-frame quantities
# --------------------------------------------------------------------------------------
def within_features(j, fps):
    """Within-player per-frame features from a joint dict {name: (n,3)}."""
    lsh, rsh = j["left_shoulder"], j["right_shoulder"]
    lel, rel = j["left_elbow"], j["right_elbow"]
    lw, rw = j["left_wrist"], j["right_wrist"]
    lh, rh = j["left_hip"], j["right_hip"]
    lk, rk = j["left_knee"], j["right_knee"]
    la, ra = j["left_ankle"], j["right_ankle"]
    sm = 0.5 * (lsh + rsh)
    hm = 0.5 * (lh + rh)
    am = 0.5 * (la + ra)
    sw = vec_norm(lsh - rsh)
    torso_len = vec_norm(sm - hm)
    leg_len = 0.5 * (vec_norm(lh - la) + vec_norm(rh - ra))
    tll = torso_len + leg_len
    _, yb, _ = body_frame(lsh, rsh)
    fe = {}
    fe["elbow_angle_left"] = angle_at(lsh, lel, lw)
    fe["elbow_angle_right"] = angle_at(rsh, rel, rw)
    fe["elbow_angvel_left"] = fwd_abs_diff(fe["elbow_angle_left"], fps)
    fe["elbow_angvel_right"] = fwd_abs_diff(fe["elbow_angle_right"], fps)
    fe["punch_asymmetry"] = np.abs(fe["elbow_angle_left"] - fe["elbow_angle_right"])
    with np.errstate(invalid="ignore", divide="ignore"):
        fe["wrist_elev_left"] = dot_rows(lw - sm, yb) / sw
        fe["wrist_elev_right"] = dot_rows(rw - sm, yb) / sw
    ws_l = fwd_speed(lw, fps)
    ws_r = fwd_speed(rw, fps)
    fe["wrist_speed_left"] = ws_l
    fe["wrist_speed_right"] = ws_r
    fe["wrist_speed"] = nanmax2(ws_l, ws_r)
    fe["knee_flexion_left"] = angle_at(lh, lk, la)
    fe["knee_flexion_right"] = angle_at(rh, rk, ra)
    fe["hip_flexion_left"] = angle_at(lsh, lh, lk)
    fe["hip_flexion_right"] = angle_at(rsh, rh, rk)
    fe["trunk_lean"] = angle_to_up(sm - hm)
    with np.errstate(invalid="ignore", divide="ignore"):
        fe["balance_offset"] = np.hypot(hm[:, 0] - am[:, 0], hm[:, 2] - am[:, 2]) / tll
    return fe


def b3d_extra_features(j_self, j_opp, fps):
    """Inter-player per-frame features (shared camera frame) for one player."""
    sm_s = 0.5 * (j_self["left_shoulder"] + j_self["right_shoulder"])
    sm_o = 0.5 * (j_opp["left_shoulder"] + j_opp["right_shoulder"])
    hm_s = 0.5 * (j_self["left_hip"] + j_self["right_hip"])
    tll_s = (vec_norm(sm_s - hm_s) +
             0.5 * (vec_norm(j_self["left_hip"] - j_self["left_ankle"]) +
                    vec_norm(j_self["right_hip"] - j_self["right_ankle"])))
    sw_o = vec_norm(j_opp["left_shoulder"] - j_opp["right_shoulder"])
    xo, _, _ = body_frame(j_opp["left_shoulder"], j_opp["right_shoulder"])
    lw = j_self["left_wrist"]
    rw = j_self["right_wrist"]
    fe = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        fe["hand_width_rel_opp_shoulder"] = vec_norm(lw - rw) / sw_o
        fe["hand_pen_left"] = dot_rows(lw - sm_o, xo) / sw_o
        fe["hand_pen_right"] = dot_rows(rw - sm_o, xo) / sw_o
        feet = np.stack([j_self[k][:, 1] for k in FOOT_KEYS], axis=0)  # (8, n)
        finite = np.isfinite(feet)
        cnt = finite.sum(axis=0)
        foot_floor_y = np.where(cnt > 0, np.where(finite, feet, -np.inf).max(axis=0), np.nan)
        fe["pad_level"] = (foot_floor_y - sm_s[:, 1]) / tll_s
    d_sh = vec_norm(sm_s - sm_o)
    n = sm_s.shape[0]
    closing = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        closing[:-1] = -fps * (d_sh[1:] - d_sh[:-1])
    fe["closing_speed"] = closing
    return fe


# --------------------------------------------------------------------------------------
# Paths / inputs
# --------------------------------------------------------------------------------------
BODY3D_CANDIDATES = []  # filled by resolve_body3d_root(), reported in numbers.json


def resolve_body3d_root():
    """Find the body3d root directory.  Returns (chosen_or_None, tried).

    Env rule (`SHRINE_BODY3D`):
      - set and non-empty -> only that path (expanded) is considered;
      - set but empty ("") -> default to <raw>/body3d (SHRINE_RAW's "body3d"
        subfolder); used if it exists and holds at least one .npz (D48: Conor's
        body3d lives at <raw>/body3d, so no separate body3d path is needed);
      - unset -> the built-in candidate list below, in order (direct-script and
        run_all.sh reproducibility: it is what produced numbers.json's root).
    """
    if "SHRINE_BODY3D" in os.environ:
        env = os.environ["SHRINE_BODY3D"]
        cands = [Path(env).expanduser()] if env else [RAW / "body3d"]
    else:
        cands = [
            RAW / "body3d",
            REPO / "body3d",
            REPO.parent / "body3d",
            Path("/mnt/projectdata/body3d_sample"),
            Path.home() / "data" / "body3d_sample",
        ]
    tried = []
    chosen = None
    for cand in cands:
        exists = cand.is_dir()
        has_npz = False
        if exists:
            has_npz = any(cand.glob("*.npz"))
        tried.append({"path": str(cand), "exists": bool(exists)})
        log(f"[03] body3d candidate: {cand}  exists={exists}  has_npz={has_npz}")
        if chosen is None and exists and has_npz:
            chosen = cand
    return chosen, tried


def resolve_b3d_names(root):
    """Returns (names, source_str).  Raises RuntimeError if names file lacks a required name."""
    if root is None:
        return None, None
    p = root / "keypoints.csv"
    if p.is_file():
        src = p
    else:
        cands = sorted(root.glob("keypoints*.csv"))
        if not cands:
            return list(BUILTIN_B3D_NAMES), "builtin_70_name_list"
        src = cands[0]
    try:
        df = pd.read_csv(src, encoding="utf-8")
    except Exception as exc:
        raise RuntimeError(f"body3d keypoint names file could not be read: {src}: {exc}")
    if "name" not in df.columns:
        raise RuntimeError(f"body3d keypoint names file {src} has no 'name' column "
                           f"(columns: {list(df.columns)})")
    names = df["name"].astype(str).tolist()
    missing = [k for k in REQUIRED_B3D_KP if k not in names]
    if missing:
        raise RuntimeError(f"body3d keypoint names file {src} is missing required names: {missing}")
    return names, src.name


def load_b3d_clip(path, names, first, n):
    """Load one <clip>.npz, map to the clip grid, return (P (2,n,70,3) raw, missing, outside, k2)."""
    try:
        z = np.load(path)
    except Exception as exc:
        raise RuntimeError(f"body3d file could not be read: {path}: {exc}")
    try:
        files = list(z.files)
        for key in ("frame", "keypoints_3d", "camera_t", "keypoints_2d"):
            if key not in files:
                raise RuntimeError(f"body3d file {path} is missing required array '{key}'")
        frame = np.asarray(z["frame"])
        k3 = np.asarray(z["keypoints_3d"], dtype=np.float64)
        cam = np.asarray(z["camera_t"], dtype=np.float64)
        k2 = np.asarray(z["keypoints_2d"], dtype=np.float64)
    finally:
        z.close()
    nkp = len(names)
    if k3.ndim != 4 or k3.shape[1] != 2 or k3.shape[2] != nkp or k3.shape[3] != 3:
        raise RuntimeError(f"body3d file {path}: array 'keypoints_3d' has shape {k3.shape}, "
                           f"expected (F, 2, {nkp}, 3)")
    if cam.ndim != 3 or cam.shape[:2] != k3.shape[:2] or cam.shape[2] != 3:
        raise RuntimeError(f"body3d file {path}: array 'camera_t' has shape {cam.shape}, "
                           f"expected ({k3.shape[0]}, 2, 3)")
    if k2.ndim != 4 or k2.shape[1] != 2 or k2.shape[2] != nkp or k2.shape[3] != 2:
        raise RuntimeError(f"body3d file {path}: array 'keypoints_2d' has shape {k2.shape}, "
                           f"expected (F, 2, {nkp}, 2)")
    if frame.ndim != 1 or frame.shape[0] != k3.shape[0]:
        raise RuntimeError(f"body3d file {path}: array 'frame' has shape {frame.shape}, "
                           f"expected ({k3.shape[0]},)")
    pos = frame.astype(np.int64) - int(first)
    inside = (pos >= 0) & (pos < int(n))
    n_outside = int((~inside).sum())
    P = np.full((2, int(n), nkp, 3), np.nan, dtype=np.float64)
    idx = np.flatnonzero(inside)
    if idx.size:
        vals = (k3[idx] + cam[idx][:, :, None, :]).transpose(1, 0, 2, 3)  # (2, len(idx), nkp, 3)
        P[:, pos[idx], :, :] = vals
        n_missing = int(int(n) - np.unique(pos[idx]).size)
    else:
        n_missing = int(n)
    # grid position -> npz row index (-1 where the grid frame is absent from the npz)
    lut = np.full(int(n), -1, dtype=np.int64)
    lut[pos[inside]] = idx
    return P, n_missing, n_outside, k2, lut


def smooth_b3d(P, fps, cutoff_hz, skip_counter):
    """Phase 1 smoothing rules on the (2, n, nkp, 3) shared-frame array."""
    n_p, n, nkp, _ = P.shape
    obs = np.isfinite(P).all(axis=-1)  # (2, n, nkp)
    interp = np.zeros_like(obs)
    for p in range(n_p):
        for k in range(nkp):
            coords = {"x": P[p, :, k, 0].copy(), "y": P[p, :, k, 1].copy(), "z": P[p, :, k, 2].copy()}
            it = fill_short_gaps(obs[p, :, k], coords)
            interp[p, :, k] = it
            P[p, :, k, 0] = coords["x"]
            P[p, :, k, 1] = coords["y"]
            P[p, :, k, 2] = coords["z"]
    valid = obs | interp
    P[~valid] = np.nan
    out = np.full_like(P, np.nan)
    for p in range(n_p):
        for k in range(nkp):
            for c in range(3):
                s, skipped = smooth_series(P[p, :, k, c], cutoff_hz, fps)
                out[p, :, k, c] = s
                skip_counter[0] += int(skipped)
    return out


# --------------------------------------------------------------------------------------
# Per-clip processing
# --------------------------------------------------------------------------------------
CLEAN_COLS_NEEDED = ["source", "player", "keypoint", "frame_idx", "x", "y",
                     "x_smooth", "y_smooth", "z_smooth", "player_id", "drop_2d_wrist_contact"]


def clip_grid(df, first, n, names, source, cols):
    """Build (2, n, len(names), 3) from clean_trajectories rows of one source."""
    sub = df[df["source"].astype(str) == source]
    present = set(sub["keypoint"].astype(str).unique().tolist())
    arr = np.full((2, int(n), len(names), 3), np.nan, dtype=np.float64)
    if sub.empty:
        return arr, present
    sub = sub[sub["keypoint"].astype(str).isin(names)]
    p_map = {p: i for i, p in enumerate(PLAYERS)}
    k_map = {k: i for i, k in enumerate(names)}
    pl = sub["player"].astype(str).map(p_map)
    kp = sub["keypoint"].astype(str).map(k_map)
    if pl.isna().any():
        raise RuntimeError(f"unmapped player in clip {sub['player'].unique().tolist()}")
    if kp.isna().any():
        raise RuntimeError(f"unmapped {source} keypoint in clip: "
                           f"{sorted(set(sub.loc[kp.isna(), 'keypoint'].astype(str)))}")
    pl = pl.to_numpy(dtype=np.int64)
    kp = kp.to_numpy(dtype=np.int64)
    fr = sub["frame_idx"].to_numpy(dtype=np.int64) - int(first)
    if (fr < 0).any() or (fr >= int(n)).any():
        raise RuntimeError(f"{source} rows outside the clip frame grid: "
                           f"min {int(fr.min())}, max {int(fr.max())}, n {int(n)}")
    for ci, col in enumerate(cols):
        arr[pl, fr, kp, ci] = sub[col].to_numpy(dtype=np.float64)
    return arr, present


def identity_stats(df, k2, lut, names, first, n):
    """Direct vs swapped pixel agreement between body3d keypoints_2d and 2D x,y."""
    names = list(names)
    k2_idx = {k: names.index(k) for k in IDENTITY_KP}
    direct = []
    swapped = []
    d2 = df[df["source"].astype(str) == "2d"]
    for kp in IDENTITY_KP:
        sub_k = d2[d2["keypoint"].astype(str) == kp]
        if sub_k.empty:
            continue
        ik = k2_idx[kp]
        for p, pl_name in enumerate(PLAYERS):
            sub = sub_k[sub_k["player"].astype(str) == pl_name]
            if sub.empty:
                continue
            fx = sub["frame_idx"].to_numpy(dtype=np.int64) - int(first)
            ok = (fx >= 0) & (fx < int(n))
            if not ok.any():
                continue
            fx = fx[ok]
            pos = lut[fx]
            x = sub["x"].to_numpy(dtype=np.float64)[ok]
            y = sub["y"].to_numpy(dtype=np.float64)[ok]
            ok2 = (pos >= 0) & np.isfinite(x) & np.isfinite(y)
            if not ok2.any():
                continue
            pos = pos[ok2]
            x = x[ok2]
            y = y[ok2]
            dd = np.hypot(k2[pos, p, ik, 0] - x, k2[pos, p, ik, 1] - y)
            ds = np.hypot(k2[pos, 1 - p, ik, 0] - x, k2[pos, 1 - p, ik, 1] - y)
            direct.append(dd)
            swapped.append(ds)
    if not direct:
        return None
    direct = np.concatenate(direct)
    swapped = np.concatenate(swapped)
    ok = np.isfinite(direct) & np.isfinite(swapped)
    if not ok.any():
        return None
    return {
        "n_points": int(ok.sum()),
        "median_direct": float(np.median(direct[ok])),
        "median_swapped": float(np.median(swapped[ok])),
    }


def process_clip(c, df, cutoff_hz, b3d_root, b3d_names, has_b3d, skip_counter):
    """Compute per-frame feature arrays for one clip (no binning yet)."""
    cid = str(c["clip_id"])
    fps = float(c["fps"])
    first = int(c["pose_first_frame"])
    n = int(c["n_frames_pose"])
    rec = {
        "clip_id": cid, "rep_id": str(c["rep_id"]), "year": int(c["year"]),
        "period": str(c["period"]), "camera": str(c["camera"]), "set": str(c["set"]),
        "fps": fps, "first": first, "n": n, "last": int(c["pose_last_frame"]),
        "contact_frame_supplied": (None if pd.isna(c["contact_frame"]) else float(c["contact_frame"])),
        "rep_end_frame": (None if pd.isna(c["rep_end_frame"]) else float(c["rep_end_frame"])),
        "has_body3d": bool(has_b3d), "b3d": None, "n3d": {}, "delta": None,
        "sm": None, "hm": None, "player_ids": {}, "drop_flag": False,
        "identity": None, "b3d_missing_grid": 0, "b3d_outside_grid": 0,
    }

    # ---- n3d block: NVIDIA pose3d smoothed (all clips) ----
    arr3, present3 = clip_grid(df, first, n, REQUIRED_N3D_JOINTS, "3d",
                               ["x_smooth", "y_smooth", "z_smooth"])
    miss3 = [k for k in REQUIRED_N3D_JOINTS if k not in present3]
    if miss3:
        raise RuntimeError(f"clip {cid}: missing required 3D joints in clean_trajectories: {miss3}")
    kp_idx3 = {k: i for i, k in enumerate(REQUIRED_N3D_JOINTS)}
    n3d = {}
    for p in (0, 1):
        jp = {k: arr3[p, :, i, :] for k, i in kp_idx3.items()}
        fe = within_features(jp, fps)
        for base in BASE_ORDER:
            n3d.setdefault("n3d_" + base, np.full((2, n), np.nan, dtype=np.float64))[p] = fe[base]
    rec["n3d"] = n3d

    # ---- player_id / drop flag from clean_trajectories ----
    d3 = df[df["source"].astype(str) == "3d"]
    for p, pl_name in enumerate(PLAYERS):
        pid = None
        if not d3.empty:
            vals = d3.loc[d3["player"].astype(str) == pl_name, "player_id"]
            vals = vals.dropna()
            if len(vals):
                pid = str(vals.iloc[0])
        rec["player_ids"][pl_name] = pid
    if not df.empty:
        rec["drop_flag"] = bool(df["drop_2d_wrist_contact"].astype(bool).any())

    # ---- b3d block: body3d shared camera frame ----
    if has_b3d:
        path = b3d_root / f"{cid}.npz"
        P, n_missing, n_outside, k2, lut = load_b3d_clip(path, b3d_names, first, n)
        rec["b3d_missing_grid"] = n_missing
        rec["b3d_outside_grid"] = n_outside
        P = smooth_b3d(P, fps, cutoff_hz, skip_counter)
        names = list(b3d_names)
        kp_idx = {k: names.index(k) for k in REQUIRED_B3D_KP}
        jp = [{k: P[p, :, i, :] for k, i in kp_idx.items()} for p in (0, 1)]
        b3d = {}
        for p in (0, 1):
            wf = within_features(jp[p], fps)
            for base in BASE_ORDER:
                b3d.setdefault("b3d_" + base, np.full((2, n), np.nan, dtype=np.float64))[p] = wf[base]
            ex = b3d_extra_features(jp[p], jp[1 - p], fps)
            for base in B3D_EXTRA_ORDER:
                if base != "pad_level_diff":
                    b3d.setdefault("b3d_" + base, np.full((2, n), np.nan, dtype=np.float64))[p] = ex[base]
        pl_arr = b3d["b3d_pad_level"]
        b3d["b3d_pad_level_diff"] = np.stack([pl_arr[0] - pl_arr[1], pl_arr[1] - pl_arr[0]], axis=0)
        rec["b3d"] = b3d

        # derived midpoints for contact detection and outcomes
        sm = np.stack([0.5 * (jp[p]["left_shoulder"] + jp[p]["right_shoulder"]) for p in (0, 1)], axis=0)
        hm = np.stack([0.5 * (jp[p]["left_hip"] + jp[p]["right_hip"]) for p in (0, 1)], axis=0)
        rec["sm"] = sm
        rec["hm"] = hm

        # pose-based contact detector input: delta_clip(t)
        delta_p = []
        for p in (0, 1):
            o = 1 - p
            A = hm[o]
            B = sm[o]
            dl = point_seg_dist(jp[p]["left_wrist"], A, B)
            dr = point_seg_dist(jp[p]["right_wrist"], A, B)
            delta_p.append(nanmin2(dl, dr))
        rec["delta"] = nanmin2(delta_p[0], delta_p[1])

        rec["identity"] = identity_stats(df, k2, lut, names, first, n)

    return rec


# --------------------------------------------------------------------------------------
# Windows / bins
# --------------------------------------------------------------------------------------
def clip_window(rec):
    """(f_start, f_end) or (None, None); empty when f_end < f_start."""
    fps = rec["fps"]
    r_pre = int(np.round(PRE_S * fps))
    r_post = int(np.round(POST_CAP_S * fps))
    c = rec["contact_frame"]
    f_start = max(rec["first"], c - r_pre)
    rep_end = rec["rep_end_frame"] if rec["rep_end_frame"] is not None else rec["last"]
    f_end = min(rec["last"], c + r_post, int(rep_end))
    if f_end < f_start:
        return None, None
    return int(f_start), int(f_end)


def bin_index_array(frames, c, fps):
    t_rel_ms = (frames.astype(np.float64) - float(c)) / fps * 1000.0
    return np.floor(t_rel_ms / BIN_MS).astype(np.int64)


# --------------------------------------------------------------------------------------
# Outcomes helpers
# --------------------------------------------------------------------------------------
def mw_auc(scores, labels):
    """Mann-Whitney AUC of scores for binary labels (tie-average ranks).

    Returns (auc_or_None, reason_or_None).
    """
    from scipy.stats import rankdata
    n = int(len(scores))
    if n == 0:
        return None, "n = 0 clips with both finite"
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return None, f"one class only (n_label_positive = {n_pos} of n = {n})"
    ranks = rankdata(scores, method="average")
    auc = (float(ranks[labels == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc), None


def _q(v):
    return float(np.quantile(v, 0.25, method="linear")) if v.size else None


def dist_summary(values, extra=None):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    out = {"n_defined": int(v.size)}
    if extra:
        out.update(extra)
    out.update({
        "median": float(np.median(v)) if v.size else None,
        "q25": float(np.quantile(v, 0.25, method="linear")) if v.size else None,
        "q75": float(np.quantile(v, 0.75, method="linear")) if v.size else None,
    })
    return out


# --------------------------------------------------------------------------------------
# Definitions text (numbers.json["features"]["definition"] and feature_definitions.md)
# --------------------------------------------------------------------------------------
def definitions(cutoff_source):
    return {
        "contact_anchor": (
            "anchor_source = 'metadata' when clips.contact_frame is finite (anchor = "
            "int(contact_frame)); else 'pose_body3d' when the pose-based detector returns a frame "
            "on a body3d clip; else no anchor and no bin rows for that clip. [CHECK]"),
        "contact_pose": (
            "body3d clips only, smoothed shared-frame positions: for player p at frame t, "
            "delta_p(t) = min over his two wrists of the 3D distance from the wrist to the "
            "opponent's torso segment [hip_mid_opp(t), shoulder_mid_opp(t)] (point-to-segment); "
            "delta_clip(t) = min(delta_offense(t), delta_defense(t)) (the 4 wrists); "
            "contact_frame_pose = first frame f on the clip grid with delta_clip(f..f+4) all "
            "finite and <= d (5 consecutive frames), else None; the detector never looks at "
            "contact_frame. Torso line = hip midpoint to shoulder midpoint. [CHECK]"),
        "d_rule": (
            "d = np.quantile(pooled delta_clip(t) over all grid frames of all clips with body3d "
            "available, 0.05, method='linear'); one global scalar computed at runtime. [CHECK]"),
        "window": (
            "fps = clips.fps; c = anchor frame; f_start = max(pose_first_frame, c - "
            "round(0.25*fps)); f_end = min(pose_last_frame, c + round(3.0*fps), rep_end_frame if "
            "finite else pose_last_frame); f_end < f_start -> no bins for that clip."),
        "bins": (
            "t_rel_ms(f) = (f - c)/fps*1000; bin_index = floor(t_rel_ms/100) (integer; bin k "
            "covers [k*100, (k+1)*100) ms relative to contact); t_bin_start_ms = 100*bin_index, "
            "t_bin_end_ms = 100*(bin_index+1); bins with zero frames in the window do not appear; "
            "no minimum-frames-per-bin gate (a 1-frame bin is kept and n_frames carries the count); "
            "one row per (clip, player, bin) present in the window, both players, role = OL for "
            "offense and DL for defense."),
        "bin_agg": (
            "positions/angles/elevations/flexions/lean/balance/asymmetry = mean of the finite "
            "per-frame values in the bin; speeds/angular speeds/closing speed = max (peak) of the "
            "finite per-frame values in the bin; an all-NaN bin is NaN (no imputation); no gate."),
        "frames": (
            "per-frame quantities are computed at the clip fps grid (59.9401 Hz) on the clip frame "
            "grid pose_first_frame..pose_last_frame after smoothing; forward differences "
            "v(t) = fps*(p(t+1) - p(t)) and |dtheta/dt| = fps*|theta(t+1) - theta(t)| assigned to "
            "frame t, NaN when either frame is NaN, the last grid frame has no speed; vertical is "
            "camera y (y down) and 'up' is camera -y (0,-1,0) (cameras assumed level, no "
            "calibration exists); body3d positions are keypoints_3d + camera_t in metres along "
            "the camera axes. [CHECK] camera-up vertical"),
        "normalisers": (
            "OL hand width is divided by the opponent (DL) 3D shoulder width; hand penetration is "
            "the wrist lateral coordinate in the opponent's body frame divided by the opponent's "
            "shoulder width (0 = opponent midline, +0.5 = his left shoulder, -0.5 = his right); "
            "wrist elevation is divided by the player's own shoulder width; pad level and balance "
            "are divided by the player's own torso+leg length (torso_len = |shoulder_mid - "
            "hip_mid|, leg_len = 0.5*(|left_hip - left_ankle| + |right_hip - right_ankle|), "
            "torso_leg_len = torso_len + leg_len); pen = hip_mid (body3d has no pelvis keypoint). "
            "[CHECK] foot-floor pad level: no ground plane exists, foot_floor_y = max camera y "
            "over left_ankle, right_ankle, left_heel, right_heel, left_big_toe_tip, "
            "right_big_toe_tip, left_small_toe_tip, right_small_toe_tip. [CHECK] body3d "
            "single-camera scale: depth/size come from one camera and a guessed lens, so absolute "
            "metre scale is approximate; features lean on ratios and per-player normalisation and "
            "outcomes report metres as-is."),
        "body_frame": (
            "body frame of a player at frame t from smoothed keypoints: origin = shoulder_mid; "
            "x = unit(left_shoulder - right_shoulder) (towards the player's anatomical left); "
            "u = (0,-1,0) camera up; y = unit(u - (u.x)x); z = x cross y (player's facing); "
            "recomputed every frame."),
        "b3d_smoothing": (
            "body3d positions smoothed here with the Phase 1 rules per (clip, player, keypoint) "
            "coordinate series on the frame grid: observed = finite x,y,z; linear fill of internal "
            "gaps <= 3 frames between observed frames only; 4th-order zero-phase Butterworth "
            "butter(4, fc/(fps/2)) + filtfilt per coordinate at the Phase 1 cutoff (from "
            f"qc_report.json; source: {cutoff_source}; fallback 12 Hz when absent); remaining NaN "
            "gaps linearly interpolated for the filter only and re-masked to NaN; series with < 16 "
            "finite frames copy the unfiltered values and are counted."),
        "rush_axis": (
            "horizontal (camera x,z) component of shoulder_mid_OL(f_start) - shoulder_mid_DL(f_start), "
            "normalised to unit length (from rusher toward blocker at the window start); if the "
            "norm < 1e-6 or positions are NaN the axis and the outcomes are NaN (counted). [CHECK]"),
        "passing": (
            "rusher_passed = (hip_mid_DL(f_end) - hip_mid_OL(f_end)) . rush_axis > 0 (the DL pelvis "
            "crossed the OL pelvis plane along the rush axis by the window end); rusher_passing_m "
            "is that signed distance in metres (negative = rusher still behind). [CHECK]"),
        "separation": (
            "sep(t) = horizontal (camera x,z) distance |hip_mid_DL(t) - hip_mid_OL(t)|; "
            "sep_threshold_m = np.quantile(pooled sep(t) over all window frames f_start..f_end of "
            "all clips in the outcomes table, 0.75, linear); time_to_separation_s = (first frame "
            "f >= contact_frame in the window with sep(f) >= threshold - contact_frame)/fps, null "
            "if never reached (separation_censored = true); sep_max_m = max sep(f) over the window. "
            "[CHECK]"),
        "outcomes_agreement": (
            "for each of pair_displacement_m, rusher_passing_m, time_to_separation_s x each of "
            "win_ol, win_dl: n clips with both finite, n_label_positive, Mann-Whitney AUC "
            "(tie-average ranks) of the objective outcome as a score for the win label, null with "
            "a reason when n = 0, one class only, or the outcome is undefined; for the binary "
            "rusher_passed: contingency counts n_passed_won, n_passed_lost, n_notpassed_won, "
            "n_notpassed_lost. Reported, not used to tune anything; labels are PROVISIONAL_P1_v1 "
            "(provisional). [CHECK]"),
        "zscore_note": (
            "No z-scoring in Phase 2: features.parquet holds raw unscaled features; later phases "
            "fit z-scorers per role inside training folds only (leakage check there); 03 writes "
            "no scaler or fitted statistic into artifacts/."),
    }


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------
def make_contact_plot(ids, data, d_value, path):
    """Up to 25 panels of delta_clip(t) with d and the supplied / pose contact frames."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(ids)
    if n == 0:
        return None
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(np.array(sorted(ids), dtype=object), size=min(PLOT_MAX_CLIPS, n),
                        replace=False)
    chosen = sorted([str(x) for x in chosen])
    ncols = min(5, len(chosen))
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.6 * nrows), squeeze=False)
    for i, cid in enumerate(chosen):
        ax = axes[i // ncols][i % ncols]
        rec = data[cid]
        frames = np.arange(rec["first"], rec["first"] + rec["n"])
        ax.plot(frames, rec["delta"], lw=0.8, color="tab:blue")
        ax.axhline(d_value, color="tab:red", lw=0.9)
        if rec["contact_frame_supplied"] is not None:
            ax.axvline(rec["contact_frame_supplied"], color="tab:green", lw=0.9)
        if rec.get("contact_frame_pose") is not None:
            ax.axvline(rec["contact_frame_pose"], color="tab:orange", lw=0.9, ls="--")
        ax.set_title(cid.replace("2026-01-25_", ""), fontsize=6)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.set_ylabel("delta_clip (m)", fontsize=7)
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("frame", fontsize=7)
    for i in range(len(chosen), nrows * ncols):
        axes[i // ncols][i % ncols].axis("off")
    fig.suptitle("delta_clip(t) vs frame; red = d; green = supplied contact; orange = pose contact",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return len(chosen)


# --------------------------------------------------------------------------------------
# feature_definitions.md
# --------------------------------------------------------------------------------------
def write_feature_definitions(path, meta, cutoff_hz, cutoff_source, defs, coverage, d_value,
                              population=None):
    reg = FEATURE_REGISTRY()
    field_line_coverage = field_line_coverage_text()
    lines = []
    lines.append("# Feature definitions — Phase 2 (Shrine Bowl, OL vs DL 1-on-1)")
    lines.append("")
    lines.append("- Phase: 2 (features)")
    lines.append("- Source script: `src/03_features.py`")
    lines.append(f"- Seed: {SEED}")
    lines.append(f"- Git commit: {meta.get('git_commit') if meta.get('git_commit') else 'none'}")
    lines.append(f"- Generated at (UTC): {meta.get('generated_at_utc') if meta.get('generated_at_utc') else 'none'}")
    lines.append(f"- Body3d smoothing cutoff: {cutoff_hz} Hz (source: {cutoff_source})")
    if population:
        if analysis_population.POPULATION_MODE == "full":
            pop_line = (
                f"- Analysis population: full data (both sets A and B, `{population['id']}`, rule "
                f"in `{population['source']}`): {population['n_clips_analysis']} clips of "
                f"{population['n_clips_all']} all, {population['n_reps_analysis']} reps in of "
                f"{population['n_reps_all']} all; every coverage denominator below is the "
                "full-data row count.")
        else:
            pop_line = (
                f"- Analysis population: set A clips only (`{population['id']}`, rule in "
                f"`{population['source']}`): {population['n_clips_analysis']} clips of "
                f"{population['n_clips_all']} all, {population['n_reps_analysis']} reps in of "
                f"{population['n_reps_all']} all; every coverage denominator below is the set A "
                "row count.")
        lines.append(pop_line)
    lines.append("- Coverage numbers in this file come from the run that wrote it; re-running on a "
                 "different body3d root updates the coverage table.")
    lines.append("")
    lines.append("Raw, unscaled features: no z-scoring is done in Phase 2 (later phases fit "
                 "z-scorers per role inside training folds only). `features.parquet` has one row per "
                 "anchored (clip, player, ~100 ms bin); `outcomes.parquet` has one row per clip with "
                 "body3d, an anchor and a non-empty window.")
    lines.append("")
    lines.append("## Contact anchor, window and bins")
    lines.append("")
    for key in ("contact_anchor", "contact_pose", "d_rule", "window", "bins", "bin_agg",
                "frames", "normalisers", "body_frame", "b3d_smoothing", "rush_axis", "passing",
                "separation", "outcomes_agreement", "zscore_note"):
        lines.append(f"- **{key}**: {defs[key]}")
    lines.append("")
    lines.append("## Feature columns")
    lines.append("")
    lines.append("| column | source block | aggregation | units | definition |")
    lines.append("|---|---|---|---|---|")
    for r in reg:
        d = r["definition"].replace("|", "\\|")
        lines.append(f"| `{r['column']}` | {r['block']} | {r['aggregation']} | {r['units']} | {d} |")
    lines.append("")
    lines.append("## Feature coverage (this run)")
    lines.append("")
    lines.append("| column | n_finite | n_rows | share |")
    lines.append("|---|---|---|---|")
    for r in reg:
        c = coverage.get(r["column"], {})
        sh = c.get("share")
        sh_txt = "n/a" if sh is None else f"{sh:.4f}"
        lines.append(f"| `{r['column']}` | {c.get('n_finite')} | {c.get('n_rows')} | {sh_txt} |")
    lines.append("")
    lines.append("`d` (contact distance threshold) for this run: "
                 f"{'n/a' if d_value is None else f'{d_value:.6f}'} m.")
    lines.append("")
    lines.append("## Documented alternative (not implemented)")
    lines.append("")
    lines.append("A 2D-pixel + field-line metric-scale fallback for clips without body3d is NOT "
                 "implemented and is not the plan of record (Conor, 2026-12-16 19:06 GMT: he has "
                 "all of body3d, so the body3d shared camera frame is the primary geometry). Phase "
                 f"0 (D18) showed field-line masks exist for {field_line_coverage} so a metric "
                 "scale is plausible, but it was never fitted, and normalising by "
                 "a projected 2D shoulder span is forbidden by TASK.md. Clips without body3d simply "
                 "have NaN b3d_* columns and are reported in the coverage block, never faked.")
    lines.append("")
    lines.append("## CHECK items")
    lines.append("")
    for item in CHECK_ITEMS:
        lines.append(f"- {item}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def field_line_coverage_text():
    """Coverage phrase for feature_definitions.md, derived from audit.masks.field_lines.

    Reads OUT/numbers.json when it carries the Phase 0 masks block (clips with a field-line file /
    clips total, and the share of clip frames with any line). Falls back to a wording that states
    the coverage numbers are unavailable when the block is absent.
    """
    try:
        num = json.loads((OUT / "numbers.json").read_text(encoding="utf-8"))
        fl = num["audit"]["masks"]["field_lines"]
        n_with = int(fl["n_clips_with_file"])
        n_total = int(fl["n_clips_total"])
        sh = fl.get("share_clip_frames_with_any_line")
        if sh is None:
            return (f"{n_with}/{n_total} canonical clips (all sets; frame share with a line not "
                    "reported)")
        return (f"{n_with}/{n_total} canonical clips (all sets; {100.0 * float(sh):.1f}% of "
                "frames have a line)")
    except Exception:
        return ("the clips in this run (audit.masks.field_lines unavailable in "
                "outputs/numbers.json, so the coverage numbers are not stated here)")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    no_stamp = "--no-stamp" in sys.argv
    num_path = OUT / "numbers.json"
    out_features = ART / "features.parquet"
    out_outcomes = ART / "outcomes.parquet"
    plot_path = OUT / "contact_check_plot.png"
    # Keep the repo clean when SHRINE_OUTPUTS points elsewhere (tests, temp runs):
    # feature_definitions.md lives in REPO only for the default real run.
    md_path = (REPO / "feature_definitions.md") if not os.environ.get("SHRINE_OUTPUTS") \
        else (OUT / "feature_definitions.md")

    # ---------------- required inputs ----------------
    required = {
        "clean_trajectories.parquet": ART / "clean_trajectories.parquet",
        "clips.parquet": ART / "clips.parquet",
        "reps.parquet": ART / "reps.parquet",
    }
    log(f"[03] artifacts dir: {ART} (SHRINE_ARTIFACTS={'set' if os.environ.get('SHRINE_ARTIFACTS') else 'default'})")
    for name, path in required.items():
        log(f"[03] required input: {path}  exists={path.is_file()}")
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing required Phase 0/1 artifact(s): " + ", ".join(missing) +
            f". Set SHRINE_ARTIFACTS to the artifacts folder (currently {ART}). Run the Phase 0-1 "
            "notebooks first.")
    qc_path = ART / "qc_report.json"
    cutoff_hz = None
    cutoff_source = None
    if qc_path.is_file():
        try:
            qc = json.loads(qc_path.read_text(encoding="utf-8"))
            cutoff_hz = float(qc["preprocess"]["smoothing"]["chosen_cutoff_hz"])
            cutoff_source = "qc_report.json:preprocess.smoothing.chosen_cutoff_hz"
        except Exception as exc:
            log(f"[03] qc_report.json present at {qc_path} but cutoff could not be read ({exc}); "
                f"fallback {DEFAULT_CUTOFF_HZ} Hz")
    else:
        log(f"[03] qc_report.json not found at {qc_path}; fallback {DEFAULT_CUTOFF_HZ} Hz")
    if cutoff_hz is None:
        cutoff_hz = float(DEFAULT_CUTOFF_HZ)
        cutoff_source = "fallback_default_12"
    log(f"[03] body3d smoothing cutoff = {cutoff_hz} Hz ({cutoff_source})")

    clips = pd.read_parquet(ART / "clips.parquet")
    clips["clip_id"] = clips["clip_id"].astype(str)
    clips["rep_id"] = clips["rep_id"].astype(str)
    reps = pd.read_parquet(ART / "reps.parquet")
    reps["rep_id"] = reps["rep_id"].astype(str)
    # analysis population (single source of truth: analysis_population.py)
    population = analysis_population.population_record(clips, reps)
    clips, reps = analysis_population.filter_population(clips, reps)
    clip_ids_a = set(clips["clip_id"].astype(str).tolist())
    clean_rows = int(pq.ParquetFile(ART / "clean_trajectories.parquet").metadata.num_rows)
    log(f"[03] population {population['id']}: clips {len(clips)}/{population['n_clips_all']} "
        f"reps {len(reps)}/{population['n_reps_all']}")
    log(f"[03] clips={len(clips)} reps={len(reps)} clean_trajectories_rows={clean_rows}")

    # ---------------- body3d root + names ----------------
    b3d_root, b3d_tried = resolve_body3d_root()
    b3d_names, kp_names_source = resolve_b3d_names(b3d_root)
    if b3d_root is None:
        log("[03] no body3d root found: b3d block empty, coverage 0/n")
    else:
        log(f"[03] body3d root: {b3d_root}  keypoint names: {kp_names_source} (n={len(b3d_names)})")

    # ---------------- per-clip pass ----------------
    data = {}
    skip_counter = [0]
    n_body3d = 0
    id_direct = []
    id_swapped = []
    id_points = 0
    id_clips = 0
    id_closer = 0
    # Read clean_trajectories in chunks (grouped by clip_id) instead of one filtered read
    # per clip: bounds memory to CLIP_CHUNK clips and cuts the number of file opens ~CLIP_CHUNK-fold.
    n_clips = len(clips)
    for start in range(0, n_clips, CLIP_CHUNK):
        sub = clips.iloc[start:start + CLIP_CHUNK]
        batch_ids = sub["clip_id"].astype(str).tolist()
        clean_batch = pq.read_table(
            ART / "clean_trajectories.parquet",
            filters=[("clip_id", "in", sorted(batch_ids))],
            columns=CLEAN_COLS_NEEDED + ["clip_id"]).to_pandas()
        clean_batch["clip_id"] = clean_batch["clip_id"].astype(str)
        by_clip = {cid: g for cid, g in clean_batch.groupby("clip_id", sort=False)}
        for i, c in sub.iterrows():
            cid = str(c["clip_id"])
            if cid not in clip_ids_a:  # defensive: clips is the analysis population
                continue
            has_b3d = bool(b3d_root is not None and (b3d_root / f"{cid}.npz").is_file())
            df = by_clip.get(cid)
            if df is None:
                raise RuntimeError(f"clip {cid} has no clean_trajectories rows")
            rec = process_clip(c, df, cutoff_hz, b3d_root, b3d_names, has_b3d, skip_counter)
            data[cid] = rec
        n_body3d += int(has_b3d)
        if has_b3d and rec["identity"] is not None:
            id_direct.append(rec["identity"]["median_direct"])
            id_swapped.append(rec["identity"]["median_swapped"])
            id_points += rec["identity"]["n_points"]
            id_clips += 1
            if rec["identity"]["median_direct"] < rec["identity"]["median_swapped"]:
                id_closer += 1
        if i % 25 == 0 or i == len(clips) - 1:
            log(f"[03] processed clip {i + 1}/{len(clips)} ({cid}) elapsed {time.time() - t0:.1f}s "
                f"rss {rss_str()} MB")

    # ---------------- d and pose-based contact detector ----------------
    pooled_delta = [data[cid]["delta"][np.isfinite(data[cid]["delta"])]
                    for cid in sorted(data) if data[cid]["has_body3d"]]
    pooled_delta = np.concatenate(pooled_delta) if pooled_delta else np.zeros(0)
    delta_n_frames = int(pooled_delta.size)
    if delta_n_frames:
        d_value = float(np.quantile(pooled_delta, D_QUANTILE, method="linear"))
        delta_q = {f"q{int(p * 100):02d}": float(np.quantile(pooled_delta, p, method="linear"))
                   for p in (0.01, 0.05, 0.10, 0.25, 0.50)}
    else:
        d_value = None
        delta_q = {f"q{int(p * 100):02d}": None for p in (0.01, 0.05, 0.10, 0.25, 0.50)}
    log(f"[03] d = {d_value} m (pooled n_frames={delta_n_frames}); quantiles={delta_q}")

    pose_n = 0
    pose_none = 0
    agree_diffs = []
    for cid in sorted(data):
        rec = data[cid]
        if not rec["has_body3d"] or rec["delta"] is None:
            rec["contact_frame_pose"] = None
            continue
        if d_value is None:
            rec["contact_frame_pose"] = None
        else:
            cond = np.isfinite(rec["delta"]) & (rec["delta"] <= d_value)
            pos = first_run_start(cond, CONTACT_RUN)
            rec["contact_frame_pose"] = None if pos is None else int(rec["first"] + pos)
        if rec["contact_frame_pose"] is None:
            pose_none += 1
        else:
            pose_n += 1
        if rec["contact_frame_supplied"] is not None and rec["contact_frame_pose"] is not None:
            agree_diffs.append(float(rec["contact_frame_pose"]) - float(rec["contact_frame_supplied"]))

    # ---------------- anchors ----------------
    n_metadata = 0
    n_pose_body3d = 0
    n_none = 0
    by_set_anchor = {}
    clips_no_anchor = []
    for cid in sorted(data):
        rec = data[cid]
        s = rec["set"]
        by_set_anchor.setdefault(s, {"n_clips": 0, "n_metadata": 0, "n_pose_body3d": 0, "n_none": 0})
        by_set_anchor[s]["n_clips"] += 1
        if rec["contact_frame_supplied"] is not None:
            rec["anchor_source"] = "metadata"
            rec["contact_frame"] = int(rec["contact_frame_supplied"])
            n_metadata += 1
            by_set_anchor[s]["n_metadata"] += 1
        elif rec["has_body3d"] and rec.get("contact_frame_pose") is not None:
            rec["anchor_source"] = "pose_body3d"
            rec["contact_frame"] = int(rec["contact_frame_pose"])
            n_pose_body3d += 1
            by_set_anchor[s]["n_pose_body3d"] += 1
        else:
            rec["anchor_source"] = None
            rec["contact_frame"] = None
            n_none += 1
            by_set_anchor[s]["n_none"] += 1
            clips_no_anchor.append(cid)
    by_set_anchor = {k: by_set_anchor[k] for k in sorted(by_set_anchor)}
    log(f"[03] anchors: metadata={n_metadata} pose_body3d={n_pose_body3d} none={n_none}")

    agree = {
        "n_compared": int(len(agree_diffs)),
        "median_signed_diff_frames": float(np.median(agree_diffs)) if agree_diffs else None,
        "median_abs_diff_frames": float(np.median(np.abs(agree_diffs))) if agree_diffs else None,
        "share_within_5_frames": share(int(np.sum(np.abs(agree_diffs) <= 5)), len(agree_diffs)),
        "share_within_15_frames": share(int(np.sum(np.abs(agree_diffs) <= 15)), len(agree_diffs)),
        "share_pose_earlier": share(int(np.sum(np.array(agree_diffs) < 0)), len(agree_diffs)),
        "share_pose_later": share(int(np.sum(np.array(agree_diffs) > 0)), len(agree_diffs)),
    }

    # ---------------- outcomes ----------------
    outcome_clips = []
    for cid in sorted(data):
        rec = data[cid]
        if not rec["has_body3d"] or rec["contact_frame"] is None:
            continue
        f_start, f_end = clip_window(rec)
        if f_start is None:
            continue
        rec["f_start"] = f_start
        rec["f_end"] = f_end
        frames = np.arange(f_start, f_end + 1)
        pos = frames - rec["first"]
        hm = rec["hm"]
        sep = np.hypot(hm[1, pos, 0] - hm[0, pos, 0], hm[1, pos, 2] - hm[0, pos, 2])
        rec["window_frames"] = frames
        rec["window_sep"] = sep
        outcome_clips.append(cid)

    pooled_sep = [data[cid]["window_sep"][np.isfinite(data[cid]["window_sep"])]
                  for cid in outcome_clips]
    pooled_sep = np.concatenate(pooled_sep) if pooled_sep else np.zeros(0)
    sep_threshold = (float(np.quantile(pooled_sep, SEP_QUANTILE, method="linear"))
                     if pooled_sep.size else None)
    log(f"[03] sep_threshold_m = {sep_threshold} m (pooled n={int(pooled_sep.size)} frames over "
        f"{len(outcome_clips)} clips)")

    labels = reps.set_index("rep_id")
    outcome_rows = []
    n_degenerate_axis = 0
    for cid in outcome_clips:
        rec = data[cid]
        f_start, f_end = rec["f_start"], rec["f_end"]
        frames = rec["window_frames"]
        pos = frames - rec["first"]
        sm = rec["sm"]
        hm = rec["hm"]
        c = rec["contact_frame"]
        fps = rec["fps"]
        p_start = f_start - rec["first"]
        p_end = f_end - rec["first"]
        ax = ay = None
        degenerate = True
        v = sm[0, p_start] - sm[1, p_start]  # OL - DL
        if np.isfinite(v[0]) and np.isfinite(v[2]):
            nrm = float(np.hypot(v[0], v[2]))
            if nrm >= 1e-6:
                ax = float(v[0] / nrm)
                ay = float(v[2] / nrm)
                degenerate = False
        if degenerate:
            n_degenerate_axis += 1
        pair_displacement = rusher_passing = rusher_passed = None
        sep_max = None
        t_sep = None
        censored = None
        if not degenerate:
            pm_start = 0.5 * (sm[0, p_start] + sm[1, p_start])
            pm_end = 0.5 * (sm[0, p_end] + sm[1, p_end])
            pair_displacement = float((pm_end[0] - pm_start[0]) * ax + (pm_end[2] - pm_start[2]) * ay)
            dh = hm[1, p_end] - hm[0, p_end]
            rusher_passing = float(dh[0] * ax + dh[2] * ay)
            rusher_passed = bool(rusher_passing > 0) if np.isfinite(rusher_passing) else None
            sep = rec["window_sep"]
            if sep.size and np.isfinite(sep).any():
                sep_max = float(np.nanmax(sep))
            if sep_threshold is not None and sep.size:
                ok = np.isfinite(sep) & (sep >= sep_threshold) & (frames >= c)
                if ok.any():
                    f_hit = int(frames[np.argmax(ok)])
                    t_sep = float(f_hit - c) / fps
                    censored = False
                else:
                    censored = True
        rep_id = rec["rep_id"]
        if rep_id in labels.index:
            r = labels.loc[rep_id]
            win_ol = r.get("win_offense")
            win_dl = r.get("win_defense")
            out_ol = r.get("outcome_offense")
            out_dl = r.get("outcome_defense")
            lmv = r.get("label_mapping_version")
        else:
            win_ol = win_dl = out_ol = out_dl = lmv = None
        outcome_rows.append({
            "clip_id": cid, "rep_id": rep_id, "year": int(rec["year"]), "set": rec["set"],
            "anchor_source": rec["anchor_source"], "contact_frame": int(c),
            "f_start": int(f_start), "f_end": int(f_end),
            "rush_axis_x": ax, "rush_axis_z": ay,
            "pair_displacement_m": pair_displacement,
            "rusher_passing_m": rusher_passing,
            "rusher_passed": rusher_passed,
            "sep_threshold_m": sep_threshold, "sep_max_m": sep_max,
            "time_to_separation_s": t_sep, "separation_censored": censored,
            "win_ol": (None if win_ol is None or (isinstance(win_ol, float) and not np.isfinite(win_ol)) else float(win_ol)),
            "win_dl": (None if win_dl is None or (isinstance(win_dl, float) and not np.isfinite(win_dl)) else float(win_dl)),
            "outcome_ol": (None if out_ol is None or (isinstance(out_ol, float) and not np.isfinite(out_ol)) else str(out_ol)),
            "outcome_dl": (None if out_dl is None or (isinstance(out_dl, float) and not np.isfinite(out_dl)) else str(out_dl)),
            "label_mapping_version": (None if lmv is None else str(lmv)),
        })

    def _col(name):
        return [r[name] for r in outcome_rows]

    def _fcol(name):
        return pa.array(np.array([np.nan if v is None else v for v in _col(name)], dtype=np.float32),
                        type=pa.float32())

    def _dcol(name):
        return pa.array([("" if v is None else v) for v in _col(name)], type=pa.string()).dictionary_encode()

    def _scol(name):
        return pa.array([v for v in _col(name)], type=pa.string())

    def _bcol(name):
        return pa.array([v for v in _col(name)], type=pa.bool_())

    out_tbl = pa.Table.from_arrays(
        [_dcol("clip_id"), _scol("rep_id"), pa.array(_col("year"), type=pa.int16()),
         _dcol("set"), _dcol("anchor_source"),
         pa.array(_col("contact_frame"), type=pa.int32()),
         pa.array(_col("f_start"), type=pa.int32()),
         pa.array(_col("f_end"), type=pa.int32()),
         _fcol("rush_axis_x"), _fcol("rush_axis_z"),
         _fcol("pair_displacement_m"), _fcol("rusher_passing_m"),
         _bcol("rusher_passed"), _fcol("sep_threshold_m"), _fcol("sep_max_m"),
         _fcol("time_to_separation_s"), _bcol("separation_censored"),
         _fcol("win_ol"), _fcol("win_dl"), _scol("outcome_ol"), _scol("outcome_dl"),
         _scol("label_mapping_version")],
        schema=OUTCOMES_SCHEMA,
    )
    pq.write_table(out_tbl, out_outcomes)
    log(f"[write] {out_outcomes} ({len(outcome_rows)} rows)")

    # outcomes agreement
    def _vals(name):
        return np.array([np.nan if r[name] is None else float(r[name]) for r in outcome_rows],
                        dtype=np.float64)

    agreement = {}
    for name in ("pair_displacement_m", "rusher_passing_m", "time_to_separation_s"):
        vals = _vals(name)
        agreement[name] = {}
        for lname in ("win_ol", "win_dl"):
            lab = _vals(lname)
            ok = np.isfinite(vals) & np.isfinite(lab)
            n = int(ok.sum())
            n_pos = int(np.sum(lab[ok] == 1)) if n else 0
            entry = {"n": n, "n_label_positive": n_pos, "auc": None}
            if n == 0:
                entry["reason"] = "n = 0 clips with both finite"
            elif n_pos == 0 or n_pos == n:
                entry["reason"] = f"one class only (n_label_positive = {n_pos} of n = {n})"
            elif not np.isfinite(vals[ok]).all():
                entry["reason"] = "outcome undefined"
            else:
                auc, reason = mw_auc(vals[ok], lab[ok])
                entry["auc"] = auc
                if reason is not None:
                    entry["reason"] = reason
            agreement[name][lname] = entry
    passed = [r["rusher_passed"] for r in outcome_rows]
    agreement["rusher_passed"] = {}
    for lname in ("win_ol", "win_dl"):
        lab = _vals(lname)
        ok = np.array([(p is not None) and np.isfinite(lab[i]) for i, p in enumerate(passed)])
        n = int(ok.sum())
        n_pos = int(np.sum(lab[ok] == 1)) if n else 0
        n_pw = n_pl = n_nw = n_nl = 0
        for i, p in enumerate(passed):
            if not ok[i]:
                continue
            won = bool(lab[i] == 1)
            if p:
                if won:
                    n_pw += 1
                else:
                    n_pl += 1
            else:
                if won:
                    n_nw += 1
                else:
                    n_nl += 1
        agreement["rusher_passed"][lname] = {
            "n": n, "n_label_positive": n_pos, "n_passed_won": n_pw, "n_passed_lost": n_pl,
            "n_notpassed_won": n_nw, "n_notpassed_lost": n_nl,
        }

    # ---------------- features rows ----------------
    reg = FEATURE_REGISTRY()
    agg_of = {r["column"]: r["aggregation"] for r in reg}
    cols = {
        "clip_id": [], "rep_id": [], "year": [], "period": [], "camera": [], "set": [],
        "player": [], "role": [], "player_id": [], "bin_index": [], "t_bin_start_ms": [],
        "t_bin_end_ms": [], "n_frames": [], "has_body3d": [], "anchor_source": [],
        "contact_frame": [], "drop_2d_wrist_contact": [],
    }
    for c in B3D_COLS + N3D_COLS:
        cols[c] = []
    n_bins_total = 0
    bins_per_clip = []
    frames_per_bin = []
    bins_by_index = {}
    n_clips_with_bins = 0
    n_clips_window_empty = 0
    n_rows_body3d = 0
    for cid in sorted(data):
        rec = data[cid]
        if rec["contact_frame"] is None:
            continue
        f_start, f_end = clip_window(rec)
        if f_start is None:
            n_clips_window_empty += 1
            continue
        n_clips_with_bins += 1
        frames = np.arange(f_start, f_end + 1)
        bi = bin_index_array(frames, rec["contact_frame"], rec["fps"])
        uniq = np.unique(bi)
        n_bins_total += int(uniq.size)
        bins_per_clip.append(int(uniq.size))
        groups = [(int(k), np.flatnonzero(bi == k)) for k in uniq]
        pos = frames - rec["first"]
        b3d = rec["b3d"]
        n3d = rec["n3d"]
        bin_stats = {}
        for k, gi in groups:
            n_fr = int(gi.size)
            bin_stats[k] = (n_fr, pos[gi])
            frames_per_bin.append(n_fr)
            bins_by_index[str(k)] = bins_by_index.get(str(k), 0) + 1
        for p, pl_name in [(1, "defense"), (0, "offense")]:
            pid = rec["player_ids"].get(pl_name)
            for k, gi in groups:
                n_fr, gpos = bin_stats[k]
                cols["clip_id"].append(cid)
                cols["rep_id"].append(rec["rep_id"])
                cols["year"].append(rec["year"])
                cols["period"].append(rec["period"])
                cols["camera"].append(rec["camera"])
                cols["set"].append(rec["set"])
                cols["player"].append(pl_name)
                cols["role"].append(ROLE_BY_PLAYER[pl_name])
                cols["player_id"].append(pid)
                cols["bin_index"].append(int(k))
                cols["t_bin_start_ms"].append(float(k) * BIN_MS)
                cols["t_bin_end_ms"].append(float(k + 1) * BIN_MS)
                cols["n_frames"].append(n_fr)
                cols["has_body3d"].append(bool(rec["has_body3d"]))
                cols["anchor_source"].append(rec["anchor_source"])
                cols["contact_frame"].append(int(rec["contact_frame"]))
                cols["drop_2d_wrist_contact"].append(bool(rec["drop_flag"]))
                if rec["has_body3d"]:
                    n_rows_body3d += 1
                for colname in B3D_COLS:
                    arr = b3d[colname] if b3d is not None else None
                    if arr is None:
                        v = np.nan
                    else:
                        seg = arr[p][gpos]
                        v = point_in_bin_agg(seg.reshape(1, -1), agg_of[colname])[0]
                    cols[colname].append(float(v))
                for colname in N3D_COLS:
                    seg = n3d[colname][p][gpos]
                    v = point_in_bin_agg(seg.reshape(1, -1), agg_of[colname])[0]
                    cols[colname].append(float(v))

    n_rows_features = len(cols["clip_id"])

    def _fdict(name):
        return pa.array([("" if v is None else v) for v in cols[name]],
                        type=pa.string()).dictionary_encode()

    feat_tbl = pa.Table.from_arrays(
        [_fdict("clip_id"), pa.array(cols["rep_id"], type=pa.string()),
         pa.array(cols["year"], type=pa.int16()), _fdict("period"), _fdict("camera"),
         _fdict("set"), pa.array(cols["player"], type=pa.string()),
         pa.array(cols["role"], type=pa.string()),
         pa.array(cols["player_id"], type=pa.string()),
         pa.array(cols["bin_index"], type=pa.int16()),
         pa.array(np.array(cols["t_bin_start_ms"], dtype=np.float32), type=pa.float32()),
         pa.array(np.array(cols["t_bin_end_ms"], dtype=np.float32), type=pa.float32()),
         pa.array(cols["n_frames"], type=pa.int16()),
         pa.array(cols["has_body3d"], type=pa.bool_()), _fdict("anchor_source"),
         pa.array(cols["contact_frame"], type=pa.int32()),
         pa.array(cols["drop_2d_wrist_contact"], type=pa.bool_())]
        + [pa.array(np.array(cols[c], dtype=np.float32), type=pa.float32())
           for c in B3D_COLS + N3D_COLS],
        schema=FEATURES_SCHEMA,
    )
    pq.write_table(feat_tbl, out_features)
    log(f"[write] {out_features} ({n_rows_features} rows)")

    # ---------------- feature coverage ----------------
    feature_coverage = {}
    for cname in B3D_COLS + N3D_COLS:
        v = np.array(cols[cname], dtype=np.float32).astype(np.float64)
        nf = int(np.isfinite(v).sum())
        feature_coverage[cname] = {"n_finite": nf, "n_rows": int(n_rows_features),
                                   "share": share(nf, n_rows_features)}

    # ---------------- plot ----------------
    plot_ids = [cid for cid in sorted(data)
                if data[cid]["has_body3d"] and data[cid]["contact_frame"] is not None]
    plot_n = None
    if plot_ids:
        plot_n = make_contact_plot(plot_ids, data, d_value, plot_path)
        log(f"[write] {plot_path} ({plot_n} panels of {len(plot_ids)} body3d clips with an anchor)")
    else:
        log("[03] contact_check_plot: 0 body3d clips with an anchor, nothing written")

    # ---------------- body3d coverage block ----------------
    clips_with_b3d = [cid for cid in sorted(data) if data[cid]["has_body3d"]]
    n_clips_total = len(data)
    reps_clips = clips.groupby("rep_id")["clip_id"].apply(lambda s: list(s.astype(str)))
    n_reps_any = 0
    n_reps_all = 0
    for rep_id, cids in reps_clips.items():
        k = sum(1 for cid in cids if cid in set(clips_with_b3d))
        if k > 0:
            n_reps_any += 1
        if k == len(cids):
            n_reps_all += 1
    by_set = {}
    for s in sorted(clips["set"].astype(str).unique().tolist()):
        sub = clips[clips["set"].astype(str) == s]
        w = sum(1 for cid in sub["clip_id"].astype(str) if cid in set(clips_with_b3d))
        tot = int(len(sub))
        by_set[s] = {"with": int(w), "total": tot, "share": share(w, tot)}
    body3d_coverage = {
        "root": None if b3d_root is None else str(b3d_root),
        "candidates_tried": b3d_tried,
        "keypoint_names_source": kp_names_source,
        "n_clips_with_body3d": int(len(clips_with_b3d)),
        "n_clips_total": int(n_clips_total),
        "share_clips_with_body3d": share(len(clips_with_b3d), n_clips_total),
        "by_set": by_set,
        "n_reps_with_any_body3d": int(n_reps_any),
        "n_reps_total": int(len(reps)),
        "n_reps_all_clips_body3d": int(n_reps_all),
        "clips_with_body3d": clips_with_b3d,
        "n_body3d_frames_missing_on_grid": int(sum(data[c]["b3d_missing_grid"] for c in data)),
        "n_body3d_frames_outside_grid": int(sum(data[c]["b3d_outside_grid"] for c in data)),
    }

    # ---------------- inputs block ----------------
    cf = clips["contact_frame"].astype(float)
    cf_by_set = {}
    for s in sorted(clips["set"].astype(str).unique().tolist()):
        sub = clips[clips["set"].astype(str) == s]
        cf_by_set[s] = {"with": int(sub["contact_frame"].notna().sum()), "total": int(len(sub))}
    inputs = {
        "n_clips": int(len(clips)),
        "n_reps": int(len(reps)),
        "clean_trajectories_rows": clean_rows,
        "clips_with_contact_frame": int(cf.notna().sum()),
        "clips_with_contact_frame_by_set": cf_by_set,
        "cutoff_hz_used": float(cutoff_hz),
        "cutoff_source": cutoff_source,
    }

    # ---------------- numbers.json ----------------
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = None
    meta = {
        "generated_by": "src/03_features.py",
        "seed": SEED,
        "git_commit": None if no_stamp else git_commit,
        "generated_at_utc": None if no_stamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    defs = definitions(cutoff_source)

    b3d_finite_rows = int(sum(1 for v in cols["b3d_elbow_angle_left"] if np.isfinite(v)))
    n3d_finite_rows = int(sum(1 for v in cols["n3d_elbow_angle_left"] if np.isfinite(v)))

    qc_notes = []
    qc_notes.append(
        f"body3d coverage: {len(clips_with_b3d)}/{n_clips_total} clips have a body3d npz "
        f"(share {share(len(clips_with_b3d), n_clips_total)}); root {body3d_coverage['root']}; "
        f"by set " + ", ".join(f"{s} {v['with']}/{v['total']}" for s, v in sorted(by_set.items())) +
        f"; reps with any body3d {n_reps_any}/{len(reps)}; reps with all clips body3d {n_reps_all}/{len(reps)}; "
        f"keypoint names source {kp_names_source}; grid frames missing {body3d_coverage['n_body3d_frames_missing_on_grid']}, "
        f"npz frames outside grid {body3d_coverage['n_body3d_frames_outside_grid']}.")
    qc_notes.append(
        f"anchor: {n_clips_total} clips total; metadata {n_metadata}/{n_clips_total} (supplied "
        f"contact_frame); pose_body3d {n_pose_body3d}/{n_clips_total}; none {n_none}/{n_clips_total}; "
        f"clips without an anchor {len(clips_no_anchor)}.")
    qc_notes.append(
        f"d rule: d = {d_value} m = 5th percentile (linear) of pooled delta_clip over "
        f"{delta_n_frames} finite frames of {len(clips_with_b3d)} body3d clips; quantiles "
        f"{delta_q}; pose detector detected {pose_n} of {len(clips_with_b3d)} body3d clips, none {pose_none}.")
    qc_notes.append(
        f"anchor agreement (pose - supplied, frames): n_compared {agree['n_compared']}; median signed "
        f"{agree['median_signed_diff_frames']}; median abs {agree['median_abs_diff_frames']}; "
        f"within 5 frames {agree['share_within_5_frames']} (n={agree['n_compared']}), within 15 frames "
        f"{agree['share_within_15_frames']} (n={agree['n_compared']}); pose earlier "
        f"{agree['share_pose_earlier']}, later {agree['share_pose_later']}.")
    qc_notes.append(
        f"window/bins: clips with bins {n_clips_with_bins}/{n_clips_total}; clips with an empty window "
        f"{n_clips_window_empty}; rows {n_rows_features}; bins (distinct clip x bin) {n_bins_total}; "
        f"bins per clip min/median/max "
        f"{min(bins_per_clip) if bins_per_clip else None}/"
        f"{float(np.median(bins_per_clip)) if bins_per_clip else None}/"
        f"{max(bins_per_clip) if bins_per_clip else None}; frames per bin min/median/max "
        f"{min(frames_per_bin) if frames_per_bin else None}/"
        f"{float(np.median(frames_per_bin)) if frames_per_bin else None}/"
        f"{max(frames_per_bin) if frames_per_bin else None}; rows with body3d {n_rows_body3d}/"
        f"{n_rows_features} (share {share(n_rows_body3d, n_rows_features)}). Bin index range "
        f"{min(int(k) for k in bins_by_index) if bins_by_index else None}.."
        f"{max(int(k) for k in bins_by_index) if bins_by_index else None} over "
        f"{len(bins_by_index)} distinct bin indices; n_bins_by_index counts distinct (clip, bin) at "
        f"each index. No minimum-frames gate: a 1-frame bin is kept.")
    qc_notes.append(
        f"feature coverage: b3d block finite rows {b3d_finite_rows}/{n_rows_features} for "
        f"b3d_elbow_angle_left (rows with body3d {n_rows_body3d}); n3d block finite rows "
        f"{n3d_finite_rows}/{n_rows_features} for n3d_elbow_angle_left. All 38 feature columns are "
        f"reported in feature_coverage with n_finite, n_rows and share.")
    qc_notes.append(
        f"body3d smoothing: cutoff {cutoff_hz} Hz ({cutoff_source}); series total "
        f"{skip_counter[0] * 0 + n_body3d * 2 * (len(b3d_names) if b3d_names else 0) * 3} "
        f"(n clips with body3d {n_body3d} x 2 players x {len(b3d_names) if b3d_names else 0} "
        f"keypoints x 3 coordinates); skipped short (< {MIN_FRAMES_TO_FILTER} finite frames) "
        f"{skip_counter[0]}.")
    qc_notes.append(
        f"identity check: {id_clips}/{n_body3d} body3d clips compared on {id_points} point-frame "
        f"pairs (nose, left/right shoulder, left/right hip); median pixel error direct "
        f"{float(np.median(id_direct)) if id_direct else None}, swapped "
        f"{float(np.median(id_swapped)) if id_swapped else None}; direct closer in {id_closer}/{id_clips} "
        f"clips (share {share(id_closer, id_clips)}). Diagnostic only, no gate.")
    qc_notes.append(
        f"outcomes: {len(outcome_rows)} clips in the outcomes table (body3d + anchor + non-empty "
        f"window); degenerate rush axis {n_degenerate_axis}/{len(outcome_rows)}; sep_threshold_m "
        f"{sep_threshold} = q75 of pooled sep over {int(pooled_sep.size)} window frames.")
    qc_notes.append(
        "objective outcomes vs grades: " + "; ".join(
            f"{name} win_ol n={agreement[name]['win_ol']['n']} n_pos={agreement[name]['win_ol']['n_label_positive']} "
            f"auc={agreement[name]['win_ol'].get('auc')} reason={agreement[name]['win_ol'].get('reason')}"
            for name in ("pair_displacement_m", "rusher_passing_m", "time_to_separation_s")
        ) + "; rusher_passed win_ol " + str(agreement["rusher_passed"]["win_ol"]) +
        ". Labels PROVISIONAL_P1_v1 (provisional); reported, not used to tune anything.")
    if plot_ids:
        qc_notes.append(
            f"contact_check_plot.png: {plot_n} panels of {len(plot_ids)} body3d clips with an anchor "
            f"(np.random.default_rng(42).choice over sorted clip ids, size min(25, n)); delta_clip(t) "
            "with horizontal d and vertical supplied/pose-detected contact lines.")
    else:
        qc_notes.append("contact_check_plot.png: 0 body3d clips with an anchor; nothing written.")
    qc_notes.append(
        "No z-scoring in Phase 2: features.parquet holds raw unscaled features; z-scorers are fitted "
        "per role inside training folds only in later phases; 03 writes no scaler or fitted statistic.")
    qc_notes.append(
        "seed=42; randomness is used only for the contact-check plot panel choice. Row order: "
        "clip_id asc, player asc (defense before offense), bin_index asc; arithmetic is deterministic "
        "float64 with float32 output.")
    qc_notes.append(
        "b3d depth/size come from one camera and a guessed lens (README): absolute metre scale is "
        "approximate; features lean on ratios and per-player normalisation and outcomes report metres "
        "as-is. [CHECK]")

    features_block = {
        "meta": meta,
        "definition": defs,
        "inputs": inputs,
        "body3d_coverage": body3d_coverage,
        "anchor": {
            "n_clips_total": int(n_clips_total),
            "n_metadata": int(n_metadata),
            "n_pose_body3d": int(n_pose_body3d),
            "n_none": int(n_none),
            "by_set": by_set_anchor,
            "clips_no_anchor": sorted(clips_no_anchor),
            "d_value": d_value,
            "delta_n_frames": int(delta_n_frames),
            "delta_quantiles": delta_q,
            "pose_detection": {"n_detected": int(pose_n), "n_none": int(pose_none)},
            "agreement": agree,
        },
        "window_bins": {
            "n_clips_with_bins": int(n_clips_with_bins),
            "n_clips_window_empty": int(n_clips_window_empty),
            "n_rows_features": int(n_rows_features),
            "n_bins_total": int(n_bins_total),
            "bins_per_clip": {
                "min": int(min(bins_per_clip)) if bins_per_clip else None,
                "median": float(np.median(bins_per_clip)) if bins_per_clip else None,
                "max": int(max(bins_per_clip)) if bins_per_clip else None,
            },
            "n_frames_per_bin": {
                "min": int(min(frames_per_bin)) if frames_per_bin else None,
                "median": float(np.median(frames_per_bin)) if frames_per_bin else None,
                "max": int(max(frames_per_bin)) if frames_per_bin else None,
            },
            "n_bins_by_index": {k: bins_by_index[k] for k in sorted(bins_by_index, key=int)},
            "n_rows_body3d": int(n_rows_body3d),
            "share_rows_body3d": share(n_rows_body3d, n_rows_features),
        },
        "feature_coverage": feature_coverage,
        "smoothing_body3d": {
            "cutoff_hz": float(cutoff_hz),
            "n_series_total": int(n_body3d * 2 * (len(b3d_names) if b3d_names else 0) * 3),
            "n_series_skipped_short": int(skip_counter[0]),
        },
        "identity_check": {
            "n_clips": int(id_clips),
            "n_points_compared": int(id_points),
            "median_px_error_direct": float(np.median(id_direct)) if id_direct else None,
            "median_px_error_swapped": float(np.median(id_swapped)) if id_swapped else None,
            "share_clips_direct_closer": share(id_closer, id_clips),
        },
        "outcomes": {
            "n_clips_outcomes": int(len(outcome_rows)),
            "n_degenerate_axis": int(n_degenerate_axis),
            "sep_threshold_m": sep_threshold,
            "pair_displacement_m": dist_summary(_vals("pair_displacement_m")),
            "rusher_passing_m": dist_summary(
                _vals("rusher_passing_m"),
                extra={"share_passed": share(int(sum(1 for r in outcome_rows if r["rusher_passed"])),
                                             int(sum(1 for r in outcome_rows if r["rusher_passed"] is not None)))}),
            "time_to_separation_s": {
                "n_defined": int(np.isfinite(_vals("time_to_separation_s")).sum()),
                "n_censored": int(sum(1 for r in outcome_rows if r["separation_censored"])),
                "median": (float(np.median(_vals("time_to_separation_s")[
                    np.isfinite(_vals("time_to_separation_s"))]))
                    if np.isfinite(_vals("time_to_separation_s")).any() else None),
            },
            "agreement": agreement,
        },
        "qc_notes": qc_notes,
    }

    # keep non-finite floats out, round to 6 dp
    features_block = jsonable(features_block)

    existing = {}
    if num_path.exists():
        try:
            existing = json.loads(num_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
    new_obj = dict(existing)
    new_obj["population"] = population
    new_obj["features"] = features_block
    num_path.parent.mkdir(parents=True, exist_ok=True)
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    log(f"[write] {num_path}")

    # ---------------- feature_definitions.md ----------------
    write_feature_definitions(md_path, features_block["meta"], cutoff_hz, cutoff_source, defs,
                              features_block["feature_coverage"], d_value, population=population)
    log(f"[write] {md_path}")

    log(f"[03] rows: features={n_rows_features} outcomes={len(outcome_rows)} "
        f"clips_with_bins={n_clips_with_bins}/{n_clips_total} body3d_clips={len(clips_with_b3d)}/"
        f"{n_clips_total}")
    log(f"[done] elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()
