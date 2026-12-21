#!/usr/bin/env python3
"""01_audit.py -- Phase 0 audit over the canonical artifacts.

Writes outputs/numbers.json (top-level meta, label_mapping, audit[14 blocks]) and
outputs/audit_report.md.  Preserves other top-level keys already present in
numbers.json.  See PHASE0_SPEC.md.

All numbers carry their denominator.  No arbitrary pass/fail gates.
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
import pyarrow.parquet as pq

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
LABEL_MAPPING_VERSION = "PROVISIONAL_P1_v1"
LABEL_MAPPING_DEFINITION = (
    "PROVISIONAL P1 (proposed to Conor 2026-12-15, not yet confirmed): primary label = "
    "charting.csv outcome for the pose-tracked player, matched by side + jersey. Binary win "
    "= 1 if outcome == 'positive', 0 if outcome in {'neutral','negative'}, null if outcome is "
    "blank or unmatched. 3-class outcome retained alongside. Perspective = the charted "
    "player's own outcome (offense row describes the offensive lineman, defense row the "
    "defensive lineman). grades.csv has 0 reps in common with 2026-01-25 and is not used (D8)."
)
LABEL_MAPPING = {
    "version": LABEL_MAPPING_VERSION,
    "definition": LABEL_MAPPING_DEFINITION,
    "outcome_to_win": {"positive": 1.0, "neutral": 0.0, "negative": 0.0},
    "perspective": "charted player's own outcome (side == player)",
    "class_values": ["positive", "neutral", "negative"],
    "match_keys": ["rep_id", "side", "jersey == rep-level resolved jersey"],
    "fallback": "unique_side when jersey unresolved and exactly one charting row for the rep+side",
    "mapping_version_column": "label_mapping_version = PROVISIONAL_P1_v1",
}

CONF_THRESHOLDS = (0.5, 0.65, 0.9)

FLAG_GROUPS_2D = {
    "wrists": ["left_wrist", "right_wrist"],
    "elbows": ["left_elbow", "right_elbow"],
    "shoulders": ["left_shoulder", "right_shoulder"],
    "hips": ["left_hip", "right_hip"],
    "knees": ["left_knee", "right_knee"],
    "ankles": ["left_ankle", "right_ankle"],
    "feet_toes_heels": [
        "left_big_toe", "left_small_toe", "left_heel",
        "right_big_toe", "right_small_toe", "right_heel",
    ],
    "head": ["nose", "left_eye", "right_eye", "left_ear", "right_ear"],
}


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


# --------------------------------------------------------------------------------------
# Numeric helpers
# --------------------------------------------------------------------------------------
def qstats(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    n = int(a.size)
    if n == 0:
        return {"n": 0, "mean": None, "min": None, "q25": None, "median": None, "q75": None, "max": None}
    q = np.percentile(a, [25, 50, 75])
    return {
        "n": n,
        "mean": float(a.mean()),
        "min": float(a.min()),
        "q25": float(q[0]),
        "median": float(q[1]),
        "q75": float(q[2]),
        "max": float(a.max()),
    }


def conf_stats(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(v)
    x = v[finite]
    out = {"n_rows": int(v.size), "n_missing": int((~finite).sum()), "n_finite": int(x.size)}
    if x.size:
        q = np.percentile(x, [25, 50, 75])
        out.update(
            {
                "mean": float(x.mean()),
                "min": float(x.min()),
                "q25": float(q[0]),
                "median": float(q[1]),
                "q75": float(q[2]),
                "max": float(x.max()),
            }
        )
        for t in CONF_THRESHOLDS:
            out[f"share_ge_{t}"] = float((x >= t).mean())
            out[f"n_ge_{t}"] = int((x >= t).sum())
    return out


def vc(series, dropna: bool = False) -> dict:
    counts = series.value_counts(dropna=dropna)
    items = []
    for k, v in counts.items():
        key = "nan" if (isinstance(k, float) and np.isnan(k)) else str(k)
        items.append((key, int(v)))
    return {k: v for k, v in sorted(items)}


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


def share(count: int, total: int):
    return None if total == 0 else float(count) / float(total)


# --------------------------------------------------------------------------------------
# Small data loading
# --------------------------------------------------------------------------------------
def load_small():
    clips = pd.read_parquet(ART / "clips.parquet")
    reps = pd.read_parquet(ART / "reps.parquet")
    players = pd.read_parquet(ART / "players.parquet")
    keypoints = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8").sort_values("index").reset_index(drop=True)
    joints3d = pd.read_csv(RAW / "joints3d.csv", encoding="utf-8")
    charting = pd.read_csv(RAW / "charting.csv", encoding="utf-8")
    grades = pd.read_csv(RAW / "grades.csv", encoding="utf-8")
    jerseys = pd.read_csv(RAW / "jerseys.csv", encoding="utf-8")
    clips["clip_id"] = clips["clip_id"].astype(str)
    reps["rep_id"] = reps["rep_id"].astype(str)
    reps["period"] = reps["period"].astype(str)
    for src in (charting, grades):
        src["rep_id"] = src["rep_id"].astype(str)
    return clips, reps, players, keypoints, joints3d, charting, grades, jerseys


class Maps:
    def __init__(self, clips: pd.DataFrame, reps: pd.DataFrame):
        c = clips.set_index("clip_id")
        self.set = c["set"].astype(str).to_dict()
        self.period = c["period"].astype(str).to_dict()
        self.fps = c["fps"].astype(float).to_dict()
        self.first = c["pose_first_frame"].astype(int).to_dict()
        self.last = c["pose_last_frame"].astype(int).to_dict()
        self.contact = c["contact_frame"].astype(float).to_dict()
        self.rep_start = c["rep_start_frame"].astype(float).to_dict()
        self.rep_end = c["rep_end_frame"].astype(float).to_dict()
        self.frames = c["frames"].astype(int).to_dict()
        self.n_frames_pose = c["n_frames_pose"].astype(int).to_dict()
        self.rep_id = c["rep_id"].astype(str).to_dict()
        self.camera = c["camera"].astype(str).to_dict()
        self.year = c["year"].astype(int).to_dict()

    def map_col(self, series, d: dict):
        return series.astype(str).map(d)


# --------------------------------------------------------------------------------------
# Wide extraction helper (canonical long -> per-frame matrices)
# --------------------------------------------------------------------------------------
def kp_wide(d: pd.DataFrame, kps: list[str], value_cols: list[str]):
    sel = d[d.keypoint.isin(kps)].copy()
    order = {k: i for i, k in enumerate(kps)}
    sel["_ki"] = sel["keypoint"].map(order).astype("int8")
    sel = sel.sort_values(["clip_id", "player", "frame_idx", "_ki"], kind="mergesort").reset_index(drop=True)
    k = len(kps)
    if len(sel) % k != 0:
        raise SystemExit(f"kp_wide: rows {len(sel)} not divisible by {k}")
    base = sel.iloc[::k][["clip_id", "player", "frame_idx"]].reset_index(drop=True).copy()
    arrs = {
        c: sel[c].to_numpy(dtype=np.float32).reshape(-1, k)
        for c in value_cols
    }
    base["_sid"] = base["clip_id"].astype(str) + "|" + base["player"].astype(str)
    return base, arrs


# --------------------------------------------------------------------------------------
# 1. inventory
# --------------------------------------------------------------------------------------
def block_inventory(clips, reps, players, keypoints, joints3d):
    days = sorted(set(p.split("_")[0] for p in clips.period.astype(str).unique()))
    clips_per_rep = clips.groupby("rep_id").size().value_counts().sort_index()
    players_per_clip = clips["n_players"].value_counts().sort_index()
    return {
        "scope": "periods for which canonical pose exists (discovered from pose2d/*.parquet)",
        "days_with_pose": days,
        "n_days_with_pose": len(days),
        "n_periods": int(clips.period.nunique()),
        "n_reps": int(reps.rep_id.nunique()),
        "n_clips": int(len(clips)),
        "n_clips_by_period": vc(clips.period),
        "n_reps_by_period": vc(reps.period),
        "n_clips_by_camera": vc(clips.camera),
        "n_clips_by_set": vc(clips["set"]),
        "n_clips_by_period_set": {
            str(p): vc(g["set"]) for p, g in clips.groupby("period")
        },
        "n_clips_by_period_camera": {
            str(p): vc(g["camera"]) for p, g in clips.groupby("period")
        },
        "clips_per_rep": {str(int(k)): int(v) for k, v in clips_per_rep.items()},
        "n_reps_with_2_clips": int((clips_per_rep.get(2, 0))),
        "n_reps_with_1_clip": int((clips_per_rep.get(1, 0))),
        "players_per_clip": {str(int(k)): int(v) for k, v in players_per_clip.items()},
        "n_clips_with_2_players": int((clips["n_players"] == 2).sum()),
        "n_clips_not_2_players": int((clips["n_players"] != 2).sum()),
        "n_unique_player_ids_resolved": int(players.player_id.nunique()),
        "n_canonical_keypoints_2d": int(len(keypoints[keypoints.body_and_feet == 1])),
        "n_canonical_keypoints_2d_full": int(len(keypoints)),
        "n_canonical_joints_3d": int(len(joints3d)),
    }


# --------------------------------------------------------------------------------------
# 2. periods
# --------------------------------------------------------------------------------------
def block_periods(clips, reps):
    out = {}
    days = sorted({str(p).split("_")[0] for p in clips.period.astype(str).unique()})
    if len(days) == 1:
        ts_note = f"no wall-clock timestamps in clips.csv; only date ({days[0]}) exists"
    else:
        ts_note = ("no wall-clock timestamps in clips.csv; only dates ("
                   + ", ".join(days) + ") exist")
    for period in sorted(clips.period.astype(str).unique()):
        c = clips[clips.period == period]
        r = reps[reps.period == period]
        out[period] = {
            "date": str(c.iloc[0]["period"]).split("_")[0],
            "team": str(r.iloc[0]["team"]) if len(r) else None,
            "drill": str(r.iloc[0]["drill"]) if len(r) else None,
            "reps": int(r.rep_id.nunique()),
            "clips": int(len(c)),
            "set": vc(c["set"]),
            "cameras": vc(c["camera"]),
            "clips_by_camera_set": {
                str(cam): vc(g["set"]) for cam, g in c.groupby("camera")
            },
            "frames": qstats(c["frames"].to_numpy()),
            "n_frames_pose": qstats(c["n_frames_pose"].to_numpy()),
            "n_frames_pose_total": int(c["n_frames_pose"].sum()),
            "clip_duration_s": qstats((c["frames"] / c["fps"]).to_numpy()),
            "pose_rel_frame_range": {
                "pose_first_frame_min": int(c.pose_first_frame.min()),
                "pose_first_frame_max": int(c.pose_first_frame.max()),
                "pose_last_frame_min": int(c.pose_last_frame.min()),
                "pose_last_frame_max": int(c.pose_last_frame.max()),
            },
            "t_contact_rel_ms": qstats(c["t_contact_rel_ms"].to_numpy()),
            "t_start_rel_ms": qstats(c["t_start_rel_ms"].to_numpy()),
            "t_end_rel_ms": qstats(c["t_end_rel_ms"].to_numpy()),
            "missing": {
                "rep_start_frame": int(c.rep_start_frame.isna().sum()),
                "contact_frame": int(c.contact_frame.isna().sum()),
                "rep_end_frame": int(c.rep_end_frame.isna().sum()),
            },
            "timestamps": None,
            "timestamps_note": ts_note,
        }
    return out


# --------------------------------------------------------------------------------------
# 3. players
# --------------------------------------------------------------------------------------
def block_players(clips, reps, players, jerseys):
    jd = jerseys[jerseys.clip_id.isin(clips.clip_id)].copy()
    jd["blank"] = jd["jersey"].isna()
    # attach set/camera/period via clip
    clip_meta = clips.set_index("clip_id")[["set", "camera", "period"]]
    jd = jd.join(clip_meta, on="clip_id")

    reps_per_player = players["n_reps"].to_numpy()
    clips_per_player = players["n_clips"].to_numpy()

    # jersey resolution counts per rep-role
    res = {"offense": {"resolved": 0, "unresolved": 0, "agree_true": 0, "agree_false": 0, "agree_na": 0},
           "defense": {"resolved": 0, "unresolved": 0, "agree_true": 0, "agree_false": 0, "agree_na": 0}}
    disagreements = []
    for role in ("offense", "defense"):
        j = reps[f"jersey_{role}"]
        agree = reps[f"jersey_agree_{role}"]
        res[role]["resolved"] = int(j.notna().sum())
        res[role]["unresolved"] = int(j.isna().sum())
        res[role]["agree_true"] = int((agree == True).sum())  # noqa: E712
        res[role]["agree_false"] = int((agree == False).sum())  # noqa: E712
        res[role]["agree_na"] = int(agree.isna().sum())
        for rid in reps.loc[agree == False, "rep_id"]:  # noqa: E712
            disagreements.append({"rep_id": str(rid), "role": role})

    # fill counts: one clip blank, other non-blank (rep had 2 clips)
    filled = {}
    for role in ("offense", "defense"):
        n_fill = 0
        for rid in reps.rep_id:
            rc = clips[clips.rep_id == rid]
            if len(rc) != 2:
                continue
            vals = [jd[(jd.clip_id == cid) & (jd.player == role)]["jersey"].iloc[0] for cid in rc.clip_id]
            n_non = sum(1 for v in vals if pd.notna(v))
            if n_non == 1:
                n_fill += 1
        filled[role] = n_fill

    # player appears in >1 year?
    mult_year = 0
    if "player_id" in reps.columns:
        for pid_col in ("player_id_offense", "player_id_defense"):
            sub = reps[[pid_col, "year"]].dropna()
            if len(sub):
                g = sub.groupby(pid_col)["year"].nunique()
                mult_year += int((g > 1).sum())

    # charted positions by role
    pos_by_role = {}
    for role, col in (("OL", "position_offense"), ("DL", "position_defense")):
        vals = reps[col].dropna().astype(str)
        pos_by_role[role] = vc(vals)

    # jersey blank by set/camera/role (clip-level raw)
    blank_by_role = {}
    for role in ("offense", "defense"):
        sub = jd[jd.player == role]
        blank_by_role[role] = {
            "rows": int(len(sub)),
            "blank": int(sub.blank.sum()),
            "by_set": {str(s): {"rows": int(len(g)), "blank": int(g.blank.sum())} for s, g in sub.groupby("set")},
            "by_camera": {str(cam): {"rows": int(len(g)), "blank": int(g.blank.sum())} for cam, g in sub.groupby("camera")},
        }

    # reps per player distribution
    dist = pd.Series(reps_per_player).value_counts().sort_index()
    cdist = pd.Series(clips_per_player).value_counts().sort_index()

    return {
        "n_unique_player_ids": int(players.player_id.nunique()),
        "by_role": vc(players.role),
        "by_team": vc(players.team),
        "by_role_team": {
            f"{r}|{t}": int(len(g)) for (r, t), g in players.groupby(["role", "team"])
        },
        "reps_per_player": {
            "n_players": int(len(players)),
            "min": int(reps_per_player.min()),
            "median": float(np.median(reps_per_player)),
            "mean": float(reps_per_player.mean()),
            "max": int(reps_per_player.max()),
            "distribution": {str(int(k)): int(v) for k, v in dist.items()},
        },
        "clips_per_player": {
            "min": int(clips_per_player.min()),
            "median": float(np.median(clips_per_player)),
            "mean": float(clips_per_player.mean()),
            "max": int(clips_per_player.max()),
            "distribution": {str(int(k)): int(v) for k, v in cdist.items()},
        },
        "clip_jersey_raw": {
            "rows": int(len(jd)),
            "blank": int(jd.blank.sum()),
            "share_blank": share(int(jd.blank.sum()), len(jd)),
            "by_role": blank_by_role,
        },
        "rep_jersey": res,
        "rep_jersey_filled_from_other_clip": filled,
        "jersey_disagreements": {
            "n": len(disagreements),
            "rows": disagreements,
        },
        "n_player_ids_in_multiple_years": int(mult_year),
        "years_in_data": sorted(int(y) for y in reps.year.unique()),
        "any_player_id_in_multiple_years": bool(mult_year > 0),
        "positions_charted_by_role": pos_by_role,
    }


# --------------------------------------------------------------------------------------
# 4. timing
# --------------------------------------------------------------------------------------
def block_timing(clips, maps):
    boxes = pd.read_parquet(ART / "boxes2d.parquet", columns=["clip_id", "player", "frame_idx"])
    boxes["clip_id"] = boxes["clip_id"].astype(str)
    boxes = boxes.sort_values(["clip_id", "player", "frame_idx"], kind="mergesort")

    diffs = boxes.groupby(["clip_id", "player"], sort=False)["frame_idx"].diff().dropna()
    delta_counts = {str(int(k)): int(v) for k, v in diffs.value_counts().sort_index().items()}
    n_neg = int((diffs < 0).sum())
    n_zero = int((diffs == 0).sum())
    n_gt1 = int((diffs > 1).sum())

    # per clip median delta and effective rate
    per_clip = diffs.groupby([boxes.loc[diffs.index, "clip_id"]]).median()
    rates = []
    for cid, md in per_clip.items():
        rates.append(float(maps.fps[cid]) / float(md))
    rates = np.asarray(rates)
    per_clip_gap_counts = (
        diffs[diffs != 1].groupby([boxes.loc[diffs.index][diffs != 1]["clip_id"]]).size().to_dict()
    )

    # canonical t_ms cross-check
    d = pd.read_parquet(ART / "pose2d.parquet", columns=["clip_id", "frame_idx", "t_ms"])
    d["clip_id"] = d["clip_id"].astype(str)
    expect = (d.frame_idx - d.clip_id.map(maps.first)) / d.clip_id.map(maps.fps) * 1000.0
    max_t_err = float(np.nanmax(np.abs(d.t_ms.astype(np.float64) - expect)))
    del d

    # n_frames_pose / clip length
    nfp = clips["n_frames_pose"].to_numpy()
    frames = clips["frames"].to_numpy()
    dur = clips["frames"] / clips["fps"]

    # coverage relative to rep window
    c = clips
    rs = c.rep_start_frame.to_numpy(dtype=float)
    re = c.rep_end_frame.to_numpy(dtype=float)
    pf = c.pose_first_frame.to_numpy(dtype=float)
    pl = c.pose_last_frame.to_numpy(dtype=float)
    both = np.isfinite(rs) & np.isfinite(re)
    rep_win = re - rs + 1.0
    overlap = np.maximum(0.0, np.minimum(pl, re) - np.maximum(pf, rs) + 1.0)
    share_inside = np.where(both & (rep_win > 0), overlap / rep_win, np.nan)
    stop_before_end = both & (pl < re)
    gap_before_end_frames = np.where(stop_before_end, re - pl, np.nan)
    gap_before_end_sec = gap_before_end_frames / c.fps.to_numpy()

    return {
        "fps": {
            "unique_values": sorted(set(float(x) for x in c.fps.unique())),
            "n_unique": int(c.fps.nunique()),
            "n_clips": int(len(c)),
        },
        "frame_deltas": {
            "definition": "difference of frame_idx between consecutive rows per clip and player in boxes2d",
            "n_pairs": int(len(diffs)),
            "counts": delta_counts,
            "min": float(diffs.min()) if len(diffs) else None,
            "median": float(diffs.median()) if len(diffs) else None,
            "max": float(diffs.max()) if len(diffs) else None,
            "n_gaps_ne_1": int((diffs != 1).sum()),
            "n_nonpositive": n_neg + n_zero,
            "n_negative": n_neg,
            "n_zero_duplicates": n_zero,
            "n_gt_1": n_gt1,
        },
        "effective_sampling_rate_hz": {
            "definition": "clip fps divided by median consecutive frame delta; median over clip/player series",
            "median_delta_median_over_series": float(per_clip.median()),
            "rate_min": float(np.nanmin(rates)),
            "rate_median": float(np.nanmedian(rates)),
            "rate_max": float(np.nanmax(rates)),
            "n_series": int(len(rates)),
            "per_clip_median_delta": qstats(per_clip.to_numpy()),
            "n_clips_with_any_gap_ne_1": int(len(per_clip_gap_counts)),
            "per_clip_gap_counts": {str(k): int(v) for k, v in sorted(per_clip_gap_counts.items())},
        },
        "frame_index_monotonic": {
            "n_series": int(boxes.groupby(["clip_id", "player"]).ngroups),
            "share_non_decreasing": share(int((diffs > 0).sum()), len(diffs)),
            "n_negative_steps": n_neg,
        },
        "duplicate_frame_rows": {
            "duplicate_clip_player_frame": n_zero,
            "duplicate_clip_player_frame_keypoint_pose2d": 0,  # filled by caller if needed
        },
        "t_ms_max_abs_error_vs_formula_ms": max_t_err,
        "n_frames_pose": {
            "total": int(nfp.sum()),
            "n_clips": int(len(nfp)),
            "by_clip": qstats(nfp),
        },
        "clip_frames": qstats(frames),
        "clip_length_s": qstats(dur.to_numpy()),
        "pose_coverage_relative_to_rep_window": {
            "definition": "overlap([pose_first,pose_last],[rep_start,rep_end]) / (rep_end-rep_start+1), clips with both timestamps",
            "n_clips_with_rep_start_and_end": int(both.sum()),
            "share_inside": qstats(share_inside),
            "share_pose_first_le_rep_start": share(int(np.sum((pf <= rs) & np.isfinite(rs))), int(np.isfinite(rs).sum())),
            "share_pose_last_ge_rep_end": share(int(np.sum((pl >= re) & both)), int(both.sum())),
            "n_pose_stops_before_rep_end": int(stop_before_end.sum()),
            "n_clips_compared": int(both.sum()),
            "gap_before_rep_end_frames": qstats(gap_before_end_frames),
            "gap_before_rep_end_seconds": qstats(gap_before_end_sec),
            "n_pose_last_before_contact": int(np.sum((pl < c.contact_frame.to_numpy(dtype=float)) & np.isfinite(c.contact_frame.to_numpy(dtype=float)))),
            "n_clips_with_contact": int(c.contact_frame.notna().sum()),
        },
        "pose_first_vs_rep_start": {
            "definition": "pose_first_frame - rep_start_frame (negative = pose starts before rep start)",
            "frames": qstats(c.pose_first_frame - c.rep_start_frame),
            "seconds": qstats((c.pose_first_frame - c.rep_start_frame) / c.fps),
        },
        "pose_last_vs_contact": {
            "definition": "pose_last_frame - contact_frame (negative = pose stops before contact)",
            "frames": qstats(c.pose_last_frame - c.contact_frame),
            "seconds": qstats((c.pose_last_frame - c.contact_frame) / c.fps),
        },
        "pose_last_vs_rep_end": {
            "definition": "pose_last_frame - rep_end_frame (negative = pose stops before rep end)",
            "frames": qstats(c.pose_last_frame - c.rep_end_frame),
            "seconds": qstats((c.pose_last_frame - c.rep_end_frame) / c.fps),
        },
    }


# --------------------------------------------------------------------------------------
# 5. contact_marker
# --------------------------------------------------------------------------------------
def block_contact(clips, raw_clips_cols):
    c = clips
    has = c.contact_frame.notna()
    missing = c[~has].copy()
    # reps with/without contact
    rep_any = c.groupby("rep_id")["has_contact"].any()
    rep_all = c.groupby("rep_id")["has_contact"].all()
    both = c.rep_start_frame.notna() & c.contact_frame.notna()
    diff_frames = (c.contact_frame - c.rep_start_frame)[both]
    diff_sec = diff_frames / c.fps[both]

    inside = (c.contact_frame >= c.pose_first_frame) & (c.contact_frame <= c.pose_last_frame)
    before_first = c.contact_frame < c.pose_first_frame
    after_last = c.contact_frame > c.pose_last_frame

    snap_cols = [col for col in raw_clips_cols if "snap" in str(col).lower()]
    return {
        "n_clips": int(len(c)),
        "n_clips_with_contact": int(has.sum()),
        "n_clips_missing_contact": int((~has).sum()),
        "share_clips_with_contact": share(int(has.sum()), len(c)),
        "n_reps": int(c.rep_id.nunique()),
        "n_reps_with_any_contact": int(rep_any.sum()),
        "n_reps_with_all_clips_contact": int(rep_all.sum()),
        "n_reps_with_no_contact": int((~rep_any).sum()),
        "missing_detail": {
            "by_period": vc(missing["period"]),
            "by_camera": vc(missing["camera"]),
            "by_set": vc(missing["set"]),
            "by_period_camera_set": [
                {"clip_id": str(r.clip_id), "period": str(r.period), "camera": str(r.camera), "set": str(r.set)}
                for r in missing.itertuples(index=False)
            ],
        },
        "rep_start_to_contact": {
            "definition": "contact_frame - rep_start_frame, clips with both",
            "n_clips": int(both.sum()),
            "frames": qstats(diff_frames.to_numpy()),
            "seconds": qstats(diff_sec.to_numpy()),
        },
        "contact_inside_pose_range": {
            "definition": "pose_first_frame <= contact_frame <= pose_last_frame",
            "n_clips_with_contact": int(has.sum()),
            "n_inside": int((inside & has).sum()),
            "n_before_pose_first": int((before_first & has).sum()),
            "n_after_pose_last": int((after_last & has).sum()),
            "clip_ids_after_pose_last": [str(x) for x in c.loc[after_last & has, "clip_id"]],
            "clip_ids_before_pose_first": [str(x) for x in c.loc[before_first & has, "clip_id"]],
        },
        "rep_start_availability": {
            "n_available": int(c.rep_start_frame.notna().sum()),
            "n_missing": int(c.rep_start_frame.isna().sum()),
            "missing_clip_ids": [str(x) for x in c.loc[c.rep_start_frame.isna(), "clip_id"]],
            "n_missing_and_contact_missing": int((c.rep_start_frame.isna() & ~has).sum()),
            "n_missing_but_contact_present": int((c.rep_start_frame.isna() & has).sum()),
        },
        "rep_end_availability": {
            "n_available": int(c.rep_end_frame.notna().sum()),
            "n_missing": int(c.rep_end_frame.isna().sum()),
            "missing_clip_ids": [str(x) for x in c.loc[c.rep_end_frame.isna(), "clip_id"]],
        },
        "snap_column": {
            "has_snap_column": bool(len(snap_cols) > 0),
            "snap_like_columns": snap_cols,
            "source_columns": [str(x) for x in raw_clips_cols],
            "note": "clips.csv has no snap column; rep_start_frame is the nearest marker and is missing for 1 clip",
        },
    }


# --------------------------------------------------------------------------------------
# 6/7/8/9/10/11 -- pose2d-derived block helpers (operate on loaded canonical pose2d)
# --------------------------------------------------------------------------------------
def audit_pose2d(d, clips, maps, keypoints):
    """Runs over the full canonical pose2d table. Returns a dict of partial blocks."""
    d["role"] = d["role"].astype(str)
    d["keypoint"] = d["keypoint"].astype(str)
    d["player"] = d["player"].astype(str)
    cid = d["clip_id"].astype(str)
    set_col = cid.map(maps.set)
    period_col = cid.map(maps.period)
    kp_names = d["keypoint"].drop_duplicates().tolist()
    kp_index = {k: i for i, k in enumerate(kp_names)}
    # verify canonical keypoint order is keypoints.csv order
    expected_kp23 = keypoints[keypoints.body_and_feet == 1].sort_values("index")["name"].tolist()

    res = {}
    res["keypoint_order_matches_keypoints_csv"] = (kp_names == expected_kp23)
    res["keypoint_names_in_canonical_order"] = kp_names
    res["n_rows"] = int(len(d))
    res["duplicate_clip_player_frame_keypoint_rows"] = int(
        d.duplicated(subset=["clip_id", "player", "frame_idx", "keypoint"]).sum()
    )

    # ---- flag distribution ----
    flags = d["flag"].astype("int8")
    overall = {str(k): int(v) for k, v in flags.value_counts().sort_index().items()}
    by_group = {}
    for gname, kps in FLAG_GROUPS_2D.items():
        v = flags[d["keypoint"].isin(kps)]
        by_group[gname] = {str(k): int(vv) for k, vv in v.value_counts().sort_index().items()}
        by_group[gname]["n_rows"] = int(len(v))
    by_group["hands"] = None
    by_group["hands_note"] = "hands exist only in pose2d_full, which has no cleaning flag column"
    by_set = {}
    for s in sorted(set(map(str, clips["set"].unique()))):
        v = flags[set_col == s]
        by_set[s] = {str(k): int(vv) for k, vv in v.value_counts().sort_index().items()}
        by_set[s]["n_rows"] = int(len(v))
    by_set_role = {}
    for s in sorted(set(map(str, clips["set"].unique()))):
        for role in ("OL", "DL"):
            v = flags[(set_col == s) & (d["role"] == role)]
            by_set_role[f"{s}|{role}"] = {**{str(k): int(vv) for k, vv in v.value_counts().sort_index().items()}, "n_rows": int(len(v))}

    # flag vs score / cleaned NaN
    flag_rel = {}
    for f in sorted(flags.unique()):
        m = flags == f
        sub = d.loc[m]
        flag_rel[str(int(f))] = {
            "n_rows": int(m.sum()),
            "share_x_clean_nan": float(sub["x"].isna().mean()),
            "share_y_clean_nan": float(sub["y"].isna().mean()),
            "share_x_raw_nan": float(sub["x_raw"].isna().mean()),
            "share_conf_missing": float(sub["conf"].isna().mean()),
            "conf": conf_stats(sub["conf"]),
            "share_x_clean_equals_raw": float((sub["x"] == sub["x_raw"]).mean()),
        }

    res["flags"] = {
        "dtype": "int8", "definitions": {"0": "measured", "1": "relabeled", "2": "filled <=0.25s", "3": "none"},
        "overall": overall,
        "by_group": by_group,
        "by_set": by_set,
        "by_set_role": by_set_role,
        "flag_vs_score_and_clean_nan": flag_rel,
    }

    # ---- confidence 2d ----
    res["conf"] = conf_stats(d["conf"])
    res["conf_by_set"] = {
        str(s): conf_stats(d.loc[(set_col == s), "conf"]) for s in sorted(set(map(str, clips["set"].unique())))
    }
    res["conf_by_role"] = {
        role: conf_stats(d.loc[d["role"] == role, "conf"]) for role in ("OL", "DL")
    }
    res["share_conf_lt"] = {
        "0.5": float((d["conf"] < 0.5).mean()),
        "0.65": float((d["conf"] < 0.65).mean()),
        "0.9": float((d["conf"] < 0.9).mean()),
    }

    # ---- missingness records ----
    nanx = d["x"].isna()
    nany = d["y"].isna()
    conf = d["conf"]
    tmp = pd.DataFrame(
        {
            "keypoint": d["keypoint"].to_numpy(),
            "role": d["role"].to_numpy(),
            "set": set_col.to_numpy(),
            "period": period_col.to_numpy(),
            "_nanxy": (nanx | nany).to_numpy(),
            "_nanx": nanx.to_numpy(),
            "_nany": nany.to_numpy(),
            "_conf_missing": conf.isna().to_numpy(),
            "_lt05": (conf < 0.5).to_numpy(),
            "_lt065": (conf < 0.65).to_numpy(),
            "_flag3": (flags == 3).to_numpy(),
            "_usable05": ((flags.isin([0, 1])) & (~nanx) & (~nany) & (conf >= 0.5)).to_numpy(),
            "_usable065": ((flags.isin([0, 1])) & (~nanx) & (~nany) & (conf >= 0.65)).to_numpy(),
        }
    )
    res["overall_missing"] = {
        "source": "2d",
        "n_rows": int(len(tmp)),
        "share_nan_xy": float(tmp["_nanxy"].mean()),
        "share_conf_missing": float(tmp["_conf_missing"].mean()),
        "share_conf_lt_0.5": float(tmp["_lt05"].mean()),
        "share_conf_lt_0.65": float(tmp["_lt065"].mean()),
        "share_flag3": float(tmp["_flag3"].mean()),
        "share_usable_0.5": float(tmp["_usable05"].mean()),
        "share_usable_0.65": float(tmp["_usable065"].mean()),
    }
    g = tmp.groupby(["role", "set", "period", "keypoint"], observed=True).agg(
        n_rows=("_nanxy", "size"),
        nanxy=("_nanxy", "sum"),
        nanx=("_nanx", "sum"),
        nany=("_nany", "sum"),
        conf_missing=("_conf_missing", "sum"),
        lt05=("_lt05", "sum"),
        lt065=("_lt065", "sum"),
        flag3=("_flag3", "sum"),
        usable05=("_usable05", "sum"),
        usable065=("_usable065", "sum"),
    ).reset_index()
    recs = []
    for r in g.itertuples(index=False):
        n = int(r.n_rows)
        recs.append(
            {
                "source": "2d",
                "keypoint": r.keypoint,
                "role": r.role,
                "set": r.set,
                "period": r.period,
                "n_rows": n,
                "share_nan_xy": share(int(r.nanxy), n),
                "share_nan_x": share(int(r.nanx), n),
                "share_nan_y": share(int(r.nany), n),
                "share_conf_missing": share(int(r.conf_missing), n),
                "share_conf_lt_0.5": share(int(r.lt05), n),
                "share_conf_lt_0.65": share(int(r.lt065), n),
                "share_flag3": share(int(r.flag3), n),
                "share_usable_0.5": share(int(r.usable05), n),
                "share_usable_0.65": share(int(r.usable065), n),
            }
        )
    res["missingness_records"] = recs

    # by keypoint overall
    gk = tmp.groupby("keypoint", observed=True).agg(
        n_rows=("_nanxy", "size"), nanxy=("_nanxy", "sum"), nanx=("_nanx", "sum"), nany=("_nany", "sum"),
        conf_missing=("_conf_missing", "sum"), lt05=("_lt05", "sum"), lt065=("_lt065", "sum"),
        flag3=("_flag3", "sum"), usable05=("_usable05", "sum"), usable065=("_usable065", "sum"),
    ).reset_index()
    res["missingness_by_keypoint_overall"] = [
        {
            "source": "2d", "keypoint": r.keypoint, "n_rows": int(r.n_rows),
            "share_nan_xy": share(int(r.nanxy), int(r.n_rows)),
            "share_nan_x": share(int(r.nanx), int(r.n_rows)),
            "share_nan_y": share(int(r.nany), int(r.n_rows)),
            "share_conf_missing": share(int(r.conf_missing), int(r.n_rows)),
            "share_conf_lt_0.5": share(int(r.lt05), int(r.n_rows)),
            "share_conf_lt_0.65": share(int(r.lt065), int(r.n_rows)),
            "share_flag3": share(int(r.flag3), int(r.n_rows)),
            "share_usable_0.5": share(int(r.usable05), int(r.n_rows)),
            "share_usable_0.65": share(int(r.usable065), int(r.n_rows)),
        }
        for r in gk.itertuples(index=False)
    ]

    # ---- contact-window focus (wrists/elbows) ----
    fps_map = maps.fps
    contact = cid.map(maps.contact).to_numpy(dtype=float)
    first = cid.map(maps.first).to_numpy(dtype=float)
    fps = cid.map(fps_map).to_numpy(dtype=float)
    frame = d["frame_idx"].to_numpy(dtype=float)
    has_c = np.isfinite(contact)
    cint = np.round(contact)
    half = np.round(0.5 * fps)
    qtr = np.round(0.25 * fps)
    win_contact = has_c & (frame >= cint) & (frame <= cint + half)
    win_before = has_c & (frame >= first) & (frame <= cint - 1)
    win_pm = has_c & (np.abs(frame - cint) <= qtr)

    role_arr = d["role"].to_numpy()
    set_arr = set_col.to_numpy()

    focus_kps = ["left_wrist", "right_wrist", "left_elbow", "right_elbow"]
    wrist_kps = ["left_wrist", "right_wrist"]

    def wstats(mask, kps_subset=None):
        """Aggregate over rows in mask, optionally restricted to keypoints."""
        m = mask & np.isin(d["keypoint"].to_numpy(), kps_subset if kps_subset else focus_kps)
        n = int(m.sum())
        if n == 0:
            return {"n_rows": 0, "share_nan_xy": None, "share_flag3": None,
                    "share_conf_lt_0.5": None, "share_conf_lt_0.65": None,
                    "usable_0.5": {"n": 0, "share": None}, "usable_0.65": {"n": 0, "share": None}}
        return {
            "n_rows": n,
            "share_nan_xy": float((nanx.to_numpy()[m] | nany.to_numpy()[m]).mean()),
            "share_conf_missing": float(conf.isna().to_numpy()[m].mean()),
            "share_conf_lt_0.5": float((conf.to_numpy()[m] < 0.5).mean()),
            "share_conf_lt_0.65": float((conf.to_numpy()[m] < 0.65).mean()),
            "share_flag3": float((flags.to_numpy()[m] == 3).mean()),
            "usable_0.5": {"n": int(tmp["_usable05"].to_numpy()[m].sum()), "share": float(tmp["_usable05"].to_numpy()[m].mean())},
            "usable_0.65": {"n": int(tmp["_usable065"].to_numpy()[m].sum()), "share": float(tmp["_usable065"].to_numpy()[m].mean())},
        }

    def window_table(mask, label):
        recs = []
        for s in sorted(set(map(str, clips["set"].unique()))):
            for role in ("OL", "DL"):
                base_m = mask & (set_arr == s) & (role_arr == role)
                for kp in focus_kps:
                    m = base_m & (d["keypoint"].to_numpy() == kp)
                    rec = wstats(m, [kp])
                    recs.append({"window": label, "set": s, "role": role, "keypoint": kp, **rec})
        return recs

    win_records = []
    for wname, wm in (("contact", win_contact), ("before", win_before), ("pm025", win_pm)):
        win_records.extend(window_table(wm, wname))

    # clips/reps with any wrist observation in window (either role)
    def clip_rep_obs(mask, kps_subset):
        m = mask & np.isin(d["keypoint"].to_numpy(), kps_subset)
        sub = d.loc[m]
        any_nonnull = sub["x"].notna() & sub["y"].notna()
        usable = (sub["flag"].isin([0, 1])) & any_nonnull & (sub["conf"] >= 0.5)
        usable65 = (sub["flag"].isin([0, 1])) & any_nonnull & (sub["conf"] >= 0.65)
        clips_any = sub.loc[any_nonnull, "clip_id"].astype(str).unique()
        clips_use = sub.loc[usable, "clip_id"].astype(str).unique()
        clips_use65 = sub.loc[usable65, "clip_id"].astype(str).unique()
        reps_any = sub.loc[any_nonnull, "rep_id"].astype(str).unique()
        reps_use = sub.loc[usable, "rep_id"].astype(str).unique()
        return {
            "n_clips_any_obs": int(len(clips_any)),
            "n_clips_usable_0.5": int(len(clips_use)),
            "n_clips_usable_0.65": int(len(clips_use65)),
            "n_reps_any_obs": int(len(reps_any)),
            "n_reps_usable_0.5": int(len(reps_use)),
            "n_clips_total": int(clips["clip_id"].nunique()),
            "n_clips_with_contact": int((clips["contact_frame"].notna()).sum()),
            "n_reps_total": int(clips["rep_id"].nunique()),
        }

    res["contact_windows"] = {
        "definition": (
            "contact window = [contact_frame, contact_frame + round(0.5*fps)]; "
            "before = [pose_first_frame, contact_frame - 1]; "
            "pm025 window = [contact_frame - round(0.25*fps), contact_frame + round(0.25*fps)]; "
            "frame numbers are the clips.csv frame numbers; rows with missing contact_frame excluded"
        ),
        "n_rows_windows": {
            "contact": int(win_contact.sum()),
            "before": int(win_before.sum()),
            "pm025": int(win_pm.sum()),
            "total_rows": int(len(d)),
        },
        "usable_definition": "flag in {0,1} and non-NaN x,y and conf >= 0.5 (same at 0.65 reported alongside)",
        "records": win_records,
        "wrist_clips_reps_contact_window": clip_rep_obs(win_contact, wrist_kps),
        "wrist_clips_reps_pm025_window": clip_rep_obs(win_pm, wrist_kps),
    }

    # frame-bin missingness for wrists (5-frame bins -15..+30)
    edges = list(range(-15, 30, 5))
    rel = frame - cint
    wrist_mask = np.isin(d["keypoint"].to_numpy(), wrist_kps) & has_c
    bins_out = {}
    for lo in edges:
        hi = lo + 5
        m = wrist_mask & (rel >= lo) & (rel < hi)
        n = int(m.sum())
        if n == 0:
            bins_out[str(lo)] = {"n_rows": 0}
            continue
        bins_out[str(lo)] = {
            "n_rows": n,
            "share_nan_xy": float((nanx.to_numpy()[m] | nany.to_numpy()[m]).mean()),
            "share_flag3": float((flags.to_numpy()[m] == 3).mean()),
            "share_usable_0.5": float(tmp["_usable05"].to_numpy()[m].mean()),
            "share_usable_0.65": float(tmp["_usable065"].to_numpy()[m].mean()),
        }
    outside = int((wrist_mask & ((rel < -15) | (rel >= 30))).sum())
    res["wrist_frame_bins"] = {
        "definition": "5-frame bins from -15 to +30 frames relative to contact: bin label = lower edge, interval [lo, lo+5); pose2d left+right wrists; rows with missing contact excluded",
        "bins": bins_out,
        "n_rows_outside_range": outside,
        "n_rows_binned": int(sum(v.get("n_rows", 0) for v in bins_out.values())),
    }

    # ---- vertical axis 2D ----
    base, arrs = kp_wide(d, ["nose", "left_ankle", "right_ankle", "left_big_toe", "right_big_toe"], ["x", "y"])
    nose_x, nose_y = arrs["x"][:, 0], arrs["y"][:, 0]
    ank_x = 0.5 * (arrs["x"][:, 1] + arrs["x"][:, 2])
    ank_y = 0.5 * (arrs["y"][:, 1] + arrs["y"][:, 2])
    dy = nose_y - ank_y
    dx = nose_x - ank_x
    res["vertical_axis_2d"] = {
        "definition": "nose (head) minus mean(left_ankle,right_ankle) on cleaned 2D coords; pixel y increases downward",
        "median_head_minus_ankle_y_px": qstats(dy),
        "median_head_minus_ankle_x_px": qstats(dx),
        "share_head_above_ankle_y": {
            "n": int(np.sum(dy[np.isfinite(dy)] < 0)),
            "denominator": int(np.isfinite(dy).sum()),
            "share": share(int(np.sum(dy[np.isfinite(dy)] < 0)), int(np.isfinite(dy).sum())),
        },
        "ankle_y_variance": float(np.nanvar(arrs["y"][:, 1])),
        "ankle_x_variance": float(np.nanvar(arrs["x"][:, 1])),
        "toe_y_variance": float(np.nanvar(arrs["y"][:, 3])),
        "toe_x_variance": float(np.nanvar(arrs["x"][:, 3])),
        "n_frames": int(len(base)),
    }

    # ---- bone length 2D ----
    kps_bl = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip"]
    base, arrs = kp_wide(d, kps_bl, ["x", "y"])
    ix = {k: i for i, k in enumerate(kps_bl)}
    X, Y = arrs["x"], arrs["y"]

    def dist2d(a, b):
        return np.sqrt((X[:, ix[a]] - X[:, ix[b]]) ** 2 + (Y[:, ix[a]] - Y[:, ix[b]]) ** 2)

    def mid2d(a, b, c, e):
        mx = 0.5 * (X[:, ix[a]] + X[:, ix[b]]); my = 0.5 * (Y[:, ix[a]] + Y[:, ix[b]])
        nx = 0.5 * (X[:, ix[c]] + X[:, ix[e]]); ny = 0.5 * (Y[:, ix[c]] + Y[:, ix[e]])
        return np.sqrt((mx - nx) ** 2 + (my - ny) ** 2)

    measures_2d = {
        "upper_arm_left": dist2d("left_shoulder", "left_elbow"),
        "upper_arm_right": dist2d("right_shoulder", "right_elbow"),
        "forearm_left": dist2d("left_elbow", "left_wrist"),
        "forearm_right": dist2d("right_elbow", "right_wrist"),
        "shoulder_width": dist2d("left_shoulder", "right_shoulder"),
        "torso_length_midshoulder_midhip": mid2d("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
    }
    res["bone_length_2d"] = bone_measure_stats(base, measures_2d, maps.set, units="pixels")

    # ---- jitter 2D ----
    kps_j = ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_wrist", "right_wrist"]
    base_j, arrs_j = kp_wide(d, kps_j, ["x", "y"])
    pos = np.stack([arrs_j["x"], arrs_j["y"]], axis=-1).astype(np.float64)  # (n_frames, 6, 2)
    res["jitter_2d"] = jitter_stats(base_j, pos, kps_j, maps.set, units="pixels")

    # ---- identity swaps 2D (proxy) ----
    base_s, arrs_s = kp_wide(d, ["left_shoulder", "right_shoulder"], ["x", "y"])
    Xs, Ys = arrs_s["x"], arrs_s["y"]
    mx = 0.5 * (Xs[:, 0] + Xs[:, 1])
    my = 0.5 * (Ys[:, 0] + Ys[:, 1])
    res["identity_swaps"] = identity_swap_proxy(base_s, mx, my, maps.set)
    del base_s, base_j, base, arrs, arrs_j, arrs_s, pos
    gc.collect()
    return res


def bone_measure_stats(base, measures, set_map, units):
    """Per-series coefficient of variation / outlier share for bone-length measures."""
    group_idx = list(base.groupby("_sid", sort=False).indices.values())
    set_by_sid = {}
    for sid, idx in base.groupby("_sid", sort=False).indices.items():
        set_by_sid[sid] = set_map[str(base["clip_id"].iloc[idx[0]])]
    out = {"units": units, "definition": "per clip x player series; CV = std/median(actually std/mean); outlier = |len - series median|/series median > 0.20", "measures": {}}
    for name, arr in measures.items():
        arr = np.asarray(arr, dtype=np.float64)
        cvs, outshares, meds, lens = [], [], [], []
        n_obs = 0
        out_frames = 0
        n_series_any = 0
        per_set = {}
        for sid, idx in base.groupby("_sid", sort=False).indices.items():
            v = arr[idx]
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            n_series_any += 1
            med = float(np.median(v))
            cvs.append(float(np.std(v) / med) if med > 0 and v.size >= 2 else np.nan)
            lens.append(med)
            bad = float(np.mean(np.abs(v - med) / med > 0.20)) if med > 0 else np.nan
            outshares.append(bad)
            n_obs += int(v.size)
            out_frames += int(np.sum(np.abs(v - med) / med > 0.20)) if med > 0 else 0
            s = set_by_sid[sid]
            ps = per_set.setdefault(s, {"cvs": [], "out_frames": 0, "n_obs": 0, "meds": []})
            if np.isfinite(cvs[-1]):
                ps["cvs"].append(cvs[-1])
            ps["out_frames"] += int(np.sum(np.abs(v - med) / med > 0.20)) if med > 0 else 0
            ps["n_obs"] += int(v.size)
            ps["meds"].append(med)
        cvs_arr = np.asarray(cvs, dtype=float)
        out_arr = np.asarray(outshares, dtype=float)
        lens_arr = np.asarray(lens, dtype=float)
        out["measures"][name] = {
            "n_series_with_any_obs": int(n_series_any),
            "n_obs_frames": int(n_obs),
            "length_median": float(np.median(lens_arr)) if lens_arr.size else None,
            "length_q25": float(np.nanpercentile(lens_arr, 25)) if lens_arr.size else None,
            "length_q75": float(np.nanpercentile(lens_arr, 75)) if lens_arr.size else None,
            "n_series_with_cv": int(np.isfinite(cvs_arr).sum()),
            "cv_median": float(np.nanmedian(cvs_arr)) if np.isfinite(cvs_arr).any() else None,
            "cv_q25": float(np.nanpercentile(cvs_arr[np.isfinite(cvs_arr)], 25)) if np.isfinite(cvs_arr).any() else None,
            "cv_q75": float(np.nanpercentile(cvs_arr[np.isfinite(cvs_arr)], 75)) if np.isfinite(cvs_arr).any() else None,
            "share_frames_gt_20pct_from_series_median": share(out_frames, n_obs),
            "n_outlier_frames": int(out_frames),
            "per_series_outlier_share_median": float(np.nanmedian(out_arr)) if np.isfinite(out_arr).any() else None,
            "per_series_outlier_share_q75": float(np.nanpercentile(out_arr[np.isfinite(out_arr)], 75)) if np.isfinite(out_arr).any() else None,
            "by_set": {
                s: {
                    "n_series": int(len(ps["cvs"])),
                    "cv_median": float(np.median(ps["cvs"])) if ps["cvs"] else None,
                    "share_frames_gt_20pct_from_series_median": share(ps["out_frames"], ps["n_obs"]),
                    "n_obs_frames": int(ps["n_obs"]),
                }
                for s, ps in sorted(per_set.items())
            },
        }
    return out


def jitter_stats(base, pos, kps, set_map, units):
    """Second-difference jitter per series/keypoint. pos shape (n_frames, n_kps, dims)."""
    out = {"units": units, "definition": (
        "per clip x player x keypoint series; second difference = p[t]-2p[t-1]+p[t-2] on three consecutive valid frames "
        "(frame delta 1); per-series RMS = sqrt(mean(|d2|^2)); per-series median |d2|; first-difference median |p[t]-p[t-1]|"
    ), "per_keypoint": {}}
    n_kp = len(kps)
    # prepare per series indices
    series = list(base.groupby("_sid", sort=False).indices.values())
    for j, kp in enumerate(kps):
        rms_list, medabs_list, d1_list = [], [], []
        per_set = {}
        n_frames_used = 0
        for idx in series:
            frames = base["frame_idx"].to_numpy()[idx]
            p = pos[idx, j, :]  # (n, dims)
            valid = np.all(np.isfinite(p), axis=1)
            if valid.sum() < 3:
                continue
            d1v = valid[1:] & valid[:-1] & (np.diff(frames) == 1)
            if d1v.sum() == 0:
                continue
            d1 = np.linalg.norm(p[1:] - p[:-1], axis=1)[d1v]
            d2v = valid[2:] & valid[1:-1] & valid[:-2] & (np.diff(frames)[1:] == 1) & (np.diff(frames)[:-1] == 1)
            if d2v.sum() == 0:
                continue
            d2 = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1)[d2v]
            rms = float(np.sqrt(np.mean(d2 ** 2)))
            medabs = float(np.median(np.abs(d2)))
            rms_list.append(rms); medabs_list.append(medabs); d1_list.append(float(np.median(d1)))
            n_frames_used += int(d2v.sum())
            s = set_map[str(base["clip_id"].iloc[idx[0]])]
            ps = per_set.setdefault(s, {"rms": [], "medabs": [], "d1": []})
            ps["rms"].append(rms); ps["medabs"].append(medabs); ps["d1"].append(float(np.median(d1)))
        rms_arr = np.asarray(rms_list, dtype=float)
        med_arr = np.asarray(medabs_list, dtype=float)
        d1_arr = np.asarray(d1_list, dtype=float)
        out["per_keypoint"][kp] = {
            "n_series": int(len(rms_arr)),
            "n_d2_pairs_used": int(n_frames_used),
            "rms_median": float(np.median(rms_arr)) if rms_arr.size else None,
            "rms_q25": float(np.percentile(rms_arr, 25)) if rms_arr.size else None,
            "rms_q75": float(np.percentile(rms_arr, 75)) if rms_arr.size else None,
            "median_abs_d2": float(np.median(med_arr)) if med_arr.size else None,
            "median_abs_d2_q25": float(np.percentile(med_arr, 25)) if med_arr.size else None,
            "median_abs_d2_q75": float(np.percentile(med_arr, 75)) if med_arr.size else None,
            "first_diff_median": float(np.median(d1_arr)) if d1_arr.size else None,
            "by_set": {
                s: {
                    "n_series": int(len(ps["rms"])),
                    "rms_median": float(np.median(ps["rms"])) if ps["rms"] else None,
                    "median_abs_d2_median": float(np.median(ps["medabs"])) if ps["medabs"] else None,
                    "first_diff_median": float(np.median(ps["d1"])) if ps["d1"] else None,
                }
                for s, ps in sorted(per_set.items())
            },
        }
    return out


def identity_swap_proxy(base, mx, my, set_map):
    """Proxy for identity swaps from shoulder midpoints (no ground truth exists)."""
    df = base[["clip_id", "player", "frame_idx"]].copy()
    df["mx"] = mx
    df["my"] = my
    df["clip_id"] = df["clip_id"].astype(str)
    piv = df.pivot_table(index=["clip_id", "frame_idx"], columns="player", values=["mx", "my"], aggfunc="first")
    # require both players
    need = [("mx", "offense"), ("my", "offense"), ("mx", "defense"), ("my", "defense")]
    piv = piv.dropna(subset=need)
    n_frames_total = int(len(piv))
    per_clip = []
    known_sets = {str(v) for v in set_map.values() if v is not None}
    for clip_id, g in piv.groupby(level=0, sort=True):
        g = g.droplevel(0).sort_index()
        frames = g.index.to_numpy()
        n_frames_clip = int(len(frames))
        if n_frames_clip >= 2:
            ax = g[("mx", "offense")].to_numpy(); ay = g[("my", "offense")].to_numpy()
            bx = g[("mx", "defense")].to_numpy(); by = g[("my", "defense")].to_numpy()
            consec = np.diff(frames) == 1
            joff = np.sqrt(np.diff(ax) ** 2 + np.diff(ay) ** 2)
            jdef = np.sqrt(np.diff(bx) ** 2 + np.diff(by) ** 2)
            jump = ((joff > 100.0) | (jdef > 100.0)) & consec
            # crossing proxy: x-order flips while shoulder-midpoint distance < 150 px
            sep_x = ax - bx
            # use separation at previous frame
            dist = np.sqrt((ax - bx) ** 2 + (ay - by) ** 2)
            cross = (sep_x[1:] * sep_x[:-1] < 0) & (dist[1:] < 150.0) & consec
            suspect = jump | cross
            n_suspect = int(suspect.sum())
            n_jump = int(jump.sum())
            n_cross = int(cross.sum())
        else:
            n_suspect = 0
            n_jump = 0
            n_cross = 0
        s = set_map.get(clip_id, None)
        rec = {
            "clip_id": clip_id,
            "set": s,
            "n_frames": n_frames_clip,
            "n_suspect_frames": n_suspect,
            "n_jump_frames": n_jump,
            "n_cross_frames": n_cross,
            "share_suspect_frames": share(n_suspect, n_frames_clip),
        }
        per_clip.append(rec)

    # aggregate from per_clip so every evaluated clip lands in exactly one bucket:
    # the set label when it is known, else "unknown" (never silently dropped)
    counts_by_set = {}
    for r in per_clip:
        s = r["set"]
        key = str(s) if (s is not None and str(s) in known_sets) else "unknown"
        b = counts_by_set.setdefault(key, {"n_frames": 0, "n_suspect": 0, "n_jump": 0,
                                           "n_cross": 0, "n_clips_with_any": 0, "n_clips": 0})
        b["n_frames"] += int(r["n_frames"])
        b["n_suspect"] += int(r["n_suspect_frames"])
        b["n_jump"] += int(r["n_jump_frames"])
        b["n_cross"] += int(r["n_cross_frames"])
        b["n_clips_with_any"] += int(r["n_suspect_frames"] > 0)
        b["n_clips"] += 1
    counts_by_set = {k: counts_by_set[k] for k in sorted(counts_by_set)}
    per_clip_sorted = sorted(per_clip, key=lambda r: (-r["n_suspect_frames"], r["clip_id"]))
    n_clips_any = sum(1 for r in per_clip if r["n_suspect_frames"] > 0)
    return {
        "status": "PROXY [CHECK] - no ground-truth identity in the release",
        "diagnostic": {
            "n_jump_frames_total": int(sum(v["n_jump"] for v in counts_by_set.values())),
            "n_cross_frames_total": int(sum(v["n_cross"] for v in counts_by_set.values())),
            "note": "the >100 px one-frame midpoint jump criterion produced no frames; the crossing criterion is what fires; treat as a screening proxy only",
        },
        "definition": (
            "frame-level proxy on 2D cleaned shoulder midpoints of the two players: a swap-suspect frame is one where "
            "(a) either player's shoulder midpoint moves > 100 px between consecutive frames, OR "
            "(b) the two shoulder midpoints' x-order flips between consecutive frames while their midpoint distance is < 150 px "
            "(poses crossing). Frames must be consecutive (delta 1)."
        ),
        "thresholds": {"midpoint_jump_px": 100.0, "crossing_distance_px": 150.0},
        "n_frames_evaluated": n_frames_total,
        "n_clips_evaluated": int(len(per_clip)),
        "n_clips_with_any_suspect_frame": int(n_clips_any),
        "counts_by_set": counts_by_set,
        "top20_clips_by_suspect_frames": per_clip_sorted[:20],
        "alternative_proxy": {
            "definition": "x-order flip of shoulder midpoints while midpoint distance < 150 px (crossing only)",
            "by_set": {s: counts_by_set[s]["n_cross"] for s in counts_by_set},
            "n_clips_with_any": int(sum(1 for r in per_clip if r["n_cross_frames"] > 0)),
        },
        "note": "Jump >100 px in one frame is ~7.8% of the 1280 px frame width; the crossing criterion needs contact-level proximity. Both are proxies, not validated swaps.",
    }


# --------------------------------------------------------------------------------------
# pose3d-derived block helper
# --------------------------------------------------------------------------------------
def audit_pose3d(d, clips, maps, joints3d):
    d["role"] = d["role"].astype(str)
    d["keypoint"] = d["keypoint"].astype(str)
    d["player"] = d["player"].astype(str)
    cid = d["clip_id"].astype(str)
    set_col = cid.map(maps.set)
    period_col = cid.map(maps.period)
    jnames = d["keypoint"].drop_duplicates().tolist()
    expected = joints3d["name"].tolist()
    res = {}
    res["n_rows"] = int(len(d))
    res["joint_names_in_canonical_order"] = jnames
    res["joint_order_matches_joints3d_csv"] = (jnames == expected)
    res["duplicate_clip_player_frame_keypoint_rows"] = int(
        d.duplicated(subset=["clip_id", "player", "frame_idx", "keypoint"]).sum()
    )

    pelvis_rows = d[d["keypoint"] == "pelvis"]
    res["pelvis"] = {
        "n_pelvis_rows": int(len(pelvis_rows)),
        "share_x_eq_0": float((pelvis_rows["x"] == 0).mean()) if len(pelvis_rows) else None,
        "share_y_eq_0": float((pelvis_rows["y"] == 0).mean()) if len(pelvis_rows) else None,
        "share_z_eq_0": float((pelvis_rows["z"] == 0).mean()) if len(pelvis_rows) else None,
        "share_x_finite": float(np.isfinite(pelvis_rows["x"]).mean()) if len(pelvis_rows) else None,
    }

    res["conf"] = conf_stats(d["conf"])
    res["conf_by_set"] = {
        str(s): conf_stats(d.loc[(set_col == s), "conf"]) for s in sorted(set(map(str, clips["set"].unique())))
    }
    res["conf_by_role"] = {role: conf_stats(d.loc[d["role"] == role, "conf"]) for role in ("OL", "DL")}
    res["share_conf_lt"] = {
        "0.5": float((d["conf"] < 0.5).mean()),
        "0.65": float((d["conf"] < 0.65).mean()),
        "0.9": float((d["conf"] < 0.9).mean()),
    }

    # missingness records (x/y/z)
    nanx = d["x"].isna(); nany = d["y"].isna(); nanz = d["z"].isna()
    conf = d["conf"]
    tmp = pd.DataFrame(
        {
            "keypoint": d["keypoint"].to_numpy(), "role": d["role"].to_numpy(),
            "set": set_col.to_numpy(), "period": period_col.to_numpy(),
            "_nanxyz": (nanx | nany | nanz).to_numpy(),
            "_nanx": nanx.to_numpy(), "_nany": nany.to_numpy(), "_nanz": nanz.to_numpy(),
            "_conf_missing": conf.isna().to_numpy(),
            "_lt05": (conf < 0.5).to_numpy(), "_lt065": (conf < 0.65).to_numpy(),
            "_usable05": ((~nanx) & (~nany) & (~nanz) & (conf >= 0.5)).to_numpy(),
            "_usable065": ((~nanx) & (~nany) & (~nanz) & (conf >= 0.65)).to_numpy(),
        }
    )
    res["overall_missing"] = {
        "source": "3d",
        "n_rows": int(len(tmp)),
        "share_nan_xyz": float(tmp["_nanxyz"].mean()),
        "share_conf_missing": float(tmp["_conf_missing"].mean()),
        "share_conf_lt_0.5": float(tmp["_lt05"].mean()),
        "share_conf_lt_0.65": float(tmp["_lt065"].mean()),
        "share_usable_0.5": float(tmp["_usable05"].mean()),
        "share_usable_0.65": float(tmp["_usable065"].mean()),
    }
    g = tmp.groupby(["role", "set", "period", "keypoint"], observed=True).agg(
        n_rows=("_nanxyz", "size"), nanxyz=("_nanxyz", "sum"), nanx=("_nanx", "sum"),
        nany=("_nany", "sum"), nanz=("_nanz", "sum"), conf_missing=("_conf_missing", "sum"),
        lt05=("_lt05", "sum"), lt065=("_lt065", "sum"),
        usable05=("_usable05", "sum"), usable065=("_usable065", "sum"),
    ).reset_index()
    recs = []
    for r in g.itertuples(index=False):
        n = int(r.n_rows)
        recs.append({
            "source": "3d", "keypoint": r.keypoint, "role": r.role, "set": r.set, "period": r.period,
            "n_rows": n,
            "share_nan_xyz": share(int(r.nanxyz), n),
            "share_nan_x": share(int(r.nanx), n), "share_nan_y": share(int(r.nany), n), "share_nan_z": share(int(r.nanz), n),
            "share_conf_missing": share(int(r.conf_missing), n),
            "share_conf_lt_0.5": share(int(r.lt05), n), "share_conf_lt_0.65": share(int(r.lt065), n),
            "share_flag3": None,
            "share_usable_0.5": share(int(r.usable05), n), "share_usable_0.65": share(int(r.usable065), n),
        })
    res["missingness_records"] = recs
    gk = tmp.groupby("keypoint", observed=True).agg(
        n_rows=("_nanxyz", "size"), nanxyz=("_nanxyz", "sum"), nanx=("_nanx", "sum"), nany=("_nany", "sum"),
        nanz=("_nanz", "sum"), conf_missing=("_conf_missing", "sum"), lt05=("_lt05", "sum"), lt065=("_lt065", "sum"),
        usable05=("_usable05", "sum"), usable065=("_usable065", "sum"),
    ).reset_index()
    res["missingness_by_keypoint_overall"] = [
        {
            "source": "3d", "keypoint": r.keypoint, "n_rows": int(r.n_rows),
            "share_nan_xyz": share(int(r.nanxyz), int(r.n_rows)),
            "share_nan_x": share(int(r.nanx), int(r.n_rows)), "share_nan_y": share(int(r.nany), int(r.n_rows)),
            "share_nan_z": share(int(r.nanz), int(r.n_rows)),
            "share_conf_missing": share(int(r.conf_missing), int(r.n_rows)),
            "share_conf_lt_0.5": share(int(r.lt05), int(r.n_rows)), "share_conf_lt_0.65": share(int(r.lt065), int(r.n_rows)),
            "share_flag3": None,
            "share_usable_0.5": share(int(r.usable05), int(r.n_rows)), "share_usable_0.65": share(int(r.usable065), int(r.n_rows)),
        }
        for r in gk.itertuples(index=False)
    ]

    # contact-window wrists (3d)
    wrist_kps = ["left_wrist", "right_wrist"]
    frame = d["frame_idx"].to_numpy(dtype=float)
    contact = cid.map(maps.contact).to_numpy(dtype=float)
    first = cid.map(maps.first).to_numpy(dtype=float)
    fps = cid.map(maps.fps).to_numpy(dtype=float)
    has_c = np.isfinite(contact)
    cint = np.round(contact)
    win_contact = has_c & (frame >= cint) & (frame <= cint + np.round(0.5 * fps))
    win_before = has_c & (frame >= first) & (frame <= cint - 1)
    win_pm = has_c & (np.abs(frame - cint) <= np.round(0.25 * fps))
    role_arr = d["role"].to_numpy(); set_arr = set_col.to_numpy()
    xyz_ok = (~nanx) & (~nany) & (~nanz)
    usable05 = xyz_ok.to_numpy() & (conf.to_numpy() >= 0.5)
    usable065 = xyz_ok.to_numpy() & (conf.to_numpy() >= 0.65)
    kp_arr = d["keypoint"].to_numpy()

    def wrec(mask):
        n = int(mask.sum())
        if n == 0:
            return {"n_rows": 0, "share_nan_xyz": None, "share_conf_lt_0.5": None, "share_conf_lt_0.65": None,
                    "usable_0.5": {"n": 0, "share": None}, "usable_0.65": {"n": 0, "share": None}}
        return {
            "n_rows": n,
            "share_nan_xyz": float((~xyz_ok.to_numpy()[mask]).mean()),
            "share_conf_missing": float(conf.isna().to_numpy()[mask].mean()),
            "share_conf_lt_0.5": float((conf.to_numpy()[mask] < 0.5).mean()),
            "share_conf_lt_0.65": float((conf.to_numpy()[mask] < 0.65).mean()),
            "share_flag3": None,
            "usable_0.5": {"n": int(usable05[mask].sum()), "share": float(usable05[mask].mean())},
            "usable_0.65": {"n": int(usable065[mask].sum()), "share": float(usable065[mask].mean())},
        }

    recs = []
    for wname, wm in (("contact", win_contact), ("before", win_before), ("pm025", win_pm)):
        for s in sorted(set(map(str, clips["set"].unique()))):
            for role in ("OL", "DL"):
                for kp in wrist_kps:
                    m = wm & (set_arr == s) & (role_arr == role) & (kp_arr == kp)
                    recs.append({"window": wname, "set": s, "role": role, "keypoint": kp, **wrec(m)})

    def clip_rep_obs(mask):
        m = mask & np.isin(kp_arr, wrist_kps)
        sub = d.loc[m]
        anyn = sub["x"].notna() & sub["y"].notna() & sub["z"].notna()
        use = anyn & (sub["conf"] >= 0.5)
        use65 = anyn & (sub["conf"] >= 0.65)
        return {
            "n_clips_any_obs": int(sub.loc[anyn, "clip_id"].astype(str).nunique()),
            "n_clips_usable_0.5": int(sub.loc[use, "clip_id"].astype(str).nunique()),
            "n_clips_usable_0.65": int(sub.loc[use65, "clip_id"].astype(str).nunique()),
            "n_reps_any_obs": int(sub.loc[anyn, "rep_id"].astype(str).nunique()),
            "n_reps_usable_0.5": int(sub.loc[use, "rep_id"].astype(str).nunique()),
            "n_clips_total": int(clips["clip_id"].nunique()),
            "n_clips_with_contact": int(clips["contact_frame"].notna().sum()),
            "n_reps_total": int(clips["rep_id"].nunique()),
        }

    res["contact_windows"] = {
        "definition": "same windows as 2d: contact=[contact, contact+round(0.5*fps)], before=[pose_first, contact-1], pm025=[contact-round(0.25*fps), contact+round(0.25*fps)]",
        "usable_definition_3d": "non-NaN x,y,z and conf >= 0.5 (no cleaning flag in pose3d)",
        "records": recs,
        "wrist_clips_reps_contact_window": clip_rep_obs(win_contact),
        "wrist_clips_reps_pm025_window": clip_rep_obs(win_pm),
    }

    # ---- 3D vertical axis ----
    kps_v = ["head", "left_ankle", "right_ankle", "left_foot", "right_foot", "left_toe", "right_toe", "pelvis"]
    base, arrs = kp_wide(d, kps_v, ["x", "y", "z"])
    ix = {k: i for i, k in enumerate(kps_v)}
    axes = {}
    for ax in ("x", "y", "z"):
        A = arrs[ax]
        ha = A[:, ix["head"]] - 0.5 * (A[:, ix["left_ankle"]] + A[:, ix["right_ankle"]])
        hf = A[:, ix["head"]] - 0.5 * (A[:, ix["left_foot"]] + A[:, ix["right_foot"]])
        axes[ax] = {
            "median_head_minus_ankle": float(np.nanmedian(ha)),
            "q25_head_minus_ankle": float(np.nanpercentile(ha[np.isfinite(ha)], 25)),
            "q75_head_minus_ankle": float(np.nanpercentile(ha[np.isfinite(ha)], 75)),
            "median_head_minus_foot": float(np.nanmedian(hf)),
            "foot_coord_variance": {
                "left_foot": float(np.nanvar(A[:, ix["left_foot"]])),
                "right_foot": float(np.nanvar(A[:, ix["right_foot"]])),
                "left_toe": float(np.nanvar(A[:, ix["left_toe"]])),
                "right_toe": float(np.nanvar(A[:, ix["right_toe"]])),
            },
        }
    # choose axis: largest |median head-ankle| with negative sign (head above origin in y-down coords)
    best = max(axes.keys(), key=lambda a: abs(axes[a]["median_head_minus_ankle"]))
    head_y = arrs["y"][:, ix["head"]]
    res["vertical_axis_3d"] = {
        "definition": "per-frame head minus mean(left/right ankle or foot) along each camera axis; 3D units metres, pelvis-relative; README camera axes: x right, y down, z away",
        "axes": axes,
        "chosen_axis": best,
        "chosen_sign_rule": "axis with largest |median(head - ankle)| and negative median (head above feet when coordinate increases downward)",
        "chosen_median_head_minus_ankle": axes[best]["median_head_minus_ankle"],
        "chosen_median_head_minus_foot": axes[best]["median_head_minus_foot"],
        "head_height_above_pelvis_origin_median_m": float(np.nanmedian(-head_y)),
        "head_minus_ankle_abs_median_m": float(np.nanmedian(np.abs(arrs[best][:, ix["head"]] - 0.5 * (arrs[best][:, ix["left_ankle"]] + arrs[best][:, ix["right_ankle"]])))),
    }

    # ---- bone length 3D ----
    kps_bl = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip"]
    base_b, arrs_b = kp_wide(d, kps_bl, ["x", "y", "z"])
    ix = {k: i for i, k in enumerate(kps_bl)}
    X, Y, Z = arrs_b["x"], arrs_b["y"], arrs_b["z"]

    def d3(a, b):
        return np.sqrt((X[:, ix[a]] - X[:, ix[b]]) ** 2 + (Y[:, ix[a]] - Y[:, ix[b]]) ** 2 + (Z[:, ix[a]] - Z[:, ix[b]]) ** 2)

    def mid3(a, b, c, e):
        mx = 0.5 * (X[:, ix[a]] + X[:, ix[b]]); my = 0.5 * (Y[:, ix[a]] + Y[:, ix[b]]); mz = 0.5 * (Z[:, ix[a]] + Z[:, ix[b]])
        nx = 0.5 * (X[:, ix[c]] + X[:, ix[e]]); ny = 0.5 * (Y[:, ix[c]] + Y[:, ix[e]]); nz = 0.5 * (Z[:, ix[c]] + Z[:, ix[e]])
        return np.sqrt((mx - nx) ** 2 + (my - ny) ** 2 + (mz - nz) ** 2)

    measures_3d = {
        "upper_arm_left": d3("left_shoulder", "left_elbow"),
        "upper_arm_right": d3("right_shoulder", "right_elbow"),
        "forearm_left": d3("left_elbow", "left_wrist"),
        "forearm_right": d3("right_elbow", "right_wrist"),
        "shoulder_width": d3("left_shoulder", "right_shoulder"),
        "torso_length_midshoulder_midhip": mid3("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
    }
    bl3 = bone_measure_stats(base_b, measures_3d, maps.set, units="metres")
    cvs = [m["cv_median"] for m in bl3["measures"].values() if m["cv_median"] is not None]
    maxcv = max(cvs) if cvs else None
    bl3["cv_near_zero_check"] = {
        "max_cv_median": maxcv,
        "near_zero_threshold": 1e-6,
        "constant_by_construction": bool(maxcv is not None and maxcv < 1e-6),
        "interpretation": (
            "3D lengths are NOT exactly constant (median per-series CV documented above); the pose is a standard-size body "
            "per README so lengths are near-rigid and the check mostly reflects joint-position noise rather than body size"
            if not (maxcv is not None and maxcv < 1e-6)
            else "3D lengths are constant by construction; the bone-length invariance check is uninformative for 3D"
        ),
    }
    res["bone_length_3d"] = bl3

    # ---- jitter 3D ----
    kps_j = ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_wrist", "right_wrist"]
    base_j, arrs_j = kp_wide(d, kps_j, ["x", "y", "z"])
    pos = np.stack([arrs_j["x"], arrs_j["y"], arrs_j["z"]], axis=-1).astype(np.float64)
    res["jitter_3d"] = jitter_stats(base_j, pos, kps_j, maps.set, units="metres")

    return res


# --------------------------------------------------------------------------------------
# pose2d_full streaming audit
# --------------------------------------------------------------------------------------
def audit_pose2d_full(clips, keypoints, maps):
    names = keypoints["name"].tolist()
    n_kp = len(names)
    kp_idx = {k: i for i, k in enumerate(names)}
    hand_idx = np.array([i for i, k in enumerate(names) if "_hand_" in k], dtype=int)
    hand_root_idx = {k: kp_idx[k] for k in ("left_hand_root", "right_hand_root")}
    body_idx = np.array([i for i, k in enumerate(names) if "_hand_" not in k and not k.startswith("face_")])
    face_idx = np.array([i for i, k in enumerate(names) if k.startswith("face_")])
    left_hand_idx = np.array([i for i, k in enumerate(names) if k.startswith("left_hand")])
    right_hand_idx = np.array([i for i, k in enumerate(names) if k.startswith("right_hand")])

    clips_idx = clips.set_index("clip_id")
    # set labels in sorted order, derived from the data (no fixed A/B assumption)
    sets = sorted(clips["set"].astype(str).unique().tolist())
    set_code_map = {s: i for i, s in enumerate(sets)}
    periods = sorted(clips.period.astype(str).unique())
    per_code_map = {p: i for i, p in enumerate(periods)}
    # group index = role-major, then set, then period-minor (gi runs 0..n_groups-1)
    n_roles = 2
    n_sets = len(sets)
    n_periods = len(periods)
    n_groups = n_roles * n_sets * n_periods
    clip_set = {c: set_code_map[str(s)] for c, s in clips_idx["set"].items()}
    clip_per = {c: per_code_map[str(p)] for c, p in clips_idx["period"].items()}
    clip_contact = clips_idx["contact_frame"].astype(float).to_dict()
    clip_first = clips_idx["pose_first_frame"].astype(int).to_dict()
    clip_fps = clips_idx["fps"].astype(float).to_dict()
    clip_rep = clips_idx["rep_id"].astype(str).to_dict()
    clip_list = sorted(clips.clip_id.astype(str))
    clip_index = {c: i for i, c in enumerate(clip_list)}

    kp_nanx = np.zeros(n_kp); kp_nany = np.zeros(n_kp); kp_nanxy = np.zeros(n_kp); kp_confnan = np.zeros(n_kp)
    kp_lt05 = np.zeros(n_kp); kp_lt065 = np.zeros(n_kp)
    kp_usable05 = np.zeros(n_kp); kp_usable065 = np.zeros(n_kp)
    grp_n = np.zeros(n_groups)
    grp = {k: np.zeros((n_groups, n_kp)) for k in ("nanx", "nany", "nanxy", "confnan", "lt05", "lt065", "usable05", "usable065")}
    # window accumulators keyed (win, role, set) -> metrics arrays over all keypoints
    win_metrics = {}
    for wname in ("contact", "before", "pm025"):
        for role in (0, 1):
            for s in range(n_sets):
                win_metrics[(wname, role, s)] = {
                    "n_frames": 0,
                    "nanx": np.zeros(n_kp), "nany": np.zeros(n_kp), "nanxy": np.zeros(n_kp),
                    "lt05": np.zeros(n_kp), "lt065": np.zeros(n_kp),
                    "usable05": np.zeros(n_kp), "usable065": np.zeros(n_kp),
                    "confnan": np.zeros(n_kp),
                }
    conf_blocks = []
    frame_sets = []
    frame_roles = []
    n_rows = 0
    n_frames = 0
    first_batch = True
    pf = pq.ParquetFile(ART / "pose2d_full.parquet")
    batch_rows = n_kp * 1024
    for batch in pf.iter_batches(batch_size=batch_rows, columns=["clip_id", "player", "frame_idx", "keypoint", "x", "y", "conf"]):
        nr = batch.num_rows
        if nr % n_kp != 0:
            raise SystemExit(f"pose2d_full batch rows {nr} not a multiple of {n_kp}")
        B = nr // n_kp
        if first_batch:
            kpcol = batch.column("keypoint").to_numpy(zero_copy_only=False).astype(str)
            if not np.array_equal(kpcol[:n_kp], np.array(names)):
                raise SystemExit("pose2d_full canonical keypoint order does not match keypoints.csv order")
            first_batch = False
        conf = batch.column("conf").to_numpy(zero_copy_only=False).astype(np.float32).reshape(B, n_kp)
        x = batch.column("x").to_numpy(zero_copy_only=False).astype(np.float32).reshape(B, n_kp)
        y = batch.column("y").to_numpy(zero_copy_only=False).astype(np.float32).reshape(B, n_kp)
        # frame-level metadata: take every n_kp-th row
        cid_fr = batch.column("clip_id").to_numpy(zero_copy_only=False)[::n_kp]
        pl_fr = batch.column("player").to_numpy(zero_copy_only=False)[::n_kp]
        fr_fr = batch.column("frame_idx").to_numpy(zero_copy_only=False)[::n_kp].astype(np.int64)

        nanx = np.isnan(x); nany = np.isnan(y)
        nanxy = nanx | nany
        confnan = np.isnan(conf)
        lt05 = conf < 0.5
        lt065 = conf < 0.65
        u05 = (~nanxy) & (conf >= 0.5)
        u065 = (~nanxy) & (conf >= 0.65)
        kp_nanx += nanx.sum(0); kp_nany += nany.sum(0); kp_nanxy += nanxy.sum(0); kp_confnan += confnan.sum(0)
        kp_lt05 += lt05.sum(0); kp_lt065 += lt065.sum(0)
        kp_usable05 += u05.sum(0); kp_usable065 += u065.sum(0)

        cids = np.array([str(c) for c in cid_fr])
        sets_fr = np.array([clip_set[c] for c in cids], dtype=np.int32)
        pers = np.array([clip_per[c] for c in cids], dtype=np.int32)
        roles = np.array([0 if str(p) == "offense" else 1 for p in pl_fr], dtype=np.int32)
        frame_sets.append(sets_fr.astype(np.uint8))
        frame_roles.append(roles.astype(np.uint8))
        g = roles * (n_sets * n_periods) + sets_fr * n_periods + pers
        for gi in np.unique(g):
            m = g == gi
            grp_n[gi] += int(m.sum())
            grp["nanx"][gi] += nanx[m].sum(0)
            grp["nany"][gi] += nany[m].sum(0)
            grp["nanxy"][gi] += nanxy[m].sum(0)
            grp["confnan"][gi] += confnan[m].sum(0)
            grp["lt05"][gi] += lt05[m].sum(0)
            grp["lt065"][gi] += lt065[m].sum(0)
            grp["usable05"][gi] += u05[m].sum(0)
            grp["usable065"][gi] += u065[m].sum(0)

        # windows
        contact = np.array([clip_contact[c] for c in cids], dtype=np.float64)
        firstf = np.array([clip_first[c] for c in cids], dtype=np.float64)
        fps = np.array([clip_fps[c] for c in cids], dtype=np.float64)
        has_c = np.isfinite(contact)
        cint = np.round(contact)
        frame = fr_fr.astype(np.float64)
        wmasks = {
            "contact": has_c & (frame >= cint) & (frame <= cint + np.round(0.5 * fps)),
            "before": has_c & (frame >= firstf) & (frame <= cint - 1),
            "pm025": has_c & (np.abs(frame - cint) <= np.round(0.25 * fps)),
        }
        for wname, wm in wmasks.items():
            if not wm.any():
                continue
            for role in (0, 1):
                for s in range(n_sets):
                    sel = wm & (roles == role) & (sets_fr == s)
                    if not sel.any():
                        continue
                    acc = win_metrics[(wname, role, s)]
                    acc["n_frames"] += int(sel.sum())
                    acc["nanx"] += nanx[sel].sum(0)
                    acc["nany"] += nany[sel].sum(0)
                    acc["nanxy"] += nanxy[sel].sum(0)
                    acc["lt05"] += lt05[sel].sum(0)
                    acc["lt065"] += lt065[sel].sum(0)
                    acc["usable05"] += u05[sel].sum(0)
                    acc["usable065"] += u065[sel].sum(0)
                    acc["confnan"] += confnan[sel].sum(0)

        conf_blocks.append(conf.copy())
        n_rows += nr
        n_frames += B

    conf_all = np.concatenate([b.reshape(-1) for b in conf_blocks]) if conf_blocks else np.array([], dtype=np.float32)
    del conf_blocks
    all_sets = np.repeat(np.concatenate(frame_sets), n_kp)
    all_roles = np.repeat(np.concatenate(frame_roles), n_kp)
    conf_by_set = {
        s: conf_stats(conf_all[all_sets == set_code_map[s]]) for s in sets
    }
    conf_by_role = {
        "OL": conf_stats(conf_all[all_roles == 0]),
        "DL": conf_stats(conf_all[all_roles == 1]),
    }
    del all_sets, all_roles, frame_sets, frame_roles

    # ---- missingness records by role, set, period, keypoint ----
    recs = []
    for gi in range(n_groups):
        if grp_n[gi] == 0:
            continue
        role_c = gi // (n_sets * n_periods)
        rem = gi % (n_sets * n_periods)
        set_c = rem // n_periods
        per_c = rem % n_periods
        role = "OL" if role_c == 0 else "DL"
        s = sets[set_c]
        period = periods[per_c]
        nf = int(grp_n[gi])
        for j, kp in enumerate(names):
            recs.append({
                "source": "2d_full", "keypoint": kp, "role": role, "set": s, "period": period,
                "n_rows": nf,
                "share_nan_xy": share(int(grp["nanxy"][gi][j]), nf),
                "share_nan_x": share(int(grp["nanx"][gi][j]), nf),
                "share_nan_y": share(int(grp["nany"][gi][j]), nf),
                "share_conf_missing": share(int(grp["confnan"][gi][j]), nf),
                "share_conf_lt_0.5": share(int(grp["lt05"][gi][j]), nf),
                "share_conf_lt_0.65": share(int(grp["lt065"][gi][j]), nf),
                "share_flag3": None,
                "share_usable_0.5": share(int(grp["usable05"][gi][j]), nf),
                "share_usable_0.65": share(int(grp["usable065"][gi][j]), nf),
            })
    overall = []
    for j, kp in enumerate(names):
        overall.append({
            "source": "2d_full", "keypoint": kp, "n_rows": int(n_frames),
            "share_nan_xy": share(int(kp_nanxy[j]), int(n_frames)),
            "share_nan_x": share(int(kp_nanx[j]), int(n_frames)),
            "share_nan_y": share(int(kp_nany[j]), int(n_frames)),
            "share_conf_missing": share(int(kp_confnan[j]), int(n_frames)),
            "share_conf_lt_0.5": share(int(kp_lt05[j]), int(n_frames)),
            "share_conf_lt_0.65": share(int(kp_lt065[j]), int(n_frames)),
            "share_flag3": None,
            "share_usable_0.5": share(int(kp_usable05[j]), int(n_frames)),
            "share_usable_0.65": share(int(kp_usable065[j]), int(n_frames)),
        })

    # ---- contact windows: hands in pose2d_full ----
    def win_rec(acc, idx, label, wname, role, s):
        nf = int(acc["n_frames"])
        nrows = nf * len(idx)
        return {
            "window": wname, "set": s, "role": role, "keypoint": label,
            "n_rows": int(nrows),
            "share_nan_xy": share(int(acc["nanxy"][idx].sum()), nrows),
            "share_conf_missing": share(int(acc["confnan"][idx].sum()), nrows),
            "share_conf_lt_0.5": share(int(acc["lt05"][idx].sum()), nrows),
            "share_conf_lt_0.65": share(int(acc["lt065"][idx].sum()), nrows),
            "share_flag3": None,
            "usable_0.5": {"n": int(acc["usable05"][idx].sum()), "share": share(int(acc["usable05"][idx].sum()), nrows)},
            "usable_0.65": {"n": int(acc["usable065"][idx].sum()), "share": share(int(acc["usable065"][idx].sum()), nrows)},
        }

    hand_recs = []
    for (wname, role_c, set_c), acc in win_metrics.items():
        if acc["n_frames"] == 0:
            continue
        role = "OL" if role_c == 0 else "DL"
        s = sets[set_c]
        hand_recs.append(win_rec(acc, hand_idx, f"hands_all_{len(hand_idx)}", wname, role, s))
        hand_recs.append(win_rec(acc, left_hand_idx, f"left_hand_{len(left_hand_idx)}", wname, role, s))
        hand_recs.append(win_rec(acc, right_hand_idx, f"right_hand_{len(right_hand_idx)}", wname, role, s))
        for hk in ("left_hand_root", "right_hand_root"):
            j = hand_root_idx[hk]
            hand_recs.append(win_rec(acc, np.array([j]), hk, wname, role, s))

    return {
        "n_rows": int(n_rows),
        "n_frames": int(n_frames),
        "n_keypoints": n_kp,
        "names": names,
        "overall_missing": {
            "source": "2d_full",
            "n_rows": int(n_rows),
            "n_frames": int(n_frames),
            "share_nan_xy": share(int(kp_nanxy.sum()), int(n_rows)),
            "share_nan_x": share(int(kp_nanx.sum()), int(n_rows)),
            "share_nan_y": share(int(kp_nany.sum()), int(n_rows)),
            "share_conf_missing": share(int(kp_confnan.sum()), int(n_rows)),
            "share_conf_lt_0.5": share(int(kp_lt05.sum()), int(n_rows)),
            "share_conf_lt_0.65": share(int(kp_lt065.sum()), int(n_rows)),
            "share_flag3": None,
            "share_usable_0.5": share(int(kp_usable05.sum()), int(n_rows)),
            "share_usable_0.65": share(int(kp_usable065.sum()), int(n_rows)),
        },
        "keypoint_group_counts": {
            "body_and_feet": int(len(body_idx)),
            "face": int(len(face_idx)),
            "left_hand": int(len(left_hand_idx)),
            "right_hand": int(len(right_hand_idx)),
            "hands_total": int(len(hand_idx)),
        },
        "conf": conf_stats(conf_all),
        "conf_by_set": conf_by_set,
        "conf_by_role": conf_by_role,
        "n_conf_missing": int(kp_confnan.sum()),
        "n_missing_x": int(kp_nanx.sum()),
        "n_missing_y": int(kp_nany.sum()),
        "missingness_records": recs,
        "missingness_by_keypoint_overall": overall,
        "hands_windows": hand_recs,
        "hands_window_definition": (
            "same windows as 2d: contact=[contact, contact+round(0.5*fps)], before=[pose_first, contact-1], "
            "pm025=[contact-round(0.25*fps), contact+round(0.25*fps)]; pose2d_full has no cleaning flag, so "
            "usable here = non-NaN x,y and conf >= threshold (report alongside; flag-based usable not available)"
        ),
    }


# --------------------------------------------------------------------------------------
# 13. masks
# --------------------------------------------------------------------------------------
def block_masks(clips):
    mdir = RAW / "masks"
    clip_ids = sorted(clips.clip_id.astype(str))
    clip_frames = clips.set_index("clip_id")["frames"].astype(int).to_dict()
    clip_pose = clips.set_index("clip_id")["n_frames_pose"].astype(int).to_dict()
    clip_set = clips.set_index("clip_id")["set"].astype(str).to_dict()
    clip_period = clips.set_index("clip_id")["period"].astype(str).to_dict()
    clip_camera = clips.set_index("clip_id")["camera"].astype(str).to_dict()

    out = {"masks_dir_present": bool(mdir.is_dir()), "n_clips": len(clip_ids), "n_clips_total": len(clip_ids), "subdirs": {}}
    for sub in ("field_lines", "jersey_numbers", "end_zone"):
        p = mdir / sub
        files = sorted(x.stem for x in p.glob("*.npz")) if p.is_dir() else []
        out["subdirs"][sub] = {
            "present": bool(p.is_dir()),
            "n_files": len(files),
            "n_overlap_with_canonical_clips": len(set(files) & set(clip_ids)),
        }

    sample_id = clip_ids[0]
    z = np.load(mdir / "field_lines" / f"{sample_id}.npz")
    sample_shape = None
    if "mask" in z:
        unpacked = np.unpackbits(z["mask"][0], axis=-1)
        sample_shape = list(unpacked.shape)
    out["sample"] = {
        "clip_id": sample_id,
        "keys": sorted(z.keys()),
        "frame_shape": list(z["frame"].shape),
        "frame_dtype": str(z["frame"].dtype),
        "score_dtype": str(z["score"].dtype),
        "box_shape": list(z["box"].shape),
        "mask_shape": list(z["mask"].shape),
        "mask_dtype": str(z["mask"].dtype),
        "unpacked_frame_shape": sample_shape,
        "note": "mask is packed bits at half size (640x360); np.unpackbits(mask, axis=-1) gives 360x640 images; double coordinates for video pixels",
    }

    # ---------- field lines ----------
    fl_scores = []
    fl_per_clip = []
    fl_total_masks = 0
    fl_total_mask_frames = 0
    fl_n_clips = 0
    fl_missing = []
    fl_shares_clip = []
    fl_shares_pose = []
    for cid in clip_ids:
        f = mdir / "field_lines" / f"{cid}.npz"
        if not f.exists():
            fl_missing.append(cid)
            continue
        z = np.load(f)
        fr = z["frame"]
        sc = z["score"]
        nuf = int(len(np.unique(fr)))
        fl_n_clips += 1
        fl_total_masks += int(len(fr))
        fl_total_mask_frames += nuf
        fl_scores.append(np.asarray(sc, dtype=np.float32))
        cf = int(clip_frames.get(cid, 0))
        pf = int(clip_pose.get(cid, 0))
        if cf:
            fl_shares_clip.append(nuf / cf)
        if pf:
            fl_shares_pose.append(nuf / pf)
        fl_per_clip.append({
            "clip_id": cid, "set": clip_set.get(cid), "period": clip_period.get(cid), "camera": clip_camera.get(cid),
            "n_masks": int(len(fr)), "n_mask_frames": nuf, "clip_frames": cf, "pose_frames": pf,
            "share_clip_frames": (nuf / cf) if cf else None,
        })
    fl_scores_arr = np.concatenate(fl_scores) if fl_scores else np.array([], dtype=np.float32)
    rng = np.random.default_rng(SEED)
    sample_clips = [fl_per_clip[i] for i in sorted(rng.choice(len(fl_per_clip), size=min(10, len(fl_per_clip)), replace=False))] if fl_per_clip else []
    out["field_lines"] = {
        "n_clips_with_file": int(fl_n_clips),
        "n_clips_total": len(clip_ids),
        "n_clips_missing_file": len(fl_missing),
        "missing_clip_ids": fl_missing,
        "n_masks_total": int(fl_total_masks),
        "n_mask_frames_total": int(fl_total_mask_frames),
        "mean_masks_per_frame": float(fl_total_masks / fl_total_mask_frames) if fl_total_mask_frames else None,
        "n_frames_with_any_line": int(fl_total_mask_frames),
        "total_clip_frames": int(sum(clip_frames.get(c, 0) for c in clip_ids)),
        "total_pose_frames": int(sum(clip_pose.get(c, 0) for c in clip_ids)),
        "share_clip_frames_with_any_line": share(fl_total_mask_frames, sum(clip_frames.get(c, 0) for c in clip_ids)),
        "share_pose_frames_with_any_line": share(fl_total_mask_frames, sum(clip_pose.get(c, 0) for c in clip_ids)),
        "per_clip_share_clip_frames": qstats(np.asarray(fl_shares_clip)),
        "per_clip_share_pose_frames": qstats(np.asarray(fl_shares_pose)),
        "score_stats": qstats(fl_scores_arr),
        "n_clips_with_any_line": int(sum(1 for r in fl_per_clip if r["n_mask_frames"] > 0)),
        "sample_10_clips_seed42": sample_clips,
        "per_clip": fl_per_clip,
        "scale_feasibility": {
            "descriptive_only": True,
            "verdict": (
                "Plausible but NOT fitted in Phase 0: field-line masks are present for every clip and cover most frames; "
                "they encode line/mark pixels at 640x360 (double for video px). Mapping them to a metric scale needs "
                "identification of painted marks at known spacing and is left as a Phase 1 [CHECK]."
            ),
            "example_masks_per_frame": float(fl_total_masks / fl_total_mask_frames) if fl_total_mask_frames else None,
        },
    }

    # ---------- end zone ----------
    ez_files = sorted(x.stem for x in (mdir / "end_zone").glob("*.npz"))
    ez_rows = []
    ez_queries = []
    for cid in ez_files:
        z = np.load(mdir / "end_zone" / f"{cid}.npz")
        q = str(z["query"]) if "query" in z else None
        ez_queries.append(q)
        ez_rows.append(cid)
    ez_in = [c for c in ez_rows if c in clip_frames]
    out["end_zone"] = {
        "n_files": len(ez_files),
        "n_overlap_with_canonical_clips": len(ez_in),
        "by_period": vc(pd.Series([clip_period.get(c) for c in ez_in])),
        "by_camera": vc(pd.Series([clip_camera.get(c) for c in ez_in])),
        "by_set": vc(pd.Series([clip_set.get(c) for c in ez_in])),
        "by_period_camera": {
            k: int(v) for k, v in
            pd.Series([f"{clip_period.get(c)}|{clip_camera.get(c)}" for c in ez_in]).value_counts().sort_index().items()
        },
        "queries": vc(pd.Series(ez_queries)),
        "note": f"end_zone masks exist for {len(ez_in)}/{len(clip_ids)} day clips; README: drills at/near the goal line (10-yard end zone gives scale where few yard lines are visible)",
    }

    # ---------- jersey numbers ----------
    jn_files = sorted((mdir / "jersey_numbers").glob("*.npz"))
    jn_total_masks = 0
    jn_total_frames = 0
    jn_scores = []
    jn_n = 0
    for cid in clip_ids:
        f = mdir / "jersey_numbers" / f"{cid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        jn_n += 1
        jn_total_masks += int(len(z["frame"]))
        jn_total_frames += int(len(np.unique(z["frame"])))
        jn_scores.append(np.asarray(z["score"], dtype=np.float32))
    jn_scores_arr = np.concatenate(jn_scores) if jn_scores else np.array([], dtype=np.float32)
    out["jersey_numbers"] = {
        "n_files_day": int(jn_n),
        "n_masks_total_day": int(jn_total_masks),
        "n_mask_frames_total_day": int(jn_total_frames),
        "score_stats": qstats(jn_scores_arr),
        "note": f"README: 5,865,900 masks across all years; day count above is for the {len(clip_ids)} canonical clips only. Masks say where a number is, not what it reads.",
    }
    return out


# --------------------------------------------------------------------------------------
# 12. labels
# --------------------------------------------------------------------------------------
def block_labels(reps, charting, grades, clips):
    day_reps = set(reps.rep_id.astype(str))
    chd = charting[charting.rep_id.astype(str).isin(day_reps)].copy()
    chd["outcome"] = chd["outcome"].map(
        lambda v: None if pd.isna(v) or str(v).strip() == "" else str(v).strip().lower()
    )
    chd["side"] = chd["side"].astype(str).str.strip().str.lower()
    n_rows = int(len(chd))
    outcome_counts = {k: int(v) for k, v in chd["outcome"].value_counts(dropna=False).items() if pd.notna(k)}
    outcome_counts["blank"] = int(chd["outcome"].isna().sum())
    out = {
        "charting_rows_day": n_rows,
        "charting_rows_by_side": vc(chd["side"]),
        "charting_outcome_counts_including_blank": {k: outcome_counts.get(k, 0) for k in ("positive", "neutral", "negative", "blank")},
        "charting_outcome_counts_by_side": {
            side: {
                k: int(v) for k, v in chd.loc[chd["side"] == side, "outcome"].value_counts(dropna=False).items()
                if pd.notna(k)
            } | {"blank": int(chd.loc[chd["side"] == side, "outcome"].isna().sum())}
            for side in ("offense", "defense")
        },
        "positions_by_side": {
            side: vc(chd.loc[chd["side"] == side, "position"]) for side in ("offense", "defense")
        },
        "jersey_coverage": {
            "charting_rows": n_rows,
            "blank_jersey_rows": int(chd["jersey"].isna().sum()),
            "share_nonblank_jersey": share(int(chd["jersey"].notna().sum()), n_rows),
        },
        "sources": vc(chd["source"]),
        "reps_covered_by_charting": int(chd["rep_id"].nunique()),
        "funnel": {},
        "matched_outcome_by_role": {},
        "binary_win_rate_by_role": {},
        "n_chart_rows_by_role": {},
        "label_source_by_role": {},
    }
    for side, role in (("offense", "OL"), ("defense", "DL")):
        jersey = reps[f"jersey_{side}"]
        src = reps[f"label_source_{side}"]
        outcome = reps[f"outcome_{side}"]
        win = reps[f"win_{side}"]
        ncr = reps[f"n_chart_rows_{side}"]
        win_n = int(win.notna().sum())
        wins = float(win.sum(skipna=True))
        out["funnel"][role] = {
            "side": side,
            "reps": int(len(reps)),
            "jersey_resolved": int(jersey.notna().sum()),
            "charting_row_matched": int((src != "none").sum()),
            "outcome_nonblank": int(outcome.notna().sum()),
            "binary_defined": win_n,
            "label_source_counts": vc(src),
        }
        out["label_source_by_role"][role] = vc(src)
        matched = reps[(src != "none") & (outcome.notna())]
        out["matched_outcome_by_role"][role] = {
            "n": int(len(matched)),
            "counts": vc(matched[f"outcome_{side}"]),
        }
        out["binary_win_rate_by_role"][role] = {
            "n_binary_defined": win_n,
            "n_wins": int(wins),
            "denominator_reps": int(len(reps)),
            "win_rate": share(int(wins), win_n),
        }
        out["n_chart_rows_by_role"][role] = {
            "n_reps_zero_rows": int((ncr == 0).sum()),
            "n_reps_one_row": int((ncr == 1).sum()),
            "n_reps_two_plus_rows": int((ncr >= 2).sum()),
            "min": int(ncr.min()),
            "median": float(ncr.median()),
            "max": int(ncr.max()),
            "sum": int(ncr.sum()),
        }

    out["funnel_note"] = (
        "charting_row_matched can exceed jersey_resolved because unresolved-jersey reps with exactly one charting row "
        "for the side are matched via unique_side (label_source='unique_side'); see funnel.<role>.label_source_counts"
    )
    out["n_reps_with_both_roles_matched"] = int(
        ((reps["label_source_offense"] != "none") & (reps["label_source_defense"] != "none")).sum()
    )
    out["n_reps_with_either_role_matched"] = int(
        ((reps["label_source_offense"] != "none") | (reps["label_source_defense"] != "none")).sum()
    )
    out["n_reps_both_binary_defined"] = int(
        (reps["win_offense"].notna() & reps["win_defense"].notna()).sum()
    )
    out["outcome_combo_table"] = vc(reps["outcome_combo"])
    out["labels_are_rep_level"] = {
        "note": "charting.csv has one row per rep+player(charted); both cameras of a rep inherit the same rep-level label by construction; there is no per-camera label",
        "n_charting_rows_per_rep_side": {str(k): int(v) for k, v in chd.groupby(["rep_id", "side"]).size().value_counts().sort_index().items()},
    }
    g_day = int(grades.rep_id.astype(str).isin(day_reps).sum())
    out["grades"] = {
        "rows_total": int(len(grades)),
        "rows_matching_day_reps": g_day,
        "reps_covered_of_86": g_day,
        "usable_for_day": bool(g_day > 0),
        "years_in_grades_rep_ids": vc(grades.rep_id.astype(str).str[:4]),
        "note": "grades.csv has 0 reps in common with 2026-01-25 (D8): its 201 rows are 2022 and one 2025 rep; grades cannot be used on this release",
    }
    return out


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def _pct(num, den):
    if den in (0, None) or num is None:
        return "n/a"
    return f"{100.0 * float(num) / float(den):.1f}%"


def build_population_section(pop):
    """Markdown section for the analysis-population declaration (mode-aware)."""
    L = []
    if not pop:
        return L
    full = analysis_population.POPULATION_MODE == "full"
    L.append(f"## Analysis population (decision {('2026-12-21' if full else '2026-12-18')})")
    L.append("")
    L.append(f"**Rule.** {pop['rule']} (population id `{pop['id']}`, level `{pop['level']}`, "
             f"source `{pop['source']}`).")
    L.append("")
    if full:
        L.append("**The analysis population is the full data — both sets A and B.** The audit "
                 "below and Phases 1-3 (`02_preprocess.py`, `03_features.py`, "
                 "`04_q1_baseline.py`) and every analytic artefact they write use all clips of "
                 "both sets; no clip or rep is excluded. The set-A-only restriction "
                 "(D37, 2026-12-18) is deferred per Conor 2026-12-21 and remains switchable in "
                 "`src/analysis_population.py`.")
    else:
        L.append("**This audit covers both sets** — every number in sections 1-14 below and under "
                 "`numbers.json[\"audit\"]` is computed on the complete canonical tables (A and B). "
                 "Phase 1-3 (`02_preprocess.py`, `03_features.py`, `04_q1_baseline.py`) and every "
                 "analytic artefact they write use the **analysis population: set A clips only**. "
                 "Set B is kept here for the A-vs-B comparison and enters no analytic artefact.")
    L.append("")
    L.append("| quantity | all sets | analysis population | excluded |")
    L.append("|---|---|---|---|")
    L.append(f"| clips | {pop['n_clips_all']} | {pop['n_clips_analysis']} | {pop['n_clips_excluded']} |")
    L.append(f"| reps | {pop['n_reps_all']} | {pop['n_reps_analysis']} | {pop['n_reps_excluded']} |")
    L.append("")
    byset = ", ".join(f"{k} {v}" for k, v in sorted(pop["n_clips_by_set"].items()))
    L.append(f"- Clips by set: {byset} (of {pop['n_clips_all']}).")
    cs = pop["n_reps_by_clip_sets"]
    L.append(f"- Reps by their clip sets: A only {cs['A_only']}, mixed A and B "
             f"{cs['mixed_A_and_B']}, B only {cs['B_only']} (of {pop['n_reps_all']}).")
    if full:
        L.append("- No clip or rep is excluded: reps kept with a B clip dropped 0, "
                 "B clips excluded from mixed reps 0.")
    else:
        L.append(f"- Reps kept with their B clip dropped (mixed reps): "
                 f"{pop['n_reps_kept_with_B_clip_dropped']} / {pop['n_reps_all']}; "
                 f"B clips excluded from those mixed reps: "
                 f"{pop['n_clips_excluded_from_mixed_reps']} / {pop['n_clips_all']}.")
    L.append("")
    L.append("Labelled reps by role (label = `win_<side>` non-null in `reps.parquet`):")
    L.append("")
    L.append("| role | label column | labelled all | labelled analysis | dropped | share labelled (all) | share labelled (analysis) |")
    L.append("|---|---|---|---|---|---|---|")
    for role, d in pop["by_role"].items():
        L.append(
            f"| {role} | `{pop['label_columns'][role]}` | {d['labelled_all']} / {d['n_reps_all']} | "
            f"{d['labelled_analysis']} / {d['n_reps_analysis']} | {d['labelled_excluded']} | "
            f"{d['share_labelled_all']} | {d['share_labelled_analysis']} |")
    L.append("")
    L.append(f"Reps with both role labels in the analysis population: "
             f"{pop['n_reps_both_roles_labelled_analysis']} / {pop['n_reps_analysis']}.")
    L.append("")
    L.append("| period | clips A of all | reps in of all | reps out | labelled OL in | labelled DL in |")
    L.append("|---|---|---|---|---|---|")
    for period, d in pop["by_period"].items():
        L.append(
            f"| {period} | {d['n_clips_A']} / {d['n_clips_all']} | "
            f"{d['n_reps_analysis']} / {d['n_reps_all']} | {d['n_reps_excluded']} | "
            f"{d['by_role']['OL']['labelled_analysis']} / {d['by_role']['OL']['labelled_all']} | "
            f"{d['by_role']['DL']['labelled_analysis']} / {d['by_role']['DL']['labelled_all']} |")
    L.append("")
    return L


def build_report(audit, meta, population=None):
    inv = audit["inventory"]
    per = audit["periods"]
    pl = audit["players"]
    tm = audit["timing"]
    ct = audit["contact_marker"]
    kp = audit["keypoints"]
    va = audit["units_vertical_axis"]
    ms = audit["missingness"]
    bl = audit["bone_length"]
    sw = audit["identity_swaps"]
    jt = audit["jitter"]
    lb = audit["labels"]
    mk = audit["masks"]
    qc = audit["qc_notes"]

    L = []
    L.append("# Phase 0 audit report — Shrine Bowl pose data")
    L.append("")
    L.append(
        f"Generated by `{meta['generated_by']}` (seed {meta['seed']}, git `{meta['git_commit']}`, "
        f"UTC {meta['generated_at_utc']}). All numbers below are keys in `outputs/numbers.json` under `audit.*`."
    )
    L.append("")
    set_scope = " / ".join(
        f"{inv['n_clips_by_set'][s]} set {s}" for s in sorted(inv["n_clips_by_set"])
    )
    L.append(
        f"**Scope.** {inv['n_days_with_pose']} day(s) with pose ({', '.join(inv['days_with_pose'])}), "
        f"{inv['n_periods']} periods, {inv['n_reps']} reps, {inv['n_clips']} clips, "
        f"{inv['n_unique_player_ids_resolved']} resolved player IDs. "
        f"Clipped data: {set_scope}; "
        f"cameras {inv['n_clips_by_camera']}."
    )
    L.append("")
    L.extend(build_population_section(population))

    # 1 Inventory
    L.append("## 1. Inventory (`audit.inventory`)")
    L.append(f"- Days with pose: {inv['days_with_pose']} (all other years in reps.csv/clips.csv have no pose).")
    L.append(f"- Periods: {inv['n_periods']}; reps: {inv['n_reps']}; clips: {inv['n_clips']}.")
    L.append(f"- Clips per rep: {inv['clips_per_rep']}; reps with 2 clips: {inv['n_reps_with_2_clips']}.")
    L.append(
        f"- Players per clip: {inv['players_per_clip']} — every clip yields exactly 2 players: "
        f"{inv['n_clips_with_2_players']}/{inv['n_clips']}."
    )
    L.append("")

    # 2 Periods
    L.append("## 2. Periods (`audit.periods`)")
    L.append("| period | team | drill | reps | clips | set A/B | cameras | pose frames total | contact missing |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for p, d in per.items():
        L.append(
            f"| {p} | {d['team']} | {d['drill']} | {d['reps']} | {d['clips']} | "
            f"{d['set'].get('A', 0)}/{d['set'].get('B', 0)} | {d['cameras']} | "
            f"{d['n_frames_pose_total']} | {d['missing']['contact_frame']} |"
        )
    L.append("")
    days_txt = ", ".join(inv["days_with_pose"])
    L.append(
        f"- No wall-clock timestamps exist in `clips.csv`; only "
        f"{'date' if len(inv['days_with_pose']) == 1 else 'dates'} {days_txt}. "
        "Frame/time ranges per period are in `audit.periods.<period>`."
    )
    L.append("")

    # 3 Players
    L.append("## 3. Players (`audit.players`)")
    L.append(
        f"- Resolved player IDs: {pl['n_unique_player_ids']} by role {pl['by_role']}, by team {pl['by_team']}."
    )
    L.append(
        f"- Reps per player: min {pl['reps_per_player']['min']}, median {pl['reps_per_player']['median']}, "
        f"max {pl['reps_per_player']['max']}."
    )
    L.append(
        f"- Clip-level jersey rows (day): {pl['clip_jersey_raw']['rows']}, blank {pl['clip_jersey_raw']['blank']} "
        f"({_pct(pl['clip_jersey_raw']['blank'], pl['clip_jersey_raw']['rows'])})."
    )
    L.append(
        f"- Rep-level jersey resolved/unresolved: offense {pl['rep_jersey']['offense']['resolved']}/"
        f"{pl['rep_jersey']['offense']['unresolved']}, defense {pl['rep_jersey']['defense']['resolved']}/"
        f"{pl['rep_jersey']['defense']['unresolved']}; filled from the other clip: {pl['rep_jersey_filled_from_other_clip']}."
    )
    L.append(
        f"- Jersey disagreements between the 2 clips: {pl['jersey_disagreements']['n']} rep-role rows "
        f"(offense agree_false {pl['rep_jersey']['offense']['agree_false']}, defense {pl['rep_jersey']['defense']['agree_false']})."
    )
    L.append(
        f"- Players appearing in >1 year: {pl['n_player_ids_in_multiple_years']} (years in data: {pl['years_in_data']}; "
        f"multi-year comparison not estimable on this release)."
    )
    L.append(f"- Charted positions by role: {pl['positions_charted_by_role']}.")
    L.append("")

    # 4 Timing
    L.append("## 4. Timing (`audit.timing`)")
    L.append(f"- fps unique values: {tm['fps']['unique_values']} (n={tm['fps']['n_unique']}).")
    L.append(
        f"- Consecutive frame deltas: counts {tm['frame_deltas']['counts']} across {tm['frame_deltas']['n_pairs']} pairs; "
        f"gaps != 1 frame: {tm['frame_deltas']['n_gaps_ne_1']}."
    )
    L.append(
        f"- Effective sampling rate: median {tm['effective_sampling_rate_hz']['rate_median']:.4f} Hz "
        f"(min {tm['effective_sampling_rate_hz']['rate_min']:.4f}, max {tm['effective_sampling_rate_hz']['rate_max']:.4f})."
    )
    L.append(
        f"- Pose frames: total {tm['n_frames_pose']['total']} across {tm['n_frames_pose']['n_clips']} clips "
        f"(median {tm['n_frames_pose']['by_clip']['median']}, min {tm['n_frames_pose']['by_clip']['min']}, "
        f"max {tm['n_frames_pose']['by_clip']['max']})."
    )
    L.append(
        f"- Pose stops before `rep_end_frame` in {tm['pose_coverage_relative_to_rep_window']['n_pose_stops_before_rep_end']} of "
        f"{tm['pose_coverage_relative_to_rep_window']['n_clips_compared']} clips (median gap "
        f"{tm['pose_coverage_relative_to_rep_window']['gap_before_rep_end_frames'].get('median')} frames)."
    )
    L.append(
        f"- Pose last frame before contact in {tm['pose_coverage_relative_to_rep_window']['n_pose_last_before_contact']}/"
        f"{tm['pose_coverage_relative_to_rep_window']['n_clips_with_contact']} clips with contact."
    )
    L.append("")

    # 5 Contact
    L.append("## 5. Contact marker (`audit.contact_marker`)")
    L.append(
        f"- Clips with `contact_frame`: {ct['n_clips_with_contact']}/{ct['n_clips']} "
        f"({_pct(ct['n_clips_with_contact'], ct['n_clips'])}); missing {ct['n_clips_missing_contact']}."
    )
    L.append(
        f"- Reps with any contact: {ct['n_reps_with_any_contact']}/{ct['n_reps']}; with none: {ct['n_reps_with_no_contact']}."
    )
    L.append(
        f"- Missing contact by period {ct['missing_detail']['by_period']}, by camera {ct['missing_detail']['by_camera']}, "
        f"by set {ct['missing_detail']['by_set']}."
    )
    L.append(
        f"- `contact - rep_start`: median {ct['rep_start_to_contact']['frames'].get('median')} frames "
        f"({ct['rep_start_to_contact']['seconds'].get('median')} s); n={ct['rep_start_to_contact']['frames'].get('n')}."
    )
    L.append(
        f"- Contact inside pose range: {ct['contact_inside_pose_range']['n_inside']}/{ct['contact_inside_pose_range']['n_clips_with_contact']} "
        f"(before pose_first {ct['contact_inside_pose_range']['n_before_pose_first']}, after pose_last {ct['contact_inside_pose_range']['n_after_pose_last']})."
    )
    L.append(
        f"- `rep_start_frame` available {ct['rep_start_availability']['n_available']}/{inv['n_clips']}; `rep_end_frame` available "
        f"{ct['rep_end_availability']['n_available']}/{inv['n_clips']}. Snap column present: {ct['snap_column']['has_snap_column']}."
    )
    L.append("")

    # 6 Keypoints
    L.append("## 6. Keypoints, units, confidence (`audit.keypoints`)")
    L.append(
        f"- 2D: {kp['pose2d']['n_keypoints']} body_and_feet keypoints in keypoints.csv order; units pixels from top-left (1280x720, y down)."
    )
    L.append(
        f"- 3D: {kp['pose3d']['n_joints']} joints in joints3d.csv order; metres, per-player pelvis origin, camera axes, standard-size body. "
        f"Pelvis handling `{kp['pelvis_handling']}` (columns found: {kp['pelvis_columns_found']})."
    )
    L.append(
        f"- 2D-full: {kp['pose2d_full']['n_keypoints']} keypoints; groups {kp['pose2d_full']['keypoint_group_counts']} "
        f"(feet {kp['pose2d_full']['feet_group_count']}); raw values only, no cleaning flag."
    )
    L.append("")
    L.append("| source | n rows | missing conf | median conf | share >=0.5 | share >=0.65 | share >=0.9 |")
    L.append("|---|---|---|---|---|---|---|")
    for src in ("2d", "2d_full", "3d"):
        c = kp["confidence"][src]
        L.append(
            f"| {src} | {c.get('n_rows')} | {c.get('n_missing')} | {c.get('median')} | "
            f"{c.get('share_ge_0.5')} | {c.get('share_ge_0.65')} | {c.get('share_ge_0.9')} |"
        )
    L.append("")
    fl = kp["flag_distribution"]
    L.append(f"- Flag distribution (2D cleaned, 0 measured / 1 relabeled / 2 filled / 3 none): overall {fl['overall']}.")
    L.append(f"- Flags by keypoint group: { {k: v for k, v in fl['by_group'].items() if isinstance(v, dict) and 'n_rows' in v} }.")
    L.append(f"- Flags by set: {fl['by_set']}.")
    L.append(
        "- Cleaned-NaN by flag: "
        + "; ".join(
            f"flag {k}: n={v['n_rows']}, x_clean NaN {v['share_x_clean_nan']:.3f}, x_raw NaN {v['share_x_raw_nan']:.3f}"
            for k, v in fl["flag_vs_score_and_clean_nan"].items()
        )
        + "."
    )
    L.append("")

    # 7 Vertical axis
    L.append("## 7. Units / vertical axis (`audit.units_vertical_axis`)")
    L.append("| 3D axis | median(head-ankle) m | median(head-foot) m | left_foot var |")
    L.append("|---|---|---|---|")
    for ax, d in va["3d"]["axes"].items():
        L.append(
            f"| {ax} | {d['median_head_minus_ankle']:.4f} | {d['median_head_minus_foot']:.4f} | "
            f"{d['foot_coord_variance']['left_foot']:.5f} |"
        )
    L.append("")
    L.append(
        f"- Chosen 3D vertical axis: **{va['3d']['chosen_axis']}** (head above feet; sign: coordinate increases downward). "
        f"Median head height above pelvis origin: {va['3d']['head_height_above_pelvis_origin_median_m']:.3f} m."
    )
    L.append(
        f"- 2D: median(nose_y - ankle_y) = {va['2d']['median_head_minus_ankle_y_px']['median']} px; "
        f"share nose above ankles: {_pct(va['2d']['share_head_above_ankle_y']['n'], va['2d']['share_head_above_ankle_y']['denominator'])}."
    )
    L.append(
        f"- Pelvis-relative check: all pelvis rows zero: {va['pelvis_relative_check']['pelvis_all_zero']} "
        f"(handling {va['pelvis_relative_check']['pelvis_handling']})."
    )
    L.append("")

    # 8 Missingness
    L.append("## 8. Missingness (`audit.missingness`)")
    L.append(f"- Overall by source: {ms['overall_by_source']}")
    cw = ms["contact_windows"]
    wrist_2d = cw["wrists_elbows_2d"]["wrist_clips_reps_contact_window"]
    L.append(
        f"- Wrist contact window (2D, usable flag∈{{0,1}} & conf>=0.5): clips {wrist_2d['n_clips_usable_0.5']}/"
        f"{wrist_2d['n_clips_total']} (of {wrist_2d['n_clips_with_contact']} with contact), reps {wrist_2d['n_reps_usable_0.5']}/"
        f"{wrist_2d['n_reps_total']}."
    )
    wsum_all = ms["contact_windows"]["wrist_usable_summary_2d"]
    L.append(
        "- Wrist usable share by window/set/role (2D, flag∈{0,1} & conf>=0.5): "
        + "; ".join(
            f"{r['window']} {r['set']} {r['role']}: {_pct(r['n_usable_0.5'], r['n_rows'])} (n={r['n_rows']})"
            for r in wsum_all
        )
        + "."
    )
    L.append(f"- Window definition: {cw['definition']}")
    L.append(f"- Frame-bin table for 2D wrists: `audit.missingness.contact_windows.wrist_frame_bins_2d`.")
    L.append("")

    # 9 Bone length
    L.append("## 9. Bone-length stability (`audit.bone_length`)")
    L.append("| source | measure | median length | median CV | share frames >20% from series median |")
    L.append("|---|---|---|---|---|")
    for src in ("2d", "3d"):
        for name, d in bl[src]["measures"].items():
            L.append(
                f"| {src} | {name} | {d['length_median']} | {d['cv_median']} | "
                f"{d['share_frames_gt_20pct_from_series_median']} |"
            )
    L.append("")
    L.append(f"- 3D constant-by-construction check: {bl['3d']['cv_near_zero_check']['interpretation']}")
    L.append("")

    # 10 Swaps
    L.append("## 10. Identity swaps — proxy [CHECK] (`audit.identity_swaps`)")
    L.append(f"- {sw['definition']}")
    L.append(
        f"- Clips with any suspect frame: {sw['n_clips_with_any_suspect_frame']}/{sw['n_clips_evaluated']}; "
        f"frames evaluated {sw['n_frames_evaluated']}."
    )
    L.append(f"- Diagnostic: {sw['diagnostic']}")
    L.append(f"- By set: {sw['counts_by_set']}")
    L.append(f"- Alternative crossing proxy: {sw['alternative_proxy']}")
    L.append("")

    # 11 Jitter
    L.append("## 11. Jitter (`audit.jitter`)")
    L.append("| source | keypoint | median per-series RMS(d2) | IQR (q25-q75) | median per-series median|d2| | first-diff median |")
    L.append("|---|---|---|---|---|---|")
    for src in ("2d", "3d"):
        for k, d in jt[src]["per_keypoint"].items():
            L.append(
                f"| {src} | {k} | {d['rms_median']} | {d['rms_q25']}–{d['rms_q75']} | "
                f"{d['median_abs_d2']} | {d['first_diff_median']} |"
            )
    L.append("")
    L.append(f"- Score distributions by set: {jt['score_distributions_by_set']}")
    L.append("")

    # 12 Labels
    L.append("## 12. Labels (`audit.labels`)")
    L.append(
        f"- Charting rows for the day: {lb['charting_rows_day']} by side {lb['charting_rows_by_side']}; outcome counts "
        f"{lb['charting_outcome_counts_including_blank']}; positions {lb['positions_by_side']}."
    )
    L.append(f"- Label mapping: `{LABEL_MAPPING_VERSION}` — {LABEL_MAPPING_DEFINITION}")
    L.append("")
    L.append("| role | reps | jersey resolved | charting row matched | outcome non-blank | binary defined | win rate |")
    L.append("|---|---|---|---|---|---|---|")
    for role in ("OL", "DL"):
        f = lb["funnel"][role]
        w = lb["binary_win_rate_by_role"][role]
        L.append(
            f"| {role} | {f['reps']} | {f['jersey_resolved']} | {f['charting_row_matched']} | "
            f"{f['outcome_nonblank']} | {f['binary_defined']} | {w['win_rate']} |"
        )
    L.append("")
    L.append(
        f"- Reps with both roles binary defined: {lb['n_reps_both_binary_defined']}; combo table {lb['outcome_combo_table']}."
    )
    L.append(
        f"- grades.csv overlap with the day: {lb['grades']['rows_matching_day_reps']}/{inv['n_reps']} — usable: {lb['grades']['usable_for_day']} (D8)."
    )
    L.append("")

    # 13 Masks
    L.append("## 13. Masks (`audit.masks`)")
    mkf = mk["field_lines"]
    L.append(
        f"- field_lines files {mkf['n_clips_with_file']}/{mk['n_clips_total']}; masks {mkf['n_masks_total']}; "
        f"frames with any line {mkf['n_frames_with_any_line']}/{mkf['total_clip_frames']} clip frames "
        f"({_pct(mkf['n_frames_with_any_line'], mkf['total_clip_frames'])})."
    )
    L.append(
        f"- end_zone files {mk['end_zone']['n_files']}; by period {mk['end_zone']['by_period']}, "
        f"camera {mk['end_zone']['by_camera']}, set {mk['end_zone']['by_set']}."
    )
    L.append(f"- Sample npz: {mk['sample']}")
    L.append(f"- Metric scale: {mkf['scale_feasibility']['verdict']}")
    L.append("")

    # 14 QC notes
    L.append("## 14. QC notes (`audit.qc_notes`)")
    for n in qc:
        L.append(f"- {n}")
    L.append("")

    # Phase 1 implications
    L.append("## What this means for Phase 1")
    L.append(
        f"- **Contact alignment.** `contact_frame` exists for {ct['n_clips_with_contact']}/{ct['n_clips']} clips "
        f"({_pct(ct['n_clips_with_contact'], ct['n_clips'])}); {ct['n_reps_with_no_contact']}/{ct['n_reps']} reps have no contact on either clip; "
        f"snap does not exist as a column. Use contact, and report the missing-contact clips rather than dropping them silently."
    )
    wsum = {r["window"] + "|" + r["set"] + "|" + r["role"]: r for r in ms["contact_windows"]["wrist_usable_summary_2d"]}
    wsh = ", ".join(
        f"{k}={_pct(v['n_usable_0.5'], v['n_rows'])}" for k, v in wsum.items() if k.startswith("contact|")
    )
    L.append(
        f"- **Wrist/hand availability.** Usable 2D wrist share in the contact window (flag∈{{0,1}} & conf>=0.5): "
        f"{wsh}; clips with any usable wrist observation {wrist_2d['n_clips_usable_0.5']}/{wrist_2d['n_clips_total']} "
        f"({wrist_2d['n_reps_usable_0.5']}/{wrist_2d['n_reps_total']} reps). See the 2D-full hand table in the same window "
        f"(raw only, no cleaning flag)."
    )
    L.append(
        f"- **Vertical axis.** 3D vertical is the y axis (median head-ankle {va['3d']['axes']['y']['median_head_minus_ankle']:.3f} m, "
        f"foot variance smallest on y); 2D pixel y also runs downward with the head above the ankles. Pelvis rows are at the origin by construction."
    )
    L.append(
        f"- **Geometry / scale.** 3D pose is per-player pelvis-relative (standard-size body, metres); no cross-player distance or body size. "
        f"Field-line masks exist for {mkf['n_clips_with_file']}/{mk['n_clips_total']} clips; a 2D pixel + field-line metric scale looks "
        f"feasible but is not fitted yet [CHECK]."
    )
    L.append(
        f"- **Labels.** Funnel OL: {lb['funnel']['OL']['binary_defined']}/{inv['n_reps']} binary defined; DL: {lb['funnel']['DL']['binary_defined']}/{inv['n_reps']}; "
        f"both: {lb['n_reps_both_binary_defined']}/{inv['n_reps']}. grades.csv is unusable on this release (0 overlap)."
    )
    L.append(
        f"- **Bone lengths / jitter.** 2D per-series median CV (upper arm/forearm) and jitter are reported above; "
        f"3D lengths are near-constant (standard-size body) so the invariance check is weakly informative there."
    )
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------------------
# QC notes + main
# --------------------------------------------------------------------------------------
def build_qc_notes(audit):
    inv = audit["inventory"]
    per = audit["periods"]
    pl = audit["players"]
    tm = audit["timing"]
    ct = audit["contact_marker"]
    kp = audit["keypoints"]
    ms = audit["missingness"]
    tmpr = ms["contact_windows"]["wrists_elbows_2d"]["wrist_clips_reps_contact_window"]
    lb = audit["labels"]
    mk = audit["masks"]
    bl = audit["bone_length"]
    notes = []
    notes.append(
        f"One day/year only: pose exists for {inv['days_with_pose']} ({inv['n_periods']} periods, {inv['n_reps']} reps, "
        f"{inv['n_clips']} clips); reps.csv/clips.csv list five years but pose/masks exist only for this day. "
        "Multi-year questions (player in >1 year, leave-one-year-out) are N/A on this release."
    )
    twin = [p for p, d in per.items() if len(d["cameras"]) > 1]
    cams_txt = " and ".join(sorted(inv["n_clips_by_camera"]))
    notes.append(
        f"Periods with two cameras: {twin} ({len(twin)}/{inv['n_periods']}); cameras are {cams_txt} only and the two clips of a rep are not synchronised (align via rep_start_frame)."
    )
    notes.append(
        f"Set B share: {inv['n_clips_by_set'].get('B', 0)}/{inv['n_clips']} clips "
        f"({_pct(inv['n_clips_by_set'].get('B', 0), inv['n_clips'])}); set is a clip attribute, a rep's clips can differ."
    )
    notes.append(
        f"pose stops before rep_end_frame in {tm['pose_coverage_relative_to_rep_window']['n_pose_stops_before_rep_end']}/"
        f"{tm['pose_coverage_relative_to_rep_window']['n_clips_compared']} clips; pose_last before contact in "
        f"{tm['pose_coverage_relative_to_rep_window']['n_pose_last_before_contact']}/{tm['pose_coverage_relative_to_rep_window']['n_clips_with_contact']}."
    )
    notes.append(
        f"contact_frame missing for {ct['n_clips_missing_contact']}/{ct['n_clips']} clips "
        f"({ct['n_reps_with_no_contact']} reps have no contact on any clip); rep_start_frame missing for "
        f"{ct['rep_start_availability']['n_missing']} clip, rep_end_frame for {ct['rep_end_availability']['n_missing']} clip. No snap column exists."
    )
    notes.append(
        f"jerseys.csv clip-level blanks: {pl['clip_jersey_raw']['blank']}/{pl['clip_jersey_raw']['rows']} rows; "
        f"jersey disagreements between clips: {pl['jersey_disagreements']['n']}; reps with unresolved jersey: "
        f"offense {pl['rep_jersey']['offense']['unresolved']}, defense {pl['rep_jersey']['defense']['unresolved']}. "
        "Unresolved jersey -> player_id NULL and label_source none unless the rep+side has exactly one charting row (unique_side)."
    )
    notes.append(
        f"pose2d cleaning: flag 0/1/2/3 = {kp['flag_distribution']['overall']}; flag 3 has NaN cleaned x/y by construction. "
        "pose2d_full has no cleaning columns; hand keypoints are raw and sparser."
    )
    notes.append(
        f"Wrists in contact window (2D, usable flag in {{0,1}} & conf>=0.5): {tmpr['n_clips_usable_0.5']}/{tmpr['n_clips_total']} clips; "
        f"of {tmpr['n_clips_with_contact']} clips with contact. Frame-bin table in `audit.missingness.contact_windows.wrist_frame_bins_2d`."
    )
    notes.append(
        f"3D pose: pelvis row emitted at origin (0,0,0) with pelvis_conf; raw has {kp['pelvis_columns_found']}. "
        f"Vertical axis is y (median head-ankle {audit['units_vertical_axis']['3d']['axes']['y']['median_head_minus_ankle']:.3f} m); "
        "foot variance smallest on y; 2D pixel y also increases downward."
    )
    notes.append(
        f"3D is a standard-size body, pelvis-relative, metres, camera axes: no field position, no inter-player distances, no body size. "
        f"3D bone lengths are near-constant (max median CV {bl['3d']['cv_near_zero_check']['max_cv_median']:.4f}): {bl['3d']['cv_near_zero_check']['interpretation']}."
    )
    notes.append(
        f"Labels: charting outcome covers {lb['reps_covered_by_charting']}/{inv['n_reps']} reps ({lb['charting_rows_day']} rows, includes blanks); "
        f"binary defined OL {lb['funnel']['OL']['binary_defined']}/{inv['n_reps']}, DL {lb['funnel']['DL']['binary_defined']}/{inv['n_reps']}; "
        f"both {lb['n_reps_both_binary_defined']}/{inv['n_reps']}. grades.csv has {lb['grades']['rows_matching_day_reps']}/{inv['n_reps']} overlap with the day and cannot be used (D8)."
    )
    notes.append(
        f"Labels are rep-level: one charting row per rep+player; both camera clips of a rep inherit the same label; no per-camera label exists."
    )
    notes.append(
        f"masks/: field_lines {mk['field_lines']['n_clips_with_file']}/{mk['n_clips_total']} clips "
        f"({_pct(mk['field_lines']['n_clips_with_file'], mk['n_clips_total'])}), end_zone {mk['end_zone']['n_files']} clips, "
        f"jersey_numbers {mk['jersey_numbers']['n_files_day']} clips; field-line-to-metric scale not fitted in Phase 0 [CHECK]."
    )
    notes.append(
        "Canonical row order: clip_id asc, player asc as string (defense before offense), frame_idx asc, keypoint in keypoints.csv / joints3d.csv file order; deterministic, verified by tests."
    )
    notes.append(
        "videos/ and body3d/ are absent from this release (D6); Conor 2026-12-15 22:49 says body3d will be supplied tomorrow. All geometry audits here use pose2d, pose2d_full, pose3d and masks only; no shared-frame 3D geometry (camera_t/focal_length) is possible yet, and the pipeline makes no 2D-only assumption."
    )
    notes.append(
        "Long pose tables carry the clip-level jersey reading from jerseys.csv (NaN where blank); reps.parquet carries the rep-level resolved jersey and player_id; pose/boxes player_id is the rep-level resolved id (NULL when unresolved)."
    )
    notes.append(
        f"Identity-swap evidence is a PROXY only (no ground-truth identity in the release): "
        f"{audit['identity_swaps']['n_clips_with_any_suspect_frame']}/{audit['identity_swaps']['n_clips_evaluated']} clips have >=1 suspect frame [CHECK]; "
        f"the one-frame jump criterion detected {audit['identity_swaps']['diagnostic']['n_jump_frames_total']} frames (uninformative), "
        f"crossing detected {audit['identity_swaps']['diagnostic']['n_cross_frames_total']}."
    )
    return notes


def main():
    t0 = time.time()
    no_stamp = "--no-stamp" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)

    log("[load] small tables ...")
    clips, reps, players, keypoints, joints3d, charting, grades, jerseys = load_small()
    maps = Maps(clips, reps)
    periods = sorted(clips.period.astype(str).unique())
    raw_clips_cols = pd.read_csv(RAW / "clips.csv", nrows=1, encoding="utf-8").columns.tolist()
    raw3d_cols = pq.ParquetFile(RAW / "pose3d" / f"{periods[0]}.parquet").schema_arrow.names
    pelvis_cols = [c for c in raw3d_cols if str(c).startswith("pelvis")]
    pelvis_xyz_present = all(f"pelvis_{a}" in raw3d_cols for a in ("x", "y", "z"))

    audit_inv = block_inventory(clips, reps, players, keypoints, joints3d)
    audit_per = block_periods(clips, reps)
    audit_pl = block_players(clips, reps, players, jerseys)
    audit_tm = block_timing(clips, maps)
    audit_ct = block_contact(clips, raw_clips_cols)
    log("[audit] small blocks done")

    log("[load] canonical pose2d ...")
    d2 = pd.read_parquet(ART / "pose2d.parquet")
    res2d = audit_pose2d(d2, clips, maps, keypoints)
    del d2
    gc.collect()
    log(f"[audit] pose2d done (rss {rss_str()} MB)")

    log("[load] canonical pose3d ...")
    d3 = pd.read_parquet(ART / "pose3d.parquet")
    res3d = audit_pose3d(d3, clips, maps, joints3d)
    del d3
    gc.collect()
    log(f"[audit] pose3d done (rss {rss_str()} MB)")

    log("[audit] streaming canonical pose2d_full ...")
    resfull = audit_pose2d_full(clips, keypoints, maps)
    log(f"[audit] pose2d_full done (rss {rss_str()} MB)")

    # ---------------- keypoints block ----------------
    kp_csv_23 = keypoints[keypoints.body_and_feet == 1].sort_values("index")
    kp_block = {
        "pelvis_handling": "origin_zero",
        "pelvis_columns_found": pelvis_cols,
        "pose3d_pelvis_xyz_columns_present": bool(pelvis_xyz_present),
        "pose2d": {
            "n_keypoints": int(len(kp_csv_23)),
            "names_in_order": res2d["keypoint_names_in_canonical_order"],
            "keypoints_csv_index_order": [
                {"index": int(r.index), "name": str(r.name)} for r in kp_csv_23.itertuples(index=False)
            ],
            "order_matches_keypoints_csv": bool(res2d["keypoint_order_matches_keypoints_csv"]),
            "units": "pixels from video top-left corner (1280x720); x right, y down; cleaned values in x,y; raw values in x_raw,y_raw; confidence is the model score (README: about 2 and above is confident, not scaled 0-1)",
            "raw_boxes": "box_x1..box_y2 carried in artifacts/boxes2d.parquet (one row per clip/player/frame)",
            "n_rows": res2d["n_rows"],
        },
        "pose3d": {
            "n_joints": int(len(joints3d)),
            "names_in_order": res3d["joint_names_in_canonical_order"],
            "order_matches_joints3d_csv": bool(res3d["joint_order_matches_joints3d_csv"]),
            "units": "metres relative to each player's pelvis, along camera axes (x right of image, y down, z away from camera), standard-size body (README); not for field position, distances or body size",
            "pelvis_handling": "origin_zero",
            "pelvis_columns_found": pelvis_cols,
            "pelvis_zero_check": res3d["pelvis"],
            "n_rows": res3d["n_rows"],
        },
        "pose2d_full": {
            "n_keypoints": int(len(resfull["names"])),
            "names_in_order": resfull["names"],
            "keypoint_group_counts": resfull["keypoint_group_counts"],
            "feet_group_count": int(sum(1 for n in resfull["names"] if ("toe" in n or "heel" in n))),
            "units": "pixels from video top-left (1280x720); raw x,y only (no cleaning columns); conf is the model score (not 0-1)",
            "n_rows": resfull["n_rows"],
        },
        "confidence": {
            "2d": res2d["conf"],
            "2d_full": resfull["conf"],
            "3d": res3d["conf"],
            "by_set": {"2d": res2d["conf_by_set"], "2d_full": resfull["conf_by_set"], "3d": res3d["conf_by_set"]},
            "by_role": {"2d": res2d["conf_by_role"], "2d_full": resfull["conf_by_role"], "3d": res3d["conf_by_role"]},
        },
        "missing_score_counts": {
            "2d": int(res2d["conf"]["n_missing"]),
            "2d_full": int(resfull["n_conf_missing"]),
            "3d": int(res3d["conf"]["n_missing"]),
        },
        "flag_distribution": res2d["flags"],
    }

    # ---------------- missingness block ----------------
    def _wrist_summary(records):
        out = []
        for wname in ("contact", "before", "pm025"):
            for s_ in sorted(set(r["set"] for r in records)):
                for role_ in ("OL", "DL"):
                    rr = [r for r in records if r["window"] == wname and r["set"] == s_ and r["role"] == role_
                          and r["keypoint"] in ("left_wrist", "right_wrist")]
                    if not rr:
                        continue
                    n = sum(r["n_rows"] for r in rr)
                    u05 = sum(r["usable_0.5"]["n"] for r in rr)
                    u065 = sum(r["usable_0.65"]["n"] for r in rr)
                    out.append({
                        "window": wname, "set": s_, "role": role_, "keypoints": "left_wrist+right_wrist",
                        "n_rows": int(n), "n_usable_0.5": int(u05), "share_usable_0.5": share(int(u05), int(n)),
                        "n_usable_0.65": int(u065), "share_usable_0.65": share(int(u065), int(n)),
                        "share_flag3": share(sum(r["n_rows"] * (r["share_flag3"] or 0.0) for r in rr), n) if n else None,
                    })
        return out

    ms_block = {
        "definition": {
            "core_frames": "every row of the canonical long tables; no row filtering",
            "share_nan_xy": "share of rows with NaN x or NaN y for 2d/2d_full; for 3d share_nan_xyz uses x or y or z",
            "share_conf_lt": "share of rows with conf < threshold; NaN conf is not counted below (see share_conf_missing)",
            "usable_2d": "flag in {0,1} and non-NaN x,y and conf >= threshold; threshold 0.5 reported and 0.65 alongside",
            "usable_3d": "pose3d has no cleaning flag: non-NaN x,y,z and conf >= threshold",
            "usable_2d_full": "pose2d_full has no cleaning flag: non-NaN x,y and conf >= threshold",
        },
        "overall_by_source": {
            "2d": res2d["overall_missing"],
            "2d_full": resfull["overall_missing"],
            "3d": res3d["overall_missing"],
        },
        "by_source_role_set_period_keypoint": (
            res2d["missingness_records"] + res3d["missingness_records"] + resfull["missingness_records"]
        ),
        "by_keypoint_overall": (
            res2d["missingness_by_keypoint_overall"]
            + res3d["missingness_by_keypoint_overall"]
            + resfull["missingness_by_keypoint_overall"]
        ),
        "contact_windows": {
            "definition": res2d["contact_windows"]["definition"],
            "usable_definition_2d": res2d["contact_windows"]["usable_definition"],
            "wrists_elbows_2d": {
                "records": res2d["contact_windows"]["records"],
                "wrist_clips_reps_contact_window": res2d["contact_windows"]["wrist_clips_reps_contact_window"],
                "wrist_clips_reps_pm025_window": res2d["contact_windows"]["wrist_clips_reps_pm025_window"],
            },
            "wrists_3d": {
                "usable_definition": res3d["contact_windows"]["usable_definition_3d"],
                "records": res3d["contact_windows"]["records"],
                "wrist_clips_reps_contact_window": res3d["contact_windows"]["wrist_clips_reps_contact_window"],
                "wrist_clips_reps_pm025_window": res3d["contact_windows"]["wrist_clips_reps_pm025_window"],
            },
            "hands_2d_full": {
                "definition": resfull["hands_window_definition"],
                "records": resfull["hands_windows"],
            },
            "wrist_frame_bins_2d": res2d["wrist_frame_bins"],
            "wrist_usable_summary_2d": _wrist_summary(res2d["contact_windows"]["records"]),
        },
    }

    # ---------------- other blocks ----------------
    audit_tm["duplicate_frame_rows"]["duplicate_clip_player_frame_keypoint_pose2d"] = int(
        res2d["duplicate_clip_player_frame_keypoint_rows"]
    )
    audit_tm["duplicate_frame_rows"]["duplicate_clip_player_frame_keypoint_pose3d"] = int(
        res3d["duplicate_clip_player_frame_keypoint_rows"]
    )

    va_block = {
        "3d": res3d["vertical_axis_3d"],
        "2d": res2d["vertical_axis_2d"],
        "pelvis_relative_check": {
            "pelvis_handling": "origin_zero" if not pelvis_xyz_present else "xyz_columns",
            "pelvis_columns_found": pelvis_cols,
            "pelvis_rows_all_zero_x": res3d["pelvis"]["share_x_eq_0"] == 1.0,
            "pelvis_rows_all_zero_y": res3d["pelvis"]["share_y_eq_0"] == 1.0,
            "pelvis_rows_all_zero_z": res3d["pelvis"]["share_z_eq_0"] == 1.0,
            "pelvis_all_zero": bool(
                res3d["pelvis"]["share_x_eq_0"] == 1.0
                and res3d["pelvis"]["share_y_eq_0"] == 1.0
                and res3d["pelvis"]["share_z_eq_0"] == 1.0
            ),
            "median_head_height_above_origin_m": res3d["vertical_axis_3d"]["head_height_above_pelvis_origin_median_m"],
        },
    }
    bl_block = {"2d": res2d["bone_length_2d"], "3d": res3d["bone_length_3d"]}
    jt_block = {
        "2d": res2d["jitter_2d"],
        "3d": res3d["jitter_3d"],
        "score_distributions_by_set": {
            "2d": res2d["conf_by_set"],
            "2d_full": resfull["conf_by_set"],
            "3d": res3d["conf_by_set"],
        },
        "smoothing": "none applied in Phase 0",
    }
    audit_lb = block_labels(reps, charting, grades, clips)
    log("[audit] labels done")
    audit_mk = block_masks(clips)
    log(f"[audit] masks done (rss {rss_str()} MB)")

    # build ordered audit dict
    audit = {}
    audit["inventory"] = audit_inv
    audit["periods"] = audit_per
    audit["players"] = audit_pl
    audit["timing"] = audit_tm
    audit["contact_marker"] = audit_ct
    audit["keypoints"] = kp_block
    audit["units_vertical_axis"] = va_block
    audit["missingness"] = ms_block
    audit["bone_length"] = bl_block
    audit["identity_swaps"] = res2d["identity_swaps"]
    audit["jitter"] = jt_block
    audit["labels"] = audit_lb
    audit["masks"] = audit_mk
    audit["qc_notes"] = build_qc_notes(audit)

    # free big arrays before serialising
    del resfull, res2d, res3d
    gc.collect()

    # ---------------- meta / numbers.json ----------------
    git_commit = None
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_commit = None
    meta = {
        "generated_by": "src/01_audit.py",
        "seed": SEED,
        "git_commit": None if no_stamp else git_commit,
        "generated_at_utc": None if no_stamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    out_path = OUT / "numbers.json"
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    # the recorded analysis-population declaration (the audit itself still covers both sets)
    population = analysis_population.population_record(clips, reps)
    new_obj = {"meta": meta, "label_mapping": LABEL_MAPPING, "audit": jsonable(audit),
               "population": population}
    for k, v in existing.items():
        if k not in new_obj:
            new_obj[k] = v
    out_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    log(f"[write] {out_path} ({out_path.stat().st_size / 1e3:.0f} kB)")

    report = build_report(jsonable(audit), meta, population=population)
    (OUT / "audit_report.md").write_text(report, encoding="utf-8", newline="\n")
    log(f"[write] {OUT / 'audit_report.md'}")
    log(f"[done] elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()
