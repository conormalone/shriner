#!/usr/bin/env python3
"""00_canonicalize.py -- Phase 0 canonicalization of the Shrine Bowl pose data.

Reads raw data at ~/data/shrine (read-only), discovers which periods have pose,
and writes canonical Parquet tables to artifacts/:

    clips.parquet        143 rows   (one per pose clip)
    reps.parquet          86 rows   (one per rep, wide per role)
    players.parquet                  (one per resolved player_id)
    pose2d.parquet        23 kp x 2 players x sum(n_frames_pose)
    pose3d.parquet        26 joints x 2 players x sum(n_frames_pose)   (pelvis = origin 0)
    pose2d_full.parquet   133 kp x 2 players x sum(n_frames_pose)      (streamed per clip)
    boxes2d.parquet                  (one row per clip/player/frame)

Implements PHASE0_SPEC.md exactly.  No arbitrary gates: every count is reported.
Never writes to the raw data directory.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import resource
except Exception:  # pragma: no cover - Windows has no resource module
    resource = None

SEED = 42
REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SHRINE_RAW", str(Path.home() / "data" / "shrine")))
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
LABEL_MAPPING_VERSION = "PROVISIONAL_P1_v1"
PLAYER_ORDER = ["offense", "defense"]
PLAYER_CATS = ["defense", "offense"]  # sorted lexicographically: canonical row order
ROLE_BY_PLAYER = {"offense": "OL", "defense": "DL"}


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
# Metadata discovery
# --------------------------------------------------------------------------------------
def discover_raw():
    """Discover the periods that have pose and load the day's metadata."""
    pose2d_dir = RAW / "pose2d"
    if not pose2d_dir.is_dir():
        raise SystemExit(f"pose2d directory not found: {pose2d_dir}")
    periods = sorted(p.stem for p in pose2d_dir.glob("*.parquet"))
    if not periods:
        raise SystemExit(f"no pose2d parquet files in {pose2d_dir}")

    clips_all = pd.read_csv(RAW / "clips.csv", encoding="utf-8")
    reps_all = pd.read_csv(RAW / "reps.csv", encoding="utf-8")
    missing_cols = [
        c
        for c in [
            "clip_id", "rep_id", "set", "period", "rep", "camera", "year",
            "frames", "fps", "width", "height", "pose_first_frame",
            "pose_last_frame", "rep_start_frame", "contact_frame", "rep_end_frame",
        ]
        if c not in clips_all.columns
    ]
    if missing_cols:
        raise SystemExit(f"clips.csv missing required columns: {missing_cols}")

    clips = clips_all[clips_all.period.isin(periods)].copy()
    clips = clips.sort_values("clip_id").reset_index(drop=True)
    reps = reps_all[reps_all.rep_id.isin(clips.rep_id)].copy()
    reps = reps.sort_values("rep_id").reset_index(drop=True)

    keypoints = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8").sort_values("index").reset_index(drop=True)
    joints3d = pd.read_csv(RAW / "joints3d.csv", encoding="utf-8")

    log(
        f"[discover] periods with pose: {len(periods)} -> "
        f"{clips.rep_id.nunique()} reps, {len(clips)} clips"
    )
    return periods, clips, reps, keypoints, joints3d


# --------------------------------------------------------------------------------------
# Keypoint / joint metadata
# --------------------------------------------------------------------------------------
def pose2d_keypoints(keypoints: pd.DataFrame):
    kp = keypoints[keypoints["body_and_feet"] == 1].sort_values("index")
    names = kp["name"].tolist()
    if len(names) != 23:
        raise SystemExit(f"expected 23 body_and_feet keypoints, found {len(names)}: {names}")
    return names


def identity_from_jerseys(clips: pd.DataFrame, reps: pd.DataFrame, jerseys: pd.DataFrame):
    """Resolve rep-level jersey / player_id and label matching (PROVISIONAL P1).

    Returns
    -------
    clip_jersey : dict (clip_id, player) -> float jersey or NaN
    rep_role : dict (rep_id, role) -> dict with jersey, jersey_agree, player_id,
               label_source, n_chart_rows, position, outcome, win
    """
    # clip-level jersey readings, keyed (clip_id, player)
    clip_jersey = {}
    for row in jerseys[["clip_id", "player", "jersey"]].itertuples(index=False):
        try:
            val = float(row.jersey)
        except (TypeError, ValueError):
            val = np.nan
        clip_jersey[(row.clip_id, row.player)] = val

    charting = pd.read_csv(RAW / "charting.csv", encoding="utf-8")
    for c in ["rep_id", "side", "position", "jersey", "outcome"]:
        if c not in charting.columns:
            raise SystemExit(f"charting.csv missing required column: {c}")
    charting = charting[charting.rep_id.isin(reps.rep_id)].copy()
    charting["side"] = charting["side"].astype(str).str.strip().str.lower()
    charting["outcome"] = charting["outcome"].map(
        lambda v: None if pd.isna(v) or str(v).strip() == "" else str(v).strip().lower()
    )
    charting["position"] = charting["position"].map(
        lambda v: None if pd.isna(v) or str(v).strip() == "" else str(v).strip()
    )

    clips_by_rep = clips.groupby("rep_id")["clip_id"].apply(list).to_dict()
    rep_meta = reps.set_index("rep_id").to_dict("index")

    rep_role = {}
    for rep_id, meta in rep_meta.items():
        team = str(meta["team"]).strip()
        rep_clips = clips_by_rep.get(rep_id, [])
        for player in PLAYER_ORDER:
            role = ROLE_BY_PLAYER[player]
            vals = [clip_jersey.get((cid, player), np.nan) for cid in rep_clips]
            vals_nonblank = [v for v in vals if not (v is None or (isinstance(v, float) and np.isnan(v)))]
            nvals = len(vals_nonblank)

            jersey_agree = np.nan
            if len(rep_clips) == 2 and len(vals) == 2 and nvals == 2:
                if vals_nonblank[0] == vals_nonblank[1]:
                    jersey_agree = True
                else:
                    jersey_agree = False

            if nvals == 0:
                jersey = np.nan
            elif len(rep_clips) == 2 and nvals == 2:
                jersey = vals_nonblank[0] if jersey_agree else np.nan
            else:
                # one non-blank reading (single-clip rep, or one clip blank): fill from it
                jersey = vals_nonblank[0]

            if not np.isnan(jersey):
                jersey = float(int(round(jersey)))
                player_id = f"{team}_{player}_{int(round(jersey))}".lower()
            else:
                player_id = None

            rows = charting[(charting.rep_id == rep_id) & (charting.side == player)]
            n_chart = int(len(rows))
            label_source = "none"
            matched = None
            if not np.isnan(jersey):
                mm = rows[rows["jersey"].notna() & (rows["jersey"].astype(float) == jersey)]
                if len(mm) == 1:
                    label_source = "jersey"
                    matched = mm.iloc[0]
                else:
                    if len(mm) > 1:
                        log(
                            f"[CHECK] {rep_id} {player}: {len(mm)} charting rows match "
                            f"jersey {int(jersey)}; left unmatched"
                        )
            else:
                if len(rows) == 1:
                    label_source = "unique_side"
                    matched = rows.iloc[0]

            position = None
            outcome = None
            win = np.nan
            if matched is not None:
                position = matched["position"]
                outcome = matched["outcome"]
                if outcome == "positive":
                    win = 1.0
                elif outcome in ("neutral", "negative"):
                    win = 0.0

            rep_role[(rep_id, player)] = {
                "jersey": jersey,
                "jersey_agree": jersey_agree,
                "player_id": player_id,
                "label_source": label_source,
                "n_chart_rows": n_chart,
                "position": position,
                "outcome": outcome,
                "win": win,
            }

    return clip_jersey, rep_role


OUTCOME_TOKEN = {"positive": "pos", "neutral": "neu", "negative": "neg"}


def build_clips(clips: pd.DataFrame, pose2d_player_counts: dict[int, int]) -> pd.DataFrame:
    df = clips[
        [
            "clip_id", "rep_id", "set", "period", "rep", "camera", "year",
            "frames", "fps", "width", "height", "pose_first_frame",
            "pose_last_frame", "rep_start_frame", "contact_frame", "rep_end_frame",
        ]
    ].copy()
    df["rep"] = df["rep"].astype("int64")
    df["year"] = df["year"].astype("int32")
    df["frames"] = df["frames"].astype("int64")
    df["fps"] = df["fps"].astype("float64")
    df["width"] = df["width"].astype("int32")
    df["height"] = df["height"].astype("int32")
    df["pose_first_frame"] = df["pose_first_frame"].astype("int64")
    df["pose_last_frame"] = df["pose_last_frame"].astype("int64")
    for c in ["rep_start_frame", "contact_frame", "rep_end_frame"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["n_frames_pose"] = (df["pose_last_frame"] - df["pose_first_frame"] + 1).astype("int64")
    df["has_contact"] = df["contact_frame"].notna()
    df["has_rep_start"] = df["rep_start_frame"].notna()
    span = df["pose_first_frame"]
    df["t_start_rel_ms"] = (df["rep_start_frame"] - span) / df["fps"] * 1000.0
    df["t_contact_rel_ms"] = (df["contact_frame"] - span) / df["fps"] * 1000.0
    df["t_end_rel_ms"] = (df["rep_end_frame"] - span) / df["fps"] * 1000.0
    df["n_players"] = df["clip_id"].map(pose2d_player_counts).fillna(0).astype("int32")
    df = df.sort_values("clip_id").reset_index(drop=True)
    return df


def build_reps(reps: pd.DataFrame, clips: pd.DataFrame, rep_role: dict) -> pd.DataFrame:
    n_clips = clips.groupby("rep_id").size().to_dict()
    n_clips_pose = clips.groupby("rep_id").size().to_dict()  # every canonical clip has pose
    out = reps[["rep_id", "period", "rep", "date", "team", "drill", "year"]].copy()
    out["rep"] = out["rep"].astype("int64")
    out["year"] = out["year"].astype("int32")
    out["n_clips"] = out["rep_id"].map(n_clips).fillna(0).astype("int64")
    out["n_clips_pose"] = out["rep_id"].map(n_clips_pose).fillna(0).astype("int64")

    records = []
    for rep_id in out["rep_id"]:
        rec = {}
        for role in ("offense", "defense"):
            meta = rep_role[(rep_id, role)]
            for key in (
                "jersey", "jersey_agree", "player_id", "position", "outcome", "win",
                "label_source", "n_chart_rows",
            ):
                rec[f"{key}_{role}"] = meta[key]
        combo = []
        for role in ("offense", "defense"):
            oc = rep_role[(rep_id, role)]["outcome"]
            combo.append(OUTCOME_TOKEN.get(oc) if oc in OUTCOME_TOKEN else "NA")
        rec["outcome_combo"] = "NA" if "NA" in combo else f"{combo[0]}/{combo[1]}"
        rec["label_mapping_version"] = LABEL_MAPPING_VERSION
        records.append(rec)
    extra = pd.DataFrame.from_records(records)
    out = pd.concat([out.reset_index(drop=True), extra], axis=1)
    return out


def build_players(reps: pd.DataFrame, clips: pd.DataFrame) -> pd.DataFrame:
    """One row per resolved player_id (team + side + jersey)."""
    n_clips_by_rep = clips.groupby("rep_id").size().to_dict()
    recs = {}
    for row in reps.itertuples(index=False):
        for role in ("offense", "defense"):
            pid = getattr(row, f"player_id_{role}")
            if pid is None or (isinstance(pid, float) and np.isnan(pid)):
                continue
            d = recs.setdefault(
                pid,
                {
                    "player_id": pid,
                    "team": str(row.team).strip(),
                    "role": role,
                    "side": "offense" if role == "offense" else "defense",
                    "jersey": float(getattr(row, f"jersey_{role}")),
                    "n_reps": 0,
                    "n_clips": 0,
                    "periods": set(),
                    "positions": set(),
                },
            )
            d["n_reps"] += 1
            d["n_clips"] += int(n_clips_by_rep.get(row.rep_id, 0))
            d["periods"].add(row.period)
            pos = getattr(row, f"position_{role}")
            if pos is not None and not (isinstance(pos, float) and np.isnan(pos)) and str(pos).strip():
                d["positions"].add(str(pos).strip())
    rows = []
    for pid in sorted(recs):
        d = recs[pid]
        rows.append(
            {
                "player_id": d["player_id"],
                "team": d["team"],
                "role": "OL" if d["role"] == "offense" else "DL",
                "side": d["side"],
                "jersey": d["jersey"],
                "n_reps": d["n_reps"],
                "n_clips": d["n_clips"],
                "periods": ",".join(sorted(d["periods"])),
                "positions": ",".join(sorted(d["positions"])),
            }
        )
    df = pd.DataFrame(rows, columns=[
        "player_id", "team", "role", "side", "jersey", "n_reps", "n_clips",
        "periods", "positions",
    ])
    return df


# --------------------------------------------------------------------------------------
# Arrow schemas (exact canonical columns/dtypes)
# --------------------------------------------------------------------------------------
CLIP_DICT = pa.dictionary(pa.int32(), pa.string())
PLAYER_DICT = pa.dictionary(pa.int32(), pa.string())

POSE2D_SCHEMA = pa.schema([
    pa.field("clip_id", CLIP_DICT),
    pa.field("rep_id", pa.string()),
    pa.field("year", pa.int32()),
    pa.field("player", PLAYER_DICT),
    pa.field("role", pa.string()),
    pa.field("player_id", pa.string()),
    pa.field("jersey", pa.float32()),
    pa.field("frame_idx", pa.int32()),
    pa.field("t_ms", pa.float32()),
    pa.field("keypoint", pa.string()),
    pa.field("x", pa.float32()),
    pa.field("y", pa.float32()),
    pa.field("x_raw", pa.float32()),
    pa.field("y_raw", pa.float32()),
    pa.field("conf", pa.float32()),
    pa.field("flag", pa.int8()),
    pa.field("z", pa.float32()),
])

POSE3D_SCHEMA = pa.schema([
    pa.field("clip_id", CLIP_DICT),
    pa.field("rep_id", pa.string()),
    pa.field("year", pa.int32()),
    pa.field("player", PLAYER_DICT),
    pa.field("role", pa.string()),
    pa.field("player_id", pa.string()),
    pa.field("jersey", pa.float32()),
    pa.field("frame_idx", pa.int32()),
    pa.field("t_ms", pa.float32()),
    pa.field("keypoint", pa.string()),
    pa.field("x", pa.float32()),
    pa.field("y", pa.float32()),
    pa.field("z", pa.float32()),
    pa.field("conf", pa.float32()),
])

POSE2D_FULL_SCHEMA = pa.schema([
    pa.field("clip_id", CLIP_DICT),
    pa.field("rep_id", pa.string()),
    pa.field("player", PLAYER_DICT),
    pa.field("role", pa.string()),
    pa.field("frame_idx", pa.int32()),
    pa.field("t_ms", pa.float32()),
    pa.field("keypoint", pa.string()),
    pa.field("x", pa.float32()),
    pa.field("y", pa.float32()),
    pa.field("conf", pa.float32()),
])

BOXES_SCHEMA = pa.schema([
    pa.field("clip_id", CLIP_DICT),
    pa.field("player", PLAYER_DICT),
    pa.field("frame_idx", pa.int32()),
    pa.field("box_x1", pa.float32()),
    pa.field("box_y1", pa.float32()),
    pa.field("box_x2", pa.float32()),
    pa.field("box_y2", pa.float32()),
])


def clip_categorical(series: pd.Series, clip_order: list[str]) -> pd.Series:
    return pd.Categorical(series.astype(str), categories=clip_order)


# --------------------------------------------------------------------------------------
# Long-format writers
# --------------------------------------------------------------------------------------
def _base_meta_for_clip(clip_id, clips_idx, rep_role, clip_jersey):
    crow = clips_idx[clip_id]
    out = {}
    for player in PLAYER_ORDER:
        role = ROLE_BY_PLAYER[player]
        meta = rep_role[(crow["rep_id"], player)]
        out[player] = {
            "role": role,
            "player_id": meta["player_id"],
            "jersey_clip": clip_jersey.get((clip_id, player), np.nan),
        }
    return out


def write_pose2d(periods, clips, keypoints, rep_role, clip_jersey, clip_order, n_kp):
    cols = ["clip_id", "frame", "player", "box_x1", "box_y1", "box_x2", "box_y2"]
    for k in keypoints:
        cols += [f"{k}_x", f"{k}_y", f"{k}_score", f"{k}_x_clean", f"{k}_y_clean", f"{k}_flag"]

    clips_idx = clips.set_index("clip_id").to_dict("index")
    pose2d_path = ART / "pose2d.parquet"
    boxes_path = ART / "boxes2d.parquet"
    n_rows = 0
    box_rows = 0
    with pq.ParquetWriter(pose2d_path, POSE2D_SCHEMA, compression="snappy") as w2, pq.ParquetWriter(
        boxes_path, BOXES_SCHEMA, compression="snappy"
    ) as wb:
        for period in periods:
            raw_path = RAW / "pose2d" / f"{period}.parquet"
            pf = pq.ParquetFile(raw_path)
            missing = [c for c in cols if c not in pf.schema_arrow.names]
            if missing:
                raise SystemExit(f"{raw_path} missing columns: {missing[:10]}")
            df = pf.read(columns=cols).to_pandas()
            for clip_id, g in df.groupby("clip_id", sort=True, observed=True):
                clip_id = str(clip_id)
                g = g.assign(_ps=g["player"].astype(str)).sort_values(["_ps", "frame"], kind="mergesort").drop(columns="_ps")
                m = len(g)
                frames = g["frame"].to_numpy(dtype=np.int32)
                players = g["player"].astype(str).to_numpy()
                base = _base_meta_for_clip(clip_id, clips_idx, rep_role, clip_jersey)
                role_arr = np.array([base[p]["role"] for p in players], dtype=object)
                pid_arr = np.array([base[p]["player_id"] for p in players], dtype=object)
                jersey_arr = np.array([base[p]["jersey_clip"] for p in players], dtype=np.float32)
                t_ms = (
                    (frames - float(clips_idx[clip_id]["pose_first_frame"]))
                    / float(clips_idx[clip_id]["fps"])
                    * 1000.0
                ).astype(np.float32)

                def colmat(suffix):
                    return g[[f"{k}_{suffix}" for k in keypoints]].to_numpy(dtype=np.float32)

                Xc = colmat("x_clean").reshape(-1)
                Yc = colmat("y_clean").reshape(-1)
                Xr = colmat("x").reshape(-1)
                Yr = colmat("y").reshape(-1)
                Sc = colmat("score").reshape(-1)
                Fl = g[[f"{k}_flag" for k in keypoints]].to_numpy(dtype=np.int8).reshape(-1)

                long = pd.DataFrame(
                    {
                        "clip_id": pd.Categorical(np.repeat(clip_id, m * n_kp), categories=clip_order),
                        "rep_id": np.repeat(clips_idx[clip_id]["rep_id"], m * n_kp),
                        "year": np.repeat(clips_idx[clip_id]["year"], m * n_kp).astype(np.int32),
                        "player": pd.Categorical(np.repeat(players, n_kp), categories=PLAYER_CATS),
                        "role": np.repeat(role_arr, n_kp),
                        "player_id": np.repeat(pid_arr, n_kp),
                        "jersey": np.repeat(jersey_arr, n_kp).astype(np.float32),
                        "frame_idx": np.repeat(frames, n_kp),
                        "t_ms": np.repeat(t_ms, n_kp).astype(np.float32),
                        "keypoint": np.tile(np.array(keypoints, dtype=object), m),
                        "x": Xc,
                        "y": Yc,
                        "x_raw": Xr,
                        "y_raw": Yr,
                        "conf": Sc,
                        "flag": Fl,
                        "z": np.full(m * n_kp, np.nan, dtype=np.float32),
                    }
                )
                tab = pa.Table.from_pandas(long, schema=POSE2D_SCHEMA, preserve_index=False)
                w2.write_table(tab)
                n_rows += len(long)

                boxdf = pd.DataFrame(
                    {
                        "clip_id": pd.Categorical(np.repeat(clip_id, m), categories=clip_order),
                        "player": pd.Categorical(players, categories=PLAYER_CATS),
                        "frame_idx": frames,
                        "box_x1": g["box_x1"].to_numpy(dtype=np.float32),
                        "box_y1": g["box_y1"].to_numpy(dtype=np.float32),
                        "box_x2": g["box_x2"].to_numpy(dtype=np.float32),
                        "box_y2": g["box_y2"].to_numpy(dtype=np.float32),
                    }
                )
                wb.write_table(pa.Table.from_pandas(boxdf, schema=BOXES_SCHEMA, preserve_index=False))
                box_rows += len(boxdf)
            del df
    log(f"[pose2d] wrote {n_rows} rows -> {pose2d_path}  (boxes {box_rows})")
    return n_rows, box_rows


def write_pose3d(periods, clips, joints3d, rep_role, clip_jersey, clip_order, n_joints):
    names = joints3d["name"].tolist()
    if len(names) != 26:
        raise SystemExit(f"expected 26 3D joints, found {len(names)}: {names}")
    base_cols = ["clip_id", "frame", "player"]
    want = list(base_cols)
    for jn in names:
        if jn == "pelvis":
            continue
        want += [f"{jn}_x", f"{jn}_y", f"{jn}_z", f"{jn}_conf"]

    clips_idx = clips.set_index("clip_id").to_dict("index")
    path = ART / "pose3d.parquet"
    n_rows = 0
    pelvis_handling = None
    with pq.ParquetWriter(path, POSE3D_SCHEMA, compression="snappy") as w:
        for period in periods:
            raw_path = RAW / "pose3d" / f"{period}.parquet"
            pf = pq.ParquetFile(raw_path)
            have = set(pf.schema_arrow.names)
            pelvis_xyz = all(f"pelvis_{a}" in have for a in ("x", "y", "z"))
            pelvis_cols = [f"pelvis_{a}" for a in ("x", "y", "z") if f"pelvis_{a}" in have]
            if not pelvis_xyz and "pelvis_conf" not in have:
                raise SystemExit(f"{raw_path}: neither pelvis_xyz nor pelvis_conf present")
            if pelvis_xyz:
                pelvis_handling = "xyz_columns" if pelvis_handling in (None, "xyz_columns") else pelvis_handling
                want_here = list(base_cols) + (["pelvis_conf"] if "pelvis_conf" in have else [])
                for jn in names:
                    want_here += [f"{jn}_x", f"{jn}_y", f"{jn}_z", f"{jn}_conf"]
            else:
                pelvis_handling = "origin_zero" if pelvis_handling in (None, "origin_zero") else pelvis_handling
                want_here = list(base_cols) + ["pelvis_conf"]
                for jn in names:
                    if jn == "pelvis":
                        continue
                    want_here += [f"{jn}_x", f"{jn}_y", f"{jn}_z", f"{jn}_conf"]
            missing = [c for c in want_here if c not in have]
            if missing:
                raise SystemExit(f"{raw_path} missing columns: {missing[:10]}")

            df = pf.read(columns=want_here).to_pandas()
            for clip_id, g in df.groupby("clip_id", sort=True, observed=True):
                clip_id = str(clip_id)
                g = g.assign(_ps=g["player"].astype(str)).sort_values(["_ps", "frame"], kind="mergesort").drop(columns="_ps")
                m = len(g)
                frames = g["frame"].to_numpy(dtype=np.int32)
                players = g["player"].astype(str).to_numpy()
                base = _base_meta_for_clip(clip_id, clips_idx, rep_role, clip_jersey)
                role_arr = np.array([base[p]["role"] for p in players], dtype=object)
                pid_arr = np.array([base[p]["player_id"] for p in players], dtype=object)
                jersey_arr = np.array([base[p]["jersey_clip"] for p in players], dtype=np.float32)
                t_ms = (
                    (frames - float(clips_idx[clip_id]["pose_first_frame"]))
                    / float(clips_idx[clip_id]["fps"])
                    * 1000.0
                ).astype(np.float32)

                X = np.zeros((m, n_joints), dtype=np.float32)
                Y = np.zeros((m, n_joints), dtype=np.float32)
                Z = np.zeros((m, n_joints), dtype=np.float32)
                C = np.full((m, n_joints), np.nan, dtype=np.float32)
                for jj, jn in enumerate(names):
                    if jn == "pelvis":
                        if pelvis_xyz:
                            X[:, jj] = g["pelvis_x"].to_numpy(dtype=np.float32)
                            Y[:, jj] = g["pelvis_y"].to_numpy(dtype=np.float32)
                            Z[:, jj] = g["pelvis_z"].to_numpy(dtype=np.float32)
                        else:
                            X[:, jj] = 0.0
                            Y[:, jj] = 0.0
                            Z[:, jj] = 0.0
                        C[:, jj] = g["pelvis_conf"].to_numpy(dtype=np.float32)
                    else:
                        X[:, jj] = g[f"{jn}_x"].to_numpy(dtype=np.float32)
                        Y[:, jj] = g[f"{jn}_y"].to_numpy(dtype=np.float32)
                        Z[:, jj] = g[f"{jn}_z"].to_numpy(dtype=np.float32)
                        C[:, jj] = g[f"{jn}_conf"].to_numpy(dtype=np.float32)

                long = pd.DataFrame(
                    {
                        "clip_id": pd.Categorical(np.repeat(clip_id, m * n_joints), categories=clip_order),
                        "rep_id": np.repeat(clips_idx[clip_id]["rep_id"], m * n_joints),
                        "year": np.repeat(clips_idx[clip_id]["year"], m * n_joints).astype(np.int32),
                        "player": pd.Categorical(np.repeat(players, n_joints), categories=PLAYER_CATS),
                        "role": np.repeat(role_arr, n_joints),
                        "player_id": np.repeat(pid_arr, n_joints),
                        "jersey": np.repeat(jersey_arr, n_joints).astype(np.float32),
                        "frame_idx": np.repeat(frames, n_joints),
                        "t_ms": np.repeat(t_ms, n_joints).astype(np.float32),
                        "keypoint": np.tile(np.array(names, dtype=object), m),
                        "x": X.reshape(-1),
                        "y": Y.reshape(-1),
                        "z": Z.reshape(-1),
                        "conf": C.reshape(-1),
                    }
                )
                w.write_table(pa.Table.from_pandas(long, schema=POSE3D_SCHEMA, preserve_index=False))
                n_rows += len(long)
            del df
    log(f"[pose3d] wrote {n_rows} rows -> {path}  (pelvis handling: {pelvis_handling})")
    return n_rows, pelvis_handling


def iter_raw_clips(pf: pq.ParquetFile, columns: list[str], batch_size: int = 4000):
    """Yield (clip_id, DataFrame) for a wide raw pose table, buffering across batches.

    Raw files are ordered clip-block, then player-block, frame ascending.
    """
    buf = []
    cur = None
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        df = batch.to_pandas()
        if "clip_id" not in df.columns:
            raise SystemExit("raw table has no clip_id")
        for cid, g in df.groupby("clip_id", sort=False, observed=True):
            cid = str(cid)
            if cur is not None and cid != cur:
                yield cur, pd.concat(buf, ignore_index=True)
                buf = []
            cur = cid
            buf.append(g)
    if cur is not None:
        yield cur, pd.concat(buf, ignore_index=True)


def write_pose2d_full(periods, clips, keypoints_all, rep_role, clip_jersey, clip_order, n_kp):
    names = keypoints_all["name"].tolist()
    if len(names) != n_kp:
        raise SystemExit(f"expected {n_kp} keypoints for pose2d_full, found {len(names)}")
    cols = ["clip_id", "frame", "player"]
    for k in names:
        cols += [f"{k}_x", f"{k}_y", f"{k}_score"]

    clips_idx = clips.set_index("clip_id").to_dict("index")
    path = ART / "pose2d_full.parquet"
    n_rows = 0
    with pq.ParquetWriter(path, POSE2D_FULL_SCHEMA, compression="snappy") as w:
        for period in periods:
            raw_path = RAW / "pose2d_full" / f"{period}.parquet"
            pf = pq.ParquetFile(raw_path)
            have = set(pf.schema_arrow.names)
            missing = [c for c in cols if c not in have]
            if missing:
                raise SystemExit(f"{raw_path} missing columns: {missing[:10]}")
            for clip_id, g in iter_raw_clips(pf, cols):
                if clip_id not in clips_idx:
                    continue
                g = g.assign(_ps=g["player"].astype(str)).sort_values(["_ps", "frame"], kind="mergesort").drop(columns="_ps")
                m = len(g)
                frames = g["frame"].to_numpy(dtype=np.int32)
                players = g["player"].astype(str).to_numpy()
                base = _base_meta_for_clip(clip_id, clips_idx, rep_role, clip_jersey)
                role_arr = np.array([base[p]["role"] for p in players], dtype=object)
                t_ms = (
                    (frames - float(clips_idx[clip_id]["pose_first_frame"]))
                    / float(clips_idx[clip_id]["fps"])
                    * 1000.0
                ).astype(np.float32)

                X = g[[f"{k}_x" for k in names]].to_numpy(dtype=np.float32).reshape(-1)
                Y = g[[f"{k}_y" for k in names]].to_numpy(dtype=np.float32).reshape(-1)
                S = g[[f"{k}_score" for k in names]].to_numpy(dtype=np.float32).reshape(-1)

                long = pd.DataFrame(
                    {
                        "clip_id": pd.Categorical(np.repeat(clip_id, m * n_kp), categories=clip_order),
                        "rep_id": np.repeat(clips_idx[clip_id]["rep_id"], m * n_kp),
                        "player": pd.Categorical(np.repeat(players, n_kp), categories=PLAYER_CATS),
                        "role": np.repeat(role_arr, n_kp),
                        "frame_idx": np.repeat(frames, n_kp),
                        "t_ms": np.repeat(t_ms, n_kp).astype(np.float32),
                        "keypoint": np.tile(np.array(names, dtype=object), m),
                        "x": X,
                        "y": Y,
                        "conf": S,
                    }
                )
                w.write_table(pa.Table.from_pandas(long, schema=POSE2D_FULL_SCHEMA, preserve_index=False))
                n_rows += len(long)
            del pf
    log(f"[pose2d_full] wrote {n_rows} rows -> {path}")
    return n_rows


# --------------------------------------------------------------------------------------
# Small tables
# --------------------------------------------------------------------------------------
def write_small_tables(clips_df, reps_df, players_df):
    clips_df.to_parquet(ART / "clips.parquet", index=False)
    reps_df.to_parquet(ART / "reps.parquet", index=False)
    players_df.to_parquet(ART / "players.parquet", index=False)
    log(
        f"[tables] clips={len(clips_df)} reps={len(reps_df)} players={len(players_df)} "
        "-> artifacts/"
    )


def main():
    t0 = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYARROW_NUM_THREADS", "2")

    periods, clips, reps, keypoints, joints3d = discover_raw()
    kp23 = pose2d_keypoints(keypoints)
    kp133 = keypoints["name"].tolist()

    jerseys = pd.read_csv(RAW / "jerseys.csv", encoding="utf-8")
    for c in ["clip_id", "player", "jersey"]:
        if c not in jerseys.columns:
            raise SystemExit(f"jerseys.csv missing required column: {c}")
    jerseys = jerseys[jerseys.clip_id.isin(clips.clip_id)].copy()
    clip_jersey, rep_role = identity_from_jerseys(clips, reps, jerseys)
    log(
        f"[identity] jersey rows={len(jerseys)} blank="
        f"{int(jerseys.jersey.isna().sum())} reps-with-role={len(rep_role)}"
    )

    clip_order = sorted(clips.clip_id.astype(str).tolist())

    # count distinct players per clip from pose2d (discovered, not assumed)
    player_counts = {}
    for period in periods:
        raw_path = RAW / "pose2d" / f"{period}.parquet"
        pc = pq.read_table(raw_path, columns=["clip_id", "player"]).to_pandas()
        for cid, g in pc.groupby("clip_id", sort=False, observed=True):
            player_counts[str(cid)] = int(g["player"].nunique())
        del pc

    clips_df = build_clips(clips, player_counts)
    reps_df = build_reps(reps, clips, rep_role)
    players_df = build_players(reps_df, clips)
    write_small_tables(clips_df, reps_df, players_df)

    n2d, nbox = write_pose2d(periods, clips, kp23, rep_role, clip_jersey, clip_order, len(kp23))
    n3d, pelvis = write_pose3d(periods, clips, joints3d, rep_role, clip_jersey, clip_order, 26)
    nfull = write_pose2d_full(periods, clips, keypoints, rep_role, clip_jersey, clip_order, 133)

    log(
        f"[done] rows: pose2d={n2d} pose3d={n3d} pose2d_full={nfull} boxes={nbox} "
        f"| elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB"
    )


if __name__ == "__main__":
    main()
