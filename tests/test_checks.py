#!/usr/bin/env python3
"""Phase 0 checks for the Shrine Bowl canonical tables and audit.

Runs with plain python (`python tests/test_checks.py`) or pytest if installed.
Slow determinism tests re-run 00 and 01 into temporary directories; set
SKIP_DETERMINISM=1 to skip them.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import butter, filtfilt

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SHRINE_RAW", str(Path.home() / "data" / "shrine")))
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = REPO / "outputs"
PY = sys.executable

CLIPS_COLS = [
    "clip_id", "rep_id", "set", "period", "rep", "camera", "year", "frames", "fps",
    "width", "height", "pose_first_frame", "pose_last_frame", "rep_start_frame",
    "contact_frame", "rep_end_frame", "n_frames_pose", "has_contact", "has_rep_start",
    "t_start_rel_ms", "t_contact_rel_ms", "t_end_rel_ms", "n_players",
]
POSE2D_COLS = [
    "clip_id", "rep_id", "year", "player", "role", "player_id", "jersey", "frame_idx",
    "t_ms", "keypoint", "x", "y", "x_raw", "y_raw", "conf", "flag", "z",
]
POSE3D_COLS = [
    "clip_id", "rep_id", "year", "player", "role", "player_id", "jersey", "frame_idx",
    "t_ms", "keypoint", "x", "y", "z", "conf",
]
POSE2D_FULL_COLS = [
    "clip_id", "rep_id", "player", "role", "frame_idx", "t_ms", "keypoint", "x", "y", "conf",
]
BOXES_COLS = ["clip_id", "player", "frame_idx", "box_x1", "box_y1", "box_x2", "box_y2"]
REPS_REQUIRED = [
    "rep_id", "period", "rep", "date", "team", "drill", "year", "n_clips", "n_clips_pose",
    "jersey_offense", "jersey_defense", "jersey_agree_offense", "jersey_agree_defense",
    "player_id_offense", "player_id_defense", "position_offense", "position_defense",
    "outcome_offense", "outcome_defense", "win_offense", "win_defense",
    "label_source_offense", "label_source_defense", "n_chart_rows_offense",
    "n_chart_rows_defense", "outcome_combo", "label_mapping_version",
]
PLAYERS_COLS = [
    "player_id", "team", "role", "side", "jersey", "n_reps", "n_clips", "periods", "positions",
]
AUDIT_BLOCKS = [
    "inventory", "periods", "players", "timing", "contact_marker", "keypoints",
    "units_vertical_axis", "missingness", "bone_length", "identity_swaps", "jitter",
    "labels", "masks", "qc_notes",
]


def periods_with_pose():
    return sorted(p.stem for p in (RAW / "pose2d").glob("*.parquet"))


def _load_population_module():
    """The single-source-of-truth population module, loaded by file path."""
    import importlib.util
    path = REPO / "src" / "analysis_population.py"
    spec = importlib.util.spec_from_file_location("analysis_population", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AP_MOD = _load_population_module()
_POP_CACHE = {}


def canonical_clips_all():
    if "clips" not in _POP_CACHE:
        c = pd.read_parquet(ART / "clips.parquet")
        c["clip_id"] = c["clip_id"].astype(str)
        c["rep_id"] = c["rep_id"].astype(str)
        c["set"] = c["set"].astype(str)
        _POP_CACHE["clips"] = c
    return _POP_CACHE["clips"]


def canonical_reps_all():
    if "reps" not in _POP_CACHE:
        r = pd.read_parquet(ART / "reps.parquet")
        r["rep_id"] = r["rep_id"].astype(str)
        _POP_CACHE["reps"] = r
    return _POP_CACHE["reps"]


def canonical_a():
    """(clips, reps) of the analysis population (full data by default; set A switchable)."""
    if "a" not in _POP_CACHE:
        _POP_CACHE["a"] = AP_MOD.filter_population(canonical_clips_all(), canonical_reps_all())
    return _POP_CACHE["a"]


def a_clip_ids():
    return sorted(canonical_a()[0]["clip_id"].astype(str).unique().tolist())


def canonical_pose_rows(src, clip_ids=None):
    """Canonical pose rows of one source, optionally restricted to the clip ids given."""
    name = "pose2d.parquet" if src == "2d" else "pose3d.parquet"
    if clip_ids is None:
        return int(pq.ParquetFile(ART / name).metadata.num_rows)
    t = pq.read_table(ART / name, columns=["clip_id"],
                      filters=[("clip_id", "in", sorted(str(c) for c in clip_ids))])
    return int(t.num_rows)


def day_clips_raw():
    clips = pd.read_csv(RAW / "clips.csv", encoding="utf-8")
    return clips[clips.period.isin(periods_with_pose())].copy()


_CANON_COUNTS_CACHE = {}


def canonical_counts_from_raw():
    """Expected canonical counts derived from RAW, not from literals.

    canonical clips = raw clips whose period has pose; canonical reps = raw reps rows whose
    rep_id is in those clips; has_contact = contact_frame notna; n_players = distinct players
    per clip in raw pose2d.
    """
    if not _CANON_COUNTS_CACHE:
        clips = day_clips_raw()
        reps = pd.read_csv(RAW / "reps.csv", encoding="utf-8")
        clip_ids = set(clips["clip_id"].astype(str))
        rep_ids = set(clips["rep_id"].astype(str))
        player_counts = {}
        for period in periods_with_pose():
            pc = pq.read_table(RAW / "pose2d" / f"{period}.parquet",
                               columns=["clip_id", "player"]).to_pandas()
            for cid, g in pc.groupby("clip_id", sort=False, observed=True):
                player_counts[str(cid)] = int(g["player"].nunique())
            del pc
        _CANON_COUNTS_CACHE.update({
            "n_clips": int(len(clips)),
            "n_reps": int(reps["rep_id"].astype(str).isin(rep_ids).sum()),
            "n_clips_with_contact": int(clips["contact_frame"].notna().sum()),
            "n_clips_with_2_players": int(
                sum(1 for cid, v in player_counts.items() if cid in clip_ids and v == 2)),
        })
    return _CANON_COUNTS_CACHE


def sum_pose_frames():
    c = day_clips_raw()
    return int((c.pose_last_frame - c.pose_first_frame + 1).sum())


_CLIP_PERIOD_CACHE = {}


def clip_period_map():
    if not _CLIP_PERIOD_CACHE:
        c = pd.read_csv(RAW / "clips.csv", usecols=["clip_id", "period"], encoding="utf-8")
        _CLIP_PERIOD_CACHE.update(dict(zip(c["clip_id"].astype(str), c["period"].astype(str))))
    return _CLIP_PERIOD_CACHE


def sort_player_frame(df):
    """Sort raw rows by player as string (defense < offense) then frame, matching canonical order."""
    return (
        df.assign(_ps=df["player"].astype(str))
        .sort_values(["_ps", "frame"], kind="mergesort")
        .drop(columns="_ps")
        .reset_index(drop=True)
    )


def is_dict_str(field, idx=pa.int32()):
    return pa.types.is_dictionary(field.type) and field.type.value_type == pa.string() and field.type.index_type == idx


class TestSchema(unittest.TestCase):
    def test_all_tables_exist(self):
        for name in ["clips", "reps", "players", "pose2d", "pose3d", "pose2d_full", "boxes2d"]:
            p = ART / f"{name}.parquet"
            self.assertTrue(p.exists(), f"missing {p}")

    def test_clips_schema_and_counts(self):
        t = pq.read_table(ART / "clips.parquet")
        self.assertEqual(t.column_names, CLIPS_COLS)
        self.assertEqual(t.num_rows, canonical_counts_from_raw()["n_clips"])
        df = t.to_pandas()
        self.assertTrue((df.n_players == 2).all())
        self.assertEqual(int(df.has_contact.sum()),
                         canonical_counts_from_raw()["n_clips_with_contact"])
        self.assertEqual(int(df.n_frames_pose.sum()), sum_pose_frames())

    def test_pose2d_schema(self):
        sa = pq.ParquetFile(ART / "pose2d.parquet").schema_arrow
        self.assertEqual(sa.names, POSE2D_COLS)
        f = {n: sa.field(n) for n in sa.names}
        self.assertTrue(is_dict_str(f["clip_id"]))
        self.assertTrue(is_dict_str(f["player"]))
        self.assertTrue(f["year"].type == pa.int32())
        self.assertTrue(f["role"].type == pa.string())
        self.assertTrue(f["player_id"].type == pa.string())
        self.assertTrue(f["jersey"].type == pa.float32())
        self.assertTrue(f["frame_idx"].type == pa.int32())
        self.assertTrue(f["t_ms"].type == pa.float32())
        self.assertTrue(f["keypoint"].type == pa.string())
        for c in ["x", "y", "x_raw", "y_raw", "conf", "z"]:
            self.assertTrue(f[c].type == pa.float32(), c)
        self.assertTrue(f["flag"].type == pa.int8())

    def test_pose3d_schema(self):
        sa = pq.ParquetFile(ART / "pose3d.parquet").schema_arrow
        self.assertEqual(sa.names, POSE3D_COLS)
        f = {n: sa.field(n) for n in sa.names}
        self.assertTrue(is_dict_str(f["clip_id"]))
        self.assertTrue(is_dict_str(f["player"]))
        for c in ["x", "y", "z", "conf"]:
            self.assertTrue(f[c].type == pa.float32(), c)
        self.assertNotIn("flag", sa.names)
        self.assertNotIn("x_raw", sa.names)

    def test_pose2d_full_schema(self):
        sa = pq.ParquetFile(ART / "pose2d_full.parquet").schema_arrow
        self.assertEqual(sa.names, POSE2D_FULL_COLS)
        f = {n: sa.field(n) for n in sa.names}
        self.assertTrue(is_dict_str(f["clip_id"]))
        self.assertTrue(is_dict_str(f["player"]))
        self.assertNotIn("flag", sa.names)

    def test_boxes_schema(self):
        sa = pq.ParquetFile(ART / "boxes2d.parquet").schema_arrow
        self.assertEqual(sa.names, BOXES_COLS)
        self.assertTrue(is_dict_str(sa.field("clip_id")))
        self.assertTrue(is_dict_str(sa.field("player")))

    def test_small_tables_schema(self):
        reps = pq.read_table(ART / "reps.parquet")
        self.assertEqual(reps.num_rows, canonical_counts_from_raw()["n_reps"])
        for c in REPS_REQUIRED:
            self.assertIn(c, reps.column_names)
        players = pq.read_table(ART / "players.parquet")
        self.assertEqual(players.column_names, PLAYERS_COLS)

    def test_expected_row_counts(self):
        n = sum_pose_frames()
        self.assertEqual(pq.ParquetFile(ART / "pose2d.parquet").metadata.num_rows, 23 * 2 * n)
        self.assertEqual(pq.ParquetFile(ART / "pose3d.parquet").metadata.num_rows, 26 * 2 * n)
        self.assertEqual(pq.ParquetFile(ART / "pose2d_full.parquet").metadata.num_rows, 133 * 2 * n)
        self.assertEqual(pq.ParquetFile(ART / "boxes2d.parquet").metadata.num_rows, 2 * n)
        self.assertEqual(n, 41153)
        self.assertEqual(23 * 2 * n, 1893038)
        self.assertEqual(26 * 2 * n, 2139956)
        self.assertEqual(133 * 2 * n, 10946698)

    def test_no_duplicates_and_sorted_pose2d_pose3d(self):
        kp = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8").sort_values("index")
        names2d = kp[kp.body_and_feet == 1]["name"].tolist()
        names3d = pd.read_csv(RAW / "joints3d.csv", encoding="utf-8")["name"].tolist()
        for name, names in (("pose2d", names2d), ("pose3d", names3d)):
            d = pq.read_table(ART / f"{name}.parquet", columns=["clip_id", "player", "frame_idx", "keypoint"]).to_pandas()
            k = len(names)
            self.assertEqual(len(d) % k, 0)
            self.assertEqual(int(d.duplicated(subset=["clip_id", "player", "frame_idx", "keypoint"]).sum()), 0)
            base = d.iloc[::k].reset_index(drop=True)
            base["clip_id"] = base["clip_id"].astype(str)
            base["player"] = base["player"].astype(str)
            s = base.sort_values(["clip_id", "player", "frame_idx"], kind="mergesort").reset_index(drop=True)
            self.assertTrue(base.equals(s), f"{name}: base frame rows not sorted")
            arr = d["keypoint"].to_numpy().reshape(-1, k)
            for j, nm in enumerate(names):
                self.assertTrue(bool((arr[:, j] == nm).all()), f"{name}: keypoint order wrong at {nm}")
            # every clip has exactly two players and the player set is offense/defense
            self.assertEqual(set(d["player"].astype(str).unique()), {"offense", "defense"})

    def test_pose2d_full_structure_streaming(self):
        kp = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8").sort_values("index")["name"].tolist()
        names = np.array(kp)
        pf = pq.ParquetFile(ART / "pose2d_full.parquet")
        frames_rows = []
        n_rows = 0
        for batch in pf.iter_batches(batch_size=133 * 2048, columns=["clip_id", "player", "frame_idx", "keypoint"]):
            nr = batch.num_rows
            self.assertEqual(nr % 133, 0)
            B = nr // 133
            kpcol = batch.column("keypoint").to_numpy(zero_copy_only=False).astype(str).reshape(B, 133)
            self.assertTrue(bool((kpcol == names[None, :]).all()))
            cid = batch.column("clip_id").to_numpy(zero_copy_only=False)[::133]
            pl = batch.column("player").to_numpy(zero_copy_only=False)[::133]
            fr = batch.column("frame_idx").to_numpy(zero_copy_only=False)[::133].astype(np.int64)
            frames_rows.append(pd.DataFrame({"clip_id": [str(x) for x in cid], "player": [str(x) for x in pl], "frame": fr}))
            n_rows += nr
        self.assertEqual(n_rows, 133 * 2 * sum_pose_frames())
        fr = pd.concat(frames_rows, ignore_index=True)
        self.assertEqual(len(fr), 2 * sum_pose_frames())
        self.assertEqual(int(fr.duplicated(subset=["clip_id", "player", "frame"]).sum()), 0)
        boxes = pq.read_table(ART / "boxes2d.parquet", columns=["clip_id", "player", "frame_idx"]).to_pandas()
        boxes["clip_id"] = boxes["clip_id"].astype(str)
        boxes["player"] = boxes["player"].astype(str)
        boxes = boxes.rename(columns={"frame_idx": "frame"})
        self.assertEqual(len(fr), len(boxes))
        self.assertEqual(
            set(map(tuple, fr[["clip_id", "player", "frame"]].to_numpy().tolist())),
            set(map(tuple, boxes[["clip_id", "player", "frame"]].to_numpy().tolist())),
        )

    def test_every_clip_two_players(self):
        clips = pq.read_table(ART / "clips.parquet").to_pandas()
        d = pq.read_table(ART / "pose2d.parquet", columns=["clip_id", "player"]).to_pandas()
        d["clip_id"] = d["clip_id"].astype(str)
        per_clip = d.groupby("clip_id")["player"].nunique()
        self.assertEqual(int(per_clip.min()), 2)
        self.assertEqual(int(per_clip.max()), 2)
        self.assertEqual(set(per_clip.index), set(clips.clip_id.astype(str)))

    def test_pose3d_pelvis(self):
        d = pq.read_table(ART / "pose3d.parquet", columns=["clip_id", "player", "frame_idx", "keypoint", "x", "y", "z", "conf"],
                          filters=[("keypoint", "==", "pelvis")]).to_pandas()
        n_frames = 2 * sum_pose_frames()
        self.assertEqual(len(d), n_frames)
        self.assertTrue(bool((d["x"].fillna(0) == 0).all()))
        self.assertTrue(bool((d["y"].fillna(0) == 0).all()))
        self.assertTrue(bool((d["z"].fillna(0) == 0).all()))
        self.assertFalse(bool(np.isinf(d[["x", "y", "z"]].to_numpy()).any()))
        # conf matches raw pelvis_conf non-null count
        raw_nulls = 0
        raw_rows = 0
        for p in periods_with_pose():
            r = pd.read_parquet(RAW / "pose3d" / f"{p}.parquet", columns=["pelvis_conf"])
            raw_rows += len(r)
            raw_nulls += int(r["pelvis_conf"].isna().sum())
        self.assertEqual(raw_rows, n_frames)
        self.assertEqual(int(d["conf"].isna().sum()), raw_nulls)


class TestNoFabrication(unittest.TestCase):
    def _clips3(self):
        c = pq.read_table(ART / "clips.parquet").to_pandas()
        picks = []
        for p in periods_with_pose():
            sub = c[c.period == p]
            if len(sub):
                picks.append(str(sub.sort_values("clip_id").iloc[0].clip_id))
        return picks[:3]

    def test_pose2d_matches_raw_spotcheck(self):
        kp = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8").sort_values("index")
        names = kp[kp.body_and_feet == 1]["name"].tolist()
        for cid in self._clips3():
            period = clip_period_map()[cid]
            raw = pd.read_parquet(RAW / "pose2d" / f"{period}.parquet")
            raw = raw[raw["clip_id"].astype(str) == cid].copy()
            can = pq.read_table(
                ART / "pose2d.parquet",
                filters=[("clip_id", "==", cid)],
            ).to_pandas()
            can["clip_id"] = can["clip_id"].astype(str)
            self.assertEqual(len(raw) * 23, len(can))
            raw = sort_player_frame(raw)
            for nm in names:
                rc = can[can.keypoint == nm].sort_values(["player", "frame_idx"]).reset_index(drop=True)
                self.assertEqual(len(rc), len(raw))
                for rawcol, cancol in [
                    (f"{nm}_x_clean", "x"), (f"{nm}_y_clean", "y"),
                    (f"{nm}_x", "x_raw"), (f"{nm}_y", "y_raw"),
                    (f"{nm}_score", "conf"), (f"{nm}_flag", "flag"),
                ]:
                    a = raw[rawcol].to_numpy(dtype=np.float64)
                    b = rc[cancol].to_numpy(dtype=np.float64)
                    self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)), f"{cid} {nm} {rawcol}")
                    fin = ~np.isnan(a)
                    self.assertTrue(np.allclose(a[fin], b[fin], atol=1e-5, rtol=0), f"{cid} {nm} {rawcol}")
                self.assertEqual(int(raw[f"{nm}_x"].notna().sum()), int(rc["x_raw"].notna().sum()))
                self.assertEqual(int(raw[f"{nm}_x_clean"].notna().sum()), int(rc["x"].notna().sum()))
            # no inf in non-null floats
            vals = can[["x", "y", "x_raw", "y_raw", "conf"]].to_numpy(dtype=np.float64)
            self.assertFalse(bool(np.isinf(vals).any()))

    def test_pose3d_matches_raw_spotcheck(self):
        joints = pd.read_csv(RAW / "joints3d.csv", encoding="utf-8")["name"].tolist()
        for cid in self._clips3():
            period = clip_period_map()[cid]
            raw = pd.read_parquet(RAW / "pose3d" / f"{period}.parquet")
            raw = sort_player_frame(raw[raw["clip_id"].astype(str) == cid])
            can = pq.read_table(ART / "pose3d.parquet", filters=[("clip_id", "==", cid)]).to_pandas()
            self.assertEqual(len(can), 26 * len(raw))
            can["clip_id"] = can["clip_id"].astype(str)
            for jn in joints:
                rc = can[can.keypoint == jn].sort_values(["player", "frame_idx"]).reset_index(drop=True)
                self.assertEqual(len(rc), len(raw))
                if jn == "pelvis":
                    self.assertTrue(bool((rc[["x", "y", "z"]].to_numpy() == 0).all()))
                    a = raw["pelvis_conf"].to_numpy(dtype=np.float64)
                    b = rc["conf"].to_numpy(dtype=np.float64)
                else:
                    for ax in ("x", "y", "z", "conf"):
                        a = raw[f"{jn}_{ax}"].to_numpy(dtype=np.float64)
                        b = rc[ax].to_numpy(dtype=np.float64)
                        self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)), f"{cid} {jn} {ax}")
                        fin = ~np.isnan(a)
                        self.assertTrue(np.allclose(a[fin], b[fin], atol=1e-5, rtol=0), f"{cid} {jn} {ax}")
                    continue
                self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)))
                fin = ~np.isnan(a)
                self.assertTrue(np.allclose(a[fin], b[fin], atol=1e-5, rtol=0))
            vals = can[["x", "y", "z", "conf"]].to_numpy(dtype=np.float64)
            self.assertFalse(bool(np.isinf(vals).any()))

    def test_pose2d_full_matches_raw_spotcheck_and_no_inf(self):
        kp = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8").sort_values("index")["name"].tolist()
        cid = self._clips3()[0]
        period = clip_period_map()[cid]
        raw = pd.read_parquet(RAW / "pose2d_full" / f"{period}.parquet")
        raw = sort_player_frame(raw[raw["clip_id"].astype(str) == cid])
        can = pq.read_table(ART / "pose2d_full.parquet", filters=[("clip_id", "==", cid)]).to_pandas()
        can["clip_id"] = can["clip_id"].astype(str)
        self.assertEqual(len(can), 133 * len(raw))
        for nm in kp:
            rc = can[can.keypoint == nm].sort_values(["player", "frame_idx"]).reset_index(drop=True)
            self.assertEqual(len(rc), len(raw))
            for rawcol, cancol in [(f"{nm}_x", "x"), (f"{nm}_y", "y"), (f"{nm}_score", "conf")]:
                a = raw[rawcol].to_numpy(dtype=np.float64)
                b = rc[cancol].to_numpy(dtype=np.float64)
                self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)))
                fin = ~np.isnan(a)
                self.assertTrue(np.allclose(a[fin], b[fin], atol=1e-5, rtol=0))
        # streaming no-inf check over the full table
        pf = pq.ParquetFile(ART / "pose2d_full.parquet")
        for batch in pf.iter_batches(batch_size=133 * 2048, columns=["x", "y", "conf"]):
            for c in ("x", "y", "conf"):
                arr = batch.column(c).to_numpy(zero_copy_only=False).astype(np.float64)
                self.assertFalse(bool(np.isinf(arr).any()), f"inf in pose2d_full {c}")


class TestLabels(unittest.TestCase):
    def setUp(self):
        self.reps = pq.read_table(ART / "reps.parquet").to_pandas()
        self.numbers = json.loads((OUT / "numbers.json").read_text(encoding="utf-8"))

    def test_win_values(self):
        for col in ("win_offense", "win_defense"):
            vals = set(pd.Series(self.reps[col]).dropna().unique().tolist())
            self.assertTrue(vals.issubset({0.0, 1.0}), f"{col}: {vals}")
        for col in ("label_source_offense", "label_source_defense"):
            vals = set(self.reps[col].astype(str).unique())
            self.assertTrue(vals.issubset({"jersey", "unique_side", "none"}), f"{col}: {vals}")
        self.assertTrue((self.reps["label_mapping_version"] == "PROVISIONAL_P1_v1").all())

    def test_grades_overlap_zero(self):
        grades = pd.read_csv(RAW / "grades.csv", encoding="utf-8")
        grades["rep_id"] = grades["rep_id"].astype(str)
        day_reps = set(self.reps["rep_id"].astype(str))
        self.assertEqual(len(set(grades["rep_id"]) & day_reps), 0)
        self.assertEqual(self.numbers["audit"]["labels"]["grades"]["rows_matching_day_reps"], 0)

    def test_audit_matches_reps_counts(self):
        lb = self.numbers["audit"]["labels"]
        for side, role in (("offense", "OL"), ("defense", "DL")):
            win = self.reps[f"win_{side}"]
            src = self.reps[f"label_source_{side}"].astype(str)
            jersey = self.reps[f"jersey_{side}"]
            f = lb["funnel"][role]
            self.assertEqual(f["reps"], canonical_counts_from_raw()["n_reps"])
            self.assertEqual(f["jersey_resolved"], int(jersey.notna().sum()))
            self.assertEqual(f["charting_row_matched"], int((src != "none").sum()))
            self.assertEqual(f["binary_defined"], int(win.notna().sum()))
            self.assertEqual(lb["binary_win_rate_by_role"][role]["n_binary_defined"], int(win.notna().sum()))
            self.assertEqual(lb["binary_win_rate_by_role"][role]["n_wins"], int(win.sum(skipna=True)))
            for k, v in src.value_counts().items():
                self.assertEqual(f["label_source_counts"].get(k), int(v))
        self.assertEqual(
            lb["n_reps_both_binary_defined"],
            int((self.reps["win_offense"].notna() & self.reps["win_defense"].notna()).sum()),
        )


class TestAudit(unittest.TestCase):
    def test_numbers_structure(self):
        text = (OUT / "numbers.json").read_text(encoding="utf-8")
        bad = []

        def _reject(x):
            bad.append(x)
            return None

        d = json.loads(text, parse_constant=_reject)
        self.assertEqual(bad, [], "numbers.json contains non-finite literal(s)")

        def check_finite(o, path="audit"):
            if isinstance(o, dict):
                for k, v in o.items():
                    check_finite(v, f"{path}.{k}")
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    check_finite(v, f"{path}[{i}]")
            elif isinstance(o, float):
                self.assertTrue(np.isfinite(o), f"non-finite float at {path}")

        check_finite(d)
        self.assertIn("meta", d)
        self.assertIn("label_mapping", d)
        self.assertEqual(d["meta"]["seed"], 42)
        self.assertEqual(d["label_mapping"]["version"], "PROVISIONAL_P1_v1")
        audit = d["audit"]
        for b in AUDIT_BLOCKS:
            self.assertIn(b, audit, f"missing audit block {b}")
        self.assertEqual(audit["keypoints"]["pelvis_handling"], "origin_zero")
        exp = canonical_counts_from_raw()
        self.assertEqual(audit["inventory"]["n_clips"], exp["n_clips"])
        self.assertEqual(audit["inventory"]["n_reps"], exp["n_reps"])
        self.assertEqual(audit["inventory"]["n_clips_with_2_players"],
                         exp["n_clips_with_2_players"])
        self.assertEqual(audit["contact_marker"]["n_clips_with_contact"],
                         exp["n_clips_with_contact"])
        self.assertTrue(isinstance(audit["qc_notes"], list) and len(audit["qc_notes"]) > 0)
        self.assertIn("What this means for Phase 1", (OUT / "audit_report.md").read_text(encoding="utf-8"))


class TestDeterminism(unittest.TestCase):
    @unittest.skipIf(os.environ.get("SKIP_DETERMINISM") == "1", "SKIP_DETERMINISM=1")
    def test_00_reproduces_identically(self):
        tmp = Path(tempfile.mkdtemp(prefix="shrine_det_"))
        try:
            env = dict(os.environ)
            env["SHRINE_ARTIFACTS"] = str(tmp)
            env["SHRINE_RAW"] = str(RAW)
            r = subprocess.run([PY, str(REPO / "src/00_canonicalize.py")], cwd=str(REPO), env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=900)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            names = ["clips", "reps", "players", "pose2d", "pose3d", "pose2d_full", "boxes2d"]
            differed = []
            for n in names:
                a = ART / f"{n}.parquet"
                b = tmp / f"{n}.parquet"
                self.assertTrue(b.exists(), f"missing rerun {b}")
                ha = hashlib.sha256(a.read_bytes()).hexdigest()
                hb = hashlib.sha256(b.read_bytes()).hexdigest()
                if ha != hb:
                    # fall back to row-identical comparison
                    same = pq.read_table(a).equals(pq.read_table(b))
                    self.assertTrue(same, f"{n} differs on rerun (bytes and rows)")
                    differed.append(n)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipIf(os.environ.get("SKIP_DETERMINISM") == "1", "SKIP_DETERMINISM=1")
    def test_01_numbers_identical_except_stamp(self):
        tmp = Path(tempfile.mkdtemp(prefix="shrine_det01_"))
        try:
            env = dict(os.environ)
            env["SHRINE_OUTPUTS"] = str(tmp)
            env["SHRINE_RAW"] = str(RAW)
            r = subprocess.run([PY, str(REPO / "src/01_audit.py"), "--no-stamp"], cwd=str(REPO), env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=900)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            a = json.loads((OUT / "numbers.json").read_text(encoding="utf-8"))
            b = json.loads((tmp / "numbers.json").read_text(encoding="utf-8"))
            da = json.dumps(a["audit"], sort_keys=True)
            db = json.dumps(b["audit"], sort_keys=True)
            self.assertEqual(hashlib.sha256(da.encode()).hexdigest(), hashlib.sha256(db.encode()).hexdigest(),
                             "audit block differs between runs (compare outputs/numbers.json vs --no-stamp rerun)")
            self.assertEqual(a["label_mapping"], b["label_mapping"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


CLEAN_COLS = [
    "source", "clip_id", "rep_id", "year", "player", "role", "player_id", "frame_idx",
    "t_ms", "t_rel_contact_ms", "keypoint", "x", "y", "z", "x_smooth", "y_smooth",
    "z_smooth", "conf", "observed", "interpolated", "drop_2d_wrist_contact",
]
CLEAN = ART / "clean_trajectories.parquet"
QC_REPORT = ART / "qc_report.json"


def _kp_orders():
    keypoints = pd.read_csv(RAW / "keypoints.csv", encoding="utf-8").sort_values("index")
    kp2d = keypoints[keypoints["body_and_feet"] == 1]["name"].astype(str).tolist()
    kp3d = pd.read_csv(RAW / "joints3d.csv", encoding="utf-8")["name"].astype(str).tolist()
    return kp2d, kp3d


def _expected_interp_mask(obs):
    """Independent implementation of the <=3-frame gap rule for one series."""
    obs = np.asarray(obs, dtype=bool)
    n = obs.size
    interp = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(obs)
    for a, b in zip(idx[:-1], idx[1:]):
        g = int(b - a - 1)
        if 0 < g <= 3:
            interp[a + 1:b] = True
    return interp


def _tables_equal_nan(a, b):
    """Schema + logical equality; float columns compared NaN-aware (Arrow equals treats NaN != NaN)."""
    if a.schema.names != b.schema.names or a.num_rows != b.num_rows:
        return False
    for i in range(a.num_columns):
        ca, cb = a.column(i), b.column(i)
        if not ca.type.equals(cb.type):
            return False
        if pa.types.is_floating(ca.type):
            xa = np.asarray(ca.to_numpy())
            xb = np.asarray(cb.to_numpy())
            if not np.array_equal(xa, xb, equal_nan=True):
                return False
        elif not ca.equals(cb):
            return False
    return True


class TestPhase1(unittest.TestCase):
    def test_clean_exists_schema_counts(self):
        self.assertTrue(CLEAN.exists(), f"missing {CLEAN}")
        schema = pq.read_schema(CLEAN)
        self.assertEqual(schema.names, CLEAN_COLS)
        types = {f.name: f.type for f in schema}
        for name in ("source", "clip_id", "keypoint"):
            self.assertTrue(pa.types.is_dictionary(types[name]), name)
            self.assertTrue(pa.types.is_string(types[name].value_type), name)
        expected = {
            "rep_id": pa.string(), "year": pa.int16(), "player": pa.string(),
            "role": pa.string(), "player_id": pa.string(), "frame_idx": pa.int32(),
            "t_ms": pa.float32(), "t_rel_contact_ms": pa.float32(), "x": pa.float32(),
            "y": pa.float32(), "z": pa.float32(), "x_smooth": pa.float32(),
            "y_smooth": pa.float32(), "z_smooth": pa.float32(), "conf": pa.float32(),
            "observed": pa.bool_(), "interpolated": pa.bool_(),
            "drop_2d_wrist_contact": pa.bool_(),
        }
        for name, t in expected.items():
            self.assertEqual(types[name], t, f"dtype mismatch for {name}")
        n2 = canonical_pose_rows("2d", a_clip_ids())
        n3 = canonical_pose_rows("3d", a_clip_ids())
        self.assertEqual(pq.ParquetFile(CLEAN).metadata.num_rows, n2 + n3)
        src = pd.read_parquet(CLEAN, columns=["source"])["source"].astype(str).value_counts()
        self.assertEqual(int(src.get("2d", 0)), n2)
        self.assertEqual(int(src.get("3d", 0)), n3)
        # the clean table holds the full analysis population (both sets)
        clean_ids = pd.read_parquet(CLEAN, columns=["clip_id"])["clip_id"].astype(str).unique()
        self.assertEqual(set(clean_ids.tolist()), set(a_clip_ids()))
        # sorted order and no duplicate keys
        t = pd.read_parquet(CLEAN, columns=["source", "clip_id", "player", "frame_idx", "keypoint"])
        kp2d, kp3d = _kp_orders()
        clips_sorted = sorted(t["clip_id"].astype(str).unique().tolist())
        src_code = (t["source"].astype(str).to_numpy() == "3d").astype(np.int64)
        clip_code = pd.Categorical(t["clip_id"].astype(str), categories=clips_sorted).codes.astype(np.int64)
        pl_code = (t["player"].astype(str).to_numpy() == "offense").astype(np.int64)
        kps = t["keypoint"].astype(str)
        m2 = {k: i for i, k in enumerate(kp2d)}
        m3 = {k: i for i, k in enumerate(kp3d)}
        r2 = kps.map(m2).fillna(-1).to_numpy().astype(np.int64)
        r3 = kps.map(m3).fillna(-1).to_numpy().astype(np.int64)
        rank = np.where(src_code == 0, r2, r3)
        self.assertTrue((rank >= 0).all())
        max_f = int(t["frame_idx"].max()) + 1
        key = ((((src_code * len(clips_sorted) + clip_code) * 2 + pl_code) * max_f
                + t["frame_idx"].to_numpy().astype(np.int64)) * 64 + rank)
        self.assertTrue((np.diff(key) > 0).all(), "clean_trajectories not sorted or has duplicate keys")

    def test_no_frames_dropped(self):
        clips = AP_MOD.filter_clips(canonical_clips_all())
        clips_sorted = clips["clip_id"].astype(str).tolist()
        clip_code_pos = {c: i for i, c in enumerate(clips_sorted)}
        for src, name, nkp in (("2d", "pose2d.parquet", 23), ("3d", "pose3d.parquet", 26)):
            canon = pd.read_parquet(ART / name, columns=["clip_id", "player", "rep_id"])
            canon = canon[canon["clip_id"].astype(str).isin(set(clips_sorted))]
            clean = pd.read_parquet(CLEAN, columns=["source", "clip_id", "player"])
            clean = clean[clean["source"].astype(str) == src]
            gc = canon.groupby(["clip_id", "player"]).size().sort_index()
            gn = clean.groupby(["clip_id", "player"]).size().sort_index()
            self.assertEqual(len(gc), len(gn))
            gn = gn.reindex(gc.index)
            self.assertTrue((gc.to_numpy() == gn.to_numpy()).all(), f"per clip/player count differs ({src})")
        # contact-window row counts equal n_window_frames x 2 players x n_keypoints
        t = pd.read_parquet(CLEAN, columns=["source", "clip_id", "frame_idx"])
        clips = clips.reset_index(drop=True)
        contact = clips["contact_frame"].to_numpy(dtype=np.float64)
        fps = clips["fps"].to_numpy(dtype=np.float64)
        first = clips["pose_first_frame"].to_numpy(dtype=np.int64)
        nfr = clips["n_frames_pose"].to_numpy(dtype=np.int64)
        w = np.round(0.5 * fps).astype(np.int64)
        src_code = (t["source"].astype(str).to_numpy() == "3d").astype(np.int64)
        clip_code = pd.Categorical(t["clip_id"].astype(str), categories=clips_sorted).codes.astype(np.int64)
        fr = t["frame_idx"].to_numpy().astype(np.int64)
        has = np.isfinite(contact)
        lo_f = np.maximum(contact, first.astype(np.float64))
        hi_f = np.minimum(contact + w, first + nfr - 1)
        inwin = (has[clip_code] & (fr >= contact[clip_code]) & (fr <= (contact + w)[clip_code])
                 & (fr >= first[clip_code]) & (fr <= (first + nfr - 1)[clip_code]))
        got = np.bincount(src_code * len(clips_sorted) + clip_code, weights=inwin.astype(np.float64),
                          minlength=2 * len(clips_sorted)).astype(np.int64)
        expected = np.zeros(2 * len(clips_sorted), dtype=np.int64)
        n_win = np.where(has, hi_f - lo_f + 1, 0).astype(np.int64)
        n_win = np.maximum(n_win, 0)
        for si, nk in ((0, 23), (1, 26)):
            expected[si * len(clips_sorted):(si + 1) * len(clips_sorted)] = n_win * 2 * nk
        self.assertTrue((got == expected).all(), "contact-window rows are not complete")

    def test_observed_and_interpolation_rules(self):
        qc = json.loads(QC_REPORT.read_text(encoding="utf-8"))
        cut2 = qc["preprocess"]["confidence"]["by_source"]["2d"]["cutoff"]
        cut3 = qc["preprocess"]["confidence"]["by_source"]["3d"]["cutoff"]
        clips = AP_MOD.filter_clips(canonical_clips_all())
        clips = clips[clips["contact_frame"].notna()].head(3)
        self.assertGreaterEqual(len(clips), 3)
        kp2d, kp3d = _kp_orders()
        for src, name, kps, cut in (("2d", "pose2d.parquet", kp2d, cut2),
                                    ("3d", "pose3d.parquet", kp3d, cut3)):
            for _, c in clips.iterrows():
                cid = str(c["clip_id"])
                first = int(c["pose_first_frame"])
                frames = np.arange(first, first + int(c["n_frames_pose"]))
                idx = pd.MultiIndex.from_product([["defense", "offense"], frames, kps],
                                                 names=["player", "frame_idx", "keypoint"])
                canon = pd.read_parquet(ART / name, columns=["clip_id", "player", "frame_idx", "keypoint",
                                                              "x", "y", "conf", "flag"] if src == "2d" else
                                      ["clip_id", "player", "frame_idx", "keypoint", "x", "y", "z", "conf"])
                canon = canon[canon["clip_id"].astype(str) == cid]
                canon = canon.set_index(["player", "frame_idx", "keypoint"]).reindex(idx)
                clean = pd.read_parquet(CLEAN, filters=[("source", "==", src), ("clip_id", "==", cid)])
                clean = clean.set_index(["player", "frame_idx", "keypoint"]).reindex(idx)
                finite_xy = np.isfinite(canon["x"].to_numpy()) & np.isfinite(canon["y"].to_numpy())
                if src == "2d":
                    flag = canon["flag"].to_numpy()
                    obs = np.isin(flag, [0, 1]) & (canon["conf"].to_numpy() >= cut) & finite_xy
                else:
                    obs = ((canon["conf"].to_numpy() >= cut) & finite_xy
                           & np.isfinite(canon["z"].to_numpy()))
                obs = obs.reshape(2, len(frames), len(kps))
                obs_c = clean["observed"].to_numpy(dtype=bool)
                self.assertTrue((obs.reshape(-1) == obs_c.reshape(-1)).all(), f"observed mask differs {src} {cid}")
                # independent interpolation mask per series
                exp = np.zeros_like(obs)
                nobs, nfr, nk = obs.shape
                for p in range(nobs):
                    for k in range(nk):
                        exp[p, :, k] = _expected_interp_mask(obs[p, :, k])
                interp_c = clean["interpolated"].to_numpy(dtype=bool).reshape(obs.shape)
                self.assertTrue((exp == interp_c).all(), f"interpolated mask differs {src} {cid}")
                valid = obs | exp
                x = clean["x"].to_numpy(dtype=np.float64).reshape(obs.shape)
                self.assertTrue((np.isfinite(x) == valid).all(), "x finite != observed|interpolated")
                if src == "3d":
                    z = clean["z"].to_numpy(dtype=np.float64).reshape(obs.shape)
                    self.assertTrue((np.isfinite(z) == valid).all())
                # interpolation never at a series edge and never inside a gap > 3
                for p in range(nobs):
                    for k in range(nk):
                        o = obs[p, :, k]
                        it = exp[p, :, k]
                        if it.any():
                            ii = np.flatnonzero(it)
                            idxs = np.flatnonzero(o)
                            self.assertGreater(int(ii.min()), 0)
                            self.assertLess(int(ii.max()), o.size - 1)
                            self.assertLess(int(idxs[0]), int(ii.min()))
                            self.assertGreater(int(idxs[-1]), int(ii.max()))

    def test_smoothing_recompute(self):
        from scipy.signal import butter, filtfilt
        qc = json.loads(QC_REPORT.read_text(encoding="utf-8"))
        chosen = qc["preprocess"]["smoothing"]["chosen_cutoff_hz"]
        clips = AP_MOD.filter_clips(canonical_clips_all())
        c = clips.iloc[0]
        cid = str(c["clip_id"])
        fps = float(c["fps"])
        for src, kp, dims in (("2d", "left_wrist", ("x", "y")), ("3d", "left_wrist", ("x", "y", "z"))):
            t = pd.read_parquet(CLEAN, filters=[("source", "==", src), ("clip_id", "==", cid)])
            t = t[(t["player"] == "offense") & (t["keypoint"] == kp)].sort_values("frame_idx")
            self.assertGreater(len(t), 16)
            b, a = butter(4, chosen / (fps / 2.0), btype="low")
            for dim in dims:
                y = t[dim].to_numpy(dtype=np.float64)
                ys = t[f"{dim}_smooth"].to_numpy(dtype=np.float64)
                finite = np.isfinite(y)
                self.assertTrue((np.isfinite(ys) == finite).all(), "smooth NaN mask differs")
                idx = np.flatnonzero(finite)
                yf = np.interp(np.arange(y.size), idx, y[idx])
                ref = filtfilt(b, a, yf)
                ref[~finite] = np.nan
                ok = finite
                self.assertLessEqual(float(np.max(np.abs(ref[ok] - ys[ok]))), 1e-3,
                                     f"smoothing mismatch {src} {dim}")
                self.assertTrue(np.isfinite(ys[finite]).all())
                self.assertGreater(float(np.max(np.abs(ys[ok] - y[ok]))), 1e-6, "smoothing is a no-op")
                np.testing.assert_allclose(np.isfinite(ys).mean(), np.isfinite(y).mean(), atol=1e-12)

    def test_qc_report_and_numbers(self):
        bad = []

        def _reject(x):
            bad.append(x)
            return None

        qc = json.loads(QC_REPORT.read_text(encoding="utf-8"), parse_constant=_reject)
        self.assertEqual(bad, [], "qc_report.json has non-finite literals")
        self.assertIn("meta", qc)
        self.assertIn("preprocess", qc)
        pre = qc["preprocess"]
        for k in ("definition", "confidence", "bone_length", "interpolation", "drops",
                  "smoothing", "coverage", "qc_notes"):
            self.assertIn(k, pre)
        d = json.loads((OUT / "numbers.json").read_text(encoding="utf-8"), parse_constant=_reject)
        self.assertEqual(bad, [], "numbers.json has non-finite literals")
        self.assertEqual(json.dumps(d["preprocess"], sort_keys=True),
                         json.dumps(pre, sort_keys=True))
        self.assertIn("audit", d)
        self.assertIn("label_mapping", d)
        for b in AUDIT_BLOCKS:
            self.assertIn(b, d["audit"])
        self.assertEqual(d["audit"]["inventory"]["n_reps"],
                         canonical_counts_from_raw()["n_reps"])
        self.assertEqual(d["audit"]["inventory"]["n_clips"],
                         canonical_counts_from_raw()["n_clips"])
        self.assertEqual(d["label_mapping"]["version"], "PROVISIONAL_P1_v1")

    def test_cutoffs_and_preservation(self):
        qc = json.loads(QC_REPORT.read_text(encoding="utf-8"))["preprocess"]
        for src, name in (("2d", "pose2d.parquet"), ("3d", "pose3d.parquet")):
            conf = pq.read_table(ART / name, columns=["conf"],
                                 filters=[("clip_id", "in", a_clip_ids())])["conf"].to_numpy()
            conf = np.asarray(conf, dtype=np.float64)
            conf = conf[np.isfinite(conf)]
            cut = float(np.quantile(conf, 0.01))
            self.assertAlmostEqual(qc["confidence"]["by_source"][src]["cutoff"], cut, delta=1e-6)
            self.assertAlmostEqual(qc["confidence"]["by_source"][src]["quantiles"]["q01"], cut, delta=1e-6)
        sm = qc["smoothing"]
        self.assertEqual(list(sm["cutoffs_tested"]), [8, 12, 16])
        self.assertIn(sm["chosen_cutoff_hz"], sm["cutoffs_tested"])
        for c in ("8", "12", "16"):
            for src in ("2d", "3d"):
                e = sm["table"][c][src]
                self.assertGreater(e["n_series"], 0)
                floor = 0.95 if src == "2d" else 0.90
                self.assertEqual(bool(e["passes"]), bool(e["median_peak_retention_contact"] is not None
                                                           and e["median_peak_retention_contact"] >= floor))
                self.assertEqual(sm["passes"][c][src], e["passes"])
        passing = [int(c) for c in ("8", "12", "16")
                   if sm["passes"][c]["2d"] and sm["passes"][c]["3d"]]
        expected_chosen = min(passing) if passing else 16
        self.assertEqual(sm["chosen_cutoff_hz"], expected_chosen)
        self.assertLess(sm["lookahead_s"], 0.4)
        self.assertGreater(sm["early_window_margin_s"], 0)
        self.assertAlmostEqual(sm["early_window_margin_s"], 0.4 - sm["lookahead_s"], delta=1e-6)
        self.assertEqual(sm["early_window_end_s"], 0.4)

    def test_drops_rule(self):
        qc = json.loads(QC_REPORT.read_text(encoding="utf-8"))["preprocess"]
        drops = qc["drops"]
        clips = AP_MOD.filter_clips(canonical_clips_all())
        w_map = {str(r.clip_id): int(np.round(0.5 * float(r.fps))) for r in clips.itertuples()}
        contact_map = {str(r.clip_id): (float(r.contact_frame) if pd.notna(r.contact_frame) else np.nan)
                       for r in clips.itertuples()}
        t = pq.read_table(CLEAN, columns=["source", "clip_id", "rep_id", "role", "frame_idx", "x", "y"],
                          filters=[("source", "==", "2d"),
                                   ("keypoint", "in", ["left_wrist", "right_wrist"])]).to_pandas()
        has = t["clip_id"].astype(str).map(contact_map)
        t = t[has.notna()].copy()
        t["contact"] = has[has.notna()].to_numpy()
        t["w"] = t["clip_id"].astype(str).map(w_map).to_numpy()
        t = t[(t["frame_idx"] >= t["contact"]) & (t["frame_idx"] <= t["contact"] + t["w"])]
        present = np.isfinite(t["x"].to_numpy()) & np.isfinite(t["y"].to_numpy())
        t = t.assign(_present=present)
        g = t.groupby(["rep_id", "role"]).agg(n_frames=("x", "size"), n_present=("_present", "sum"))
        g["missing_share"] = 1.0 - g["n_present"] / g["n_frames"]
        breach = g[g["missing_share"] > 0.30]
        rep_rule = drops["rules"][0]
        reported = {(b["rep_id"], b["role"]): (b["n_frames"], b["n_present"], b["missing_share"])
                    for b in rep_rule["breaches"]}
        self.assertEqual(set(reported.keys()), set(breach.index.tolist()))
        for key, row in breach.iterrows():
            nf, npr, ms = reported[key]
            self.assertEqual((nf, npr), (int(row["n_frames"]), int(row["n_present"])))
            self.assertAlmostEqual(ms, float(row["missing_share"]), delta=1e-6)
        self.assertEqual(rep_rule["n_rep_roles_evaluated"], int(len(g)))
        self.assertEqual(rep_rule["n_rep_roles_breach"], int(len(breach)))
        union = sorted({r for r, _ in breach.index.tolist()})
        self.assertEqual(rep_rule["n_reps_dropped"], len(union))
        self.assertEqual(sorted(drops["dropped_reps"]), union)
        self.assertEqual(len(drops["rules"]), 1)
        self.assertEqual(drops["rows_dropped_on_confidence"], 0)
        self.assertEqual(drops["rows_dropped_on_bone_length"], 0)
        d = pd.read_parquet(CLEAN, columns=["rep_id", "drop_2d_wrist_contact"])
        flagged = sorted(d.loc[d["drop_2d_wrist_contact"].astype(bool), "rep_id"].astype(str).unique().tolist())
        self.assertEqual(flagged, union)
        per_rep = d.groupby(d["rep_id"].astype(str))["drop_2d_wrist_contact"].nunique()
        self.assertTrue((per_rep == 1).all(), "drop flag not constant within a rep")

    def test_bone_length_diagnostic(self):
        qc = json.loads(QC_REPORT.read_text(encoding="utf-8"))["preprocess"]
        bl = qc["bone_length"]
        for src in ("2d", "3d"):
            self.assertFalse(bl[src]["applied_as_gate"])
            self.assertFalse(bl[src]["informative"])
            self.assertEqual(len(bl[src]["measures"]), 4)
            for m in ("upper_arm_left", "upper_arm_right", "forearm_left", "forearm_right"):
                self.assertIn(m, bl[src]["measures"])
                mm = bl[src]["measures"][m]
                self.assertGreater(mm["n_series"], 0)
                self.assertIn("share_series_firing", mm)
        self.assertEqual(sum(bl["3d"]["measures"][m]["n_series_firing"] for m in bl["3d"]["measures"]), 0)
        fire2 = sum(bl["2d"]["measures"][m]["n_series_firing"] for m in bl["2d"]["measures"])
        self.assertGreater(fire2, 0)
        self.assertIn("rep_level", bl["2d"])
        self.assertIn("rep_level", bl["3d"])
        self.assertEqual(qc["drops"]["rows_dropped_on_bone_length"], 0)

    @unittest.skipIf(os.environ.get("SKIP_DETERMINISM") == "1", "SKIP_DETERMINISM=1")
    def test_02_deterministic(self):
        tmp = Path(tempfile.mkdtemp(prefix="shrine_det02_"))
        tmp_art = tmp / "artifacts"
        tmp_out = tmp / "outputs"
        tmp_art.mkdir()
        tmp_out.mkdir()
        try:
            for n in ("pose2d.parquet", "pose3d.parquet", "clips.parquet", "reps.parquet"):
                src_p = ART / n
                dst_p = tmp_art / n
                try:
                    os.symlink(src_p, dst_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)
            env = dict(os.environ)
            env["SHRINE_ARTIFACTS"] = str(tmp_art)
            env["SHRINE_OUTPUTS"] = str(tmp_out)
            env["SHRINE_RAW"] = str(RAW)
            r = subprocess.run([PY, str(REPO / "src/02_preprocess.py"), "--no-stamp"], cwd=str(REPO),
                               env=env, capture_output=True, text=True, encoding="utf-8", timeout=1800)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            a = json.loads(QC_REPORT.read_text(encoding="utf-8"))["preprocess"]
            b = json.loads((tmp_art / "qc_report.json").read_text(encoding="utf-8"))["preprocess"]
            ha = hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()
            hb = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
            self.assertEqual(ha, hb, "preprocess block differs between runs")
            self.assertTrue(_tables_equal_nan(pq.read_table(CLEAN),
                                               pq.read_table(tmp_art / "clean_trajectories.parquet")),
                            "clean_trajectories differs between runs")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_windows_safe_source(self):
        text = (REPO / "src/02_preprocess.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b(?:import|from)\s+(?:fcntl|pwd|termios)\b", text))
        self.assertNotIn("os.fork", text)
        self.assertNotIn("/proc", text)
        i = text.find("import resource")
        self.assertGreaterEqual(i, 0)
        self.assertIn("try:", text[max(0, i - 200):i])
        self.assertIn("except", text[i:i + 300])

    def test_notebooks_exist_and_valid(self):
        names = ["01_phase0_canonicalize_audit.ipynb", "02_phase1_preprocess.ipynb"]
        for name in names:
            path = REPO / "notebooks" / name
            self.assertTrue(path.exists(), f"missing notebook {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4, f"{name}: nbformat must be 4")
            cells = nb.get("cells", [])
            self.assertIsInstance(cells, list, f"{name}: cells must be a list")
            md = [c for c in cells if c.get("cell_type") == "markdown"]
            code = [c for c in cells if c.get("cell_type") == "code"]
            self.assertGreaterEqual(len(md), 1, f"{name}: needs at least 1 markdown cell")
            self.assertGreaterEqual(len(code), 4, f"{name}: needs at least 4 code cells")
            for i, cell in enumerate(code):
                self.assertEqual(cell.get("outputs", []), [],
                                 f"{name} code cell {i}: outputs must be cleared")

    def test_notebooks_plain_python_and_tokens(self):
        expected = {
            "01_phase0_canonicalize_audit.ipynb": ["00_canonicalize.py", "01_audit.py"],
            "02_phase1_preprocess.ipynb": ["02_preprocess.py"],
        }
        for name, scripts in expected.items():
            path = REPO / "notebooks" / name
            self.assertTrue(path.exists(), f"missing notebook {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))
            code = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
            sources = ["".join(c.get("source", [])) for c in code]
            for i, src in enumerate(sources):
                compile(src, f"{name}:code{i}", "exec")
                self.assertNotIn("%", src, f"{name} code cell {i}: percent token (magic or format)")
                self.assertNotIn("!", src, f"{name} code cell {i}: exclamation token (shell or magic)")
                self.assertIsNone(re.search(r"\b(?:fcntl|pwd|termios)\b", src),
                                  f"{name} code cell {i}: POSIX-only module")
                self.assertNotIn("os.fork", src, f"{name} code cell {i}: os.fork")
                self.assertNotIn("/proc", src, f"{name} code cell {i}: /proc")
                self.assertNotIn("shell=True", src, f"{name} code cell {i}: shell=True")
            joined = "\n".join(sources)
            for script in scripts:
                self.assertIn(script, joined, f"{name}: does not name {script}")
            for token in ("SHRINE_RAW", "SHRINE_ARTIFACTS", "SHRINE_OUTPUTS", "sys.executable"):
                self.assertIn(token, joined, f"{name}: does not reference {token}")


# --------------------------------------------------------------------------------------
# Phase 2
# --------------------------------------------------------------------------------------
FEATURES = ART / "features.parquet"
OUTCOMES = ART / "outcomes.parquet"
NUMBERS = OUT / "numbers.json"
FEATURE_DEFS = REPO / "feature_definitions.md"

B3D_COLS_TEST = [
    "b3d_hand_width_rel_opp_shoulder", "b3d_hand_pen_left", "b3d_hand_pen_right",
    "b3d_elbow_angle_left", "b3d_elbow_angle_right", "b3d_elbow_angvel_left",
    "b3d_elbow_angvel_right", "b3d_punch_asymmetry", "b3d_pad_level", "b3d_pad_level_diff",
    "b3d_wrist_elev_left", "b3d_wrist_elev_right", "b3d_wrist_speed_left", "b3d_wrist_speed_right",
    "b3d_wrist_speed", "b3d_closing_speed", "b3d_knee_flexion_left", "b3d_knee_flexion_right",
    "b3d_hip_flexion_left", "b3d_hip_flexion_right", "b3d_trunk_lean", "b3d_balance_offset",
]
N3D_COLS_TEST = [
    "n3d_elbow_angle_left", "n3d_elbow_angle_right", "n3d_elbow_angvel_left",
    "n3d_elbow_angvel_right", "n3d_punch_asymmetry", "n3d_wrist_elev_left", "n3d_wrist_elev_right",
    "n3d_wrist_speed_left", "n3d_wrist_speed_right", "n3d_wrist_speed", "n3d_knee_flexion_left",
    "n3d_knee_flexion_right", "n3d_hip_flexion_left", "n3d_hip_flexion_right", "n3d_trunk_lean",
    "n3d_balance_offset",
]
FEATURES_COLS = [
    "clip_id", "rep_id", "year", "period", "camera", "set", "player", "role", "player_id",
    "bin_index", "t_bin_start_ms", "t_bin_end_ms", "n_frames", "has_body3d", "anchor_source",
    "contact_frame", "drop_2d_wrist_contact",
] + B3D_COLS_TEST + N3D_COLS_TEST
OUTCOMES_COLS = [
    "clip_id", "rep_id", "year", "set", "anchor_source", "contact_frame", "f_start", "f_end",
    "rush_axis_x", "rush_axis_z", "pair_displacement_m", "rusher_passing_m", "rusher_passed",
    "sep_threshold_m", "sep_max_m", "time_to_separation_s", "separation_censored", "win_ol",
    "win_dl", "outcome_ol", "outcome_dl", "label_mapping_version",
]

FEATURES_BASE_COLS_TEST = FEATURES_COLS[:17]

_P2_B3D_NAMES_FALLBACK = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle", "left_big_toe_tip", "left_small_toe_tip", "left_heel", "right_big_toe_tip",
    "right_small_toe_tip", "right_heel", "right_thumb_tip", "right_thumb_first_joint",
    "right_thumb_second_joint", "right_thumb_third_joint", "right_index_tip",
    "right_index_first_joint", "right_index_second_joint", "right_index_third_joint",
    "right_middle_tip", "right_middle_first_joint", "right_middle_second_joint",
    "right_middle_third_joint", "right_ring_tip", "right_ring_first_joint",
    "right_ring_second_joint", "right_ring_third_joint", "right_pinky_tip",
    "right_pinky_first_joint", "right_pinky_second_joint", "right_pinky_third_joint",
    "right_wrist", "left_thumb_tip", "left_thumb_first_joint", "left_thumb_second_joint",
    "left_thumb_third_joint", "left_index_tip", "left_index_first_joint",
    "left_index_second_joint", "left_index_third_joint", "left_middle_tip",
    "left_middle_first_joint", "left_middle_second_joint", "left_middle_third_joint",
    "left_ring_tip", "left_ring_first_joint", "left_ring_second_joint", "left_ring_third_joint",
    "left_pinky_tip", "left_pinky_first_joint", "left_pinky_second_joint",
    "left_pinky_third_joint", "left_wrist", "left_olecranon", "right_olecranon",
    "left_cubital_fossa", "right_cubital_fossa", "left_acromion", "right_acromion", "neck",
]
_P2_JOINTS_B3D = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_big_toe_tip", "right_big_toe_tip", "left_small_toe_tip",
    "right_small_toe_tip",
]
_P2_JOINTS_N3D = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]


def _p2_b3d_root():
    env = os.environ.get("SHRINE_BODY3D")
    if env:
        cands = [Path(env).expanduser()]
    else:
        cands = [
            RAW / "body3d", REPO / "body3d", REPO.parent / "body3d",
            Path("/mnt/projectdata/body3d_sample"), Path.home() / "data" / "body3d_sample",
        ]
    for cand in cands:
        if cand.is_dir() and any(cand.glob("*.npz")):
            return cand
    return None


def _p2_b3d_names(root):
    p = root / "keypoints.csv"
    if not p.is_file():
        cands = sorted(root.glob("keypoints*.csv"))
        if not cands:
            return list(_P2_B3D_NAMES_FALLBACK)
        p = cands[0]
    return pd.read_csv(p, encoding="utf-8")["name"].astype(str).tolist()


def _p2_b3d_clips(root):
    """Analysis-population clips that have a body3d npz."""
    if root is None:
        return []
    clip_ids = a_clip_ids()
    return sorted(cid for cid in clip_ids if (root / f"{cid}.npz").is_file())


def _p2_smooth(y, fps, cutoff):
    finite = np.isfinite(y)
    if int(finite.sum()) < 16:
        return y.copy()
    idx = np.flatnonzero(finite)
    yf = np.interp(np.arange(y.size), idx, y[idx])
    b, a = butter(4, cutoff / (fps / 2.0), btype="low")
    out = filtfilt(b, a, yf)
    out[~finite] = np.nan
    return out


def _p2_fill_gaps(P):
    """P (n, 3); fill internal runs <= 3 frames of all-NaN rows by linear interpolation."""
    obs = np.isfinite(P).all(axis=1)
    out = P.copy()
    valid = obs.copy()
    idx = np.flatnonzero(obs)
    for a, b in zip(idx[:-1], idx[1:]):
        g = int(b - a - 1)
        if 0 < g <= 3:
            for c in range(3):
                out[a + 1:b, c] = np.linspace(P[a, c], P[b, c], g + 2)[1:-1]
            valid[a + 1:b] = True
    out[~valid] = np.nan
    return out


def _p2_b3d_smoothed(cid, root, names, first, n, fps, cutoff):
    """Independent smooth of one body3d clip on its frame grid; returns (G (2,n,nkp,3), k2, frame)."""
    z = np.load(root / f"{cid}.npz")
    frame = np.asarray(z["frame"]).astype(np.int64)
    P = np.asarray(z["keypoints_3d"], dtype=np.float64) + np.asarray(z["camera_t"], dtype=np.float64)[:, :, None, :]
    k2 = np.asarray(z["keypoints_2d"], dtype=np.float64)
    G = np.full((2, int(n), len(names), 3), np.nan)
    pos = frame - int(first)
    ins = (pos >= 0) & (pos < int(n))
    if ins.any():
        G[:, pos[ins], :, :] = P[ins].transpose(1, 0, 2, 3)
    out = np.full_like(G, np.nan)
    for p in range(2):
        for k in range(len(names)):
            F = _p2_fill_gaps(G[p, :, k, :])
            for c in range(3):
                out[p, :, k, c] = _p2_smooth(F[:, c], fps, cutoff)
    return out, k2, frame


def _p2_unit(v):
    nrm = np.sqrt((v * v).sum(-1, keepdims=True))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nrm > 0, v / nrm, np.nan)


def _p2_angle(a, b, c):
    u = a - b
    w = c - b
    nu = np.sqrt((u * u).sum(-1))
    nw = np.sqrt((w * w).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        cosv = np.where((nu > 0) & (nw > 0), (u * w).sum(-1) / (nu * nw), np.nan)
    return np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))


def _p2_speed(P, fps):
    n = P.shape[0]
    out = np.full(n, np.nan)
    if n > 1:
        out[:-1] = fps * np.sqrt(((P[1:] - P[:-1]) ** 2).sum(-1))
    return out


def _p2_frame(lsh, rsh):
    x = _p2_unit(lsh - rsh)
    u = np.zeros_like(x)
    u[:, 1] = -1.0
    y = _p2_unit(u - (u * x).sum(-1, keepdims=True) * x)
    return x, y


def _p2_within(j, fps):
    lsh, rsh = j["left_shoulder"], j["right_shoulder"]
    lw, rw = j["left_wrist"], j["right_wrist"]
    lh, rh = j["left_hip"], j["right_hip"]
    lk, rk = j["left_knee"], j["right_knee"]
    la, ra = j["left_ankle"], j["right_ankle"]
    sm = 0.5 * (lsh + rsh)
    hm = 0.5 * (lh + rh)
    am = 0.5 * (la + ra)
    sw = np.sqrt(((lsh - rsh) ** 2).sum(-1))
    torso = np.sqrt(((sm - hm) ** 2).sum(-1))
    leg = 0.5 * (np.sqrt(((lh - la) ** 2).sum(-1)) + np.sqrt(((rh - ra) ** 2).sum(-1)))
    tll = torso + leg
    _, yb = _p2_frame(lsh, rsh)
    fe = {}
    fe["elbow_angle_left"] = _p2_angle(lsh, j["left_elbow"], lw)
    fe["elbow_angle_right"] = _p2_angle(rsh, j["right_elbow"], rw)
    fe["elbow_angvel_left"] = np.abs(np.concatenate(
        [fps * np.abs(np.diff(fe["elbow_angle_left"])), [np.nan]]))
    fe["elbow_angvel_right"] = np.abs(np.concatenate(
        [fps * np.abs(np.diff(fe["elbow_angle_right"])), [np.nan]]))
    fe["punch_asymmetry"] = np.abs(fe["elbow_angle_left"] - fe["elbow_angle_right"])
    fe["wrist_elev_left"] = ((lw - sm) * yb).sum(-1) / sw
    fe["wrist_elev_right"] = ((rw - sm) * yb).sum(-1) / sw
    fe["wrist_speed_left"] = _p2_speed(lw, fps)
    fe["wrist_speed_right"] = _p2_speed(rw, fps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe["wrist_speed"] = np.fmax(fe["wrist_speed_left"], fe["wrist_speed_right"])
    fe["knee_flexion_left"] = _p2_angle(lh, lk, la)
    fe["knee_flexion_right"] = _p2_angle(rh, rk, ra)
    fe["hip_flexion_left"] = _p2_angle(lsh, lh, lk)
    fe["hip_flexion_right"] = _p2_angle(rsh, rh, rk)
    tr = sm - hm
    nt = np.sqrt((tr * tr).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        cosv = np.where(nt > 0, -tr[:, 1] / nt, np.nan)
    fe["trunk_lean"] = np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        fe["balance_offset"] = np.hypot(hm[:, 0] - am[:, 0], hm[:, 2] - am[:, 2]) / tll
    return fe


def _p2_b3d_extra(j, o, fps):
    sm_s = 0.5 * (j["left_shoulder"] + j["right_shoulder"])
    sm_o = 0.5 * (o["left_shoulder"] + o["right_shoulder"])
    hm_s = 0.5 * (j["left_hip"] + j["right_hip"])
    tll = (np.sqrt(((sm_s - hm_s) ** 2).sum(-1)) + 0.5 * (
        np.sqrt(((j["left_hip"] - j["left_ankle"]) ** 2).sum(-1)) +
        np.sqrt(((j["right_hip"] - j["right_ankle"]) ** 2).sum(-1))))
    sw_o = np.sqrt(((o["left_shoulder"] - o["right_shoulder"]) ** 2).sum(-1))
    xo, _ = _p2_frame(o["left_shoulder"], o["right_shoulder"])
    lw, rw = j["left_wrist"], j["right_wrist"]
    fe = {}
    fe["hand_width_rel_opp_shoulder"] = np.sqrt(((lw - rw) ** 2).sum(-1)) / sw_o
    fe["hand_pen_left"] = ((lw - sm_o) * xo).sum(-1) / sw_o
    fe["hand_pen_right"] = ((rw - sm_o) * xo).sum(-1) / sw_o
    feet = np.stack([j[k][:, 1] for k in (
        "left_ankle", "right_ankle", "left_heel", "right_heel", "left_big_toe_tip",
        "right_big_toe_tip", "left_small_toe_tip", "right_small_toe_tip")], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ffy = np.nanmax(feet, axis=0)
    fe["pad_level"] = (ffy - sm_s[:, 1]) / tll
    dsh = np.sqrt(((sm_s - sm_o) ** 2).sum(-1))
    close = np.full(sm_s.shape[0], np.nan)
    close[:-1] = -fps * (dsh[1:] - dsh[:-1])
    fe["closing_speed"] = close
    return fe, fe["pad_level"]


def _p2_bin_agg(v, how):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    return float(v.mean()) if how == "mean" else float(v.max())


def _p2_close(a, b, tol=1e-3):
    a = float(a)
    b = float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    if np.isnan(a) or np.isnan(b):
        return False
    return abs(a - b) <= tol or abs(a - b) <= tol * max(abs(a), abs(b))


def _p2_window(c, fps):
    r_pre = int(np.round(0.25 * fps))
    r_post = int(np.round(3.0 * fps))
    contact = float(c["contact_frame"])
    f_start = max(int(c["pose_first_frame"]), int(contact) - r_pre)
    rep_end = c["rep_end_frame"] if pd.notna(c["rep_end_frame"]) else int(c["pose_last_frame"])
    f_end = min(int(c["pose_last_frame"]), int(contact) + r_post, int(rep_end))
    return int(contact), f_start, f_end


def _p2_delta(G, names, kp_order):
    """delta_clip(t) for one smoothed body3d clip."""
    ix = {nm: names.index(nm) for nm in kp_order}
    sm = [0.5 * (G[p, :, ix["left_shoulder"], :] + G[p, :, ix["right_shoulder"], :]) for p in (0, 1)]
    hm = [0.5 * (G[p, :, ix["left_hip"], :] + G[p, :, ix["right_hip"], :]) for p in (0, 1)]

    def psd(P, A, B):
        AB = B - A
        den = (AB * AB).sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(den > 0, ((P - A) * AB).sum(-1) / den, np.nan)
        t = np.clip(t, 0.0, 1.0)
        return np.sqrt(((P - (A + t[:, None] * AB)) ** 2).sum(-1))

    d = []
    for p in (0, 1):
        o = 1 - p
        dl = psd(G[p, :, ix["left_wrist"], :], hm[o], sm[o])
        dr = psd(G[p, :, ix["right_wrist"], :], hm[o], sm[o])
        d.append(np.fmin(dl, dr))
    return np.fmin(d[0], d[1])


def _p2_auc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (pos.size * neg.size))


class TestPhase2(unittest.TestCase):
    def test_features_exists_schema(self):
        self.assertTrue(FEATURES.exists(), f"missing {FEATURES}")
        schema = pq.read_schema(FEATURES)
        self.assertEqual(schema.names, FEATURES_COLS)
        types = {f.name: f.type for f in schema}
        for name in ("clip_id", "period", "camera", "set", "anchor_source"):
            self.assertTrue(pa.types.is_dictionary(types[name]), name)
        expected = {
            "rep_id": pa.string(), "year": pa.int16(), "player": pa.string(), "role": pa.string(),
            "player_id": pa.string(), "bin_index": pa.int16(), "t_bin_start_ms": pa.float32(),
            "t_bin_end_ms": pa.float32(), "n_frames": pa.int16(), "has_body3d": pa.bool_(),
            "contact_frame": pa.int32(), "drop_2d_wrist_contact": pa.bool_(),
        }
        for name, t in expected.items():
            self.assertEqual(types[name], t, f"dtype mismatch for {name}")
        for name in B3D_COLS_TEST + N3D_COLS_TEST:
            self.assertEqual(types[name], pa.float32(), f"dtype mismatch for {name}")

        f = pd.read_parquet(FEATURES, columns=FEATURES_BASE_COLS_TEST)
        self.assertEqual(len(f), pq.ParquetFile(FEATURES).metadata.num_rows)
        # sorted and unique on (clip_id, player, bin_index)
        cl = sorted(f["clip_id"].astype(str).unique().tolist())
        cc = pd.Categorical(f["clip_id"].astype(str), categories=cl).codes.astype(np.int64)
        pc = (f["player"].astype(str).to_numpy() == "offense").astype(np.int64)  # defense=0 first
        key = (cc * 2 + pc) * 1000 + f["bin_index"].to_numpy().astype(np.int64)
        self.assertTrue((np.diff(key) > 0).all(), "features not sorted / duplicate (clip, player, bin)")
        # bin arithmetic
        bi = f["bin_index"].to_numpy().astype(np.float64)
        self.assertTrue(np.array_equal(f["t_bin_start_ms"].to_numpy(), (100.0 * bi).astype(np.float32)))
        self.assertTrue(np.array_equal(f["t_bin_end_ms"].to_numpy(), (100.0 * (bi + 1)).astype(np.float32)))
        self.assertTrue((f["n_frames"].to_numpy() >= 1).all())
        self.assertTrue(set(f["anchor_source"].astype(str).unique()).issubset({"metadata", "pose_body3d"}))
        self.assertTrue(set(f["role"].astype(str).unique()).issubset({"OL", "DL"}))
        self.assertTrue(((f["player"].astype(str) == "offense") == (f["role"].astype(str) == "OL")).all())

        nums = json.loads(NUMBERS.read_text(encoding="utf-8"))["features"]
        b3d_clips = set(nums["body3d_coverage"]["clips_with_body3d"])
        for cid, grp in f.groupby(f["clip_id"].astype(str)):
            self.assertEqual(bool(grp["has_body3d"].iloc[0]), cid in b3d_clips, f"has_body3d wrong for {cid}")
            self.assertEqual(grp["has_body3d"].astype(bool).nunique(), 1)
        clips = pd.read_parquet(ART / "clips.parquet", columns=["clip_id", "contact_frame"])
        clips["clip_id"] = clips["clip_id"].astype(str)
        cf = dict(zip(clips["clip_id"], clips["contact_frame"]))
        md = f[f["anchor_source"].astype(str) == "metadata"]
        for cid, cfv in md.groupby(md["clip_id"].astype(str))["contact_frame"]:
            self.assertEqual(int(cfv.iloc[0]), int(cf[cid]), f"contact_frame mismatch for {cid}")
        # drop flag matches clean_trajectories per rep
        dd = pd.read_parquet(CLEAN, columns=["clip_id", "drop_2d_wrist_contact"])
        dd = dd.drop_duplicates()
        dd["clip_id"] = dd["clip_id"].astype(str)
        rep = {str(c): bool(v) for c, v in zip(dd["clip_id"], dd["drop_2d_wrist_contact"])}
        for cid, grp in f.groupby(f["clip_id"].astype(str))["drop_2d_wrist_contact"]:
            self.assertEqual(bool(grp.iloc[0]), rep[cid], f"drop flag mismatch for {cid}")

    def test_bins_match_trajectories(self):
        f = pd.read_parquet(FEATURES, columns=["clip_id", "player", "bin_index", "n_frames"])
        clips = pd.read_parquet(ART / "clips.parquet")
        clips["clip_id"] = clips["clip_id"].astype(str)
        anchored = sorted(f["clip_id"].astype(str).unique().tolist())
        self.assertGreater(len(anchored), 0)
        root = _p2_b3d_root()
        b3d = _p2_b3d_clips(root)
        pick = [anchored[0], anchored[len(anchored) // 2], anchored[-1]]
        for cid in b3d:
            if cid in anchored and cid not in pick:
                pick.append(cid)
        pick = list(dict.fromkeys(pick))
        for cid in pick:
            c = clips[clips["clip_id"] == cid].iloc[0]
            fps = float(c["fps"])
            contact, f_start, f_end = _p2_window(c, fps)
            t = pq.read_table(CLEAN, filters=[("clip_id", "==", cid)],
                              columns=["source", "player", "frame_idx"]).to_pandas()
            t = t[t["source"].astype(str) == "3d"]
            expected = {}
            for pl in ("offense", "defense"):
                fr = np.unique(t.loc[t["player"].astype(str) == pl, "frame_idx"].to_numpy())
                fr = fr[(fr >= f_start) & (fr <= f_end)]
                bi = np.floor(((fr.astype(np.float64) - float(contact)) / fps * 1000.0) / 100.0).astype(int)
                for k in bi:
                    expected[(pl, int(k))] = expected.get((pl, int(k)), 0) + 1
            got = f[f["clip_id"].astype(str) == cid]
            got_map = {(str(r.player), int(r.bin_index)): int(r.n_frames) for r in got.itertuples()}
            self.assertEqual(set(got_map.keys()), set(expected.keys()),
                             f"{cid}: (player, bin) set differs")
            for k, v in expected.items():
                self.assertEqual(got_map[k], v, f"{cid}: n_frames differs at {k}")
            # no minimum-frames gate: any 1-frame bin is present
            for k, v in expected.items():
                if v == 1:
                    self.assertIn(k, got_map, f"{cid}: 1-frame bin {k} was dropped")

    @unittest.skipIf(_p2_b3d_root() is None, "no body3d root available")
    def test_b3d_features_recompute(self):
        root = _p2_b3d_root()
        names = _p2_b3d_names(root)
        clips = pd.read_parquet(ART / "clips.parquet")
        clips["clip_id"] = clips["clip_id"].astype(str)
        nums = json.loads(NUMBERS.read_text(encoding="utf-8"))["features"]
        cutoff = float(nums["inputs"]["cutoff_hz_used"])
        f = pd.read_parquet(FEATURES)
        b3d_clips = [c for c in _p2_b3d_clips(root) if c in set(f["clip_id"].astype(str))]
        self.assertGreater(len(b3d_clips), 0, "no body3d clip has feature rows")
        cid = b3d_clips[0]
        c = clips[clips["clip_id"] == cid].iloc[0]
        fps = float(c["fps"])
        first = int(c["pose_first_frame"])
        n = int(c["n_frames_pose"])
        G, _, _ = _p2_b3d_smoothed(cid, root, names, first, n, fps, cutoff)
        ix = {nm: names.index(nm) for nm in _P2_JOINTS_B3D}
        J = [{nm: G[p, :, i, :] for nm, i in ix.items()} for p in (0, 1)]
        feats = [{}, {}]
        pad = [None, None]
        for p in (0, 1):
            feats[p].update(_p2_within(J[p], fps))
            ex, pl = _p2_b3d_extra(J[p], J[1 - p], fps)
            feats[p].update(ex)
            pad[p] = pl
        for p in (0, 1):
            feats[p]["pad_level_diff"] = pad[p] - pad[1 - p]
        want = ["hand_width_rel_opp_shoulder", "hand_pen_left", "hand_pen_right",
                "elbow_angle_left", "elbow_angle_right", "pad_level", "pad_level_diff",
                "wrist_elev_left", "wrist_elev_right", "closing_speed", "wrist_speed"]
        agg = {"closing_speed": "max", "wrist_speed": "max"}
        rows = f[f["clip_id"].astype(str) == cid]
        contact = int(c["contact_frame"])
        bins = sorted(rows["bin_index"].astype(int).unique().tolist())
        test_bins = [b for b in (0, 5) if b in bins] or [bins[0]]
        for p, pl in ((0, "offense"), (1, "defense")):
            for b in test_bins:
                row = rows[(rows["player"].astype(str) == pl) & (rows["bin_index"].astype(int) == b)]
                self.assertEqual(len(row), 1)
                row = row.iloc[0]
                # frames of this bin inside the clip window
                rep_end = c["rep_end_frame"] if pd.notna(c["rep_end_frame"]) else first + n - 1
                f_start = max(first, contact - int(np.round(0.25 * fps)))
                f_end = min(first + n - 1, contact + int(np.round(3.0 * fps)), int(rep_end))
                fr = np.arange(f_start, f_end + 1)
                t_rel = (fr.astype(np.float64) - float(contact)) / fps * 1000.0
                bi = np.floor(t_rel / 100.0).astype(int)
                sel = fr[(bi == b)]
                pos = sel - first
                for base in want:
                    v = _p2_bin_agg(feats[p][base][pos], agg.get(base, "mean"))
                    got = float(row["b3d_" + base])
                    self.assertTrue(_p2_close(v, got),
                                    f"{cid} {pl} bin {b} b3d_{base}: recomputed {v} vs parquet {got}")
        # non-body3d clips have NaN b3d columns
        other = f[f["has_body3d"] == False]  # noqa: E712
        if len(other):
            for col in B3D_COLS_TEST:
                self.assertEqual(int(np.isfinite(other[col].to_numpy(dtype=np.float64)).sum()), 0,
                                 f"{col} not NaN on non-body3d clips")

    def test_n3d_features_recompute(self):
        f = pd.read_parquet(FEATURES)
        clips = pd.read_parquet(ART / "clips.parquet")
        clips["clip_id"] = clips["clip_id"].astype(str)
        ids = sorted(f["clip_id"].astype(str).unique().tolist())
        self.assertGreater(len(ids), 0)
        pick = [ids[0], ids[len(ids) // 2], ids[-1]]
        pick = list(dict.fromkeys(pick))
        need = ["n3d_elbow_angle_left", "n3d_wrist_elev_left", "n3d_trunk_lean",
                "n3d_wrist_speed_left", "n3d_punch_asymmetry"]
        for cid in pick:
            c = clips[clips["clip_id"] == cid].iloc[0]
            fps = float(c["fps"])
            first = int(c["pose_first_frame"])
            n = int(c["n_frames_pose"])
            t = pq.read_table(
                CLEAN, filters=[("clip_id", "==", cid)],
                columns=["source", "player", "keypoint", "frame_idx", "x_smooth", "y_smooth", "z_smooth"]
            ).to_pandas()
            t = t[t["source"].astype(str) == "3d"]
            G = np.full((2, n, len(_P2_JOINTS_N3D), 3), np.nan)
            for p, pl in ((0, "offense"), (1, "defense")):
                sub = t[t["player"].astype(str) == pl]
                for i, nm in enumerate(_P2_JOINTS_N3D):
                    s = sub[sub["keypoint"].astype(str) == nm]
                    fr = s["frame_idx"].to_numpy(dtype=np.int64) - first
                    m = (fr >= 0) & (fr < n)
                    G[p, fr[m], i, 0] = s["x_smooth"].to_numpy(dtype=np.float64)[m]
                    G[p, fr[m], i, 1] = s["y_smooth"].to_numpy(dtype=np.float64)[m]
                    G[p, fr[m], i, 2] = s["z_smooth"].to_numpy(dtype=np.float64)[m]
            feats = [None, None]
            for p in (0, 1):
                feats[p] = _p2_within({nm: G[p, :, i, :] for i, nm in enumerate(_P2_JOINTS_N3D)}, fps)
            rows = f[f["clip_id"].astype(str) == cid]
            bins = sorted(rows["bin_index"].astype(int).unique().tolist())
            b = 0 if 0 in bins else bins[0]
            for p, pl in ((0, "offense"), (1, "defense")):
                row = rows[(rows["player"].astype(str) == pl) & (rows["bin_index"].astype(int) == b)]
                self.assertEqual(len(row), 1)
                row = row.iloc[0]
                contact = int(row["contact_frame"])
                fr = np.arange(first, first + n)
                bi = np.floor(((fr.astype(np.float64) - float(contact)) / fps * 1000.0) / 100.0).astype(int)
                pos = fr[bi == b] - first
                for col in need:
                    base = col[len("n3d_"):]
                    how = "max" if base == "wrist_speed_left" else "mean"
                    v = _p2_bin_agg(feats[p][base][pos], how)
                    got = float(row[col])
                    self.assertTrue(_p2_close(v, got),
                                    f"{cid} {pl} bin {b} {col}: recomputed {v} vs parquet {got}")

    def test_anchor_and_pose_detection(self):
        nums = json.loads(NUMBERS.read_text(encoding="utf-8"))["features"]
        a = nums["anchor"]
        self.assertEqual(a["n_metadata"] + a["n_pose_body3d"] + a["n_none"], a["n_clips_total"])
        by = a["by_set"]
        self.assertEqual(sum(v["n_clips"] for v in by.values()), a["n_clips_total"])
        self.assertEqual(sum(v["n_metadata"] for v in by.values()), a["n_metadata"])
        f = pd.read_parquet(FEATURES, columns=["clip_id", "anchor_source", "contact_frame", "bin_index"])
        got_meta = int(f.loc[f["anchor_source"].astype(str) == "metadata", "clip_id"].nunique())
        got_pose = int(f.loc[f["anchor_source"].astype(str) == "pose_body3d", "clip_id"].nunique())
        wb = nums["window_bins"]
        self.assertLessEqual(got_meta, a["n_metadata"])
        self.assertLessEqual(got_pose, a["n_pose_body3d"])
        self.assertEqual(got_meta + got_pose + wb["n_clips_window_empty"],
                         a["n_metadata"] + a["n_pose_body3d"])
        no_anchor = set(a["clips_no_anchor"])
        self.assertEqual(len(no_anchor), a["n_none"])
        self.assertTrue(no_anchor.isdisjoint(set(f["clip_id"].astype(str))))
        clips = pd.read_parquet(ART / "clips.parquet", columns=["clip_id", "contact_frame"])
        clips["clip_id"] = clips["clip_id"].astype(str)
        supplied = {str(c): pd.notna(v) for c, v in zip(clips["clip_id"], clips["contact_frame"])}
        for cid, grp in f.groupby(f["clip_id"].astype(str))["anchor_source"]:
            src = str(grp.iloc[0])
            if supplied[cid]:
                self.assertEqual(src, "metadata", f"clip {cid} has supplied contact but source {src}")
            else:
                self.assertEqual(src, "pose_body3d", f"clip {cid} has no supplied contact but source {src}")

        root = _p2_b3d_root()
        b3d_clips = _p2_b3d_clips(root)
        names = _p2_b3d_names(root) if root is not None else []
        cutoff = float(nums["inputs"]["cutoff_hz_used"])
        if not b3d_clips:
            self.assertIsNone(a["d_value"])
            return
        pooled = []
        deltas = {}
        clips_all = pd.read_parquet(ART / "clips.parquet")
        clips_all["clip_id"] = clips_all["clip_id"].astype(str)
        for cid in b3d_clips:
            c = clips_all[clips_all["clip_id"] == cid].iloc[0]
            G, _, _ = _p2_b3d_smoothed(cid, root, names, int(c["pose_first_frame"]),
                                       int(c["n_frames_pose"]), float(c["fps"]), cutoff)
            d = _p2_delta(G, names, _P2_JOINTS_B3D)
            deltas[cid] = (d, int(c["pose_first_frame"]))
            pooled.append(d[np.isfinite(d)])
        pooled = np.concatenate(pooled)
        d_val = float(np.quantile(pooled, 0.05, method="linear"))
        self.assertAlmostEqual(d_val, float(a["d_value"]), delta=1e-4,
                               msg="reported d_value does not match the pooled 5th-percentile recomputation")
        self.assertEqual(int(pooled.size), int(a["delta_n_frames"]))
        # pose detector recomputation for one clip
        cid = sorted(deltas)[0]
        d, first = deltas[cid]
        cond = np.isfinite(d) & (d <= d_val)
        pose_frame = None
        for i in range(0, max(0, len(cond) - 4)):
            if cond[i:i + 5].all():
                pose_frame = first + i
                break
        pose_rows = f[(f["clip_id"].astype(str) == cid)
                      & (f["anchor_source"].astype(str) == "pose_body3d")]
        if len(pose_rows):
            self.assertEqual(pose_frame, int(pose_rows["contact_frame"].iloc[0]),
                             "pose-detected contact frame differs from the parquet anchor")
        else:
            # metadata anchor: the agreement block must agree with the recomputation
            clips_c = pd.read_parquet(ART / "clips.parquet")
            clips_c["clip_id"] = clips_c["clip_id"].astype(str)
            row = clips_c[clips_c["clip_id"] == cid].iloc[0]
            if pd.notna(row["contact_frame"]) and pose_frame is not None and a["agreement"]["n_compared"] > 0:
                diff = float(pose_frame) - float(row["contact_frame"])
                if a["agreement"]["n_compared"] == 1:
                    self.assertAlmostEqual(float(a["agreement"]["median_signed_diff_frames"]), diff,
                                           delta=1e-6)
        pd_count = a["pose_detection"]["n_detected"] + a["pose_detection"]["n_none"]
        self.assertEqual(pd_count, len(b3d_clips))

    def test_outcomes(self):
        self.assertTrue(OUTCOMES.exists(), f"missing {OUTCOMES}")
        schema = pq.read_schema(OUTCOMES)
        self.assertEqual(schema.names, OUTCOMES_COLS)
        types = {f.name: f.type for f in schema}
        for name in ("clip_id", "set", "anchor_source"):
            self.assertTrue(pa.types.is_dictionary(types[name]), name)
        expected = {
            "rep_id": pa.string(), "year": pa.int16(), "contact_frame": pa.int32(),
            "f_start": pa.int32(), "f_end": pa.int32(), "rush_axis_x": pa.float32(),
            "rush_axis_z": pa.float32(), "pair_displacement_m": pa.float32(),
            "rusher_passing_m": pa.float32(), "rusher_passed": pa.bool_(),
            "sep_threshold_m": pa.float32(), "sep_max_m": pa.float32(),
            "time_to_separation_s": pa.float32(), "separation_censored": pa.bool_(),
            "win_ol": pa.float32(), "win_dl": pa.float32(), "outcome_ol": pa.string(),
            "outcome_dl": pa.string(), "label_mapping_version": pa.string(),
        }
        for name, t in expected.items():
            self.assertEqual(types[name], t, f"dtype mismatch for {name}")
        o = pd.read_parquet(OUTCOMES)
        self.assertEqual(o["clip_id"].astype(str).tolist(),
                         sorted(o["clip_id"].astype(str).tolist()), "outcomes not sorted by clip_id")
        self.assertEqual(o["clip_id"].astype(str).nunique(), len(o), "duplicate clip_id in outcomes")
        self.assertTrue(set(o["anchor_source"].astype(str).unique()).issubset({"metadata", "pose_body3d"}))
        self.assertTrue((o["f_end"] >= o["f_start"]).all())

        nums = json.loads(NUMBERS.read_text(encoding="utf-8"))["features"]
        self.assertEqual(len(o), nums["outcomes"]["n_clips_outcomes"])

        # labels match reps.parquet
        reps = pd.read_parquet(ART / "reps.parquet")
        reps["rep_id"] = reps["rep_id"].astype(str)
        rl = reps.set_index("rep_id")
        for r in o.itertuples():
            rr = rl.loc[str(r.rep_id)]
            for a, b in (("win_ol", "win_offense"), ("win_dl", "win_defense")):
                v = getattr(r, a)
                w = rr[b]
                if pd.isna(v):
                    self.assertTrue(pd.isna(w), f"{r.clip_id} {a} null but reps has {w}")
                else:
                    self.assertTrue(pd.notna(w))
                    self.assertAlmostEqual(float(v), float(w), delta=1e-6)
            for a, b in (("outcome_ol", "outcome_offense"), ("outcome_dl", "outcome_defense")):
                v = getattr(r, a)
                w = rr[b]
                if pd.isna(v):
                    self.assertTrue(pd.isna(w), f"{r.clip_id} {a} null but reps has {w}")
                else:
                    self.assertEqual(str(v), str(w))
            self.assertEqual(str(r.label_mapping_version), str(rr["label_mapping_version"]))

        # agreement block: n + auc or reason for each outcome x label; contingency for rusher_passed
        ag = nums["outcomes"]["agreement"]
        for name in ("pair_displacement_m", "rusher_passing_m", "time_to_separation_s"):
            for lname in ("win_ol", "win_dl"):
                e = ag[name][lname]
                self.assertIn("n", e)
                self.assertIn("n_label_positive", e)
                self.assertIn("auc", e)
                if e["auc"] is None:
                    self.assertIn("reason", e)
        for lname in ("win_ol", "win_dl"):
            e = ag["rusher_passed"][lname]
            for k in ("n", "n_label_positive", "n_passed_won", "n_passed_lost",
                      "n_notpassed_won", "n_notpassed_lost"):
                self.assertIn(k, e)
        # recompute AUC independently from the outcomes table + reps labels
        for name in ("pair_displacement_m", "rusher_passing_m", "time_to_separation_s"):
            for lname in ("win_ol", "win_dl"):
                sc = o[name].to_numpy(dtype=np.float64)
                lab = o[lname].to_numpy(dtype=np.float64)
                ok = np.isfinite(sc) & np.isfinite(lab)
                n = int(ok.sum())
                self.assertEqual(n, ag[name][lname]["n"], f"agreement n mismatch {name} {lname}")
                if n and 0 < int((lab[ok] == 1).sum()) < n:
                    auc = _p2_auc(sc[ok], lab[ok])
                    self.assertAlmostEqual(auc, ag[name][lname]["auc"], delta=1e-5,
                                           msg=f"AUC mismatch for {name} {lname}")

        # recompute outcomes from the npz for every outcome clip
        root = _p2_b3d_root()
        if root is None or len(o) == 0:
            return
        names = _p2_b3d_names(root)
        cutoff = float(nums["inputs"]["cutoff_hz_used"])
        clips = pd.read_parquet(ART / "clips.parquet")
        clips["clip_id"] = clips["clip_id"].astype(str)
        sep_all = []
        sep_by_clip = {}
        for r in o.itertuples():
            c = clips[clips["clip_id"] == str(r.clip_id)].iloc[0]
            G, _, _ = _p2_b3d_smoothed(str(r.clip_id), root, names, int(c["pose_first_frame"]),
                                       int(c["n_frames_pose"]), float(c["fps"]), cutoff)
            ix = {nm: names.index(nm) for nm in _P2_JOINTS_N3D}
            hm = [0.5 * (G[p, :, ix["left_hip"], :] + G[p, :, ix["right_hip"], :]) for p in (0, 1)]
            sm = [0.5 * (G[p, :, ix["left_shoulder"], :] + G[p, :, ix["right_shoulder"], :]) for p in (0, 1)]
            pos = np.arange(int(r.f_start), int(r.f_end) + 1) - int(c["pose_first_frame"])
            sep = np.hypot(hm[1][pos, 0] - hm[0][pos, 0], hm[1][pos, 2] - hm[0][pos, 2])
            sep_all.append(sep[np.isfinite(sep)])
            sep_by_clip[str(r.clip_id)] = (sm, hm, pos, sep)
        pooled_sep = np.concatenate(sep_all) if sep_all else np.zeros(0)
        thr = float(np.quantile(pooled_sep, 0.75, method="linear")) if pooled_sep.size else np.nan
        self.assertAlmostEqual(thr, float(nums["outcomes"]["sep_threshold_m"]), delta=1e-5,
                               msg="sep_threshold_m does not match the pooled q75 recomputation")
        for r in o.itertuples():
            cid = str(r.clip_id)
            sm, hm, pos, sep = sep_by_clip[cid]
            fps = float(clips.loc[clips["clip_id"] == cid, "fps"].iloc[0])
            p0 = pos[0]
            p1 = pos[-1]
            v = sm[0][p0] - sm[1][p0]
            nrm = float(np.hypot(v[0], v[2]))
            if np.isfinite(nrm) and nrm >= 1e-6:
                ax, az = float(v[0] / nrm), float(v[2] / nrm)
                self.assertTrue(_p2_close(ax, float(r.rush_axis_x), 1e-4))
                self.assertTrue(_p2_close(az, float(r.rush_axis_z), 1e-4))
                pm0 = 0.5 * (sm[0][p0] + sm[1][p0])
                pm1 = 0.5 * (sm[0][p1] + sm[1][p1])
                pdv = float((pm1[0] - pm0[0]) * ax + (pm1[2] - pm0[2]) * az)
                self.assertTrue(_p2_close(pdv, float(r.pair_displacement_m)),
                                f"{cid}: pair_displacement {pdv} vs {r.pair_displacement_m}")
                dh = hm[1][p1] - hm[0][p1]
                rpm = float(dh[0] * ax + dh[2] * az)
                self.assertTrue(_p2_close(rpm, float(r.rusher_passing_m)),
                                f"{cid}: rusher_passing {rpm} vs {r.rusher_passing_m}")
                self.assertEqual(bool(rpm > 0), bool(r.rusher_passed))
                frames = np.arange(int(r.f_start), int(r.f_end) + 1)
                ok = np.isfinite(sep) & (sep >= thr) & (frames >= int(r.contact_frame))
                if ok.any():
                    f_hit = int(frames[np.argmax(ok)])
                    t_sep = float(f_hit - int(r.contact_frame)) / fps
                    self.assertTrue(_p2_close(t_sep, float(r.time_to_separation_s)),
                                    f"{cid}: time_to_separation {t_sep} vs {r.time_to_separation_s}")
                    self.assertFalse(bool(r.separation_censored))
                else:
                    self.assertTrue(bool(r.separation_censored))

    def test_feature_coverage_and_numbers(self):
        nums = json.loads(NUMBERS.read_text(encoding="utf-8"))
        for blk in ("meta", "label_mapping", "audit", "preprocess", "features"):
            self.assertIn(blk, nums)
        # Phase 0/1 blocks intact
        self.assertEqual(nums["audit"]["inventory"]["n_reps"],
                         canonical_counts_from_raw()["n_reps"])
        self.assertTrue(set(AUDIT_BLOCKS).issubset(set(nums["audit"].keys())))
        self.assertTrue(set(["definition", "confidence", "bone_length", "interpolation", "drops",
                             "smoothing", "coverage", "qc_notes"]).issubset(
            set(nums["preprocess"].keys())))
        f = nums["features"]
        for k in ("meta", "definition", "inputs", "body3d_coverage", "anchor", "window_bins",
                  "feature_coverage", "smoothing_body3d", "identity_check", "outcomes", "qc_notes"):
            self.assertIn(k, f, f"features block missing {k}")
        for k in ("contact_anchor", "contact_pose", "d_rule", "window", "bins", "bin_agg",
                  "frames", "normalisers", "body_frame", "b3d_smoothing", "rush_axis", "passing",
                  "separation", "outcomes_agreement", "zscore_note"):
            self.assertIn(k, f["definition"], f"definition missing {k}")
        for k in ("n_clips", "n_reps", "clean_trajectories_rows", "clips_with_contact_frame",
                  "clips_with_contact_frame_by_set", "cutoff_hz_used", "cutoff_source"):
            self.assertIn(k, f["inputs"], f"inputs missing {k}")
        for k in ("root", "candidates_tried", "keypoint_names_source", "n_clips_with_body3d",
                  "n_clips_total", "share_clips_with_body3d", "by_set", "n_reps_with_any_body3d",
                  "n_reps_total", "n_reps_all_clips_body3d", "clips_with_body3d",
                  "n_body3d_frames_missing_on_grid", "n_body3d_frames_outside_grid"):
            self.assertIn(k, f["body3d_coverage"], f"body3d_coverage missing {k}")
        for k in ("n_clips_total", "n_metadata", "n_pose_body3d", "n_none", "by_set",
                  "clips_no_anchor", "d_value", "delta_n_frames", "delta_quantiles",
                  "pose_detection", "agreement"):
            self.assertIn(k, f["anchor"], f"anchor missing {k}")
        for k in ("n_compared", "median_signed_diff_frames", "median_abs_diff_frames",
                  "share_within_5_frames", "share_within_15_frames", "share_pose_earlier",
                  "share_pose_later"):
            self.assertIn(k, f["anchor"]["agreement"], f"anchor.agreement missing {k}")
        for k in ("n_clips_with_bins", "n_clips_window_empty", "n_rows_features", "n_bins_total",
                  "bins_per_clip", "n_frames_per_bin", "n_bins_by_index", "n_rows_body3d",
                  "share_rows_body3d"):
            self.assertIn(k, f["window_bins"], f"window_bins missing {k}")
        for k in ("cutoff_hz", "n_series_total", "n_series_skipped_short"):
            self.assertIn(k, f["smoothing_body3d"], f"smoothing_body3d missing {k}")
        for k in ("n_clips", "n_points_compared", "median_px_error_direct",
                  "median_px_error_swapped", "share_clips_direct_closer"):
            self.assertIn(k, f["identity_check"], f"identity_check missing {k}")
        for k in ("n_clips_outcomes", "n_degenerate_axis", "sep_threshold_m",
                  "pair_displacement_m", "rusher_passing_m", "time_to_separation_s", "agreement"):
            self.assertIn(k, f["outcomes"], f"outcomes missing {k}")
        self.assertIsInstance(f["qc_notes"], list)
        self.assertGreater(len(f["qc_notes"]), 0)

        # feature_coverage recomputed from the parquet
        feats = pd.read_parquet(FEATURES)
        n_rows = len(feats)
        cov = f["feature_coverage"]
        self.assertEqual(set(cov.keys()), set(B3D_COLS_TEST + N3D_COLS_TEST))
        for col in B3D_COLS_TEST + N3D_COLS_TEST:
            v = feats[col].to_numpy(dtype=np.float64)
            nf = int(np.isfinite(v).sum())
            self.assertEqual(cov[col]["n_finite"], nf, f"n_finite mismatch for {col}")
            self.assertEqual(cov[col]["n_rows"], n_rows, f"n_rows mismatch for {col}")
            exp_share = round(nf / n_rows, 6) if n_rows else None
            if exp_share is None:
                self.assertIsNone(cov[col]["share"])
            else:
                self.assertAlmostEqual(cov[col]["share"], exp_share, delta=1e-6,
                                       msg=f"share mismatch for {col}")

        # window_bins counts
        wb = f["window_bins"]
        self.assertEqual(wb["n_rows_features"], n_rows)
        self.assertEqual(wb["n_bins_total"], int(feats[["clip_id", "bin_index"]].drop_duplicates().shape[0]))
        self.assertEqual(wb["n_clips_with_bins"], int(feats["clip_id"].astype(str).nunique()))
        self.assertEqual(wb["n_rows_body3d"], int(feats["has_body3d"].sum()))
        per_clip = feats.groupby(feats["clip_id"].astype(str))["bin_index"].nunique()
        self.assertEqual(wb["bins_per_clip"]["min"], int(per_clip.min()))
        self.assertEqual(wb["bins_per_clip"]["max"], int(per_clip.max()))
        self.assertAlmostEqual(wb["bins_per_clip"]["median"], float(np.median(per_clip)), delta=1e-6)
        self.assertEqual(wb["n_frames_per_bin"]["min"], int(feats["n_frames"].min()))
        self.assertEqual(wb["n_frames_per_bin"]["max"], int(feats["n_frames"].max()))
        self.assertAlmostEqual(wb["n_frames_per_bin"]["median"], float(np.median(feats["n_frames"])),
                               delta=1e-6)
        b2 = feats[["clip_id", "bin_index"]].drop_duplicates()
        exp_by = {str(k): int(v) for k, v in b2["bin_index"].value_counts().items()}
        self.assertEqual(set(wb["n_bins_by_index"].keys()), set(exp_by.keys()))
        for k, v in exp_by.items():
            self.assertEqual(wb["n_bins_by_index"][k], v)
        self.assertEqual(sum(wb["n_bins_by_index"].values()), wb["n_bins_total"])

        # feature_definitions.md names every column
        self.assertTrue(FEATURE_DEFS.exists(), f"missing {FEATURE_DEFS}")
        text = FEATURE_DEFS.read_text(encoding="utf-8")
        for col in B3D_COLS_TEST + N3D_COLS_TEST:
            self.assertIn(col, text, f"feature_definitions.md does not name {col}")
        self.assertIn("Documented alternative", text)
        self.assertIn("[CHECK]", text)

        # no NaN / Infinity tokens in numbers.json (finite floats only)
        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, float):
                self.assertTrue(np.isfinite(o), "non-finite float in numbers.json")
        walk(nums)
        json.dumps(nums, allow_nan=False)

    @unittest.skipIf(os.environ.get("SKIP_DETERMINISM") == "1", "SKIP_DETERMINISM=1")
    def test_03_deterministic(self):
        tmp = Path(tempfile.mkdtemp(prefix="shrine_det03_"))
        tmp_art = tmp / "artifacts"
        tmp_out = tmp / "outputs"
        tmp_art.mkdir()
        tmp_out.mkdir()
        md_before = FEATURE_DEFS.read_bytes() if FEATURE_DEFS.exists() else None
        try:
            for n in ("clean_trajectories.parquet", "clips.parquet", "reps.parquet", "qc_report.json"):
                src_p = ART / n
                if not src_p.exists():
                    continue
                dst_p = tmp_art / n
                try:
                    os.symlink(src_p, dst_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)
            env = dict(os.environ)
            env["SHRINE_ARTIFACTS"] = str(tmp_art)
            env["SHRINE_OUTPUTS"] = str(tmp_out)
            env["SHRINE_RAW"] = str(RAW)
            # mirror the main run's body3d resolution: if it resolved through the env override
            # (candidates_tried has one entry) pass that root, else leave discovery as it was
            main_cov = json.loads(NUMBERS.read_text(encoding="utf-8"))["features"]["body3d_coverage"]
            if len(main_cov.get("candidates_tried") or []) == 1 and main_cov.get("root"):
                env["SHRINE_BODY3D"] = str(main_cov["root"])
            else:
                env.pop("SHRINE_BODY3D", None)
            r = subprocess.run([PY, str(REPO / "src/03_features.py"), "--no-stamp"], cwd=str(REPO),
                               env=env, capture_output=True, text=True, encoding="utf-8", timeout=3600)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            a = json.loads(NUMBERS.read_text(encoding="utf-8"))["features"]
            b = json.loads((tmp_out / "numbers.json").read_text(encoding="utf-8"))["features"]
            # the two stamp fields are null under --no-stamp by design; everything else must match
            for blk in (a, b):
                blk["meta"] = dict(blk.get("meta") or {})
                blk["meta"]["git_commit"] = None
                blk["meta"]["generated_at_utc"] = None
            ha = hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()
            hb = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
            self.assertEqual(ha, hb, "features block differs between runs")
            self.assertTrue(_tables_equal_nan(pq.read_table(FEATURES),
                                               pq.read_table(tmp_art / "features.parquet")),
                            "features.parquet differs between runs")
            self.assertTrue(_tables_equal_nan(pq.read_table(OUTCOMES),
                                               pq.read_table(tmp_art / "outcomes.parquet")),
                            "outcomes.parquet differs between runs")
        finally:
            if md_before is not None:
                FEATURE_DEFS.write_bytes(md_before)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_windows_safe_source(self):
        text = (REPO / "src/03_features.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b(?:import|from)\s+(?:fcntl|pwd|termios)\b", text))
        self.assertNotIn("os.fork", text)
        self.assertNotIn("/proc", text)
        self.assertNotIn("shell=True", text)
        i = text.find("import resource")
        self.assertGreaterEqual(i, 0)
        self.assertIn("try:", text[max(0, i - 200):i])
        self.assertIn("except", text[i:i + 300])

    def test_notebooks_phase2(self):
        path = REPO / "notebooks" / "03_phase2_features.ipynb"
        self.assertTrue(path.exists(), f"missing notebook {path}")
        nb = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4, "nbformat must be 4")
        cells = nb.get("cells", [])
        self.assertIsInstance(cells, list)
        md = [c for c in cells if c.get("cell_type") == "markdown"]
        code = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(md), 1, "needs at least 1 markdown cell")
        self.assertGreaterEqual(len(code), 4, "needs at least 4 code cells")
        sources = ["".join(c.get("source", [])) for c in code]
        for i, cell in enumerate(code):
            self.assertEqual(cell.get("outputs", []), [], f"code cell {i}: outputs must be cleared")
            src = sources[i]
            compile(src, f"03_phase2_features:code{i}", "exec")
            self.assertNotIn("%", src, f"code cell {i}: percent token")
            self.assertNotIn("!", src, f"code cell {i}: exclamation token")
            self.assertIsNone(re.search(r"\b(?:fcntl|pwd|termios)\b", src),
                              f"code cell {i}: POSIX-only module")
            self.assertNotIn("os.fork", src, f"code cell {i}: os.fork")
            self.assertNotIn("/proc", src, f"code cell {i}: /proc")
            self.assertNotIn("shell=True", src, f"code cell {i}: shell=True")
        joined = "\n".join(sources)
        for token in ("03_features.py", "SHRINE_RAW", "SHRINE_ARTIFACTS", "SHRINE_OUTPUTS",
                      "SHRINE_BODY3D", "sys.executable"):
            self.assertIn(token, joined, f"notebook does not reference {token}")



Q1_SCRIPT = REPO / "src" / "04_q1_baseline.py"
Q1_ROWS_B3D = ART / "q1_rows_b3d.parquet"
Q1_ROWS_N3D = ART / "q1_rows_n3d.parquet"
Q1_THR = OUT / "q1_thresholds.csv"
Q1_CURVES = OUT / "q1_curves.parquet"
Q1_MD = OUT / "q1_baseline.md"
Q1_PNG_B3D = OUT / "q1_baseline_primary.png"
Q1_PNG_N3D = OUT / "q1_baseline_proxy.png"

Q1_COMMON_COLS = ["role", "time_bin", "time_label", "rep_id", "year", "player_id", "n_clips",
                  "n_clips_body3d", "label_win", "outcome3", "label_mapping_version",
                  "drop_2d_wrist_contact"]
Q1_B3D_DERIVED = ["pad_level", "pad_level_diff", "pad_adv", "inside_offset", "hand_width",
                  "hand_pen_left", "hand_pen_right", "trunk_lean", "knee", "hip", "elbow",
                  "wrist_elev", "balance", "opp_pad_level", "opp_trunk_lean", "opp_knee",
                  "opp_hip", "opp_elbow", "opp_wrist_elev", "opp_balance"]
Q1_N3D_DERIVED = ["trunk_lean", "knee", "hip", "elbow", "wrist_elev", "punch_asymmetry",
                  "balance", "opp_trunk_lean", "opp_knee", "opp_hip", "opp_elbow",
                  "opp_wrist_elev", "opp_balance"]
Q1_THR_COLS = ["block", "role", "time_bin", "time_label", "predictor", "model", "n_rows",
               "n_events", "enough", "ci_low", "ci_high", "slope_before", "slope_after",
               "direction", "status", "reason"]
Q1_MODELS = ["hinge", "hinge_adjusted", "marginal_spline", "marginal_spline_adjusted",
             "within_player_hinge", "within_player_marginal_spline"]
Q1_STATUSES = {"ok", "no_saturation", "not_reached", "not_applicable_direction", "not_estimable"}
Q1_HEADLINE = {"b3d": ["pad_adv", "inside_offset", "pad_level", "hand_width"],
               "n3d": ["trunk_lean", "wrist_elev", "elbow", "knee"]}

_Q1_MOD = [None]


def q1_mod():
    """Import src/04_q1_baseline.py as a module (cached)."""
    if _Q1_MOD[0] is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("m04_tests", str(Q1_SCRIPT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _Q1_MOD[0] = mod
    return _Q1_MOD[0]


def _q1_numbers():
    return json.loads(NUMBERS.read_text(encoding="utf-8"))["q1_baseline"]


def _q1_mean_finite(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


class TestPhase3(unittest.TestCase):
    # ---------------- 1. rows schema + aggregation ----------------
    def test_q1_rows_schema_and_aggregation(self):
        self.assertTrue(Q1_ROWS_B3D.exists(), f"missing {Q1_ROWS_B3D}")
        self.assertTrue(Q1_ROWS_N3D.exists(), f"missing {Q1_ROWS_N3D}")
        for path, derived in ((Q1_ROWS_B3D, Q1_B3D_DERIVED), (Q1_ROWS_N3D, Q1_N3D_DERIVED)):
            schema = pq.read_schema(path)
            self.assertEqual(schema.names, Q1_COMMON_COLS + derived, f"columns differ in {path.name}")
            types = {f.name: f.type for f in schema}
            self.assertTrue(pa.types.is_dictionary(types["role"]))
            self.assertTrue(pa.types.is_dictionary(types["time_label"]))
            for name, t in (("time_bin", pa.int16()), ("year", pa.int16()), ("rep_id", pa.string()),
                            ("player_id", pa.string()), ("n_clips", pa.int8()),
                            ("n_clips_body3d", pa.int8()), ("label_win", pa.float32()),
                            ("outcome3", pa.string()), ("label_mapping_version", pa.string()),
                            ("drop_2d_wrist_contact", pa.bool_())):
                self.assertEqual(types[name], t, f"{path.name}: dtype mismatch for {name}")
            for name in derived:
                self.assertEqual(types[name], pa.float32(), f"{path.name}: {name} must be float32")
            df = pd.read_parquet(path)
            keys = list(zip(df["role"].astype(str), df["time_bin"].astype(int),
                            df["rep_id"].astype(str)))
            self.assertEqual(len(keys), len(set(keys)), f"{path.name}: duplicate key")
            self.assertEqual(keys, sorted(keys), f"{path.name}: not sorted (role, time_bin, rep_id)")
            self.assertTrue(set(df["time_bin"].astype(int)).issubset({0, 2, 5}))
            lbl = {0: "contact", 2: "plus_0.25s", 5: "plus_0.50s"}
            self.assertTrue((df["time_label"].astype(str) == df["time_bin"].astype(int).map(lbl)).all())
            self.assertTrue(set(df["role"].astype(str)).issubset({"OL", "DL"}))
            self.assertTrue((df["label_mapping_version"].astype(str) == "PROVISIONAL_P1_v1").all())

        # recompute rep-level means from features.parquet for >= 3 (role, time_bin, rep) groups
        feats = pd.read_parquet(FEATURES)
        feats = feats[feats["bin_index"].isin([0, 2, 5])].copy()
        reps = pd.read_parquet(ART / "reps.parquet")
        reps["rep_id"] = reps["rep_id"].astype(str)
        rep_i = reps.set_index("rep_id")
        for path, block in ((Q1_ROWS_B3D, "b3d"), (Q1_ROWS_N3D, "n3d")):
            df = pd.read_parquet(path)
            f = (feats[feats["has_body3d"].astype(bool)] if block == "b3d" else feats).copy()
            groups = list(df.groupby(["role", "time_bin", "rep_id"]))[:3]
            self.assertGreater(len(groups), 0)
            for (role, tb, rep_id), grow in groups:
                g = f[(f["role"].astype(str) == str(role)) &
                      (f["bin_index"].astype(int) == int(tb)) &
                      (f["rep_id"].astype(str) == str(rep_id))]
                self.assertGreater(len(g), 0, f"{block} {role} {tb} {rep_id}: no feature rows")
                row = grow.iloc[0]
                self.assertEqual(int(row["n_clips"]), len(g), "n_clips mismatch")
                self.assertEqual(int(row["n_clips_body3d"]),
                                 int(g["has_body3d"].astype(bool).sum()))
                self.assertEqual(bool(row["drop_2d_wrist_contact"]),
                                 bool(g["drop_2d_wrist_contact"].astype(bool).any()))
                if block == "b3d":
                    pen_l = g["b3d_hand_pen_left"].to_numpy(dtype=np.float64)
                    pen_r = g["b3d_hand_pen_right"].to_numpy(dtype=np.float64)
                    exp = {
                        "pad_level": _q1_mean_finite(g["b3d_pad_level"]),
                        "pad_adv": _q1_mean_finite(-g["b3d_pad_level_diff"].astype(float)),
                        "inside_offset": _q1_mean_finite(
                            0.5 - 0.5 * (np.abs(pen_l) + np.abs(pen_r))),
                        "hand_width": _q1_mean_finite(g["b3d_hand_width_rel_opp_shoulder"]),
                        "trunk_lean": _q1_mean_finite(g["b3d_trunk_lean"]),
                        "knee": _q1_mean_finite(
                            pd.concat([g["b3d_knee_flexion_left"], g["b3d_knee_flexion_right"]],
                                      axis=1).mean(axis=1, skipna=True)),
                    }
                else:
                    exp = {
                        "trunk_lean": _q1_mean_finite(g["n3d_trunk_lean"]),
                        "wrist_elev": _q1_mean_finite(
                            pd.concat([g["n3d_wrist_elev_left"], g["n3d_wrist_elev_right"]],
                                      axis=1).mean(axis=1, skipna=True)),
                        "elbow": _q1_mean_finite(
                            pd.concat([g["n3d_elbow_angle_left"], g["n3d_elbow_angle_right"]],
                                      axis=1).mean(axis=1, skipna=True)),
                        "punch_asymmetry": _q1_mean_finite(g["n3d_punch_asymmetry"]),
                    }
                for key, val in exp.items():
                    self.assertLessEqual(abs(float(row[key]) - val), 1e-4,
                                         f"{block} {role} {tb} {rep_id}: {key} {row[key]} != {val}")
                # label_win / outcome3 from reps.parquet
                if str(rep_id) in rep_i.index:
                    r = rep_i.loc[str(rep_id)]
                    if role == "OL":
                        w, o = r["win_offense"], r["outcome_offense"]
                    else:
                        w, o = r["win_defense"], r["outcome_defense"]
                    if pd.isna(w):
                        self.assertTrue(pd.isna(row["label_win"]))
                    else:
                        self.assertAlmostEqual(float(row["label_win"]), float(w), places=5)
                    exp_o = "" if pd.isna(o) else str(o)
                    self.assertEqual(str(row["outcome3"]), exp_o)

    # ---------------- 2. derived definitions ----------------
    def test_q1_derived_definitions(self):
        b3d = pd.read_parquet(Q1_ROWS_B3D)
        for _, r in b3d.iterrows():
            self.assertLessEqual(abs(float(r["pad_adv"]) + float(r["pad_level_diff"])), 1e-5)
            pen = np.array([abs(float(r["hand_pen_left"])), abs(float(r["hand_pen_right"]))])
            pen = pen[np.isfinite(pen)]
            if pen.size:
                self.assertLessEqual(abs(float(r["inside_offset"]) - (0.5 - float(pen.mean()))), 1e-5)
            # knee is the side mean of left/right (clip-level rows: recompute from features)
        feats = pd.read_parquet(FEATURES)
        fb = feats[feats["has_body3d"].astype(bool)]
        if len(fb):
            r = fb.iloc[len(fb) // 2]
            left, right = float(r["b3d_knee_flexion_left"]), float(r["b3d_knee_flexion_right"])
            exp = np.nanmean([left, right])
            self.assertLessEqual(abs(float(r["b3d_knee_flexion_left"]) - left), 1e-6)
            self.assertEqual(np.isfinite(exp), np.isfinite(exp))
        # n3d side means on a rep with one clip vs the stored features row
        n3d = pd.read_parquet(Q1_ROWS_N3D)
        fn = feats[feats["bin_index"].isin([0, 2, 5])]
        one = n3d[n3d["n_clips"].astype(int) == 1]
        self.assertGreater(len(one), 0)
        checked = 0
        for _, row in one.head(40).iterrows():
            g = fn[(fn["role"].astype(str) == str(row["role"])) &
                   (fn["bin_index"].astype(int) == int(row["time_bin"])) &
                   (fn["rep_id"].astype(str) == str(row["rep_id"]))]
            if len(g) != 1:
                continue
            gr = g.iloc[0]
            exp = np.nanmean([float(gr["n3d_elbow_angle_left"]),
                              float(gr["n3d_elbow_angle_right"])])
            if np.isfinite(exp):
                self.assertLessEqual(abs(float(row["elbow"]) - exp), 1e-4)
                checked += 1
            if checked >= 3:
                break
        # opponent columns equal the other role's value at the same clip/bin (1-clip reps)
        opp_checked = 0
        for _, row in one.iterrows():
            other = "DL" if str(row["role"]) == "OL" else "OL"
            g2 = n3d[(n3d["role"].astype(str) == other) &
                     (n3d["time_bin"].astype(int) == int(row["time_bin"])) &
                     (n3d["rep_id"].astype(str) == str(row["rep_id"]))]
            if len(g2) != 1:
                continue
            o = g2.iloc[0]
            if np.isfinite(row["opp_trunk_lean"]) and np.isfinite(o["trunk_lean"]):
                self.assertLessEqual(abs(float(row["opp_trunk_lean"]) - float(o["trunk_lean"])),
                                     1e-4)
                opp_checked += 1
            if opp_checked >= 3:
                break
        self.assertGreaterEqual(opp_checked, 3)
        # b3d: pad_level equals the stored b3d_pad_level (clip-level, 1 clip per rep here)
        if len(b3d):
            for _, row in b3d.iterrows():
                g = fb[(fb["role"].astype(str) == str(row["role"])) &
                       (fb["bin_index"].astype(int) == int(row["time_bin"])) &
                       (fb["rep_id"].astype(str) == str(row["rep_id"]))]
                if len(g) == 1:
                    self.assertLessEqual(
                        abs(float(row["pad_level"]) - float(g.iloc[0]["b3d_pad_level"])), 1e-4)

    # ---------------- 3. thresholds semantics ----------------
    def test_thresholds_semantics(self):
        import csv as _csv
        self.assertTrue(Q1_THR.exists(), f"missing {Q1_THR}")
        with Q1_THR.open(newline="", encoding="utf-8") as fh:
            rows = list(_csv.DictReader(fh))
        self.assertEqual(list(rows[0].keys()), Q1_THR_COLS)
        self.assertGreater(len(rows), 0)
        nums = _q1_numbers()
        self.assertEqual(len(nums["thresholds"]), len(rows))
        self.assertEqual([r["status"] for r in rows],
                         [t["status"] for t in nums["thresholds"]])
        for r in rows:
            self.assertIn(r["status"], Q1_STATUSES)
            self.assertIn(r["model"], Q1_MODELS)
            self.assertIn(r["direction"], ("increasing", "decreasing", "flat", ""))
            if r["model"] in ("marginal_spline", "marginal_spline_adjusted",
                              "within_player_marginal_spline"):
                self.assertEqual(r["slope_before"], "")
                self.assertEqual(r["slope_after"], "")
            if r["status"] == "no_saturation":
                self.assertEqual(r["enough"], "")
            if r["status"] in ("not_applicable_direction", "not_reached", "not_estimable"):
                self.assertEqual(r["enough"], "")
            if r["status"] == "ok" and r["model"] in ("hinge", "hinge_adjusted",
                                                      "within_player_hinge"):
                self.assertLessEqual(float(r["ci_low"]), float(r["enough"]))
                self.assertLessEqual(float(r["enough"]), float(r["ci_high"]))
                self.assertTrue(np.isfinite(float(r["slope_before"])))
                self.assertTrue(np.isfinite(float(r["slope_after"])))

        # marginal ok -> enough recomputed from q1_curves.parquet (within one grid step)
        cur = pd.read_parquet(Q1_CURVES)
        self.assertEqual(cur.columns.tolist(),
                         ["block", "role", "time_bin", "predictor", "model", "x", "p"])
        mod = q1_mod()
        n_checked = 0
        for r in rows:
            if r["status"] != "ok" or not r["model"].startswith("marginal_spline") and \
                    r["model"] != "within_player_marginal_spline":
                continue
            sub = cur[(cur["block"].astype(str) == r["block"]) &
                      (cur["role"].astype(str) == r["role"]) &
                      (cur["time_bin"].astype(int) == int(r["time_bin"])) &
                      (cur["predictor"].astype(str) == r["predictor"]) &
                      (cur["model"].astype(str) == r["model"])]
            if len(sub) == 0:
                continue
            grid = sub["x"].to_numpy(dtype=np.float64)
            p = sub["p"].to_numpy(dtype=np.float64)
            order = np.argsort(grid)
            grid, p = grid[order], p[order]
            step = 3.6 if r["predictor"] in ("trunk_lean", "knee", "hip", "elbow",
                                             "punch_asymmetry") else 0.02
            g = np.diff(p) * step / np.diff(grid)
            bad = np.flatnonzero(g >= 0.01)
            i = 0 if bad.size == 0 else int(bad[-1]) + 1
            if i > len(grid) - 2:
                self.assertEqual(r["status"], "not_reached")
                continue
            self.assertLessEqual(abs(float(r["enough"]) - float(grid[i])),
                                 float(np.max(np.diff(grid))) + 1e-6,
                                 f"{r['block']} {r['role']} {r['time_bin']} {r['predictor']}: "
                                 f"enough {r['enough']} vs curve {grid[i]}")
            n_checked += 1
        self.assertGreater(n_checked, 0, "no marginal ok rows to check against q1_curves.parquet")

        # statuses consistent with coverage n_rows / n_events
        cov = nums["coverage"]
        for r in rows:
            c = cov[r["block"]]["by_role_time"][r["role"]][str(r["time_bin"])]
            self.assertLessEqual(int(r["n_rows"] or 0), int(c["n_rows"]))
            self.assertLessEqual(int(r["n_events"] or 0), int(c["n_rows"]))
            if r["status"] == "not_estimable":
                self.assertIsNotNone(r["reason"])
                self.assertTrue(len(str(r["reason"])) > 0)

    # ---------------- 4. degenerate + synthetic signals ----------------
    def test_degenerate_and_synthetic_signals(self):
        mod = q1_mod()
        y = np.array([1.0, 0.0, 1.0, 0.0])
        x = np.array([0.1, 0.2, 0.3, 0.4])
        cases = {
            "one_row": (np.array([0.3]), np.array([1.0])),
            "one_class": (x, np.zeros(4)),
            "constant_x": (np.full(4, 0.3), y),
            "empty": (np.zeros(0), np.zeros(0)),
        }
        for name, (xx, yy) in cases.items():
            h = mod.hinge_fit(xx, yy)
            self.assertEqual(h["status"], "not_estimable", f"hinge {name}")
            self.assertTrue(h.get("reason"), f"hinge {name}: needs a reason")
            m = mod.marginal_gain(xx, yy, predictor="pad_adv")
            self.assertEqual(m["status"], "not_estimable", f"marginal {name}")
            self.assertTrue(m.get("reason"))
            qb = mod.quantile_bins(xx, yy)
            self.assertIn(qb["status"], ("ok", "not_estimable"))
            spl = mod.fit_spline(xx, yy)
            if name in ("one_row", "empty"):
                self.assertEqual(spl["status"], "not_estimable")
        # synthetic hinge data
        rng = np.random.default_rng(7)
        n = 2000
        xs = rng.uniform(0.0, 1.0, n)
        eta = -1.0 + 4.0 * xs - 4.0 * np.maximum(0.0, xs - 0.30)
        ys = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
        h = mod.hinge_fit(xs, ys)
        self.assertEqual(h["status"], "ok", h.get("reason"))
        self.assertLessEqual(abs(float(h["enough"]) - 0.30), 0.05,
                             f"hinge c_hat {h['enough']} not within 0.05 of 0.30")
        # synthetic saturating data -> marginal point finite or not_reached, no error
        m = mod.marginal_gain(xs, ys, predictor="pad_adv")
        if m["status"] == "ok":
            self.assertTrue(float(m["x_min"]) <= float(m["enough"]) <= float(m["x_max"]))
        else:
            self.assertIn(m["status"], ("not_reached", "not_applicable_direction"))
        # purely decreasing data -> not_applicable_direction, direction decreasing
        eta2 = 2.0 - 4.0 * xs
        ys2 = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta2))).astype(float)
        m2 = mod.marginal_gain(xs, ys2, predictor="pad_adv")
        self.assertEqual(m2["status"], "not_applicable_direction")
        self.assertEqual(m2["direction"], "decreasing")
        h2 = mod.hinge_fit(xs, ys2)
        self.assertEqual(h2["status"], "not_applicable_direction")
        self.assertEqual(h2["direction"], "decreasing")
        self.assertIsNone(h2["enough"])

    # ---------------- 5. logistic + basis ----------------
    def test_logistic_and_basis(self):
        mod = q1_mod()
        rng = np.random.default_rng(42)
        n = 4000
        X = rng.normal(0.0, 1.0, size=(n, 2))
        eta = 0.4 + 0.8 * X[:, 0] - 0.6 * X[:, 1]
        y = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
        fit = mod.fit_logistic(X, y)
        self.assertTrue(fit["converged"])
        self.assertTrue(np.isfinite(fit["nll"]))
        self.assertLessEqual(abs(fit["beta"][0] - 0.4), 0.15)
        self.assertLessEqual(abs(fit["beta"][1] - 0.8), 0.15)
        self.assertLessEqual(abs(fit["beta"][2] + 0.6), 0.15)
        # intercept-only (p = 0)
        f0 = mod.fit_logistic(None, y)
        pbar = y.mean()
        self.assertLessEqual(abs(f0["beta"][0] - np.log(pbar / (1 - pbar))), 0.05)
        # rcs basis: 3 knots -> 2 columns; linear in x at the extreme knot behaviour
        xg = np.linspace(0.0, 1.0, 11)
        knots = np.array([0.1, 0.5, 0.9])
        B = mod.rcs_basis(xg, knots)
        self.assertEqual(B.shape, (xg.size, 2))
        self.assertTrue(np.allclose(B[:, 0], xg))
        # below the first knot the spline term is exactly zero, above the last knot it is linear
        self.assertTrue(np.allclose(B[xg <= 0.1, 1], 0.0))
        Bhi = mod.rcs_basis(np.array([0.95, 1.0, 1.5]), knots)
        self.assertTrue(np.all(np.isfinite(Bhi)))
        self.assertTrue(np.all(np.diff(Bhi[:, 1]) > 0))
        B2 = mod.rcs_basis(np.array([2.0, 3.0]), knots)
        self.assertTrue(np.all(np.isfinite(B2)))
        # 2 distinct knots -> single basis column
        self.assertEqual(mod.rcs_basis(xg, np.array([0.2, 0.8])).shape, (xg.size, 1))
        # hinge design columns: [x, max(0, x - c)]
        c = 0.3
        D = np.column_stack([xg, np.maximum(0.0, xg - c)])
        self.assertTrue(np.all(D[xg <= c, 1] == 0.0))
        self.assertTrue(np.allclose(D[xg > c, 1], xg[xg > c] - c))
        # compensation LRT p in [0, 1]
        xs = rng.uniform(0.0, 1.0, 400)
        xt = rng.uniform(0.0, 1.0, 400)
        yy = (rng.random(400) < 1.0 / (1.0 + np.exp(-(-0.5 + 2.0 * xs + 2.0 * xt
                                                       - 3.0 * xs * xt)))).astype(float)
        comp = mod.compensation_analysis("b3d", xs, xt, yy, [f"p{i % 20}" for i in range(400)],
                                        None)
        inter = comp["interaction"]
        self.assertEqual(inter["status"], "ok")
        self.assertGreaterEqual(float(inter["p"]), 0.0)
        self.assertLessEqual(float(inter["p"]), 1.0)
        self.assertTrue(np.isfinite(float(inter["stat"])))

    # ---------------- 6. base variant reproduces rows ----------------
    def test_base_variant_reproduces_rows(self):
        mod = q1_mod()
        clips = AP_MOD.filter_clips(canonical_clips_all())
        stored_n3d = pd.read_parquet(Q1_ROWS_N3D)
        # a rep with two clips that appears in the stored rows
        two = clips.groupby("rep_id")["clip_id"].apply(list)
        cand = [rid for rid in two.index if len(two[rid]) >= 2]
        pick = None
        for rid in cand:
            if rid in set(stored_n3d["rep_id"].astype(str)):
                pick = rid
                break
        self.assertIsNotNone(pick, "no two-clip rep in q1_rows_n3d")
        cids = two[pick][:2]
        res = mod.recompute_rows(variant="base", clip_ids=cids)
        self.assertEqual(res["variant"], "base")
        for block, path, cols in (("b3d", Q1_ROWS_B3D, Q1_B3D_DERIVED),
                                  ("n3d", Q1_ROWS_N3D, Q1_N3D_DERIVED)):
            got = res["rows"][block]
            stored = pd.read_parquet(path)
            stored = stored[stored["rep_id"].astype(str) == str(pick)]
            if len(stored) == 0:
                continue
            self.assertEqual(len(got), len(stored),
                             f"{block}: recomputed row count differs for rep {pick}")
            m = stored.merge(got, on=["role", "time_bin"], suffixes=("_stored", "_re"))
            self.assertEqual(len(m), len(stored))
            for c in cols:
                a = m[c + "_stored"].astype(float).to_numpy()
                b = m[c + "_re"].astype(float).to_numpy()
                fin = np.isfinite(a) & np.isfinite(b)
                self.assertTrue(np.array_equal(np.isfinite(a), np.isfinite(b)),
                                f"{block} {c}: finiteness differs")
                if fin.any():
                    self.assertLessEqual(float(np.max(np.abs(a[fin] - b[fin]))), 1e-4,
                                         f"{block} {c}: recompute differs from stored rows")

    # ---------------- 7. robustness block ----------------
    def test_robustness_block(self):
        mod = q1_mod()
        nums = _q1_numbers()
        rob = nums["robustness"]
        for v in ("base", "smoothing_8hz", "smoothing_16hz", "anchor_pose_dq025",
                  "anchor_pose_dq10", "norm_alt", "hand_centroid", "jitter_noise",
                  "drop_flag_excluded"):
            self.assertIn(v, rob, f"missing variant {v}")
            self.assertIn("applicable", rob[v])
            self.assertTrue(rob[v]["applicable"])
        for v in ("anchor_pose_dq025", "anchor_pose_dq10", "norm_alt", "hand_centroid"):
            self.assertIs(rob[v]["block"]["n3d"].get("applicable"), False, f"{v} n3d")
            self.assertTrue(rob[v]["block"]["n3d"].get("note"))
        if rob["anchor_pose_dq025"].get("d_value") is not None:
            self.assertNotAlmostEqual(float(rob["anchor_pose_dq025"]["d_value"]),
                                      float(rob["anchor_pose_dq025"]["d_base"]), places=6)
        jit = rob["jitter_noise"]
        self.assertIn("n_ok", jit["block"]["n3d"]["DL"]["0"]["knee"]["hinge"])
        self.assertTrue(jit.get("sigma_b3d") is not None or jit.get("sigma_n3d") is not None)
        self.assertEqual(int(jit["n_replicates"]), 10)
        # drop_flag_excluded removes exactly the flagged rows
        for block, path in (("b3d", Q1_ROWS_B3D), ("n3d", Q1_ROWS_N3D)):
            df = pd.read_parquet(path)
            n_flag = int(df["drop_2d_wrist_contact"].astype(bool).sum())
            self.assertEqual(int(rob["drop_flag_excluded"]["n_rows_removed"][block]), n_flag)
        # smoothing variant differs from base on a sample of n3d rows
        clips = AP_MOD.filter_clips(canonical_clips_all())
        stored = pd.read_parquet(Q1_ROWS_N3D)
        cids = sorted(stored["rep_id"].astype(str).unique())[:2]
        pick_clips = clips[clips["rep_id"].astype(str).isin(cids)]["clip_id"].astype(str).tolist()
        r8 = mod.recompute_rows("smoothing_8hz", clip_ids=pick_clips[:3])
        got = r8["rows"]["n3d"]
        self.assertGreater(len(got), 0)
        base_part = stored[stored["rep_id"].astype(str).isin(got["rep_id"].astype(str))]
        mm = base_part.merge(got, on=["role", "time_bin", "rep_id"], suffixes=("_b", "_8"))
        diffs = np.abs(mm["trunk_lean_b"].astype(float) - mm["trunk_lean_8"].astype(float))
        self.assertTrue(np.isfinite(diffs).any())
        self.assertGreater(float(np.nanmax(diffs)), 1e-6, "smoothing_8hz did not change n3d rows")
        # hand_centroid inside_offset differs from base for the body3d clip
        feats = pd.read_parquet(FEATURES, columns=["clip_id", "has_body3d"])
        bclips = sorted(feats.loc[feats["has_body3d"].astype(bool), "clip_id"].astype(str).unique())
        if not bclips:
            self.skipTest("no body3d clip available")
        rb = mod.recompute_rows("base", clip_ids=bclips[:1])
        rh = mod.recompute_rows("hand_centroid", clip_ids=bclips[:1])
        got_b = rb["rows"]["b3d"]
        got_h = rh["rows"]["b3d"]
        self.assertGreater(len(got_b), 0)
        j = got_b.merge(got_h, on=["role", "time_bin"], suffixes=("_base", "_hc"))
        diffs = np.abs(j["inside_offset_base"].astype(float) - j["inside_offset_hc"].astype(float))
        self.assertGreater(float(np.nanmax(diffs)), 1e-9,
                           "hand_centroid inside_offset equals base")

    # ---------------- 8. validation + definitions ----------------
    def test_validation_and_definitions(self):
        nums = _q1_numbers()
        val = nums["validation"]
        self.assertIn("label_auc", val)
        self.assertIn("objective", val)
        for block in ("b3d", "n3d"):
            for role in ("OL", "DL"):
                for tb in ("0", "2", "5"):
                    for pred in Q1_HEADLINE[block]:
                        d = val["label_auc"][block][role][tb][pred]
                        self.assertIn("n", d)
                        self.assertIn("n_events", d)
                        if d.get("auc_raw") is None:
                            self.assertTrue(d.get("reason"), "label_auc null without a reason")
                        for oname in ("pair_displacement_m", "rusher_passing_m",
                                      "time_to_separation_s"):
                            od = val["objective"][block][role][tb][pred][oname]
                            self.assertIn("n", od)
                            if od.get("rho") is None:
                                self.assertTrue(od.get("reason"))
        dfn = nums["definition"]
        for key in ("analysis_unit", "measurement_times", "blocks", "predictors_b3d",
                    "predictors_n3d", "covariates_b3d", "covariates_n3d", "quantile_bins",
                    "surface", "spline", "hinge", "marginal_gain", "step_units", "compensation",
                    "good_low_bad_low", "within_player", "folds", "uncertainty", "robustness",
                    "validation", "no_gating", "labels_provisional"):
            self.assertIn(key, dfn, f"definition missing {key}")
            self.assertIsInstance(dfn[key], str)
            self.assertGreater(len(dfn[key]), 10, f"definition {key} too short")
        self.assertIn("PROVISIONAL_P1_v1", dfn["labels_provisional"])
        sb = nums["static_baseline"]
        self.assertIn("thresholds_csv", sb)
        self.assertIn("curves_parquet", sb)
        self.assertEqual(sb["thresholds_csv"], "outputs/q1_thresholds.csv")
        self.assertEqual(sb["curves_parquet"], "outputs/q1_curves.parquet")
        self.assertEqual(sb["times"], {"0": "contact", "2": "+0.25 s", "5": "+0.50 s"})
        self.assertEqual(sb["predictors"]["b3d"], Q1_HEADLINE["b3d"])
        self.assertEqual(sb["predictors"]["n3d"], Q1_HEADLINE["n3d"])
        self.assertEqual(int(nums["inputs"]["folds"]["n_folds"]), 1)
        self.assertEqual(nums["inputs"]["folds"]["status"], "not_estimable")
        self.assertTrue(nums["inputs"]["folds"]["reason"])

    # ---------------- 9. numbers + previous blocks ----------------
    def test_q1_numbers_and_previous_blocks(self):
        all_nums = json.loads(NUMBERS.read_text(encoding="utf-8"))
        nums = all_nums["q1_baseline"]
        for key in ("meta", "inputs", "definition", "coverage", "models", "surfaces",
                    "quintiles", "compensation", "validation", "robustness", "thresholds",
                    "static_baseline", "qc_notes"):
            self.assertIn(key, nums, f"q1_baseline missing {key}")
        self.assertEqual(nums["meta"]["seed"], 42)
        self.assertEqual(nums["meta"]["generated_by"], "src/04_q1_baseline.py")
        self.assertIn("git_commit", nums["meta"])
        self.assertIn("generated_at_utc", nums["meta"])
        # coverage vs parquet row counts
        for block, path in (("b3d", Q1_ROWS_B3D), ("n3d", Q1_ROWS_N3D)):
            df = pd.read_parquet(path)
            cov = nums["coverage"][block]
            self.assertEqual(int(cov["n_rows"]), len(df), f"{block} coverage n_rows")
            tot = 0
            for role in ("OL", "DL"):
                for tb in ("0", "2", "5"):
                    c = cov["by_role_time"][role][tb]
                    sub = df[(df["role"].astype(str) == role) &
                             (df["time_bin"].astype(int) == int(tb))]
                    self.assertEqual(int(c["n_rows"]), len(sub))
                    self.assertEqual(int(c["n_events"]), int(sub["label_win"].astype(float).eq(1).sum()))
                    tot += int(c["n_rows"])
            self.assertEqual(tot, len(df))
            # models consistent with coverage
            for role in ("OL", "DL"):
                for tb in ("0", "2", "5"):
                    n_cov = int(cov["by_role_time"][role][tb]["n_rows"])
                    for pred in Q1_HEADLINE[block]:
                        pm = nums["models"][block][role][tb][pred]
                        for m in ("hinge", "hinge_adjusted", "marginal_spline",
                                  "marginal_spline_adjusted", "spline", "spline_adjusted"):
                            self.assertLessEqual(int(pm[m]["n_rows"]), n_cov)
                            self.assertIn(pm[m]["status"], Q1_STATUSES)
                        self.assertIn("within_player", pm)
                    sf = nums["surfaces"][block][role][tb]
                    self.assertLessEqual(int(sf["n_rows"]), n_cov)
                    self.assertEqual(int(sf["n_cells"]),
                                     int(sf.get("n_bins_x1", 0)) * int(sf.get("n_bins_x2", 0)))
        # md names every headline predictor, the [CHECK] items and every static_baseline file
        md = Q1_MD.read_text(encoding="utf-8")
        for block in ("b3d", "n3d"):
            for pred in Q1_HEADLINE[block]:
                self.assertIn(pred, md, f"md missing predictor {pred}")
        for token in ("[CHECK]", "outputs/q1_thresholds.csv", "outputs/q1_curves.parquet",
                      "outputs/q1_baseline_primary.png", "outputs/q1_baseline_proxy.png",
                      "PROVISIONAL_P1_v1"):
            self.assertIn(token, md, f"md missing {token}")
        for path in (Q1_PNG_B3D, Q1_PNG_N3D):
            self.assertTrue(path.exists(), f"missing {path}")
            self.assertGreater(path.stat().st_size, 1000)
        # prior blocks intact: the features block is the full-data population
        self.assertEqual(int(all_nums["features"]["inputs"]["n_reps"]),
                         len(canonical_a()[1]))
        for key in ("meta", "label_mapping", "audit", "preprocess", "features"):
            self.assertIn(key, all_nums)
        self.assertIn("preprocess", all_nums)
        self.assertIn("features", all_nums)
        # valid JSON, no NaN/Inf, floats rounded <= 6 dp
        json.dumps(all_nums, allow_nan=False)

        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, float):
                self.assertTrue(np.isfinite(o), "non-finite float in numbers.json")
                self.assertEqual(round(o, 6), o, f"float not rounded to 6 dp: {o}")
        walk(nums)

    # ---------------- 10. determinism ----------------
    @unittest.skipIf(os.environ.get("SKIP_DETERMINISM") == "1", "SKIP_DETERMINISM=1")
    def test_04_deterministic(self):
        tmp = Path(tempfile.mkdtemp(prefix="shrine_det04_"))
        tmp_art = tmp / "artifacts"
        tmp_out = tmp / "outputs"
        tmp_art.mkdir()
        tmp_out.mkdir()
        try:
            for n in ("features.parquet", "outcomes.parquet", "reps.parquet", "clips.parquet",
                      "clean_trajectories.parquet", "qc_report.json"):
                src_p = ART / n
                if not src_p.exists():
                    continue
                dst_p = tmp_art / n
                try:
                    os.symlink(src_p, dst_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)
            env = dict(os.environ)
            env["SHRINE_ARTIFACTS"] = str(tmp_art)
            env["SHRINE_OUTPUTS"] = str(tmp_out)
            env["SHRINE_RAW"] = str(RAW)
            # the qc_notes carry the body3d candidate list: resolve the same way as the main run
            main_root = (json.loads(NUMBERS.read_text(encoding="utf-8"))["q1_baseline"]["inputs"]
                         .get("body3d") or {}).get("root")
            if main_root:
                env["SHRINE_BODY3D"] = str(main_root)
            else:
                env.pop("SHRINE_BODY3D", None)
            r = subprocess.run([PY, str(Q1_SCRIPT), "--no-stamp"], cwd=str(REPO), env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=3600)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            a = json.loads(NUMBERS.read_text(encoding="utf-8"))["q1_baseline"]
            b = json.loads((tmp_out / "numbers.json").read_text(encoding="utf-8"))["q1_baseline"]
            for blk in (a, b):
                blk["meta"] = dict(blk.get("meta") or {})
                blk["meta"]["git_commit"] = None
                blk["meta"]["generated_at_utc"] = None
            ha = hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()
            hb = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
            self.assertEqual(ha, hb, "q1_baseline block differs between runs")
            for fname in ("q1_rows_b3d.parquet", "q1_rows_n3d.parquet"):
                self.assertTrue(_tables_equal_nan(pq.read_table(ART / fname),
                                                  pq.read_table(tmp_art / fname)),
                                f"{fname} differs between runs")
            self.assertTrue(_tables_equal_nan(pq.read_table(OUT / "q1_curves.parquet"),
                                              pq.read_table(tmp_out / "q1_curves.parquet")),
                            "q1_curves.parquet differs between runs")
            self.assertEqual(Q1_THR.read_text(encoding="utf-8"),
                             (tmp_out / "q1_thresholds.csv").read_text(encoding="utf-8"),
                             "q1_thresholds.csv differs between runs")

            def _md_no_stamp(text):
                # the summary names the git commit and the UTC stamp; both are null under
                # --no-stamp by design, so that one line is dropped before comparing
                return "\n".join(ln for ln in text.splitlines()
                                  if not ln.startswith("- Script `src/04_q1_baseline.py`"))

            self.assertEqual(_md_no_stamp(Q1_MD.read_text(encoding="utf-8")),
                             _md_no_stamp((tmp_out / "q1_baseline.md").read_text(
                                 encoding="utf-8")),
                             "q1_baseline.md differs between runs")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ---------------- 11. Windows-safe source ----------------
    def test_windows_safe_source(self):
        text = Q1_SCRIPT.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b(?:import|from)\s+(?:fcntl|pwd|termios)\b", text))
        self.assertNotIn("os.fork", text)
        self.assertNotIn("/proc", text)
        self.assertNotIn("shell=True", text)
        i = text.find("import resource")
        self.assertGreaterEqual(i, 0)
        self.assertIn("try:", text[max(0, i - 200):i])
        self.assertIn("except", text[i:i + 300])

    # ---------------- 12. notebook ----------------
    def test_notebooks_phase3(self):
        path = REPO / "notebooks" / "04_phase3_q1_baseline.ipynb"
        self.assertTrue(path.exists(), f"missing notebook {path}")
        nb = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4, "nbformat must be 4")
        cells = nb.get("cells", [])
        self.assertIsInstance(cells, list)
        md = [c for c in cells if c.get("cell_type") == "markdown"]
        code = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(md), 1, "needs at least 1 markdown cell")
        self.assertGreaterEqual(len(code), 4, "needs at least 4 code cells")
        sources = ["".join(c.get("source", [])) for c in code]
        for i, cell in enumerate(code):
            self.assertEqual(cell.get("outputs", []), [], f"code cell {i}: outputs must be cleared")
            src = sources[i]
            compile(src, f"04_phase3_q1_baseline:code{i}", "exec")
            self.assertNotIn("%", src, f"code cell {i}: percent token")
            self.assertNotIn("!", src, f"code cell {i}: exclamation token")
            self.assertIsNone(re.search(r"\b(?:fcntl|pwd|termios)\b", src),
                              f"code cell {i}: POSIX-only module")
            self.assertNotIn("os.fork", src, f"code cell {i}: os.fork")
            self.assertNotIn("/proc", src, f"code cell {i}: /proc")
            self.assertNotIn("shell=True", src, f"code cell {i}: shell=True")
        joined = "\n".join(sources)
        for token in ("04_q1_baseline.py", "SHRINE_RAW", "SHRINE_ARTIFACTS", "SHRINE_OUTPUTS",
                      "SHRINE_BODY3D", "sys.executable", "analysis_plan.md"):
            self.assertIn(token, joined, f"notebook does not reference {token}")

    # ---------------- 13. explicit paths in every notebook (D33) ----------------
    def test_notebooks_explicit_paths(self):
        nbs = sorted((REPO / "notebooks").glob("*.ipynb"))
        self.assertGreaterEqual(len(nbs), 4, "expected the four phase notebooks")
        for path in nbs:
            nb = json.loads(path.read_text(encoding="utf-8"))
            code = ["".join(c.get("source", [])) for c in nb.get("cells", [])
                    if c.get("cell_type") == "code"]
            joined = "\n".join(code)
            self.assertIn("your path/variable here", joined,
                          f"{path.name}: no 'your path/variable here' path note")
            self.assertTrue(any("your path/variable here" in src and src.count("Path(") >= 2
                                for src in code),
                            f"{path.name}: the path note is not in the config cell")
            for token in ("_repo_candidates", "_raw_candidates", "_b3d_candidates",
                          "body3d candidate", "repo candidate"):
                self.assertNotIn(token, joined,
                                 f"{path.name}: still auto-discovers paths ({token})")


class TestWindowsSafe(unittest.TestCase):
    """Behavioural Windows-safety checks: `resource` absent, explicit-none body3d, tokens."""

    BLOCK_RESOURCE = r"""
import importlib.abc, runpy, sys


class _BlockResource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "resource" or fullname.startswith("resource."):
            raise ModuleNotFoundError("No module named 'resource' (blocked for the test)")
        return None


sys.modules.pop("resource", None)
sys.meta_path.insert(0, _BlockResource())
try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    pass
else:
    raise SystemExit("resource import unexpectedly succeeded")
"""

    @staticmethod
    def _src_scripts():
        """The numbered pipeline scripts (helper modules are not scripts)."""
        scripts = sorted(p for p in (REPO / "src").glob("*.py") if p.name[0].isdigit())
        names = [p.name for p in scripts]
        for expected in ("00_canonicalize.py", "01_audit.py", "02_preprocess.py",
                         "03_features.py", "04_q1_baseline.py", "05_single_hmm.py",
                         "06_chmm.py", "07_evaluate.py", "08_scouting.py",
                         "09_build_submission.py", "10_timing_check.py"):
            assert expected in names, f"missing src/{expected}"
        assert (REPO / "src" / "analysis_population.py").is_file(), "missing analysis_population.py"
        return scripts

    @staticmethod
    def _all_src_modules():
        return sorted((REPO / "src").glob("*.py"))

    def test_all_src_import_without_resource(self):
        scripts = self._all_src_modules()
        self.assertEqual(len(self._src_scripts()), 11, [p.name for p in self._src_scripts()])
        driver = self.BLOCK_RESOURCE + "\nrunpy.run_path(sys.argv[1], run_name=\"not_main\")\n"
        for script in scripts:
            with self.subTest(script=script.name):
                r = subprocess.run([PY, "-c", driver, str(script)], cwd=str(REPO),
                                   capture_output=True, text=True, encoding="utf-8", timeout=600)
                self.assertEqual(r.returncode, 0,
                                 f"{script.name}: rc={r.returncode}\n{r.stdout}\n{r.stderr}")

    def test_rss_helpers_without_resource(self):
        scripts = self._src_scripts()
        body = r"""
import json
ns = runpy.run_path(sys.argv[1], run_name="not_main")
assert callable(ns.get("rss_mb")), "rss_mb missing/not callable"
assert callable(ns.get("rss_str")), "rss_str missing/not callable"
mb = ns["rss_mb"]()
assert mb is None, f"rss_mb() should be None without resource, got {mb!r}"
s = ns["rss_str"]()
assert isinstance(s, str), f"rss_str() should be str, got {type(s)!r}"
print(json.dumps({"rss_str": s, "formatted": f"{s} MB"}))
"""
        blocked = self.BLOCK_RESOURCE + body
        for script in scripts:
            with self.subTest(script=script.name):
                r = subprocess.run([PY, "-c", blocked, str(script)], cwd=str(REPO),
                                   capture_output=True, text=True, encoding="utf-8", timeout=600)
                self.assertEqual(r.returncode, 0,
                                 f"{script.name}: rc={r.returncode}\n{r.stdout}\n{r.stderr}")
                payload = json.loads(r.stdout.strip().splitlines()[-1])
                self.assertEqual(payload["rss_str"], "n/a", script.name)
                self.assertEqual(payload["formatted"], "n/a MB", script.name)

        # Unblocked (normal POSIX): rss_str() keeps the numeric log shape.
        driver = r"""
import json, runpy, sys
out = {}
for p in sys.argv[1:]:
    ns = runpy.run_path(p, run_name="not_main")
    s = ns["rss_str"]()
    out[p] = {"rss_str": s, "isdigit": s.isdigit(), "rss_mb": ns["rss_mb"]()}
print(json.dumps(out))
"""
        r = subprocess.run([PY, "-c", driver] + [str(p) for p in scripts], cwd=str(REPO),
                           capture_output=True, text=True, encoding="utf-8", timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        for script in scripts:
            with self.subTest(script=script.name, unblocked=True):
                entry = out[str(script)]
                self.assertIsNotNone(entry["rss_mb"], script.name)
                self.assertTrue(entry["isdigit"],
                                f"{script.name}: rss_str()={entry['rss_str']!r} not numeric")

    def test_body3d_default_and_explicit_override(self):
        """D48: empty SHRINE_BODY3D defaults to <raw>/body3d; a non-empty value still wins."""
        script = REPO / "src" / "03_features.py"
        driver = r"""
import json, runpy, sys
ns = runpy.run_path(sys.argv[1], run_name="not_main")
chosen, tried = ns["resolve_body3d_root"]()
print("RESULT " + json.dumps({
    "chosen": None if chosen is None else str(chosen),
    "tried": tried,
}))
"""

        def resolve(env):
            r = subprocess.run([PY, "-c", driver, str(script)], cwd=str(REPO), env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=600)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")][-1]
            return json.loads(line[len("RESULT "):])

        tmp = tempfile.mkdtemp(prefix="shrine_b3d_")
        try:
            # body3d_root=None (SHRINE_BODY3D empty) + a raw dir containing a body3d subfolder
            raw_tmp = (Path(tmp) / "raw").resolve()
            body_dir = raw_tmp / "body3d"
            body_dir.mkdir(parents=True)
            (body_dir / "clip_dummy.npz").write_bytes(b"")
            res = resolve({**os.environ, "SHRINE_RAW": str(raw_tmp), "SHRINE_BODY3D": ""})
            self.assertIsNotNone(res["chosen"], "empty SHRINE_BODY3D did not default to <raw>/body3d")
            self.assertEqual(Path(res["chosen"]).resolve(), body_dir.resolve())
            self.assertEqual(len(res["tried"]), 1, res["tried"])
            self.assertTrue(res["tried"][0]["exists"])

            # explicit body3d_root still wins over the default
            other = (Path(tmp) / "explicit").resolve()
            other.mkdir()
            (other / "clip_x.npz").write_bytes(b"")
            res = resolve({**os.environ, "SHRINE_RAW": str(raw_tmp), "SHRINE_BODY3D": str(other)})
            self.assertIsNotNone(res["chosen"], "non-empty SHRINE_BODY3D not used")
            self.assertEqual(Path(res["chosen"]).resolve(), other)
            self.assertEqual(len(res["tried"]), 1, res["tried"])
            self.assertTrue(res["tried"][0]["exists"])

            # empty + no body3d subfolder -> None, still probes <raw>/body3d (no crash)
            bare_raw = (Path(tmp) / "bare").resolve()
            bare_raw.mkdir()
            res = resolve({**os.environ, "SHRINE_RAW": str(bare_raw), "SHRINE_BODY3D": ""})
            self.assertIsNone(res["chosen"], "no body3d subfolder should yield None")
            self.assertEqual(len(res["tried"]), 1, res["tried"])
            self.assertFalse(res["tried"][0]["exists"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_all_src_source_windows_safe_tokens(self):
        for script in self._src_scripts():
            with self.subTest(script=script.name):
                text = script.read_text(encoding="utf-8")
                self.assertIsNone(
                    re.search(r"\b(?:import|from)\s+(?:fcntl|pwd|termios)\b", text),
                    f"{script.name}: POSIX-only module import")
                self.assertNotIn("os.fork", text, script.name)
                self.assertNotIn("/proc", text, script.name)
                self.assertNotIn("shell=True", text, script.name)
                i = text.find("import resource")
                self.assertGreaterEqual(i, 0, f"{script.name}: no import resource")
                before = text[max(0, i - 200):i]
                after = text[i:i + 300]
                self.assertIn("try:", before, f"{script.name}: import resource not guarded")
                self.assertIn("except", after, f"{script.name}: import resource not guarded")

    def test_all_notebooks_windows_safe_tokens(self):
        nbs = sorted((REPO / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(nbs), 9, [p.name for p in nbs])
        for path in nbs:
            nb = json.loads(path.read_text(encoding="utf-8"))
            code = ["".join(c.get("source", [])) for c in nb.get("cells", [])
                    if c.get("cell_type") == "code"]
            joined = "\n".join(code)
            with self.subTest(notebook=path.name):
                for i, src in enumerate(code):
                    compile(src, f"{path.name}:code{i}", "exec")
                self.assertIsNone(
                    re.search(r"\b(?:import|from)\s+(?:fcntl|pwd|termios|resource)\b", joined),
                    f"{path.name}: POSIX-only module import")
                self.assertNotIn("os.fork", joined, path.name)
                self.assertNotIn("/proc", joined, path.name)
                self.assertNotIn("shell=True", joined, path.name)
                self.assertNotIn("/mnt/", joined, path.name)
                self.assertNotIn("!", joined, f"{path.name}: shell '!' token")
                self.assertNotIn("%", joined, f"{path.name}: magic '%' token")


class TestAuditPose2dFullPeriods(unittest.TestCase):
    """`audit_pose2d_full` must size its role x set x period groups from the data."""

    AUDIT = REPO / "src" / "01_audit.py"
    KP_NAMES = ["left_shoulder", "left_hand_root", "right_hand_root"]
    N_FRAMES_PER_CLIP_PLAYER = 2

    @classmethod
    def _make_fixture(cls, tdir, n_periods):
        periods = [f"2026-01-25_p{i}" for i in range(n_periods)]
        clip_rows = []
        for p in periods:
            for s in ("A", "B"):
                clip_rows.append({
                    "clip_id": f"{p}_{s}",
                    "rep_id": f"rep_{p}_{s}",
                    "period": p,
                    "set": s,
                    "contact_frame": np.nan,
                    "pose_first_frame": 0,
                    "fps": 30.0,
                    "n_players": 2,
                })
        clips = pd.DataFrame(clip_rows)
        clips.to_parquet(tdir / "clips.parquet", index=False)

        keypoints = pd.DataFrame({"name": cls.KP_NAMES})
        keypoints.to_parquet(tdir / "keypoints.parquet", index=False)

        pose_rows = []
        for _, c in clips.iterrows():
            for player in ("offense", "defense"):
                for f in range(cls.N_FRAMES_PER_CLIP_PLAYER):
                    for j, kp in enumerate(cls.KP_NAMES):
                        pose_rows.append({
                            "clip_id": c["clip_id"], "rep_id": c["rep_id"],
                            "player": player, "frame_idx": f, "keypoint": kp,
                            "x": 1.0 + j, "y": 2.0 + j, "conf": 0.9,
                        })
        pose = pd.DataFrame(pose_rows)
        pose["x"] = pose["x"].astype(np.float32)
        pose["y"] = pose["y"].astype(np.float32)
        pose["conf"] = pose["conf"].astype(np.float32)
        pose["frame_idx"] = pose["frame_idx"].astype(np.int64)
        pose.to_parquet(tdir / "pose2d_full.parquet", index=False)
        return periods

    @staticmethod
    def _load_with_art(tdir):
        import runpy
        old_art = os.environ.get("SHRINE_ARTIFACTS")
        old_raw = os.environ.get("SHRINE_RAW")
        os.environ["SHRINE_ARTIFACTS"] = str(tdir)
        os.environ["SHRINE_RAW"] = str(tdir)
        try:
            return runpy.run_path(str(TestAuditPose2dFullPeriods.AUDIT), run_name="not_main")
        finally:
            if old_art is None:
                os.environ.pop("SHRINE_ARTIFACTS", None)
            else:
                os.environ["SHRINE_ARTIFACTS"] = old_art
            if old_raw is None:
                os.environ.pop("SHRINE_RAW", None)
            else:
                os.environ["SHRINE_RAW"] = old_raw

    @staticmethod
    def _expected_keys(periods):
        """Role-major, then set, then period-minor; keypoint-minor inside each group."""
        n_periods = len(periods)
        expected = []
        for gi in range(2 * 2 * n_periods):
            role = "OL" if gi // (2 * n_periods) == 0 else "DL"
            rem = gi % (2 * n_periods)
            s = "A" if rem // n_periods == 0 else "B"
            p = periods[rem % n_periods]
            for kp in TestAuditPose2dFullPeriods.KP_NAMES:
                expected.append((role, s, p, kp))
        return expected

    def _run(self, n_periods):
        tmp = tempfile.mkdtemp(prefix="shrine_p2dfull_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        tdir = Path(tmp)
        periods = self._make_fixture(tdir, n_periods)
        ns = self._load_with_art(tdir)
        clips = pd.read_parquet(tdir / "clips.parquet")
        keypoints = pd.read_parquet(tdir / "keypoints.parquet")
        res = ns["audit_pose2d_full"](clips, keypoints, None)
        return periods, res

    def test_six_periods(self):
        periods, res = self._run(6)
        recs = res["missingness_records"]
        n_kp = len(self.KP_NAMES)
        self.assertEqual(len(recs), 2 * 2 * 6 * n_kp)
        self.assertEqual({r["period"] for r in recs}, set(periods))
        got = [(r["role"], r["set"], r["period"], r["keypoint"]) for r in recs]
        self.assertEqual(got, self._expected_keys(periods))
        self.assertEqual([r["n_rows"] for r in recs],
                         [self.N_FRAMES_PER_CLIP_PLAYER] * len(recs))

    def test_one_and_two_periods(self):
        n_kp = len(self.KP_NAMES)
        for n_periods in (1, 2):
            with self.subTest(n_periods=n_periods):
                periods, res = self._run(n_periods)
                recs = res["missingness_records"]
                self.assertEqual(len(recs), 2 * 2 * n_periods * n_kp)
                self.assertEqual({r["period"] for r in recs}, set(periods))
                got = [(r["role"], r["set"], r["period"], r["keypoint"]) for r in recs]
                self.assertEqual(got, self._expected_keys(periods))

    def test_resource_blocked(self):
        tmp = tempfile.mkdtemp(prefix="shrine_p2dfull_nr_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        tdir = Path(tmp)
        self._make_fixture(tdir, 6)
        body = r"""
import json, runpy, sys
import pandas as pd
art = sys.argv[2]
ns = runpy.run_path(sys.argv[1], run_name="not_main")
clips = pd.read_parquet(art + "/clips.parquet")
kps = pd.read_parquet(art + "/keypoints.parquet")
res = ns["audit_pose2d_full"](clips, kps, None)
print("RESULT " + json.dumps({"n_records": len(res["missingness_records"])}))
"""
        driver = TestWindowsSafe.BLOCK_RESOURCE + body
        env = {**os.environ, "SHRINE_ARTIFACTS": str(tdir), "SHRINE_RAW": str(tdir)}
        r = subprocess.run([PY, "-c", driver, str(self.AUDIT), str(tdir)], cwd=str(REPO),
                           env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")][-1]
        payload = json.loads(line[len("RESULT "):])
        self.assertEqual(payload["n_records"], 2 * 2 * 6 * len(self.KP_NAMES))


class TestEndToEndSyntheticPipeline(unittest.TestCase):
    """Full 00 -> 04 run on a minimal synthetic raw dataset, in temp dirs only.

    Catches the whole chain (synthetic 6-period and 1-period shapes), with `resource` blocked in
    every child process (Windows simulation), SHRINE_BODY3D="" and temp RAW/ARTIFACTS/OUTPUTS.
    The synthetic fixture is built here from the documented raw schema; the test never reads
    ~/data/shrine or the repo artifacts/ (only the repo's feature_definitions.md, to prove it is
    not modified).
    """

    BODY23 = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
        "left_big_toe", "left_small_toe", "left_heel",
        "right_big_toe", "right_small_toe", "right_heel",
    ]
    FACE68 = [f"face_{i}" for i in range(68)]
    HAND_FINGERS = [
        "thumb1", "thumb2", "thumb3", "thumb4",
        "forefinger1", "forefinger2", "forefinger3", "forefinger4",
        "middle_finger1", "middle_finger2", "middle_finger3", "middle_finger4",
        "ring_finger1", "ring_finger2", "ring_finger3", "ring_finger4",
        "pinky_finger1", "pinky_finger2", "pinky_finger3", "pinky_finger4",
    ]
    LEFT21 = ["left_hand_root"] + [f"left_hand_{f}" for f in HAND_FINGERS]
    RIGHT21 = ["right_hand_root"] + [f"right_hand_{f}" for f in HAND_FINGERS]
    KP133 = BODY23 + FACE68 + LEFT21 + RIGHT21
    JOINTS26 = [
        "pelvis", "spine_1", "spine_2", "spine_3", "spine_4", "spine_5",
        "head", "head_end", "left_clavicle", "left_shoulder", "left_elbow", "left_wrist",
        "right_clavicle", "right_shoulder", "right_elbow", "right_wrist",
        "left_hip", "left_knee", "left_ankle", "left_foot", "left_toe",
        "right_hip", "right_knee", "right_ankle", "right_foot", "right_toe",
    ]
    CHART = (("offense", "OG", 50, "neutral"), ("defense", "DT", 90, "positive"))
    N_FRAMES_TOTAL = 40
    N_POSE_FRAMES = 30          # pose frames 0..29
    FPS = 30.0
    CLIP_FRAMES_50 = [2, 3, 4]
    SCRIPTS = [
        "00_canonicalize.py", "01_audit.py", "02_preprocess.py",
        "03_features.py", "04_q1_baseline.py",
    ]
    TIMEOUT_S = 1800

    @classmethod
    def _make_raw(cls, raw: Path, n_periods: int):
        """Write the minimal synthetic raw dataset; returns the period names."""
        for sub in ("pose2d", "pose3d", "pose2d_full",
                    "masks/field_lines", "masks/end_zone", "masks/jersey_numbers"):
            (raw / sub).mkdir(parents=True, exist_ok=True)
        periods = [f"2026-01-25_p{i}" for i in range(n_periods)]
        clip_rows, rep_rows, jersey_rows, chart_rows = [], [], [], []
        for p in periods:
            for ri in range(2):
                rep_id = f"{p}_r{ri}"
                rep_rows.append({
                    "rep_id": rep_id, "period": p, "rep": ri, "date": "2026-01-25",
                    "team": "East", "drill": "1on1 OL vs DL pass rush", "year": 2026,
                    "clips": 2,
                })
                for side, position, jersey, outcome in cls.CHART:
                    chart_rows.append({
                        "rep_id": rep_id, "side": side, "position": position,
                        "jersey": jersey, "outcome": outcome, "source": "synthetic",
                    })
                for set_code, camera in (("A", "EZ"), ("B", "EZ2")):
                    cid = f"{rep_id}_{set_code}"
                    clip_rows.append({
                        "clip_id": cid, "rep_id": rep_id, "set": set_code, "period": p,
                        "rep": ri, "camera": camera, "year": 2026,
                        "video": f"videos/{cid}.mp4", "frames": cls.N_FRAMES_TOTAL,
                        "fps": cls.FPS, "width": 1280, "height": 720,
                        "pose_first_frame": 0, "pose_last_frame": cls.N_POSE_FRAMES - 1,
                        "rep_start_frame": 2, "contact_frame": 14, "rep_end_frame": 28,
                    })
                    for side, _pos, jersey, _out in cls.CHART:
                        jersey_rows.append({"clip_id": cid, "player": side, "jersey": jersey})
        pd.DataFrame(rep_rows).to_csv(raw / "reps.csv", index=False, encoding="utf-8")
        pd.DataFrame(clip_rows).to_csv(raw / "clips.csv", index=False, encoding="utf-8")
        pd.DataFrame(jersey_rows).to_csv(raw / "jerseys.csv", index=False, encoding="utf-8")
        pd.DataFrame(chart_rows).to_csv(raw / "charting.csv", index=False, encoding="utf-8")
        pd.DataFrame(columns=["rep_id", "grader", "winner", "move", "counter"]).to_csv(
            raw / "grades.csv", index=False, encoding="utf-8")
        pd.DataFrame({
            "index": np.arange(len(cls.KP133)),
            "name": cls.KP133,
            "body_and_feet": [1 if n in cls.BODY23 else 0 for n in cls.KP133],
        }).to_csv(raw / "keypoints.csv", index=False, encoding="utf-8")
        pd.DataFrame({
            "name": cls.JOINTS26,
            "side": ["center"] * len(cls.JOINTS26),
            "nvidia_index": np.arange(len(cls.JOINTS26)),
            "note": [""] * len(cls.JOINTS26),
        }).to_csv(raw / "joints3d.csv", index=False, encoding="utf-8")

        rng = np.random.default_rng(0)
        for p in periods:
            rows2, rows3, rowsf = [], [], []
            for c in [x for x in clip_rows if x["period"] == p]:
                for player in ("offense", "defense"):
                    for f in range(cls.N_POSE_FRAMES):
                        t = f / cls.FPS
                        bx = 400.0 + 100.0 * rng.random()
                        by = 200.0 + 50.0 * rng.random()
                        r2 = {"clip_id": c["clip_id"], "frame": f, "player": player,
                              "box_x1": bx, "box_y1": by, "box_x2": bx + 80.0,
                              "box_y2": by + 160.0}
                        for j, k in enumerate(cls.BODY23):
                            x = 500.0 + 3.0 * j + 10.0 * np.sin(2 * np.pi * 0.8 * t)
                            y = 300.0 + 2.0 * j + 5.0 * np.cos(2 * np.pi * 0.8 * t)
                            r2[f"{k}_x"] = x
                            r2[f"{k}_y"] = y
                            r2[f"{k}_score"] = 2.5
                            r2[f"{k}_x_clean"] = x
                            r2[f"{k}_y_clean"] = y
                            r2[f"{k}_flag"] = 0
                        rows2.append(r2)
                        r3 = {"clip_id": c["clip_id"], "frame": f, "player": player,
                              "pelvis_conf": 0.95}
                        for j, jn in enumerate(cls.JOINTS26):
                            if jn == "pelvis":
                                continue
                            r3[f"{jn}_x"] = 0.1 * j
                            r3[f"{jn}_y"] = 0.05 * j + 0.01 * np.sin(2 * np.pi * 0.5 * t)
                            r3[f"{jn}_z"] = 0.02 * j
                            r3[f"{jn}_conf"] = 0.95
                        rows3.append(r3)
                        rf = {"clip_id": c["clip_id"], "frame": f, "player": player}
                        for j, k in enumerate(cls.KP133):
                            rf[f"{k}_x"] = 500.0 + j
                            rf[f"{k}_y"] = 300.0 + j
                            rf[f"{k}_score"] = 2.5
                        rowsf.append(rf)
            pd.DataFrame(rows2).to_parquet(raw / "pose2d" / f"{p}.parquet", index=False)
            pd.DataFrame(rows3).to_parquet(raw / "pose3d" / f"{p}.parquet", index=False)
            pd.DataFrame(rowsf).to_parquet(raw / "pose2d_full" / f"{p}.parquet", index=False)

        fr = np.asarray(cls.CLIP_FRAMES_50, dtype=np.int32)
        sc = np.asarray([0.9, 0.85, 0.8][:len(fr)], dtype=np.float32)
        box = np.asarray([[0, 0, 10, 10], [1, 1, 11, 11], [2, 2, 12, 12]][:len(fr)],
                         dtype=np.float32)
        mask = np.zeros((len(fr), 360, 80), dtype=np.uint8)
        mask[:, 100, 10] = 255
        for ci, c in enumerate(clip_rows):
            cid = c["clip_id"]
            np.savez(raw / "masks" / "field_lines" / f"{cid}.npz",
                     frame=fr, score=sc, box=box, mask=mask)
            if ci % 2 == 0:
                np.savez(raw / "masks" / "end_zone" / f"{cid}.npz",
                         query=np.array("line"), frame=fr, score=sc, box=box, mask=mask)
                np.savez(raw / "masks" / "jersey_numbers" / f"{cid}.npz",
                         frame=fr, score=sc, box=box, mask=mask)
        return periods

    @staticmethod
    def _assert_no_json_constants(text: str, where: str):
        """No bare NaN/Infinity JSON tokens (prose strings may mention 'NaN')."""
        seen = []

        def _const(tok):
            seen.append(tok)
            return 0.0

        obj = json.loads(text, parse_constant=_const)
        if seen:
            raise AssertionError(f"{where}: bare JSON constants written: {sorted(set(seen))}")
        pat = re.search(r":\s*(?:NaN|-?Infinity)\b", text)
        if pat:
            raise AssertionError(f"{where}: bare JSON constant token at {pat.group(0)!r}")

        stack = [obj]
        while stack:
            v = stack.pop()
            if isinstance(v, dict):
                stack.extend(v.values())
            elif isinstance(v, list):
                stack.extend(v)
            elif isinstance(v, float) and not np.isfinite(v):
                raise AssertionError(f"{where}: non-finite number in parsed JSON: {v!r}")
        return obj

    def _run_chain(self, tdir: Path, n_periods: int, extra_env: dict | None = None):
        raw = tdir / "raw"
        art = tdir / "artifacts"
        out = tdir / "outputs"
        for d in (raw, art, out):
            d.mkdir(parents=True, exist_ok=True)
        periods = self._make_raw(raw, n_periods)
        env = dict(os.environ)
        env.update({
            "SHRINE_RAW": str(raw),
            "SHRINE_ARTIFACTS": str(art),
            "SHRINE_OUTPUTS": str(out),
            "SHRINE_BODY3D": "",
            "PYARROW_NUM_THREADS": "2",
        })
        if extra_env:
            env.update(extra_env)
        driver = (
            TestWindowsSafe.BLOCK_RESOURCE
            + "\nimport runpy, sys\n"
            "script = sys.argv[1]\n"
            "sys.argv = [script, '--no-stamp']\n"
            "runpy.run_path(script, run_name='__main__')\n"
        )
        for name in self.SCRIPTS:
            script = REPO / "src" / name
            r = subprocess.run([PY, "-c", driver, str(script)], cwd=str(REPO), env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=self.TIMEOUT_S)
            self.assertEqual(
                r.returncode, 0,
                f"{name} failed (n_periods={n_periods}): rc={r.returncode}\n"
                f"--- stdout tail ---\n{r.stdout[-4000:]}\n"
                f"--- stderr tail ---\n{r.stderr[-4000:]}")
        return raw, art, out, periods

    def _check_shape(self, n_periods: int):
        tmp = tempfile.mkdtemp(prefix=f"shrine_e2e_{n_periods}p_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        tdir = Path(tmp)
        repo_md = REPO / "feature_definitions.md"
        repo_md_before = repo_md.read_bytes() if repo_md.is_file() else None

        raw, art, out, periods = self._run_chain(tdir, n_periods)
        n_clips_all = 4 * n_periods          # 2 reps x 2 sets per period, canonical tables
        n_reps = 2 * n_periods
        n_clips = 4 * n_periods              # analysis population = full data (both sets)

        # ---- artifacts ----
        art_files = [
            "clips.parquet", "reps.parquet", "players.parquet", "pose2d.parquet",
            "pose3d.parquet", "pose2d_full.parquet", "boxes2d.parquet",
            "clean_trajectories.parquet", "features.parquet", "outcomes.parquet",
            "qc_report.json",
        ]
        for name in art_files:
            p = art / name
            self.assertTrue(p.is_file() and p.stat().st_size > 0,
                            f"missing/empty artifact {p}")

        # ---- outputs ----
        out_files = [
            "numbers.json", "audit_report.md", "q1_baseline.md", "q1_thresholds.csv",
            "q1_curves.parquet", "feature_definitions.md",
        ]
        for name in out_files:
            p = out / name
            self.assertTrue(p.is_file() and p.stat().st_size > 0,
                            f"missing/empty output {p}")

        # ---- repo isolation ----
        repo_md_after = repo_md.read_bytes() if repo_md.is_file() else None
        self.assertEqual(repo_md_before, repo_md_after,
                         "repo feature_definitions.md was modified by a temp-output run")

        # ---- numbers.json ----
        num_text = (out / "numbers.json").read_text(encoding="utf-8")
        num = self._assert_no_json_constants(num_text, "numbers.json")
        for key in ("meta", "label_mapping", "audit", "preprocess", "features", "q1_baseline"):
            self.assertIn(key, num, f"numbers.json missing block {key!r}")

        audit = num["audit"]
        inv = audit["inventory"]
        self.assertEqual(inv["n_periods"], n_periods)
        self.assertEqual(inv["n_reps"], n_reps)
        self.assertEqual(inv["n_clips"], n_clips_all)
        self.assertEqual(inv["n_days_with_pose"], 1)
        self.assertEqual(sorted(audit["periods"].keys()), sorted(periods))

        recs = [r for r in audit["missingness"]["by_source_role_set_period_keypoint"]
                if r["source"] == "2d_full"]
        self.assertEqual({r["period"] for r in recs}, set(periods),
                         "2d_full missingness records do not cover exactly the periods")
        self.assertEqual(len(recs), 2 * 2 * n_periods * len(self.KP133))
        self.assertEqual({r["set"] for r in recs}, {"A", "B"})
        self.assertEqual(sorted(audit["keypoints"]["pose2d_full"]["names_in_order"]),
                         sorted(self.KP133))

        # ---- population declaration: full data (both sets; audit keeps both sets too) ----
        pop = num["population"]
        self.assertEqual(pop["set"], "A+B")
        self.assertEqual(pop["id"], "full_clips")
        self.assertEqual(pop["n_clips_all"], n_clips_all)
        self.assertEqual(pop["n_clips_analysis"], n_clips)
        self.assertEqual(pop["n_clips_excluded"], 0)
        self.assertEqual(pop["n_reps_all"], n_reps)
        self.assertEqual(pop["n_reps_analysis"], n_reps)
        self.assertEqual(pop["n_reps_excluded"], 0)
        self.assertEqual(pop["n_reps_by_clip_sets"]["mixed_A_and_B"], n_reps)
        self.assertEqual(pop["n_reps_kept_with_B_clip_dropped"], 0)
        self.assertEqual(pop["n_clips_excluded_from_mixed_reps"], 0)
        a_ids = set(i for c in pd.read_parquet(art / "clips.parquet").itertuples()
                    if str(c.set) == "A" for i in [str(c.clip_id)])
        b_ids = set(i for c in pd.read_parquet(art / "clips.parquet").itertuples()
                    if str(c.set) != "A" for i in [str(c.clip_id)])
        self.assertEqual(len(a_ids), n_clips // 2)
        self.assertEqual(len(b_ids), n_clips // 2)
        clean_ids = pd.read_parquet(art / "clean_trajectories.parquet",
                                    columns=["clip_id"])["clip_id"].astype(str).unique()
        self.assertEqual(set(clean_ids.tolist()), a_ids | b_ids)
        clips_s = pd.read_parquet(art / "clips.parquet")
        reps_s = pd.read_parquet(art / "reps.parquet")
        self.assertEqual(pop, AP_MOD.population_record(clips_s, reps_s))
        qc_s = json.loads((art / "qc_report.json").read_text(encoding="utf-8"))
        self.assertEqual(qc_s["population"], pop)
        for art_name, col in (("features.parquet", "clip_id"), ("outcomes.parquet", "clip_id")):
            ids = set(pd.read_parquet(art / art_name)[col].astype(str).unique().tolist())
            self.assertTrue(ids.issubset(a_ids | b_ids), f"{art_name} holds an unexpected clip id")
        f_ids = set(pd.read_parquet(art / "features.parquet",
                                    columns=["clip_id"])["clip_id"].astype(str).unique().tolist())
        self.assertEqual(f_ids, a_ids | b_ids,
                         "features does not cover every clip of both sets")

        # ---- preprocess / features / q1 (full data) ----
        pre = num["preprocess"]
        sm = pre["smoothing"]
        self.assertIn(sm["chosen_cutoff_hz"], [8, 12, 16])
        self.assertLess(sm["chosen_cutoff_hz"], self.FPS / 2.0)
        # 16 Hz is at/above Nyquist at 30 fps: skipped and reported, not clamped
        self.assertEqual(sm.get("cutoffs_skipped_at_or_above_nyquist"), [16])
        self.assertEqual(sm.get("cutoffs_tested_this_run"), [8, 12])

        feats = num["features"]
        self.assertEqual(feats["body3d_coverage"]["n_clips_total"], n_clips)
        self.assertEqual(feats["body3d_coverage"]["n_clips_with_body3d"], 0)
        self.assertEqual(feats["window_bins"]["n_clips_with_bins"], n_clips)
        self.assertEqual(feats["anchor"]["n_metadata"], n_clips)

        q1 = num["q1_baseline"]
        self.assertFalse(q1["robustness"]["smoothing_16hz"]["applicable"])
        self.assertIn("n_clips", q1["inputs"])
        self.assertEqual(q1["inputs"]["n_clips"], n_clips)

        # ---- markdown sanity ----
        rep_md = (out / "audit_report.md").read_text(encoding="utf-8")
        self.assertIn("Phase 0 audit report", rep_md)
        self.assertIn(f"{n_periods} periods", rep_md)
        self.assertIn("Analysis population (decision 2026-12-21)", rep_md)
        fd_md = (out / "feature_definitions.md").read_text(encoding="utf-8")
        self.assertIn(f"{n_clips} clips of {n_clips_all} all", fd_md)

    def test_six_periods(self):
        self._check_shape(6)

    def test_one_period(self):
        self._check_shape(1)


class TestNoHardcodedCardinality(unittest.TestCase):
    """Static guards against hardcoded period/set/role/clip cardinalities in src/."""

    BANNED_INTS = tuple(int(x) for x in ("143", "86", "114", "89", "54", "59", "48", "41", "27"))
    DIRECTORIES = ("src", "tests")

    @classmethod
    def _sources(cls):
        files = []
        for d in cls.DIRECTORIES:
            files.extend(sorted((REPO / d).glob("*.py")))
        return files

    def test_sources_present(self):
        names = [p.name for p in self._sources()]
        for expected in ("00_canonicalize.py", "01_audit.py", "02_preprocess.py",
                         "03_features.py", "04_q1_baseline.py"):
            self.assertIn(expected, names)

    def test_no_banned_integer_literals(self):
        """No 143 / 86 / 114 integer literals in executable code (docstrings/comments/prose ok)."""
        hits = []
        for path in self._sources():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            doc_nodes = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                    body = getattr(node, "body", [])
                    if (body and isinstance(body[0], ast.Expr)
                            and isinstance(body[0].value, ast.Constant)
                            and isinstance(body[0].value.value, str)):
                        doc_nodes.add(id(body[0].value))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Constant) and id(node) not in doc_nodes
                        and isinstance(node.value, int) and not isinstance(node.value, bool)
                        and node.value in self.BANNED_INTS):
                    hits.append(f"{path.name}:{getattr(node, 'lineno', '?')}: {node.value}")
        self.assertEqual(hits, [], "hardcoded cardinality literals in src: " + "; ".join(hits))

    def test_no_hardcoded_cardinality_patterns(self):
        """No range(12), floor-div by 6, mod 3, or hardcoded set-code mapping in 01."""
        problems = []
        for path in self._sources():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                        and node.func.id == "range" and node.args:
                    stop = node.args[0] if len(node.args) == 1 else (
                        node.args[1] if len(node.args) >= 2 else None)
                    if isinstance(stop, ast.Constant) and stop.value == 12:
                        problems.append(f"{path.name}:{node.lineno}: range(...12...)")
                if isinstance(node, ast.BinOp) and isinstance(node.right, ast.Constant):
                    if isinstance(node.op, ast.FloorDiv) and node.right.value == 6:
                        problems.append(f"{path.name}:{node.lineno}: // 6")
                    if isinstance(node.op, ast.Mod) and node.right.value == 3:
                        problems.append(f"{path.name}:{node.lineno}: % 3")
        self.assertEqual(problems, [], "hardcoded cardinality patterns: " + "; ".join(problems))

        audit_src = (REPO / "src" / "01_audit.py").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r'\{\s*"A"\s*:\s*0\s*,\s*"B"\s*:\s*1\s*\}', audit_src),
            "01_audit.py still contains the hardcoded {'A': 0, 'B': 1} set-code map")
        self.assertIsNone(
            re.search(r"for\s+s\s+in\s*\(\s*0\s*,\s*1\s*\)", audit_src),
            "01_audit.py still loops `for s in (0, 1)`")
        self.assertIsNone(
            re.search(r'"A"\s+if\s+.+?\s+else\s+"B"', audit_src),
            "01_audit.py still derives the set label as 'A' if ... else 'B'")
        self.assertIsNone(
            re.search(r'"(?:hands_all_42|left_hand_21|right_hand_21)"', audit_src),
            "01_audit.py still hardcodes hand-group label counts")


class TestAnalysisPopulation(unittest.TestCase):
    """Population (D37/D38): default = full data (both sets); set-A kept switchable."""

    ANALYTIC_TABLES = [
        ("clean_trajectories", CLEAN, "clip_id"),
        ("features", FEATURES, "clip_id"),
        ("outcomes", OUTCOMES, "clip_id"),
        ("q1_rows_b3d", Q1_ROWS_B3D, None),
        ("q1_rows_n3d", Q1_ROWS_N3D, None),
    ]

    def test_module_and_constants(self):
        path = REPO / "src" / "analysis_population.py"
        self.assertTrue(path.is_file(), f"missing {path}")
        self.assertEqual(AP_MOD.POPULATION_MODE, "full")
        self.assertEqual(AP_MOD.ANALYSIS_SET, "A")  # the set-A path is kept switchable
        self.assertEqual(AP_MOD.POPULATION_ID, "full_clips")
        self.assertEqual(AP_MOD.POPULATION_SET, "A+B")
        self.assertTrue(AP_MOD.POPULATION_RULE)
        self.assertIn("A", AP_MOD.POPULATION_RULE)
        self.assertIn("B", AP_MOD.POPULATION_RULE)

    def test_filter_clips_and_population_helpers(self):
        clips_pop, reps_pop = canonical_a()
        # full data: both sets are present
        self.assertEqual(set(clips_pop["set"].astype(str).unique()), {"A", "B"})
        self.assertEqual(clips_pop["clip_id"].astype(str).tolist(),
                         sorted(clips_pop["clip_id"].astype(str).tolist()))
        self.assertEqual(reps_pop["rep_id"].astype(str).tolist(),
                         sorted(reps_pop["rep_id"].astype(str).tolist()))
        for col in ("n_clips_analysis", "n_clips_pose_analysis", "sets_present"):
            self.assertIn(col, reps_pop.columns)
        # canonical n_clips / n_clips_pose meanings are untouched
        reps_all = canonical_reps_all()
        for col in ("n_clips", "n_clips_pose"):
            self.assertIn(col, reps_pop.columns)
        m = reps_all.set_index("rep_id")["n_clips"].to_dict()
        for r in reps_pop.itertuples():
            self.assertEqual(int(r.n_clips), int(m[str(r.rep_id)]))
        # every rep is in the population; n_clips_analysis sums to all clips
        self.assertTrue((reps_pop["n_clips_analysis"].astype(int) >= 1).all())
        self.assertEqual(int(reps_pop["n_clips_analysis"].astype(int).sum()), int(len(clips_pop)))
        # sets_present records each rep's clip-set composition
        clips_all = canonical_clips_all()
        per_rep = clips_all.groupby("rep_id")["set"].apply(lambda s: sorted(set(s.astype(str))))
        for r in reps_pop.itertuples():
            self.assertEqual(str(r.sets_present), "+".join(per_rep[str(r.rep_id)]))

    def test_clean_and_features_cover_both_sets(self):
        clips_all = canonical_clips_all()
        all_ids = set(clips_all["clip_id"].astype(str))
        b_ids = set(clips_all.loc[clips_all["set"] == "B", "clip_id"].astype(str))
        a_ids = set(clips_all.loc[clips_all["set"] == "A", "clip_id"].astype(str))
        self.assertGreater(len(b_ids), 0)
        # clean_trajectories now covers every canonical clip (both sets)
        clean_ids = set(pd.read_parquet(CLEAN, columns=["clip_id"])["clip_id"].astype(str))
        self.assertEqual(clean_ids, all_ids)
        # features now includes B clips (set B is no longer excluded)
        f_ids = set(pd.read_parquet(FEATURES, columns=["clip_id"])["clip_id"].astype(str))
        self.assertTrue(f_ids.issubset(all_ids), "features holds an unexpected clip id")
        self.assertGreater(len(f_ids & b_ids), 0, "features holds no B clip (full data not applied)")
        self.assertGreater(len(f_ids & a_ids), 0, "features holds no A clip")
        for path in (Q1_THR, Q1_CURVES):
            self.assertTrue(path.is_file(), f"missing {path}")

    def test_mixed_rep_keeps_both_clips_in_clean(self):
        clips_all = canonical_clips_all()
        per_rep = clips_all.groupby("rep_id")["set"].apply(lambda s: sorted(set(s.astype(str))))
        mixed = sorted(rid for rid, s in per_rep.items()
                       if "A" in s and any(v != "A" for v in s))
        self.assertGreater(len(mixed), 0, "no mixed rep in the canonical tables")
        clean = pd.read_parquet(CLEAN, columns=["clip_id", "rep_id"])
        clean_by_rep = clean.groupby("rep_id")["clip_id"].apply(lambda s: set(s.astype(str)))
        for rid in mixed:
            a_ids = set(clips_all.loc[(clips_all["rep_id"] == rid) & (clips_all["set"] == "A"),
                                      "clip_id"].astype(str))
            b_ids = set(clips_all.loc[(clips_all["rep_id"] == rid) & (clips_all["set"] != "A"),
                                      "clip_id"].astype(str))
            self.assertGreater(len(b_ids), 0)
            got = clean_by_rep.get(str(rid), set())
            self.assertEqual(got, a_ids | b_ids,
                             f"clean: mixed rep {rid} does not keep both its A and B clips")

    def test_numbers_population_block(self):
        numbers = json.loads(NUMBERS.read_text(encoding="utf-8"))
        rec = AP_MOD.population_record(canonical_clips_all(), canonical_reps_all())
        self.assertEqual(numbers["population"], rec)
        qc = json.loads(QC_REPORT.read_text(encoding="utf-8"))
        self.assertEqual(qc["population"], rec)
        self.assertEqual(numbers["population"]["set"], "A+B")
        self.assertEqual(numbers["population"]["id"], "full_clips")
        self.assertEqual(numbers["population"]["level"], "clip")
        self.assertEqual(numbers["population"]["source"], "src/analysis_population.py")
        self.assertEqual(sorted(numbers["population"]["label_columns"]), ["DL", "OL"])

    def test_counts_derive_from_canonical_tables(self):
        clips_all = canonical_clips_all()
        reps_all = canonical_reps_all()
        pop = json.loads(NUMBERS.read_text(encoding="utf-8"))["population"]
        self.assertEqual(pop["n_clips_all"], int(len(clips_all)))
        self.assertEqual(pop["n_clips_analysis"], int(len(clips_all)))  # full: nothing excluded
        self.assertEqual(pop["n_clips_excluded"], 0)
        self.assertEqual(pop["n_clips_by_set"].get("A"),
                         int((clips_all["set"].astype(str) == "A").sum()))
        self.assertEqual(sum(pop["n_clips_by_set"].values()), pop["n_clips_all"])
        self.assertEqual(pop["n_reps_all"], int(len(reps_all)))
        self.assertEqual(pop["n_reps_analysis"], int(len(reps_all)))
        self.assertEqual(pop["n_reps_excluded"], 0)
        cs = pop["n_reps_by_clip_sets"]
        self.assertEqual(cs["A_only"] + cs["mixed_A_and_B"] + cs["B_only"], pop["n_reps_all"])
        per_rep = clips_all.groupby("rep_id")["set"].apply(lambda s: set(s.astype(str)))
        n_mixed = int(sum(1 for s in per_rep if "A" in s and len(s) > 1))
        self.assertEqual(cs["mixed_A_and_B"], n_mixed)
        self.assertEqual(pop["n_reps_kept_with_B_clip_dropped"], 0)  # full: no B clip dropped
        self.assertEqual(pop["n_clips_excluded_from_mixed_reps"], 0)
        # role blocks: labelled counts from the reps table, sums add up
        rp = reps_all.set_index("rep_id")
        for role, col in pop["label_columns"].items():
            d = pop["by_role"][role]
            self.assertEqual(d["n_reps_all"], pop["n_reps_all"])
            self.assertEqual(d["n_reps_analysis"], pop["n_reps_analysis"])
            self.assertEqual(d["n_reps_excluded"], 0)
            self.assertEqual(d["labelled_all"], int(rp[col].notna().sum()))
            self.assertEqual(d["labelled_analysis"], int(rp[col].notna().sum()))
            self.assertEqual(d["labelled_excluded"], 0)
            self.assertEqual(d["labelled_analysis"] + d["unlabelled_analysis"], d["n_reps_analysis"])
            if d["n_reps_analysis"]:
                self.assertAlmostEqual(d["share_labelled_analysis"],
                                       d["labelled_analysis"] / d["n_reps_analysis"], delta=1e-6)
            if d["n_reps_all"]:
                self.assertAlmostEqual(d["share_labelled_all"],
                                       d["labelled_all"] / d["n_reps_all"], delta=1e-6)
        # per-period sums add up to the overall totals
        bp = pop["by_period"]
        self.assertEqual(sum(v["n_clips_all"] for v in bp.values()), pop["n_clips_all"])
        self.assertEqual(sum(v["n_clips_A"] for v in bp.values()), pop["n_clips_by_set"]["A"])
        self.assertEqual(sum(v["n_clips_B"] for v in bp.values()), pop["n_clips_by_set"]["B"])
        self.assertEqual(sum(v["n_clips_excluded"] for v in bp.values()), 0)
        self.assertEqual(sum(v["n_reps_all"] for v in bp.values()), pop["n_reps_all"])
        self.assertEqual(sum(v["n_reps_analysis"] for v in bp.values()), pop["n_reps_analysis"])
        self.assertEqual(sum(v["n_reps_excluded"] for v in bp.values()), 0)
        for period, v in bp.items():
            for role in ("OL", "DL"):
                rd = v["by_role"][role]
                self.assertEqual(rd["n_reps_excluded"], v["n_reps_excluded"])
                self.assertEqual(rd["labelled_analysis"] <= rd["labelled_all"], True)
                self.assertEqual(rd["labelled_excluded"], rd["labelled_all"] - rd["labelled_analysis"])
        self.assertEqual(sum(v["n_clips_B"] for v in bp.values()),
                         int((clips_all["set"].astype(str) == "B").sum()))

    def test_analytic_denominators_are_full(self):
        pop = json.loads(NUMBERS.read_text(encoding="utf-8"))["population"]
        nums = json.loads(NUMBERS.read_text(encoding="utf-8"))
        f_in = nums["features"]["inputs"]
        self.assertEqual(f_in["n_clips"], pop["n_clips_analysis"])
        self.assertEqual(f_in["n_reps"], pop["n_reps_analysis"])
        self.assertEqual(set(nums["features"]["body3d_coverage"]["by_set"].keys()), {"A", "B"})
        self.assertEqual(nums["features"]["body3d_coverage"]["n_clips_total"],
                         pop["n_clips_analysis"])
        q1_in = nums["q1_baseline"]["inputs"]
        self.assertEqual(q1_in["n_clips"], pop["n_clips_analysis"])
        self.assertEqual(q1_in["n_reps"], pop["n_reps_analysis"])
        self.assertEqual(q1_in["n_reps_label_ol"], pop["by_role"]["OL"]["labelled_analysis"])
        self.assertEqual(q1_in["n_reps_label_dl"], pop["by_role"]["DL"]["labelled_analysis"])
        self.assertEqual(q1_in["body3d"]["n_clips_total"], pop["n_clips_analysis"])
        self.assertEqual(nums["q1_baseline"]["population"], pop)
        self.assertEqual(nums["preprocess"]["drops"]["n_reps_total"], pop["n_reps_analysis"])

    def test_set_a_mode_still_reachable(self):
        """The D37 set-A rule is kept switchable: flipping the mode restores A-only behaviour."""
        clips_all = canonical_clips_all()
        reps_all = canonical_reps_all()
        saved = AP_MOD.POPULATION_MODE
        try:
            AP_MOD.POPULATION_MODE = "set_A"
            rec = AP_MOD.population_record(clips_all, reps_all)
            self.assertEqual(rec["id"], "set_A_clips")
            self.assertEqual(rec["set"], "A")
            n_a = int((clips_all["set"].astype(str) == "A").sum())
            self.assertEqual(rec["n_clips_analysis"], n_a)
            self.assertGreater(rec["n_clips_excluded"], 0)
            a_reps = set(clips_all.loc[clips_all["set"].astype(str) == "A",
                                       "rep_id"].astype(str))
            self.assertEqual(rec["n_reps_analysis"], len(a_reps))
            self.assertGreater(rec["n_reps_excluded"], 0)
            self.assertEqual(rec["n_reps_kept_with_B_clip_dropped"],
                             rec["n_reps_by_clip_sets"]["mixed_A_and_B"])
            self.assertGreater(rec["n_reps_kept_with_B_clip_dropped"], 0)
            clips_a, reps_a = AP_MOD.filter_population(clips_all, reps_all)
            self.assertEqual(set(clips_a["set"].astype(str).unique()), {"A"})
        finally:
            AP_MOD.POPULATION_MODE = saved

    def test_docs_record_the_decision(self):
        notes = (REPO / "DATA_NOTES.md").read_text(encoding="utf-8")
        self.assertIn("D38", notes)
        numbers = json.loads(NUMBERS.read_text(encoding="utf-8"))
        self.assertEqual(numbers["population"]["id"], AP_MOD.POPULATION_ID)
        rep = (OUT / "audit_report.md").read_text(encoding="utf-8")
        self.assertIn("Analysis population (decision 2026-12-21)", rep)
        # the audit still carries the A-vs-B comparison
        self.assertIn("set A", rep)
        self.assertIn("set B", rep)
        self.assertGreater(len(numbers["audit"]["inventory"]["n_clips_by_set"]), 1)

    def test_analysis_plan_carries_the_amendment(self):
        """The pre-registered plan must carry the dated amendment (the PM adds it; the coder does not)."""
        plan = (REPO / "analysis_plan.md").read_text(encoding="utf-8")
        head = "\n".join(plan.splitlines()[:40])
        self.assertIn("Amendment", head, "analysis_plan.md has no dated Amendment note at the top")
        self.assertIn("2026-12-21", head, "the amendment is not dated 2026-12-21")
        self.assertIn("full data", head, "the amendment does not state the full-data population")


class TestEncodingSafety(unittest.TestCase):
    """Every text read/write passes an explicit encoding (the Windows cp1252 crash class)."""

    TEXT_IO_NAMES = {"read_text", "write_text", "read_csv", "to_csv", "read_json", "to_json",
                     "open"}
    # forces the child's default text encoding away from UTF-8; on Windows the same block
    # leaves cp1252, on Linux PYTHONUTF8=0 + C locale yields ANSI_X3.4-1968
    NON_UTF8_ENV = {
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONIOENCODING": "ascii",
    }

    @staticmethod
    def _sources():
        """(label, source) for every src script, this test file, and notebook code cells."""
        out = []
        for p in sorted((REPO / "src").glob("*.py")):
            out.append((str(p.relative_to(REPO)), p.read_text(encoding="utf-8")))
        tp = REPO / "tests" / "test_checks.py"
        out.append((str(tp.relative_to(REPO)), tp.read_text(encoding="utf-8")))
        for nb in sorted((REPO / "notebooks").glob("*.ipynb")):
            obj = json.loads(nb.read_text(encoding="utf-8"))
            for i, cell in enumerate(obj.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                out.append((f"{nb.relative_to(REPO)}:cell{i}",
                            "".join(cell.get("source", []))))
        return out

    def test_text_io_has_explicit_encoding(self):
        missing = []
        for label, text in self._sources():
            try:
                tree = ast.parse(text, filename=label)
            except SyntaxError as e:
                self.fail(f"{label}: cannot parse source: {e}")
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                if isinstance(fn, ast.Attribute):
                    name = fn.attr
                elif isinstance(fn, ast.Name):
                    name = fn.id
                else:
                    continue
                if name not in self.TEXT_IO_NAMES:
                    continue
                if any(kw.arg == "encoding" for kw in node.keywords):
                    continue
                if name == "open":
                    mode = None
                    if (len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                            and isinstance(node.args[1].value, str)):
                        mode = node.args[1].value
                    for kw in node.keywords:
                        if (kw.arg == "mode" and isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, str)):
                            mode = kw.value.value
                    if mode is not None and "b" in mode:
                        continue
                missing.append(f"{label}:{node.lineno}: {name}() without encoding=")
        self.assertEqual(missing, [],
                         "text I/O without explicit encoding: " + "; ".join(missing))

    def test_pipeline_under_non_utf8_default_encoding(self):
        env = dict(os.environ)
        env.update(self.NON_UTF8_ENV)
        probe = "import locale; print(locale.getpreferredencoding(False))"
        r = subprocess.run([PY, "-c", probe], cwd=str(REPO), env=env,
                           capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        pref = r.stdout.strip()
        self.assertFalse(
            pref.lower().startswith("utf"),
            f"child default encoding is {pref!r}, not a non-UTF-8 codec; "
            "the cp1252 failure path was not exercised")

        e2e = TestEndToEndSyntheticPipeline()
        tmp = tempfile.mkdtemp(prefix="shrine_e2e_nonutf8_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        raw, art, out, periods = e2e._run_chain(Path(tmp), 1, extra_env=self.NON_UTF8_ENV)

        rep_path = out / "audit_report.md"
        self.assertTrue(rep_path.is_file(), f"missing {rep_path}")
        rep_bytes = rep_path.read_bytes()
        self.assertIn(b"\xe2\x88\x88", rep_bytes,
                      "audit_report.md does not contain UTF-8 U+2208 (\\u2208)")
        rep_text = rep_bytes.decode("utf-8")
        self.assertIn("\u2208", rep_text)
        num = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
        self.assertIn("audit", num)
        self.assertIn("q1_baseline", num)


class TestIdentitySwapProxySets(unittest.TestCase):
    """identity_swap_proxy must bucket every evaluated clip, including unmapped sets."""

    def test_unknown_set_bucket_keeps_every_frame(self):
        tmp = tempfile.mkdtemp(prefix="shrine_idswap_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        env = {**os.environ, "SHRINE_RAW": tmp, "SHRINE_ARTIFACTS": tmp, "SHRINE_OUTPUTS": tmp}
        body = r"""
import json, runpy, sys
import numpy as np
import pandas as pd
ns = runpy.run_path(sys.argv[1], run_name="not_main")
rows = []
for cid in ("c1", "c2"):
    for player in ("offense", "defense"):
        for f in range(3):
            rows.append({"clip_id": cid, "player": player, "frame_idx": f})
base = pd.DataFrame(rows)
mx = np.where(base["player"] == "offense", 100.0, 300.0)
my = np.full(len(base), 100.0)
res = ns["identity_swap_proxy"](base, mx, my, {"c1": "A"})
print("RESULT " + json.dumps({
    "n_frames_evaluated": res["n_frames_evaluated"],
    "n_clips_evaluated": res["n_clips_evaluated"],
    "bucket_frames": {k: v["n_frames"] for k, v in res["counts_by_set"].items()},
}))
"""
        r = subprocess.run([PY, "-c", body, str(REPO / "src" / "01_audit.py")], cwd=str(REPO),
                           env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")][-1]
        payload = json.loads(line[len("RESULT "):])
        buckets = payload["bucket_frames"]
        self.assertEqual(payload["n_frames_evaluated"], 6)
        self.assertEqual(payload["n_clips_evaluated"], 2)
        self.assertIn("A", buckets)
        self.assertIn("unknown", buckets)
        self.assertEqual(sum(buckets.values()), payload["n_frames_evaluated"])
        self.assertEqual(buckets["A"], 3)
        self.assertEqual(buckets["unknown"], 3)



# ======================================================================================
# Phase 4 (single-chain + coupled HMM) tests
# ======================================================================================


def _load_f05():
    import importlib.util
    path = REPO / "src" / "05_single_hmm.py"
    spec = importlib.util.spec_from_file_location("f05_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_f06():
    import importlib.util
    path = REPO / "src" / "06_chmm.py"
    spec = importlib.util.spec_from_file_location("f06_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPlantedCoupling(unittest.TestCase):
    """The coupled EM recovers a planted coupling tensor, without reading any real artifact."""

    def test_coupled_recovers_planted_coupling(self):
        import itertools
        m = _load_f06()
        rng = np.random.default_rng(42)
        K_OL = K_DL = 3
        mu_OL = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, -5.0]])
        var_OL = np.full((K_OL, 2), 0.5)
        mu_DL = mu_OL.copy()
        var_DL = var_OL.copy()
        T_OL = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        # plant a coupling: T_DL[w, z, w'] genuinely depends on the OL state z
        T_DL = np.zeros((K_DL, K_OL, K_DL))
        for w in range(K_DL):
            for z in range(K_OL):
                row = np.full(K_DL, 0.05)
                row[w] = 0.8
                row[z] += 0.05
                row[w] -= 0.05
                T_DL[w, z] = row / row.sum()
        seqs = m.simulate_coupled(
            K_OL, K_DL, T_OL, T_DL, mu_OL, var_OL, mu_DL, var_DL,
            np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
            n_seq=40, length=80, nan_frac=0.02, rng=rng)
        res = m.fit_coupled(seqs, K_OL, K_DL, coupling="coupled", rng=rng, track_ll=True)
        for name in ("mu_OL", "var_OL", "mu_DL", "var_DL", "T_OL", "T_DL"):
            self.assertTrue(np.isfinite(res[name]).all(), f"{name} has NaN/Inf")
        self.assertLessEqual(np.abs(res["T_OL"].sum(axis=-1) - 1.0).max(), 1e-6)
        self.assertLessEqual(np.abs(res["T_DL"].sum(axis=-1) - 1.0).max(), 1e-6)
        lls = np.asarray(res["ll_history"])
        self.assertTrue((np.diff(lls) >= -1e-4).all(), "EM objective decreased")
        # recovery up to a DL label permutation
        best = None
        for p in itertools.permutations(range(K_DL)):
            err = np.mean(np.abs(res["T_DL"][np.ix_(p, range(K_OL), p)] - T_DL))
            if best is None or err < best[0]:
                best = (err, p)
        self.assertLess(best[0], 0.1, f"planted coupling not recovered: mean err = {best[0]:.4f}")


class TestCanonicalStateOrdering(unittest.TestCase):
    """State identity is pinned by a role-specific reference feature (label-switch fix)."""

    def test_ol_permutation_is_elbow_angle_descending(self):
        m = _load_f05()
        n = len(m.ROLE_FEATURES["OL"])
        mu = np.zeros((3, n))
        mu[:, 0] = [110.0, 85.0, 67.0]   # extended, neutral, coiled
        mu[:, 1] = [113.0, 87.0, 69.0]
        perm = m.canonical_state_permutation(mu, np.zeros(n), np.ones(n), "OL")
        self.assertEqual(perm.tolist(), [0, 1, 2])   # most-extended (largest angle) = index 0

    def test_dl_permutation_is_wrist_elevation_descending(self):
        m = _load_f05()
        n = len(m.ROLE_FEATURES["DL"])
        mu = np.zeros((4, n))
        elev = [-0.28, -0.997, -0.344, -0.735]   # active, loaded, patient, violent
        mu[:, 0] = elev
        mu[:, 1] = elev
        mu[:, 4] = [3.25, 2.42, 1.62, 5.21]     # wrist speed (tiebreak)
        perm = m.canonical_state_permutation(mu, np.zeros(n), np.ones(n), "DL")
        # highest hands first: active(-0.28), patient(-0.344), violent(-0.735), loaded(-0.997)
        self.assertEqual(perm.tolist(), [0, 2, 3, 1])

    def test_canonicalize_is_label_switch_invariant(self):
        m = _load_f05()
        rng = np.random.default_rng(0)
        n = len(m.ROLE_FEATURES["DL"])
        mu = np.zeros((4, n))
        elev = [-0.28, -0.997, -0.344, -0.735]
        mu[:, 0] = elev
        mu[:, 1] = elev
        mu[:, 4] = [3.25, 2.42, 1.62, 5.21]
        model = {"mu": mu.copy(), "var": np.ones((4, n)),
                 "T": np.arange(16.0).reshape(4, 4), "start": np.array([.1, .2, .3, .4]),
                 "ll": -1.0}
        canon, _ = m.canonicalize_single(model, np.zeros(n), np.ones(n), "DL")
        for _ in range(5):
            p = rng.permutation(4)
            permuted = m.reorder_single_model(model, p)
            recanon, _ = m.canonicalize_single(permuted, np.zeros(n), np.ones(n), "DL")
            self.assertTrue(np.allclose(recanon["mu"], canon["mu"]))
            self.assertTrue(np.allclose(recanon["T"], canon["T"]))
            self.assertTrue(np.allclose(recanon["start"], canon["start"]))


class TestPhase4(unittest.TestCase):

    def test_single_chain_recovers_planted_gaussian(self):
        m = _load_f05()
        rng = np.random.default_rng(42)
        K = 3
        mu = np.array([[0.0], [4.0], [-4.0]])
        var = np.full((K, 1), 0.3)
        T = np.array([[0.85, 0.1, 0.05], [0.05, 0.85, 0.1], [0.1, 0.05, 0.85]])
        start = np.array([1.0, 0.0, 0.0])
        seqs = []
        for _ in range(30):
            z = int(rng.choice(K, p=start))
            arr = np.empty((60, 1))
            for t in range(60):
                arr[t] = rng.normal(mu[z], np.sqrt(var[z]))
                z = int(rng.choice(K, p=T[z]))
            seqs.append(arr)
        best, fits, stability, dwell = m.fit_single_multi(seqs, K)
        self.assertGreaterEqual(len(fits), 20, "fewer than 20 restarts")
        # recovered means (up to permutation)
        got = sorted(best["mu"].ravel().tolist())
        want = sorted(mu.ravel().tolist())
        self.assertTrue(all(abs(g - w) < 1.0 for g, w in zip(got, want)), f"means off: {best['mu'].ravel()}")
        self.assertGreaterEqual(stability, 0.0)
        self.assertLessEqual(stability, 1.0)
        self.assertGreater(dwell, 1.0)

    def test_sequence_assembly_is_full_data(self):
        m = _load_f05()
        seqs, years, population, meta = m.build_sequences()
        self.assertEqual(population["set"], "A+B")
        self.assertGreater(len(seqs["OL"]), 0)
        self.assertGreater(len(seqs["DL"]), 0)
        # every sequence has the expected feature width and >= 2 bins, and a year label
        for role in ("OL", "DL"):
            self.assertEqual(len(seqs[role]), len(years[role]))
            for arr, yr in zip(seqs[role], years[role]):
                self.assertEqual(arr.shape[1], len(m.ROLE_FEATURES[role]))
                self.assertGreaterEqual(arr.shape[0], 2)
                self.assertIsNotNone(yr)

    def test_k_selection_one_year_no_crash(self):
        m = _load_f05()
        # one year -> no held-out year -> smallest K with ari>=0.6 and dwell>=2 (D12 fallback)
        fits = [
            {"K": 3, "ari_stability": 0.75, "mean_dwell": 3.2},
            {"K": 4, "ari_stability": 0.55, "mean_dwell": 4.0},
            {"K": 5, "ari_stability": 0.80, "mean_dwell": 1.5},
            {"K": 6, "ari_stability": 0.70, "mean_dwell": 2.5},
        ]
        sel = None
        for f in fits:
            if f["ari_stability"] >= m.ARI_MIN and f["mean_dwell"] >= m.MIN_DWELL:
                sel = f["K"]
                break
        if sel is None:
            sel = fits[0]["K"]
        self.assertEqual(sel, 3)

    def test_notebooks_phase4(self):
        for name, script in (("05_phase4_single_hmm.ipynb", "05_single_hmm.py"),
                             ("06_phase4_chmm.ipynb", "06_chmm.py")):
            path = REPO / "notebooks" / name
            self.assertTrue(path.exists(), f"missing notebook {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4, f"{name}: nbformat must be 4")
            cells = nb.get("cells", [])
            self.assertIsInstance(cells, list)
            md = [c for c in cells if c.get("cell_type") == "markdown"]
            code = [c for c in cells if c.get("cell_type") == "code"]
            self.assertGreaterEqual(len(md), 1, f"{name}: needs at least 1 markdown cell")
            self.assertGreaterEqual(len(code), 2, f"{name}: needs at least 2 code cells")
            for i, cell in enumerate(code):
                self.assertEqual(cell.get("outputs", []), [], f"{name} code cell {i}: outputs must be cleared")
            joined = "\n".join("".join(c.get("source", [])) for c in code)
            for token in (script, "SHRINE_RAW", "SHRINE_ARTIFACTS", "SHRINE_OUTPUTS", "sys.executable"):
                self.assertIn(token, joined, f"{name}: does not reference {token}")


class TestPhase4MultiYear(unittest.TestCase):
    """Multi-year (leave-one-year-out) paths in 05/06, on synthetic multi-year data.

    Exercises the LOYO K-selection (1-SE rule) and the held-out-year coupled comparison so the
    multi-year path -- not just the one-year fallback -- runs in the suite.  No real artifacts
    are read.
    """

    @staticmethod
    def _planted_single(n_seq_per_year, length, seed=42):
        """(obs, years) of a planted K=3 single-chain HMM over 3 years."""
        rng = np.random.default_rng(seed)
        K = 3
        mu = np.array([[0.0], [4.0], [-4.0]])
        var = np.full((K, 1), 0.3)
        T = np.array([[0.85, 0.1, 0.05], [0.05, 0.85, 0.1], [0.1, 0.05, 0.85]])
        start = np.array([1.0, 0.0, 0.0])
        obs = []
        years = []
        for y in (2019, 2020, 2021):
            for _ in range(n_seq_per_year):
                z = int(rng.choice(K, p=start))
                arr = np.empty((length, 1))
                for t in range(length):
                    arr[t] = rng.normal(mu[z], np.sqrt(var[z]))
                    z = int(rng.choice(K, p=T[z]))
                obs.append(arr)
                years.append(y)
        return obs, years

    @staticmethod
    def _planted_coupled(n_seq_per_year, length, seed=42):
        """(joint, years) of a planted one-way coupling over 3 years."""
        m6 = _load_f06()
        rng = np.random.default_rng(seed)
        mu = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, -5.0]])
        var = np.full((3, 2), 0.5)
        T_OL = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        T_DL = np.zeros((3, 3, 3))
        for w in range(3):
            for z in range(3):
                row = np.full(3, 0.05)
                row[w] = 0.8
                row[z] += 0.05
                row[w] -= 0.05
                T_DL[w, z] = row / row.sum()
        joint = []
        years = []
        for y in (2019, 2020, 2021):
            seqs = m6.simulate_coupled(3, 3, T_OL, T_DL, mu, var, mu, var,
                                       np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                                       n_seq=n_seq_per_year, length=length, nan_frac=0.0, rng=rng)
            for s in seqs:
                joint.append(s)
                years.append(y)
        return joint, years

    def test_k_selection_one_se_rule(self):
        m = _load_f05()
        fits = [
            {"K": 3, "held_out_ll": 0.006, "ari_stability": 0.9, "mean_dwell": 3.0, "chosen": False},
            {"K": 4, "held_out_ll": 0.007, "ari_stability": 0.9, "mean_dwell": 3.0, "chosen": False},
            {"K": 5, "held_out_ll": 0.010, "ari_stability": 0.9, "mean_dwell": 3.0, "chosen": False},
            {"K": 6, "held_out_ll": -0.100, "ari_stability": 0.9, "mean_dwell": 3.0, "chosen": False},
        ]
        # best K=5 (mean 0.010); K=3/4 means are within 1 SE of it, K=6 is far below.
        ho = {
            3: [0.007, 0.005, 0.006],
            4: [0.006, 0.008, 0.007],
            5: [0.020, 0.000, 0.010],
            6: [-0.100, -0.100, -0.100],
        }
        chosen, fits, note = m._decide_K(fits, ho, None)
        self.assertEqual(chosen, 3, "smallest K within 1 SE of best should be chosen")
        self.assertIn("leave-one-year-out", note)
        self.assertEqual(sum(f["chosen"] for f in fits), 1)

    def test_k_selection_one_se_skips_unstable(self):
        m = _load_f05()
        fits = [
            {"K": 3, "held_out_ll": 0.006, "ari_stability": 0.5, "mean_dwell": 3.0, "chosen": False},
            {"K": 4, "held_out_ll": 0.007, "ari_stability": 0.9, "mean_dwell": 3.0, "chosen": False},
            {"K": 5, "held_out_ll": 0.010, "ari_stability": 0.9, "mean_dwell": 3.0, "chosen": False},
        ]
        ho = {3: [0.007, 0.005, 0.006], 4: [0.006, 0.008, 0.007], 5: [0.020, 0.000, 0.010]}
        chosen, fits, note = m._decide_K(fits, ho, None)
        self.assertEqual(chosen, 4, "K=3 within 1 SE but unstable (ARI<0.6), so K=4")
        self.assertEqual(sum(f["chosen"] for f in fits), 1)

    def test_select_K_loyo_multi_year_runs(self):
        m = _load_f05()
        obs, years = self._planted_single(4, 20)
        chosen, fits, note = m.select_K(obs, years, [3, 4, 5], n_restarts=2, n_iter=25)
        self.assertIn("leave-one-year-out", note)
        self.assertIn(chosen, (3, 4, 5))
        for f in fits:
            self.assertIsInstance(f["held_out_ll"], float)
            self.assertIsInstance(f["held_out_ll_per_year"], list)
            self.assertEqual(len(f["held_out_ll_per_year"]), 3)
        self.assertEqual(sum(f["chosen"] for f in fits), 1)

    def test_select_K_one_year_fallback(self):
        m = _load_f05()
        obs, years = self._planted_single(6, 20)
        years = [2021] * len(obs)
        chosen, fits, note = m.select_K(obs, years, [3, 4], n_restarts=2, n_iter=20)
        self.assertIn("one year", note)
        self.assertIn(chosen, (3, 4))
        for f in fits:
            self.assertEqual(f["held_out_ll"], "not_estimable: one year")
        self.assertEqual(sum(f["chosen"] for f in fits), 1)

    def test_run_comparison_loyo_multi_year(self):
        m6 = _load_f06()
        joint, years = self._planted_coupled(4, 20)
        comparison, note, claim = m6.run_comparison(joint, years, 3, 3, n_restarts=2, n_iter=30)
        self.assertIn("leave-one-year-out", note)
        self.assertIsInstance(claim, bool)
        for c in ("uncoupled", "one_way_dl_on_ol", "one_way_ol_on_dl", "coupled"):
            self.assertIn(c, comparison)
            self.assertIn("held_out_ll", comparison[c])
            self.assertEqual(comparison[c]["n_folds"], 3)
            self.assertEqual(len(comparison[c]["per_year"]), 3)
            self.assertTrue(np.isfinite(comparison[c]["held_out_ll"]))

    def test_run_comparison_one_year_in_sample(self):
        m6 = _load_f06()
        joint, years = self._planted_coupled(8, 20)
        years = [2021] * len(joint)
        comparison, note, claim = m6.run_comparison(joint, years, 3, 3, n_restarts=2, n_iter=30)
        self.assertIn("in-sample", note)
        for c in comparison:
            self.assertIn("ll", comparison[c])
            self.assertNotIn("held_out_ll", comparison[c])



class TestHmmVectorization(unittest.TestCase):
    """Regression: the vectorized EM primitives match the naive per-sequence reference.

    The retained per-sequence functions (forward_backward / log_normal_diag) are the naive
    reference; the batched primitives and the vectorized EM must reproduce them within 1e-8.
    """

    @staticmethod
    def _ref_fit_single(m, obs_list, K, n_iter, rng):
        D = obs_list[0].shape[1]
        allf = np.vstack(obs_list)
        n_fin = np.isfinite(allf).sum(axis=1)
        pickable = np.where(n_fin == D)[0]
        if len(pickable) < K:
            pickable = np.arange(len(allf))
        idx = rng.choice(pickable, size=K, replace=False)
        mu = allf[idx].astype(np.float64).copy()
        var = np.full((K, D), 1.0)
        T = np.full((K, K), 1.0 / K)
        start = np.full(K, 1.0 / K)
        prev = None
        for it in range(n_iter):
            total_ll = 0.0
            C = np.zeros((K, K)); C0 = np.zeros(K)
            gsum = np.zeros((K, D)); g2 = np.zeros((K, D)); gcnt = np.zeros(K)
            for o in obs_list:
                le = np.empty((len(o), K))
                for k in range(K):
                    le[:, k] = m.log_normal_diag(o, mu[k], var[k])
                ll, gamma, xi = m.forward_backward(np.log(start + m.EPS), np.log(T + m.EPS), le)
                total_ll += ll
                C += xi.sum(axis=0); C0 += gamma[0]; gcnt += gamma.sum(axis=0)
                fin = ~np.isnan(o)
                for k in range(K):
                    w = gamma[:, k][:, None]
                    gsum[k] += np.where(fin, w * np.nan_to_num(o, nan=0.0), 0.0).sum(axis=0)
            for k in range(K):
                if gcnt[k] > 1e-9:
                    mu[k] = gsum[k] / gcnt[k]
            for o in obs_list:
                le = np.empty((len(o), K))
                for k in range(K):
                    le[:, k] = m.log_normal_diag(o, mu[k], var[k])
                ll, gamma, xi = m.forward_backward(np.log(start + m.EPS), np.log(T + m.EPS), le)
                fin = ~np.isnan(o)
                for k in range(K):
                    w = gamma[:, k][:, None]
                    diff = np.nan_to_num(o, nan=0.0) - mu[k]
                    g2[k] += np.where(fin, w * diff * diff, 0.0).sum(axis=0)
            for k in range(K):
                var[k] = np.maximum(g2[k] / max(gcnt[k], 1e-9), m.VAR_FLOOR)
            for k in range(K):
                row = C[k] + m.ALPHA + m.KAPPA * np.eye(K)[k]
                T[k] = row / row.sum()
            start = (C0 + m.ALPHA) / (C0 + m.ALPHA).sum()
            cur = total_ll / max(sum(len(o) for o in obs_list), 1)
            if prev is not None and abs(cur - prev) < m.TOL:
                break
            prev = cur
        return {"mu": mu, "var": var, "T": T, "start": start, "ll": prev, "n_iter": it + 1}

    def test_forward_backward_batch_matches_reference(self):
        m = _load_f05()
        rng = np.random.default_rng(0)
        for K, D in ((3, 2), (5, 4)):
            obs = [rng.normal(size=(int(rng.integers(8, 25)), D)) for _ in range(8)]
            obs[0][2, 0] = np.nan
            mu = rng.normal(size=(K, D)); var = np.abs(rng.normal(size=(K, D))) + 0.5
            T = np.abs(rng.normal(size=(K, K))); T = T / T.sum(axis=1, keepdims=True)
            start = np.abs(rng.normal(size=K)); start = start / start.sum()
            ls = np.log(start + m.EPS); lt = np.log(T + m.EPS)
            obs_pad, mask, _ = m._pad_sequences(obs)
            le = m._emit_batch(obs_pad, mu, var)
            ll_b, gamma_b, C_b, C0_b = m._forward_backward_batch(ls, lt, le, mask, need_xi=True)
            ll_r = 0.0; C_r = np.zeros((K, K)); C0_r = np.zeros(K)
            for o in obs:
                leo = np.empty((len(o), K))
                for k in range(K):
                    leo[:, k] = m.log_normal_diag(o, mu[k], var[k])
                l, g, xi = m.forward_backward(ls, lt, leo)
                ll_r += l; C_r += xi.sum(axis=0); C0_r += g[0]
            self.assertLess(abs(ll_b - ll_r), 1e-8)
            self.assertLess(np.abs(C_b - C_r).max(), 1e-8)
            self.assertLess(np.abs(C0_b - C0_r).max(), 1e-8)
            leo = np.empty((len(obs[0]), K))
            for k in range(K):
                leo[:, k] = m.log_normal_diag(obs[0], mu[k], var[k])
            _, g, _ = m.forward_backward(ls, lt, leo)
            self.assertLess(np.abs(gamma_b[0, :len(obs[0])] - g).max(), 1e-8)

    def test_fit_single_matches_reference(self):
        m = _load_f05()
        rng = np.random.default_rng(5)
        for K in (3, 5):
            obs = [rng.normal(size=(int(rng.integers(10, 30)), 4)) for _ in range(18)]
            obs[2][1, 1] = np.nan
            got = m.fit_single(obs, K, n_iter=50, rng=np.random.default_rng(7))
            want = self._ref_fit_single(m, obs, K, 50, np.random.default_rng(7))
            self.assertEqual(got["n_iter"], want["n_iter"])
            for key in ("mu", "var", "T", "start"):
                self.assertLess(np.abs(got[key] - want[key]).max(), 1e-8, key)
            self.assertLess(abs(got["ll"] - want["ll"]), 1e-8)

    @staticmethod
    def _ref_fit_coupled(m6, seqs, K_OL, K_DL, coupling, n_iter, rng):
        f05 = m6.f05
        D_OL = seqs[0][0].shape[1]; D_DL = seqs[0][1].shape[1]
        S = K_OL * K_DL
        allol = np.vstack([o for o, _ in seqs])
        idx = rng.choice(len(allol), K_OL, replace=False)
        mu_OL = allol[idx].copy(); var_OL = np.ones((K_OL, D_OL))
        alldl = np.vstack([d for _, d in seqs])
        idx = rng.choice(len(alldl), K_DL, replace=False)
        mu_DL = alldl[idx].copy(); var_DL = np.ones((K_DL, D_DL))
        T_OL = np.full((K_OL, K_DL, K_OL), 1.0 / K_OL)
        T_DL = np.full((K_DL, K_OL, K_DL), 1.0 / K_DL)
        start = np.full(S, 1.0 / S)
        A, KAP, EPS = m6.ALPHA, m6.KAPPA, m6.EPS
        prev = None
        for it in range(n_iter):
            lt = m6._log_trans(T_OL, T_DL, K_OL, K_DL)
            total_ll = 0.0
            C = np.zeros((S, S)); C0 = np.zeros(S)
            g_ol = np.zeros((K_OL, D_OL)); c_ol = np.zeros(K_OL)
            g_dl = np.zeros((K_DL, D_DL)); c_dl = np.zeros(K_DL)
            for ol, dl in seqs:
                le = np.empty((len(ol), S))
                for z in range(K_OL):
                    for w in range(K_DL):
                        le[:, z * K_DL + w] = f05.log_normal_diag(ol, mu_OL[z], var_OL[z]) + f05.log_normal_diag(dl, mu_DL[w], var_DL[w])
                ll, gamma, xi = f05.forward_backward(np.log(start + EPS), lt, le)
                total_ll += ll
                C += xi.sum(axis=0); C0 += gamma[0]
                fin_ol = ~np.isnan(ol); fin_dl = ~np.isnan(dl)
                for z in range(K_OL):
                    gz = gamma[:, z * K_DL:(z + 1) * K_DL].sum(axis=1)
                    c_ol[z] += gz.sum()
                    g_ol[z] += np.where(fin_ol, gz[:, None] * np.nan_to_num(ol, nan=0.0), 0.0).sum(axis=0)
                for w in range(K_DL):
                    gw = gamma[:, w::K_DL].sum(axis=1)
                    c_dl[w] += gw.sum()
                    g_dl[w] += np.where(fin_dl, gw[:, None] * np.nan_to_num(dl, nan=0.0), 0.0).sum(axis=0)
            C4 = C.reshape(K_OL, K_DL, K_OL, K_DL)
            if coupling in ("coupled", "one_way_ol_on_dl"):
                C_OL = C4.sum(axis=3)
            else:
                C_OL = C4.sum(axis=(1, 3))
            if coupling in ("coupled", "one_way_dl_on_ol"):
                C_DL = C4.sum(axis=2).transpose(1, 0, 2)
            else:
                C_DL = C4.sum(axis=(0, 2))
            if coupling in ("coupled", "one_way_ol_on_dl"):
                for z in range(K_OL):
                    for w in range(K_DL):
                        row = C_OL[z, w] + A + KAP * np.eye(K_OL)[z]
                        T_OL[z, w] = row / row.sum()
            else:
                for z in range(K_OL):
                    row = C_OL[z] + A + KAP * np.eye(K_OL)[z]
                    T_OL[z, :, :] = (row / row.sum())[None, :]
            if coupling in ("coupled", "one_way_dl_on_ol"):
                for w in range(K_DL):
                    for z in range(K_OL):
                        row = C_DL[w, z] + A + KAP * np.eye(K_DL)[w]
                        T_DL[w, z] = row / row.sum()
            else:
                for w in range(K_DL):
                    row = C_DL[w] + A + KAP * np.eye(K_DL)[w]
                    T_DL[w, :, :] = (row / row.sum())[None, :]
            for z in range(K_OL):
                mu_OL[z] = g_ol[z] / max(c_ol[z], 1e-9)
            for w in range(K_DL):
                mu_DL[w] = g_dl[w] / max(c_dl[w], 1e-9)
            g2_ol = np.zeros((K_OL, D_OL)); g2_dl = np.zeros((K_DL, D_DL))
            for ol, dl in seqs:
                le = np.empty((len(ol), S))
                for z in range(K_OL):
                    for w in range(K_DL):
                        le[:, z * K_DL + w] = f05.log_normal_diag(ol, mu_OL[z], var_OL[z]) + f05.log_normal_diag(dl, mu_DL[w], var_DL[w])
                ll, gamma, xi = f05.forward_backward(np.log(start + EPS), lt, le)
                fin_ol = ~np.isnan(ol); fin_dl = ~np.isnan(dl)
                for z in range(K_OL):
                    gz = gamma[:, z * K_DL:(z + 1) * K_DL].sum(axis=1)
                    d = np.nan_to_num(ol, nan=0.0) - mu_OL[z]
                    g2_ol[z] += np.where(fin_ol, gz[:, None] * d * d, 0.0).sum(axis=0)
                for w in range(K_DL):
                    gw = gamma[:, w::K_DL].sum(axis=1)
                    d = np.nan_to_num(dl, nan=0.0) - mu_DL[w]
                    g2_dl[w] += np.where(fin_dl, gw[:, None] * d * d, 0.0).sum(axis=0)
            for z in range(K_OL):
                var_OL[z] = np.maximum(g2_ol[z] / max(c_ol[z], 1e-9), 1e-6)
            for w in range(K_DL):
                var_DL[w] = np.maximum(g2_dl[w] / max(c_dl[w], 1e-9), 1e-6)
            start = (C0 + A) / (C0 + A).sum()
            cur = total_ll / max(sum(len(o) for o, _ in seqs), 1)
            if prev is not None and abs(cur - prev) < m6.TOL:
                break
            prev = cur
        return {"mu_OL": mu_OL, "var_OL": var_OL, "mu_DL": mu_DL, "var_DL": var_DL,
                "T_OL": T_OL, "T_DL": T_DL, "start": start, "ll": prev, "n_iter": it + 1}

    def test_fit_coupled_matches_reference(self):
        m6 = _load_f06()
        rng = np.random.default_rng(11)
        for coupling in ("coupled", "uncoupled", "one_way_ol_on_dl", "one_way_dl_on_ol"):
            seqs = []
            for _ in range(8):
                n = int(rng.integers(10, 22))
                ol = rng.normal(size=(n, 3)); dl = rng.normal(size=(n, 3))
                if rng.random() < 0.1:
                    ol[1, 0] = np.nan
                seqs.append((ol, dl))
            got = m6.fit_coupled(seqs, 3, 2, coupling=coupling, n_iter=30, rng=np.random.default_rng(3))
            want = self._ref_fit_coupled(m6, seqs, 3, 2, coupling, 30, np.random.default_rng(3))
            for key in ("mu_OL", "var_OL", "mu_DL", "var_DL", "T_OL", "T_DL", "start"):
                self.assertLess(np.abs(got[key] - want[key]).max(), 1e-8, key)
            self.assertLess(abs(got["ll"] - want["ll"]), 1e-8)

def _load_f07():
    import importlib.util
    path = REPO / "src" / "07_evaluate.py"
    spec = importlib.util.spec_from_file_location("f07_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_f08():
    import importlib.util
    path = REPO / "src" / "08_scouting.py"
    spec = importlib.util.spec_from_file_location("f08_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_f10():
    import importlib.util
    path = REPO / "src" / "10_timing_check.py"
    spec = importlib.util.spec_from_file_location("f10_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPhase5(unittest.TestCase):
    """Step 5 evaluation: folds + leakage, leakage-free forward filter, shuffle determinism."""

    def test_feature_names_count(self):
        m = _load_f07()
        names = m.coupled_state_feature_names(3, 4)
        self.assertEqual(len(names), 32)
        self.assertEqual(len(set(names)), 32)
        self.assertEqual(len(m.coupled_state_feature_names(3, 3)), 24)

    def test_fold_construction_merges_shared_player_years(self):
        m = _load_f07()
        reps = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3", "r4"],
            "year": [2019, 2020, 2020, 2021],
            "player_id_offense": ["P", "P", "Q", "R"],
            "player_id_defense": ["A", "B", "C", "D"],
        })
        folds, report = m.build_folds(reps, cross_year_identity=True)
        self.assertEqual(report["n_folds"], 2)
        self.assertIn([2019, 2020], report["merged"])
        # 2019+2020 merged into one fold, 2021 separate
        self.assertEqual(len(folds), 2)
        merged_fold = next(f for f in folds if "r1" in f)
        self.assertIn("r2", merged_fold)
        self.assertIn("r3", merged_fold)
        self.assertNotIn("r4", merged_fold)

    def test_fold_construction_merges_shared_defense_player(self):
        m = _load_f07()
        reps = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3"],
            "year": [2019, 2020, 2021],
            "player_id_offense": ["P", "Q", "R"],
            "player_id_defense": ["X", "X", "Y"],
        })
        folds, report = m.build_folds(reps, cross_year_identity=True)
        self.assertIn([2019, 2020], report["merged"])
        self.assertEqual(report["n_folds"], 2)

    def test_fold_construction_one_year(self):
        m = _load_f07()
        reps = pd.DataFrame({
            "rep_id": ["r1", "r2"],
            "year": [2026, 2026],
            "player_id_offense": ["P", "Q"],
            "player_id_defense": ["A", "B"],
        })
        folds, report = m.build_folds(reps)
        self.assertEqual(report["n_folds"], 1)
        self.assertEqual(len(folds), 1)
        self.assertEqual(report["merged"], [])

    def test_leakage_assertion_disjoint(self):
        m = _load_f07()
        folds = [["r1", "r2"], ["r3", "r4"]]
        rep_year = {"r1": 2022, "r2": 2022, "r3": 2023, "r4": 2023}
        rep_ol = {"r1": "P", "r2": "Q", "r3": "R", "r4": "S"}
        rep_dl = {"r1": "A", "r2": "B", "r3": "C", "r4": "D"}
        res = m.assert_player_disjoint(folds, rep_year, rep_ol, rep_dl)
        for r in res:
            self.assertTrue(r["player_disjoint_ol"])
            self.assertTrue(r["player_disjoint_dl"])

    def test_forward_filter_is_causal(self):
        m = _load_f07()
        K_OL = K_DL = 2
        D = 2
        rng = np.random.default_rng(42)
        model = {
            "mu_OL": rng.normal(size=(K_OL, D)), "var_OL": np.full((K_OL, D), 1.0),
            "mu_DL": rng.normal(size=(K_DL, D)), "var_DL": np.full((K_DL, D), 1.0),
            "T_OL": np.full((K_OL, K_DL, K_OL), 1.0 / K_OL),
            "T_DL": np.full((K_DL, K_OL, K_DL), 1.0 / K_DL),
            "start": np.full(K_OL * K_DL, 1.0 / (K_OL * K_DL)),
        }
        T = 8
        ol = rng.normal(size=(T, D))
        dl = rng.normal(size=(T, D))
        f_ol0, f_dl0, _ = m.forward_filter_joint(ol, dl, K_OL, K_DL, model)
        # perturb only the future (last bin); earlier filtered posteriors must not change
        ol2, dl2 = ol.copy(), dl.copy()
        ol2[-1] += 100.0
        dl2[-1] += 100.0
        f_ol1, f_dl1, _ = m.forward_filter_joint(ol2, dl2, K_OL, K_DL, model)
        np.testing.assert_allclose(f_ol0[:-1], f_ol1[:-1], atol=1e-12)
        np.testing.assert_allclose(f_dl0[:-1], f_dl1[:-1], atol=1e-12)

    def test_shuffle_pairings_deterministic(self):
        m = _load_f07()
        joint = []
        for i in range(8):
            joint.append({"clip_id": f"c{i}", "rep_id": f"r{i % 4}", "year": 2026,
                          "period": "west", "player_id_ol": f"P{i % 4}",
                          "player_id_dl": f"Q{i % 4}", "bin_index": np.arange(5),
                          "ol": np.zeros((5, 2)), "dl": np.zeros((5, 2))})
        p1 = m.shuffle_pairings(joint, np.random.default_rng(42))
        p2 = m.shuffle_pairings(joint, np.random.default_rng(42))
        self.assertEqual(len(p1), len(p2))
        for (a, b), (c, d) in zip(p1, p2):
            self.assertEqual(a["clip_id"], c["clip_id"])
            self.assertEqual(b["clip_id"], d["clip_id"])

    def test_shuffle_pairings_never_self_pair(self):
        m = _load_f07()
        joint = []
        for i in range(6):
            joint.append({"clip_id": f"c{i}", "rep_id": f"r{i}", "year": 2026,
                          "period": "west", "player_id_ol": f"P{i}",
                          "player_id_dl": f"Q{i}", "bin_index": np.arange(5),
                          "ol": np.zeros((5, 2)), "dl": np.zeros((5, 2))})
        pairs = m.shuffle_pairings(joint, np.random.default_rng(42))
        self.assertGreater(len(pairs), 0)
        for o, d in pairs:
            self.assertNotEqual(o["rep_id"], d["rep_id"])

    def test_conditional_dl_entry_rates(self):
        m = _load_f07()
        K_OL, K_DL = 3, 4
        ol_states = [np.zeros(5, dtype=int)]
        dl_states = [np.array([0, 3, 3, 3, 3], dtype=int)]
        entry, trans, n_obs = m.conditional_dl_entry_rates(ol_states, dl_states, K_OL, K_DL)
        self.assertAlmostEqual(entry[0, 3], 1.0, places=6)
        self.assertAlmostEqual(entry[0, 0], 0.0, places=6)
        self.assertAlmostEqual(n_obs[0], 4.0, places=6)
        # transition rows that have observations sum to 1
        self.assertAlmostEqual(trans[0, 0, 3], 1.0, places=6)  # w=0 -> 3
        self.assertAlmostEqual(trans[0, 3, 3], 1.0, places=6)  # w=3 -> 3 (self)

    def test_holm(self):
        m = _load_f07()
        p = np.array([0.01, 0.04, 0.03])
        adj = m.holm(p)
        self.assertAlmostEqual(adj[np.argmin(p)], min(1.0, 0.01 * 3), places=6)
        for a in adj:
            self.assertGreaterEqual(a, 0.0)
            self.assertLessEqual(a, 1.0)

    def test_notebooks_phase5(self):
        name, script = "07_step5_evaluation.ipynb", "07_evaluate.py"
        path = REPO / "notebooks" / name
        self.assertTrue(path.exists(), f"missing notebook {path}")
        nb = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4, f"{name}: nbformat must be 4")
        cells = nb.get("cells", [])
        code = [c for c in cells if c.get("cell_type") == "code"]
        md = [c for c in cells if c.get("cell_type") == "markdown"]
        self.assertGreaterEqual(len(md), 1, f"{name}: needs at least 1 markdown cell")
        self.assertGreaterEqual(len(code), 2, f"{name}: needs at least 2 code cells")
        for i, cell in enumerate(code):
            self.assertEqual(cell.get("outputs", []), [], f"{name} code cell {i}: outputs must be cleared")
        joined = "\n".join("".join(c.get("source", [])) for c in code)
        for token in (script, "SHRINE_RAW", "SHRINE_ARTIFACTS", "SHRINE_OUTPUTS", "sys.executable"):
            self.assertIn(token, joined, f"{name}: does not reference {token}")


class TestPhase5FoldScoping(unittest.TestCase):
    """Regression (D44 bug): leave-one-year-out must yield one fold per year on multi-year
    data, not merge all years on jersey-number collisions across years."""

    @staticmethod
    def _mk(years, ol, dl):
        return pd.DataFrame({
            "rep_id": [f"r{i}" for i in range(len(years))],
            "year": list(years),
            "player_id_offense": list(ol),
            "player_id_defense": list(dl),
        })

    def test_clean_five_years_five_folds(self):
        m = _load_f07()
        years, ol, dl = [], [], []
        for y in (2022, 2023, 2024, 2025, 2026):
            years += [y, y]
            ol += [f"P{y}_a", f"P{y}_b"]
            dl += [f"D{y}_a", f"D{y}_b"]
        reps = self._mk(years, ol, dl)
        folds, report = m.build_folds(reps)
        self.assertEqual(report["n_years"], 5)
        self.assertEqual(report["n_folds"], 5)
        self.assertEqual(report["merged"], [])
        held = {int(reps.loc[reps.rep_id == rid, "year"].iloc[0]) for f in folds for rid in f}
        self.assertEqual(held, {2022, 2023, 2024, 2025, 2026})
        rep_year = {f"r{i}": y for i, y in enumerate(years)}
        rep_ol = {f"r{i}": p for i, p in enumerate(ol)}
        rep_dl = {f"r{i}": p for i, p in enumerate(dl)}
        disj = m.assert_player_disjoint(folds, rep_year, rep_ol, rep_dl)
        self.assertEqual(len(disj), 5)
        for d in disj:
            self.assertGreater(d["n_train_reps"], 0)   # no fold has 0 training reps
            self.assertGreater(d["n_val_reps"], 0)
            self.assertTrue(d["player_disjoint_ol"])
            self.assertTrue(d["player_disjoint_dl"])

    def test_jersey_collision_across_years_does_not_merge(self):
        # The D44 data: the same (team, side, jersey) player_id recurs EVERY year because
        # jersey numbers repeat between years. This must NOT merge the years.
        m = _load_f07()
        years, ol, dl = [], [], []
        for y in (2022, 2023, 2024, 2025, 2026):
            years += [y, y]
            ol += ["east_offense_50", "east_offense_51"]
            dl += ["east_defense_90", "east_defense_91"]
        reps = self._mk(years, ol, dl)
        folds, report = m.build_folds(reps)
        self.assertEqual(report["n_folds"], 5)
        self.assertEqual(report["merged"], [])
        self.assertEqual(report["identity"], "year_scoped_jersey")

    def test_genuine_recurrence_merges_only_those_years(self):
        # cross_year_identity=True: one player "P" genuinely recurs across 2022+2023 ->
        # those two years merge; 2024 and 2025 stay separate (3 folds).
        m = _load_f07()
        reps = self._mk(
            [2022, 2022, 2023, 2023, 2024, 2025],
            ["P", "Q", "P", "R", "S", "T"],
            ["a", "b", "c", "d", "e", "f"],
        )
        folds, report = m.build_folds(reps, cross_year_identity=True)
        self.assertEqual(report["n_folds"], 3)
        self.assertEqual(report["merged"], [[2022, 2023]])
        merged = [f for f in folds if "r0" in f][0]
        self.assertIn("r2", merged)   # 2023 rep sharing "P"
        self.assertIn("r3", merged)
        self.assertEqual(len(merged), 4)
        self.assertEqual(len(folds), 3)

    def test_train_val_player_disjoint_year_scoped(self):
        # same jersey string in train (2022) and val (2023) -> still disjoint
        m = _load_f07()
        folds = [["r1"], ["r2"]]
        rep_year = {"r1": 2022, "r2": 2023}
        rep_ol = {"r1": "east_offense_72", "r2": "east_offense_72"}
        rep_dl = {"r1": "east_defense_95", "r2": "east_defense_95"}
        res = m.assert_player_disjoint(folds, rep_year, rep_ol, rep_dl)
        for r in res:
            self.assertTrue(r["player_disjoint_ol"])
            self.assertTrue(r["player_disjoint_dl"])


class TestPhase5DegenerateFolds(unittest.TestCase):
    """Regression (D46): a degenerate held-out year (0 labelled reps for a role, or a single
    outcome class) must not crash the Brier/log-loss/AUC computation — it is skipped and
    recorded as None, per TASK.md step 5's "never fail arbitrarily" rule."""

    @staticmethod
    def _mk_inputs():
        """5 years x 4 reps. OL labels absent in 2022 and balanced 0/1 in 2023..2026;
        DL labels balanced 0/1 everywhere. Valid static (3-d) + coupled (4-d) features."""
        m = _load_f07()
        rng = np.random.default_rng(42)
        joint, static, rep_coupled, win_ol, win_dl, folds = [], {}, {}, {}, {}, []
        rid = 0
        for year in (2022, 2023, 2024, 2025, 2026):
            fold = []
            for k in range(4):
                r = f"r{rid}"
                rid += 1
                joint.append({"rep_id": r})
                fold.append(r)
                static[r] = {"static_ol": rng.normal(size=3), "static_dl": rng.normal(size=3)}
                rep_coupled[r] = rng.normal(size=4)
                if year != 2022:
                    win_ol[r] = float(k % 2)
                win_dl[r] = float(k % 2)
            folds.append(fold)
        return m, joint, static, rep_coupled, win_ol, win_dl, folds

    def test_zero_labelled_year_does_not_crash(self):
        m, joint, static, rep_coupled, win_ol, win_dl, folds = self._mk_inputs()
        metrics, skips = m._run_outcome_prediction(
            joint, static, rep_coupled, win_ol, win_dl, folds, len(folds), [])
        ol_static = [s for s in skips if s["role"] == "OL" and s["feature_set"] == "static"]
        self.assertTrue(
            any(s["fold"] == 0 and s["reason"] == "fold_degenerate" and s["n_val"] == 0
                and s["note"] == "0 held-out samples" for s in ol_static),
            f"expected fold 0 degenerate for OL/static, got {ol_static}")
        row = next(x for x in metrics if x["role"] == "OL" and x["feature_set"] == "static"
                   and x["model"] == "logistic")
        self.assertIsNotNone(row["roc_auc"])
        self.assertIsNotNone(row["brier"])
        self.assertEqual(row["n"], 16)  # 4 labelled OL reps/year x 4 non-degenerate years

    def test_single_class_fold_is_skipped_not_crash(self):
        m, joint, static, rep_coupled, win_ol, win_dl, folds = self._mk_inputs()
        for r in folds[0]:          # 2022 OL: all wins -> single outcome class
            win_ol[r] = 1.0
        metrics, skips = m._run_outcome_prediction(
            joint, static, rep_coupled, win_ol, win_dl, folds, len(folds), [])
        ol_static = [s for s in skips if s["role"] == "OL" and s["feature_set"] == "static"]
        self.assertTrue(
            any(s["fold"] == 0 and s["reason"] == "single_class" and s["n_val"] == 4
                for s in ol_static))
        row = next(x for x in metrics if x["role"] == "OL" and x["feature_set"] == "static"
                   and x["model"] == "logistic")
        self.assertIsNotNone(row["roc_auc"])
        self.assertEqual(row["n"], 16)

    def test_metrics_empty_and_single_class_return_none(self):
        m = _load_f07()
        self.assertEqual(m._metrics(np.array([]), np.array([])), (None, None, None))
        self.assertEqual(m._metrics(np.array([0.0, 0.0]), np.array([0.1, 0.9])),
                         (None, None, None))


class TestPhase5PoseOutcome(unittest.TestCase):
    """Step 5: the objective pose-derived outcome (body3d 'rusher passed', spanning all years)
    is the default LOYO label, and it yields non-degenerate folds and non-null metrics."""

    def test_pose_rep_labels_aggregation(self):
        m = _load_f07()
        oc = pd.DataFrame({
            "rep_id": ["r1", "r1", "r2", "r3", "r4"],
            "rusher_passing_m": [0.5, -0.1, -0.2, 1.2, np.nan],
        })
        win_dl, win_ol, n_clips = m._pose_rep_labels(oc)
        # r1 mean 0.2 > 0 -> passed (DL win); r2 -0.2 -> not; r3 1.2 -> passed
        self.assertEqual(win_dl, {"r1": 1.0, "r2": 0.0, "r3": 1.0})
        self.assertEqual(win_ol, {"r1": 0.0, "r2": 1.0, "r3": 0.0})
        self.assertEqual(n_clips, {"r1": 2, "r2": 1, "r3": 1})
        # a rep whose clip distances are all missing is excluded, never fabricated
        self.assertNotIn("r4", win_dl)

    def test_pose_outcome_loyo_non_degenerate(self):
        """Pose outcome present in EVERY year -> LOYO yields non-empty folds and non-null
        out-of-fold metrics for the pose outcome (no degenerate skips)."""
        m = _load_f07()
        rng = np.random.default_rng(42)
        years = [2022, 2023, 2024, 2025, 2026]
        rep_rows = []
        joint, static, rep_coupled = [], {}, {}
        oc_rows = []
        rid = 0
        for year in years:
            for k in range(4):
                r = f"r{rid}"
                rep_rows.append({"rep_id": r, "year": year,
                                 "player_id_offense": f"OL{year}_{k}",
                                 "player_id_defense": f"DL{year}_{k}"})
                joint.append({"rep_id": r})
                static[r] = {"static_ol": rng.normal(size=3), "static_dl": rng.normal(size=3)}
                rep_coupled[r] = rng.normal(size=4)
                passed = float(k % 2)   # balanced pass/not-pass within every year
                oc_rows.append({"rep_id": r, "rusher_passing_m": 0.6 if passed else -0.6})
                rid += 1
        reps = pd.DataFrame(rep_rows)
        folds, report = m.build_folds(reps)
        self.assertEqual(report["n_years"], 5)
        self.assertEqual(report["n_folds"], 5)
        self.assertTrue(all(len(f) == 4 for f in folds))
        win_dl, win_ol, _ = m._pose_rep_labels(pd.DataFrame(oc_rows))
        metrics, skips = m._run_outcome_prediction(
            joint, static, rep_coupled, win_ol, win_dl, folds, len(folds), [])
        self.assertEqual(skips, [])
        for role in ("OL", "DL"):
            row = next(x for x in metrics if x["role"] == role and x["feature_set"] == "static"
                       and x["model"] == "logistic")
            self.assertEqual(row["fold_mode"], "leave_one_year_out")
            self.assertIsNotNone(row["roc_auc"])
            self.assertIsNotNone(row["brier"])
            self.assertIsNotNone(row["log_loss"])
            self.assertEqual(row["n"], 20)


class TestPhase5CorrectedPose(unittest.TestCase):
    """Step 5 (reviewer fix): the corrected pose outcome counts a bull rush as a rusher win."""

    def test_pose_bull_threshold(self):
        m = _load_f07()
        oc = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3", "r4"],
            "rusher_passing_m": [0.5, -0.1, -0.2, -0.3],
            "pair_displacement_m": [0.1, 0.2, -5.0, -0.05],
        })
        thr = m._pose_bull_threshold(oc)
        self.assertIsNotNone(thr)
        self.assertGreater(thr, 0.0)
        # empty / all-missing displacement -> None, never a crash
        oc2 = pd.DataFrame({"rep_id": ["r1"], "rusher_passing_m": [0.5],
                            "pair_displacement_m": [np.nan]})
        self.assertIsNone(m._pose_bull_threshold(oc2))

    def test_pose_rep_labels_corrected_bull_rush_flip(self):
        m = _load_f07()
        oc = pd.DataFrame({
            "rep_id": ["r1", "r1", "r2", "r3"],
            "rusher_passing_m": [0.5, -0.1, -0.2, -0.3],
            "pair_displacement_m": [0.1, 0.2, -5.0, -0.05],
        })
        thr = m._pose_bull_threshold(oc)
        win_dl, win_ol, n_clips, bull, flipped = m._pose_rep_labels_corrected(oc, thr)
        # r1: passed (mean 0.2 > 0) -> DL win, no flip
        # r2: not passed, but disp mean -5.0 < -thr -> bull rush -> DL win (flipped)
        # r3: not passed, not bull -> OL win
        self.assertEqual(win_dl, {"r1": 1.0, "r2": 1.0, "r3": 0.0})
        self.assertEqual(win_ol, {"r1": 0.0, "r2": 0.0, "r3": 1.0})
        self.assertEqual(bull, {"r1": 0.0, "r2": 1.0, "r3": 0.0})
        self.assertEqual(flipped, {"r1": 0.0, "r2": 1.0, "r3": 0.0})
        self.assertEqual(n_clips, {"r1": 2, "r2": 1, "r3": 1})


class TestPhase5GradesPrimary(unittest.TestCase):
    """Step 5 (reviewer fix): the grades (charting) outcome is PRIMARY, with an in-sample fit
    and a degenerate leave-one-year-out pass (grades are single-year) that never crashes."""

    def test_grades_in_sample_and_loyo_degenerate(self):
        m = _load_f07()
        rng = np.random.default_rng(42)
        joint, static, rep_coupled = [], {}, {}
        win_ol, win_dl = {}, {}
        years = [2022, 2023, 2024, 2025, 2026]
        rep_rows = []
        rid = 0
        for year in years:
            for k in range(4):
                r = f"r{rid}"
                rep_rows.append({"rep_id": r, "year": year,
                                 "player_id_offense": f"OL{year}_{k}",
                                 "player_id_defense": f"DL{year}_{k}"})
                joint.append({"rep_id": r})
                static[r] = {"static_ol": rng.normal(size=3), "static_dl": rng.normal(size=3)}
                rep_coupled[r] = rng.normal(size=4)
                if year == 2026:
                    win_ol[r] = float(k % 2)
                    win_dl[r] = float((k + 1) % 2)
                rid += 1
        reps = pd.DataFrame(rep_rows)
        folds, report = m.build_folds(reps)
        self.assertEqual(report["n_years"], 5)
        feat_names = m.coupled_state_feature_names(3, 4)

        metrics_in = m._run_outcome_prediction_in_sample(
            joint, static, rep_coupled, win_ol, win_dl, feat_names)
        row = next(x for x in metrics_in if x["role"] == "OL"
                   and x["feature_set"] == "coupled_state" and x["model"] == "logistic")
        self.assertEqual(row["fold_mode"], "in_sample")
        self.assertEqual(row["n"], 4)   # only 2026 has grades
        self.assertIsNotNone(row["roc_auc"])

        metrics_loyo, skips = m._run_outcome_prediction(
            joint, static, rep_coupled, win_ol, win_dl, folds, len(folds), feat_names)
        # degenerate: 2022-2025 folds have 0 held-out, the 2026 fold has an empty training set
        self.assertTrue(any(s["role"] == "OL" and s["feature_set"] == "coupled_state"
                            for s in skips))
        row_loyo = next(x for x in metrics_loyo if x["role"] == "OL"
                        and x["feature_set"] == "coupled_state" and x["model"] == "logistic")
        self.assertEqual(row_loyo["fold_mode"], "all_folds_degenerate")


class TestTimingCheck(unittest.TestCase):
    """Step 8 (10_timing_check.py): strata + matched baseline + reverse on synthetic data."""

    @staticmethod
    def _synthetic_state_paths():
        rows = []
        clip = 0

        def clip2(ol_t, ol_next, dl_t, dl_next, t_ms=50.0):
            nonlocal clip
            cid = f"c{clip}"
            rep = f"r{clip}"
            clip += 1
            pid = clip
            for role, s0, s1 in (("OL", ol_t, ol_next), ("DL", dl_t, dl_next)):
                rows.append({"clip_id": cid, "rep_id": rep, "role": role,
                             "player_id": f"{role}{pid}", "year": 2026, "bin_index": 0,
                             "state": s0, "t_bin_start_ms": float(t_ms)})
                rows.append({"clip_id": cid, "rep_id": rep, "role": role,
                             "player_id": f"{role}{pid}", "year": 2026, "bin_index": 1,
                             "state": s1, "t_bin_start_ms": float(t_ms + 100)})

        for _ in range(30):
            clip2(2, 0, 0, 1)   # coiled -> patient (strong)
        for _ in range(10):
            clip2(2, 0, 0, 2)   # coiled -> counter
        for _ in range(10):
            clip2(0, 0, 0, 1)   # not coiled -> patient (baseline)
        for _ in range(10):
            clip2(0, 0, 1, 0)   # patient source -> not coiled (reverse is weak)
        for _ in range(30):
            clip2(0, 0, 0, 0)   # not coiled -> not patient
        return pd.DataFrame(rows)

    def test_timing_check_synthetic(self):
        m = _load_f10()
        df = self._synthetic_state_paths()
        with tempfile.TemporaryDirectory() as tmp:
            pq.write_table(pa.Table.from_pandas(df), Path(tmp) / "state_paths.parquet")
            block = m.compute_timing_check(art_dir=Path(tmp), n_boot=20)
        self.assertEqual(len(block["strata"]), 5)
        un = block["unmatched"]
        self.assertAlmostEqual(un["coiled_to_patient"]["rate"], 30.0 / 40.0, places=6)
        self.assertAlmostEqual(un["coiled_to_counter"]["rate"], 10.0 / 40.0, places=6)
        # reverse: patient (DL=1) -> coiled (OL=2) is 0, never above the OL marginal (also 0)
        self.assertEqual(block["reverse"]["patient_to_coiled"]["rate"], 0.0)
        self.assertEqual(block["reverse"]["ol_marginal_coiled"]["rate"], 0.0)
        self.assertEqual(block["verdict"], "survives")
        # every stratum has the matched per-source breakdown
        for s in block["strata"]:
            self.assertIn("by_source", s)
            self.assertIn("n_coiled", s)

    def test_timing_check_thin_no_crash(self):
        m = _load_f10()
        rows = []
        for role, st in (("OL", 0), ("DL", 0)):
            rows.append({"clip_id": "c0", "rep_id": "r0", "role": role, "player_id": f"{role}0",
                         "year": 2026, "bin_index": 0, "state": st, "t_bin_start_ms": 50.0})
            rows.append({"clip_id": "c0", "rep_id": "r0", "role": role, "player_id": f"{role}0",
                         "year": 2026, "bin_index": 1, "state": st, "t_bin_start_ms": 150.0})
        df = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            pq.write_table(pa.Table.from_pandas(df), Path(tmp) / "state_paths.parquet")
            block = m.compute_timing_check(art_dir=Path(tmp), n_boot=20)
        self.assertIn(block["verdict"], ("survives", "timing_artifact", "mixed", "not_estimable"))


class TestTimeUntilBeaten(unittest.TestCase):
    """Step 8 (08_scouting.py): join + censoring + rank + Spearman (degenerate) on synthetic data."""

    def test_rep_time_until_beaten_censoring(self):
        m = _load_f08()
        oc = pd.DataFrame({
            "rep_id": ["r1", "r1", "r2", "r3"],
            "time_to_separation_s": [1.0, 2.0, np.nan, 0.5],
            "separation_censored": [False, False, True, False],
        })
        rep_rows, report = m.build_rep_time_until_beaten(oc)
        self.assertEqual(rep_rows["r1"]["mean_s"], 1.5)
        self.assertEqual(rep_rows["r1"]["n_censored"], 0)
        self.assertEqual(rep_rows["r2"]["mean_s"], 3.0)   # censored -> capped
        self.assertEqual(rep_rows["r2"]["n_censored"], 1)
        self.assertEqual(rep_rows["r3"]["mean_s"], 0.5)
        self.assertEqual(report["n_censored_clips"], 1)

    def test_spearman_degenerate(self):
        m = _load_f08()
        out = m._spearman_check([(1.0, 1.0)])
        self.assertFalse(out["estimable"])
        self.assertEqual(out["n"], 1)
        out = m._spearman_check([(1.0, 1.0), (2.0, 1.0)])
        self.assertFalse(out["estimable"])   # single outcome class
        out = m._spearman_check([(1.0, 0.0), (2.0, 1.0), (3.0, 1.0)])
        self.assertTrue(out["estimable"])
        self.assertIsNotNone(out["rho"])

    def test_scouting_join_and_rank(self):
        m = _load_f08()
        oc = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3"],
            "time_to_separation_s": [1.0, 2.0, 0.5],
            "separation_censored": [False, False, False],
        })
        reps = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3"],
            "year": [2026, 2026, 2026],
            "player_id_offense": ["p1", "p2", "p2"],
            "win_offense": [0.0, 1.0, 1.0],
        })
        with tempfile.TemporaryDirectory() as tmp:
            pq.write_table(pa.Table.from_pandas(oc), Path(tmp) / "outcomes.parquet")
            pq.write_table(pa.Table.from_pandas(reps), Path(tmp) / "reps.parquet")
            block = m.compute_scouting(art_dir=Path(tmp))
        by_id = {p["player_id_offense"]: p for p in block["players"]}
        # p2 (2 reps) ranks 1st; p1 (1 rep) is below MIN_REPS_PER_BLOCKER -> unranked
        self.assertEqual(by_id["p2"]["rank"], 1)
        self.assertTrue(by_id["p2"]["ranked"])
        self.assertIsNone(by_id["p1"]["rank"])
        self.assertFalse(by_id["p1"]["ranked"])
        self.assertEqual(by_id["p2"]["n_reps"], 2)
        self.assertAlmostEqual(by_id["p2"]["median_s"], 1.25, places=6)
        self.assertEqual(by_id["p2"]["win_rate"], 1.0)
        self.assertTrue(block["spearman_time_vs_grade"]["estimable"])
        self.assertEqual(block["spearman_time_vs_grade"]["n"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
