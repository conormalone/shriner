#!/usr/bin/env python3
"""Phase 0 checks for the Shrine Bowl canonical tables and audit.

Runs with plain python (`python tests/test_checks.py`) or pytest if installed.
Slow determinism tests re-run 00 and 01 into temporary directories; set
SKIP_DETERMINISM=1 to skip them.
"""
from __future__ import annotations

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


def day_clips_raw():
    clips = pd.read_csv(RAW / "clips.csv")
    return clips[clips.period.isin(periods_with_pose())].copy()


def sum_pose_frames():
    c = day_clips_raw()
    return int((c.pose_last_frame - c.pose_first_frame + 1).sum())


_CLIP_PERIOD_CACHE = {}


def clip_period_map():
    if not _CLIP_PERIOD_CACHE:
        c = pd.read_csv(RAW / "clips.csv", usecols=["clip_id", "period"])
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
        self.assertEqual(t.num_rows, 143)
        df = t.to_pandas()
        self.assertTrue((df.n_players == 2).all())
        self.assertEqual(int(df.has_contact.sum()), 114)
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
        self.assertEqual(reps.num_rows, 86)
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
        kp = pd.read_csv(RAW / "keypoints.csv").sort_values("index")
        names2d = kp[kp.body_and_feet == 1]["name"].tolist()
        names3d = pd.read_csv(RAW / "joints3d.csv")["name"].tolist()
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
        kp = pd.read_csv(RAW / "keypoints.csv").sort_values("index")["name"].tolist()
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
        kp = pd.read_csv(RAW / "keypoints.csv").sort_values("index")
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
        joints = pd.read_csv(RAW / "joints3d.csv")["name"].tolist()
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
        kp = pd.read_csv(RAW / "keypoints.csv").sort_values("index")["name"].tolist()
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
        self.numbers = json.loads((OUT / "numbers.json").read_text())

    def test_win_values(self):
        for col in ("win_offense", "win_defense"):
            vals = set(pd.Series(self.reps[col]).dropna().unique().tolist())
            self.assertTrue(vals.issubset({0.0, 1.0}), f"{col}: {vals}")
        for col in ("label_source_offense", "label_source_defense"):
            vals = set(self.reps[col].astype(str).unique())
            self.assertTrue(vals.issubset({"jersey", "unique_side", "none"}), f"{col}: {vals}")
        self.assertTrue((self.reps["label_mapping_version"] == "PROVISIONAL_P1_v1").all())

    def test_grades_overlap_zero(self):
        grades = pd.read_csv(RAW / "grades.csv")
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
            self.assertEqual(f["reps"], 86)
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
        text = (OUT / "numbers.json").read_text()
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
        self.assertEqual(audit["inventory"]["n_clips"], 143)
        self.assertEqual(audit["inventory"]["n_reps"], 86)
        self.assertEqual(audit["inventory"]["n_clips_with_2_players"], 143)
        self.assertEqual(audit["contact_marker"]["n_clips_with_contact"], 114)
        self.assertTrue(isinstance(audit["qc_notes"], list) and len(audit["qc_notes"]) > 0)
        self.assertIn("What this means for Phase 1", (OUT / "audit_report.md").read_text())


class TestDeterminism(unittest.TestCase):
    @unittest.skipIf(os.environ.get("SKIP_DETERMINISM") == "1", "SKIP_DETERMINISM=1")
    def test_00_reproduces_identically(self):
        tmp = Path(tempfile.mkdtemp(prefix="shrine_det_"))
        try:
            env = dict(os.environ)
            env["SHRINE_ARTIFACTS"] = str(tmp)
            env["SHRINE_RAW"] = str(RAW)
            r = subprocess.run([PY, str(REPO / "src/00_canonicalize.py")], cwd=str(REPO), env=env,
                               capture_output=True, text=True, timeout=900)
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
                               capture_output=True, text=True, timeout=900)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            a = json.loads((OUT / "numbers.json").read_text())
            b = json.loads((tmp / "numbers.json").read_text())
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
    keypoints = pd.read_csv(RAW / "keypoints.csv").sort_values("index")
    kp2d = keypoints[keypoints["body_and_feet"] == 1]["name"].astype(str).tolist()
    kp3d = pd.read_csv(RAW / "joints3d.csv")["name"].astype(str).tolist()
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
        n2 = pq.ParquetFile(ART / "pose2d.parquet").metadata.num_rows
        n3 = pq.ParquetFile(ART / "pose3d.parquet").metadata.num_rows
        self.assertEqual(pq.ParquetFile(CLEAN).metadata.num_rows, n2 + n3)
        src = pd.read_parquet(CLEAN, columns=["source"])["source"].astype(str).value_counts()
        self.assertEqual(int(src.get("2d", 0)), n2)
        self.assertEqual(int(src.get("3d", 0)), n3)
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
        clips = pd.read_parquet(ART / "clips.parquet").sort_values("clip_id").reset_index(drop=True)
        clips_sorted = clips["clip_id"].astype(str).tolist()
        clip_code_pos = {c: i for i, c in enumerate(clips_sorted)}
        for src, name, nkp in (("2d", "pose2d.parquet", 23), ("3d", "pose3d.parquet", 26)):
            canon = pd.read_parquet(ART / name, columns=["clip_id", "player"])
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
        qc = json.loads(QC_REPORT.read_text())
        cut2 = qc["preprocess"]["confidence"]["by_source"]["2d"]["cutoff"]
        cut3 = qc["preprocess"]["confidence"]["by_source"]["3d"]["cutoff"]
        clips = pd.read_parquet(ART / "clips.parquet").sort_values("clip_id").reset_index(drop=True)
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
        qc = json.loads(QC_REPORT.read_text())
        chosen = qc["preprocess"]["smoothing"]["chosen_cutoff_hz"]
        clips = pd.read_parquet(ART / "clips.parquet").sort_values("clip_id").reset_index(drop=True)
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

        qc = json.loads(QC_REPORT.read_text(), parse_constant=_reject)
        self.assertEqual(bad, [], "qc_report.json has non-finite literals")
        self.assertIn("meta", qc)
        self.assertIn("preprocess", qc)
        pre = qc["preprocess"]
        for k in ("definition", "confidence", "bone_length", "interpolation", "drops",
                  "smoothing", "coverage", "qc_notes"):
            self.assertIn(k, pre)
        d = json.loads((OUT / "numbers.json").read_text(), parse_constant=_reject)
        self.assertEqual(bad, [], "numbers.json has non-finite literals")
        self.assertEqual(json.dumps(d["preprocess"], sort_keys=True),
                         json.dumps(pre, sort_keys=True))
        self.assertIn("audit", d)
        self.assertIn("label_mapping", d)
        for b in AUDIT_BLOCKS:
            self.assertIn(b, d["audit"])
        self.assertEqual(d["audit"]["inventory"]["n_reps"], 86)
        self.assertEqual(d["audit"]["inventory"]["n_clips"], 143)
        self.assertEqual(d["label_mapping"]["version"], "PROVISIONAL_P1_v1")

    def test_cutoffs_and_preservation(self):
        qc = json.loads(QC_REPORT.read_text())["preprocess"]
        for src, name in (("2d", "pose2d.parquet"), ("3d", "pose3d.parquet")):
            conf = pd.read_parquet(ART / name, columns=["conf"])["conf"].to_numpy(dtype=np.float64)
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
        qc = json.loads(QC_REPORT.read_text())["preprocess"]
        drops = qc["drops"]
        clips = pd.read_parquet(ART / "clips.parquet")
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
        qc = json.loads(QC_REPORT.read_text())["preprocess"]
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
                               env=env, capture_output=True, text=True, timeout=1800)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            a = json.loads(QC_REPORT.read_text())["preprocess"]
            b = json.loads((tmp_art / "qc_report.json").read_text())["preprocess"]
            ha = hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()
            hb = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
            self.assertEqual(ha, hb, "preprocess block differs between runs")
            self.assertTrue(_tables_equal_nan(pq.read_table(CLEAN),
                                               pq.read_table(tmp_art / "clean_trajectories.parquet")),
                            "clean_trajectories differs between runs")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_windows_safe_source(self):
        text = (REPO / "src/02_preprocess.py").read_text()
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
            Path("/mnt/project_data/body3d_sample"), Path.home() / "data" / "body3d_sample",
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
    return pd.read_csv(p)["name"].astype(str).tolist()


def _p2_b3d_clips(root):
    if root is None:
        return []
    clips = pd.read_parquet(ART / "clips.parquet", columns=["clip_id"])
    return sorted(cid for cid in clips["clip_id"].astype(str)
                  if (root / f"{cid}.npz").is_file())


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

        nums = json.loads(NUMBERS.read_text())["features"]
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
        nums = json.loads(NUMBERS.read_text())["features"]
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
        nums = json.loads(NUMBERS.read_text())["features"]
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

        nums = json.loads(NUMBERS.read_text())["features"]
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
        nums = json.loads(NUMBERS.read_text())
        for blk in ("meta", "label_mapping", "audit", "preprocess", "features"):
            self.assertIn(blk, nums)
        # Phase 0/1 blocks intact
        self.assertEqual(nums["audit"]["inventory"]["n_reps"], 86)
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
            main_cov = json.loads(NUMBERS.read_text())["features"]["body3d_coverage"]
            if len(main_cov.get("candidates_tried") or []) == 1 and main_cov.get("root"):
                env["SHRINE_BODY3D"] = str(main_cov["root"])
            else:
                env.pop("SHRINE_BODY3D", None)
            r = subprocess.run([PY, str(REPO / "src/03_features.py"), "--no-stamp"], cwd=str(REPO),
                               env=env, capture_output=True, text=True, timeout=3600)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            a = json.loads(NUMBERS.read_text())["features"]
            b = json.loads((tmp_out / "numbers.json").read_text())["features"]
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
        text = (REPO / "src/03_features.py").read_text()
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



if __name__ == "__main__":
    unittest.main(verbosity=2)
