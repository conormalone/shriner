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
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
