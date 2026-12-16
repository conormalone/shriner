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


if __name__ == "__main__":
    unittest.main(verbosity=2)
