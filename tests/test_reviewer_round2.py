#!/usr/bin/env python3
"""Reviewer round 2 unit tests for the Shrine Bowl pipeline (seed 42, no network).

Covers the new pure functions added in reviewer round 2:
  - build_player_disjoint_folds / build_leave_day_folds (07_evaluate.py)
  - the pooled matched-baseline weighted-mean math (10_timing_check.py)
  - the player-clustered Spearman permutation/bootstrap (08_scouting.py)
  - build_pose_grade_agreement (07_evaluate.py)
  - the min-reps flag / ranked bool in compute_scouting (08_scouting.py)

Run with plain python (`python tests/test_reviewer_round2.py`) or pytest.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    path = REPO / "src" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_test"), str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F07 = _load("07_evaluate.py")
F08 = _load("08_scouting.py")
F10 = _load("10_timing_check.py")


class TestPlayerDisjointAndLeaveDayFolds(unittest.TestCase):
    def test_player_disjoint_folds_counts_and_disjointness(self):
        rows = []
        rid = 0
        # 6 players x 3 reps each = 18 reps, one year
        for p in range(6):
            for k in range(3):
                rows.append({"rep_id": f"r{rid}", "year": 2026,
                             "player_id_offense": f"P{p}", "player_id_defense": f"D{p}"})
                rid += 1
        reps = pd.DataFrame(rows)
        folds, report = F07.build_player_disjoint_folds(reps)
        self.assertEqual(report["n_groups"], 6)
        self.assertEqual(report["n_folds"], 5)
        self.assertEqual(sum(len(f) for f in folds), len(reps))
        # no OL player appears in both train and val of any fold
        rep_pid = {r["rep_id"]: r["player_id_offense"] for r in rows}
        for val_ids in folds:
            val = set(val_ids)
            train = {rid for f in folds if f is not val_ids for rid in f}
            val_players = {rep_pid[r] for r in val}
            train_players = {rep_pid[r] for r in train}
            self.assertTrue(val_players.isdisjoint(train_players))

    def test_player_disjoint_folds_thin_single_group(self):
        reps = pd.DataFrame({
            "rep_id": ["r1", "r2"],
            "year": [2026, 2026],
            "player_id_offense": ["P", "P"],
            "player_id_defense": ["D", "D"],
        })
        folds, report = F07.build_player_disjoint_folds(reps)
        self.assertEqual(report["n_groups"], 1)
        self.assertEqual(report["n_folds"], 1)
        self.assertEqual(folds, [["r1", "r2"]])

    def test_leave_day_folds(self):
        reps = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3", "r4"],
            "year": [2026, 2026, 2026, 2026],
            "date": ["2026-01-25", "2026-01-25", "2026-01-26", "2026-01-26"],
        })
        folds, report = F07.build_leave_day_folds(reps)
        self.assertEqual(report["n_days"], 2)
        self.assertEqual(sorted(report["days"]), ["2026-01-25", "2026-01-26"])
        by_day = {d: sorted(f) for d, f in zip(report["days"], folds)}
        self.assertEqual(by_day["2026-01-25"], ["r1", "r2"])
        self.assertEqual(by_day["2026-01-26"], ["r3", "r4"])


class TestMatchedBaselineWeightedMean(unittest.TestCase):
    """The pooled matched baseline is a weighted mean over (stratum, DL source) cells."""

    @staticmethod
    def _clip(clip, ol_t, dl_t, ol_next, dl_next, t_ms=50.0):
        rows = []
        for role, s0, s1 in (("OL", ol_t, ol_next), ("DL", dl_t, dl_next)):
            rows.append({"clip_id": clip, "rep_id": f"r{clip}", "role": role,
                         "player_id": f"{role}{clip}", "year": 2026, "bin_index": 0,
                         "state": s0, "t_bin_start_ms": float(t_ms)})
            rows.append({"clip_id": clip, "rep_id": f"r{clip}", "role": role,
                         "player_id": f"{role}{clip}", "year": 2026, "bin_index": 1,
                         "state": s1, "t_bin_start_ms": float(t_ms + 100)})
        return rows

    def test_weighted_mean_point_estimate(self):
        rows = []
        c = 0
        # cell (stratum[0,100), dl_t=0): 2 coiled, 2 non-coiled; baseline patient = 2/4 = 0.5
        rows += self._clip(c, 2, 0, 0, 1); c += 1   # coiled -> patient
        rows += self._clip(c, 2, 0, 0, 0); c += 1   # coiled -> active
        rows += self._clip(c, 0, 0, 0, 1); c += 1   # non-coiled -> patient
        rows += self._clip(c, 0, 0, 0, 0); c += 1   # non-coiled -> active
        # cell (stratum[0,100), dl_t=1): 3 coiled, 1 non-coiled; baseline patient = 3/4 = 0.75
        rows += self._clip(c, 2, 1, 0, 1); c += 1   # coiled -> patient
        rows += self._clip(c, 2, 1, 0, 1); c += 1
        rows += self._clip(c, 2, 1, 0, 1); c += 1
        rows += self._clip(c, 0, 1, 0, 0); c += 1   # non-coiled -> active
        df = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            pq.write_table(pa.Table.from_pandas(df), Path(tmp) / "state_paths.parquet")
            block = F10.compute_timing_check(art_dir=Path(tmp), n_boot=30)
        matched = block["matched"]
        # (2*0.5 + 3*0.75) / (2 + 3) = 3.25 / 5 = 0.65
        self.assertAlmostEqual(matched["matched_baseline_patient"], 0.65, delta=1e-6)
        self.assertEqual(matched["matched_n_coiled"], 5)
        self.assertIsInstance(matched["matched_baseline_patient_ci"], list)
        self.assertEqual(len(matched["matched_baseline_patient_ci"]), 2)


class TestClusteredSpearman(unittest.TestCase):
    def _graded(self):
        rows = []
        rng = np.random.default_rng(42)
        rid = 0
        # 4 blockers, 5 reps each; time increases with win -> positive rho
        for p in range(4):
            for k in range(5):
                win = float(k % 2)
                mean_s = 0.5 + k * 0.4 + rng.normal(0, 0.02)
                rows.append({"mean_s": mean_s, "win_offense": win,
                             "year": 2026, "player_id_offense": f"P{p}"})
                rid += 1
        return rows

    def test_rho_stable_and_bounds(self):
        g = self._graded()
        out1 = F08._spearman_check_clustered(g)
        out2 = F08._spearman_check_clustered(g)
        self.assertTrue(out1["estimable"])
        self.assertIsNotNone(out1["rho"])
        self.assertEqual(out1["rho"], out2["rho"], "rho must be deterministic (seed 42)")
        self.assertGreaterEqual(out1["p_clustered"], 0.0)
        self.assertLessEqual(out1["p_clustered"], 1.0)
        self.assertLessEqual(out1["p_naive"], 1.0)
        if out1["ci_lo"] is not None and out1["ci_hi"] is not None:
            self.assertLessEqual(out1["ci_lo"], out1["ci_hi"])
        self.assertEqual(out1["n_reps"], len(g))
        self.assertEqual(out1["n_blockers"], 4)

    def test_single_class_and_thin(self):
        thin = [{"mean_s": 1.0, "win_offense": 1.0, "year": 2026, "player_id_offense": "P0"}]
        out = F08._spearman_check_clustered(thin)
        self.assertFalse(out["estimable"])
        self.assertIsNone(out["rho"])

        single = [{"mean_s": float(i), "win_offense": 1.0, "year": 2026,
                   "player_id_offense": f"P{i}"} for i in range(5)]
        out = F08._spearman_check_clustered(single)
        self.assertFalse(out["estimable"])
        self.assertIn("single outcome class", out["reason"])


class TestPoseGradeAgreement(unittest.TestCase):
    def test_agreement_and_contingency(self):
        pose_dl = {"r1": 1.0, "r2": 0.0, "r3": 1.0, "r4": 0.0}
        pose_ol = {k: 1.0 - v for k, v in pose_dl.items()}
        grade_dl = {"r1": 1.0, "r2": 0.0, "r3": 0.0, "r4": 1.0}
        grade_ol = {"r1": 1.0, "r2": 0.0, "r3": 1.0, "r4": 0.0}
        out = F07.build_pose_grade_agreement(pose_dl, pose_ol, grade_ol, grade_dl)
        self.assertEqual(out["agreement_dl"], 0.5)
        self.assertEqual(out["n_both_dl"], 4)
        self.assertEqual(out["agreement_ol"], 0.0)
        self.assertEqual(out["n_both_ol"], 4)
        self.assertEqual(out["contingency_dl"], {
            "pose_win_grade_win": 1,
            "pose_win_grade_loss": 1,
            "pose_loss_grade_win": 1,
            "pose_loss_grade_loss": 1,
        })

    def test_single_class_and_zero(self):
        out = F07.build_pose_grade_agreement({}, {}, {}, {})
        self.assertIsNone(out["agreement_dl"])
        self.assertEqual(out["n_both_dl"], 0)
        self.assertIsNone(out["agreement_ol"])
        self.assertEqual(out["n_both_ol"], 0)
        # single-class grade -> None agreement + n=0
        out = F07.build_pose_grade_agreement(
            {"r1": 1.0, "r2": 0.0}, {"r1": 0.0, "r2": 1.0},
            {"r1": 1.0, "r2": 1.0}, {"r1": 1.0, "r2": 1.0})
        self.assertIsNone(out["agreement_dl"])
        self.assertEqual(out["n_both_dl"], 0)


class TestMinRepsRankedFlag(unittest.TestCase):
    def test_ranked_bool_and_thin_players_unranked(self):
        oc = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3", "r4"],
            "time_to_separation_s": [1.0, 2.0, 0.5, 0.8],
            "separation_censored": [False, False, False, False],
            "sep_threshold_m": [1.5, 1.5, 1.5, 1.5],
        })
        reps = pd.DataFrame({
            "rep_id": ["r1", "r2", "r3", "r4"],
            "year": [2026, 2026, 2026, 2026],
            "player_id_offense": ["p1", "p2", "p2", "p3"],
            "win_offense": [0.0, 1.0, 1.0, 1.0],
        })
        with tempfile.TemporaryDirectory() as tmp:
            pq.write_table(pa.Table.from_pandas(oc), Path(tmp) / "outcomes.parquet")
            pq.write_table(pa.Table.from_pandas(reps), Path(tmp) / "reps.parquet")
            block = F08.compute_scouting(art_dir=Path(tmp))
        by_id = {p["player_id_offense"]: p for p in block["players"]}
        # p2 has 2 reps -> ranked; p1/p3 have 1 rep -> below min, unranked
        self.assertTrue(by_id["p2"]["ranked"])
        self.assertEqual(by_id["p2"]["rank"], 1)
        self.assertFalse(by_id["p1"]["ranked"])
        self.assertIsNone(by_id["p1"]["rank"])
        self.assertFalse(by_id["p3"]["ranked"])
        self.assertIsNone(by_id["p3"]["rank"])
        self.assertEqual(block["coverage"]["n_blockers_below_min_reps"], 2)
        self.assertEqual(block["meta"]["min_reps_per_blocker"], 2)
        self.assertAlmostEqual(block["meta"]["sep_threshold_m"], 1.5, delta=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
