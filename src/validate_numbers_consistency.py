#!/usr/bin/env python3
"""validate_numbers_consistency.py -- permanent consistency guard for numbers.json.

Fired inside notebook 09's build (src/09_build_submission.py). Cross-checks the
population and body3d blocks in numbers.json against the canonical artifacts on disk
(art_dir/clips.parquet, reps.parquet, features.parquet), using src/analysis_population.py
as the single source of truth for the population. Any mismatch raises ValueError with a
multi-line plain-English message naming both values and the remedy.

Only legitimate raises: missing required file, unreadable file, missing required column,
or a genuine data-integrity contradiction (this guard). A thin/zero result is never a
crash. A missing features.parquet only skips the has_body3d sub-check (logged), and
everything else still runs.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]

REMEDY = "drop the merged numbers.json and re-run 07"

# Columns read from each artifact (memory-light: only what the checks need; never
# pose2d/pose3d/clean_trajectories).
CLIPS_COLUMNS = ["clip_id", "rep_id", "set", "period", "year", "pose_first_frame",
                 "contact_frame"]
REPS_COLUMNS = ["rep_id", "period", "year", "win_offense", "win_defense"]
FEATURES_COLUMNS = ["clip_id", "has_body3d"]


def _load_population_module():
    """Import sibling analysis_population by file path (single source of truth)."""
    import importlib.util
    path = Path(__file__).resolve().parent / "analysis_population.py"
    spec = importlib.util.spec_from_file_location("analysis_population", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


analysis_population = _load_population_module()


def _read_required(art_dir: Path, name: str, columns: list):
    """Read only the named columns of art_dir/<name>.parquet; clear error if missing/partial."""
    path = Path(art_dir) / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path} (set SHRINE_ARTIFACTS)")
    try:
        return pq.read_table(str(path), columns=list(columns)).to_pandas()
    except Exception as exc:  # unreadable file or missing required column
        found = None
        try:
            found = pq.read_table(str(path)).column_names
        except Exception:
            found = None
        detail = f"cannot read required columns {list(columns)} from {path}: {exc}"
        if found is not None:
            detail += f"\nfound columns: {found}"
        raise ValueError(detail) from exc


def _year_from_key(key):
    """Leading 4-digit year from a by_period key ("YYYY-MM-DD_..."), else the whole key."""
    s = str(key)
    m = re.match(r"^(\d{4})", s)
    return int(m.group(1)) if m else s


def _year_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def _compare(problems: list, label: str, json_value, artifact_value) -> None:
    if json_value != artifact_value:
        problems.append(
            f"{label}: numbers.json says {json_value!r} but artifacts say {artifact_value!r}")


def validate(numbers: dict, art_dir: Path) -> None:
    """Cross-check numbers.json against the artifacts on disk; raise on any mismatch."""
    art_dir = Path(art_dir)
    problems = []

    # --- ground truth (single source of truth: src/analysis_population.py) ---
    clips = _read_required(art_dir, "clips", CLIPS_COLUMNS)
    reps = _read_required(art_dir, "reps", REPS_COLUMNS)
    pop = analysis_population.population_record(clips, reps)
    clips_pop, _ = analysis_population.filter_population(clips, reps)

    pop_block = numbers.get("population") or {}
    population_absent = not numbers.get("population")
    n_clips_all_json = pop_block.get("n_clips_all")
    n_reps_analysis_json = pop_block.get("n_reps_analysis")
    n_reps_all_json = pop_block.get("n_reps_all")

    # --- Check 1: population counts vs artifacts (skipped when the block is absent) ---
    if population_absent:
        print("[validate] note: numbers.json has no 'population' block; "
              "skipping population checks (1, 3a, 3b)", file=sys.stderr)
    else:
        _compare(problems, "population.n_clips_all", n_clips_all_json, pop["n_clips_all"])
        _compare(problems, "population.n_reps_analysis", n_reps_analysis_json,
                 pop["n_reps_analysis"])
        _compare(problems, "population.n_reps_all", n_reps_all_json, pop["n_reps_all"])

    # --- Check 2: body3d counts vs artifacts (skipped when the block is absent) ---
    body3d = (((numbers.get("q1_baseline") or {}).get("inputs") or {}).get("body3d") or {})
    if not body3d:
        print("[validate] note: q1_baseline.inputs.body3d block absent; "
              "skipping body3d check (2)", file=sys.stderr)
    else:
        _compare(problems, "q1_baseline.inputs.body3d.n_clips_total",
                 body3d.get("n_clips_total"), pop["n_clips_all"])
        features_path = Path(art_dir) / "features.parquet"
        if features_path.is_file():
            features = _read_required(art_dir, "features", FEATURES_COLUMNS)
            n_b3d_artifact = int(
                features.loc[features["has_body3d"].astype(bool), "clip_id"].nunique())
            _compare(problems, "q1_baseline.inputs.body3d.n_clips_with_body3d",
                     body3d.get("n_clips_with_body3d"), n_b3d_artifact)
        else:
            print(f"[validate] note: {features_path} not found; "
                  "skipping the has_body3d sub-check", file=sys.stderr)

    # --- Check 3a: population block internal consistency ---
    if not population_absent:
        by_period = pop_block.get("by_period")
        if isinstance(by_period, dict):
            sum_period = sum(int(p.get("n_clips_all") or 0)
                             for p in by_period.values() if isinstance(p, dict))
        else:
            sum_period = None
        if n_clips_all_json != sum_period:
            problems.append(
                f"population block internally inconsistent: n_clips_all={n_clips_all_json} "
                f"but by_period entries sum to {sum_period}")

    # --- Check 3b: year span vs disk ---
    if not population_absent:
        by_period = pop_block.get("by_period")
        years_by_period = (sorted({_year_from_key(k) for k in by_period})
                           if isinstance(by_period, dict) else [])
        years_disk = sorted({_year_int(y) for y in clips_pop["year"].unique()})
        if years_by_period != years_disk:
            problems.append(
                f"population by_period year span {years_by_period} differs from "
                f"artifacts/clips.parquet year span {years_disk}")

    if problems:
        lines = ["numbers.json consistency check FAILED:"]
        for p in problems:
            lines.append("  " + p)
        lines.append("")
        lines.append("Remedy: " + REMEDY)
        raise ValueError("\n".join(lines))


def main() -> None:
    art = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
    out = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))
    num_path = out / "numbers.json"
    if not num_path.is_file():
        raise FileNotFoundError(f"missing {num_path} (set SHRINE_OUTPUTS)")
    numbers = json.loads(num_path.read_text(encoding="utf-8"))
    validate(numbers, art)
    print("numbers.json consistency OK")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
