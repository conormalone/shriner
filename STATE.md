# STATE — Shrine Bowl project (coupled-HMM edition)

Last updated: 2026-12-15 22:20 (Main)

## Phase

Phase 0 — canonicalize + audit (00_canonicalize.py, 01_audit.py). In progress.

## Done

- 2026-12-15 22:08 — repo cloned: `github.com/conormalone/shriner` → `~/pose-project` (= `~/.openclaw/workspace/shriner`).
- 2026-12-15 22:11 — raw data symlinked: `~/data/shrine` → `/mnt/project_data/pose26`.
- 2026-12-15 22:15 — `TASK.md` (Conor's brief, verbatim) written; `DATA_NOTES.md` started.
- 2026-12-15 22:20 — venv on USB (`/mnt/project_data/shrine_venv`).

## Key facts about the data as supplied

- **One day only: 2026-01-25.** 3 periods (east pp, east run pods, west 1on1), 86 reps, 143 clips (A 89 / B 54). Cameras EZ / EZ2 only.
- The metadata CSVs list all five years (1,034 reps / 1,735 clips), but pose/masks only exist for 2026-01-25.
- **No `videos/` and no `body3d/` in the zip** (README describes both). Present: `pose2d/`, `pose2d_full/`, `pose3d/`, `masks/` (field_lines, jersey_numbers, end_zone), charting/grades/jerseys/reps/clips.
- Labels on the day: `charting.csv` outcome (positive / neutral / negative, per side) covers 86/86 reps; `grades.csv` has **zero** rows from 2026-01-25 (its rows are 2022 and one 2025 rep).
- `pose3d` is per-player, pelvis-relative, metres, camera axes, standard-size body (README: not for distances or body size). `pose2d` is pixels from top-left; `score` not 0–1 (≈2+ confident).
- 2026 charting includes multiple charted players per side on some reps (run pods); `jerseys.csv` gives the numbers of the two pose-tracked players (53/286 day rows blank).

## Decisions (see `DATA_NOTES.md` for full entries)

- D1 data path = symlink (above); D2 project path = repo; D3 venv on USB; D4 artifacts on USB via symlink.
- D5 single-day data → leave-one-year-out folds impossible; substitute = player-disjoint grouped folds (asked Conor).
- D6 geometry: 3D pose is pelvis-relative per player; cross-player distances need a shared frame → use 2D pixel space + field-line-derived scale (asked Conor).
- D7 primary label = charting outcome for the pose-tracked player(s) (asked Conor).

## Next

- PM phase 0: write 00_canonicalize.py + 01_audit.py, run on the day, commit, report audit numbers.
- Then Phase 1: 02_preprocess.py.
