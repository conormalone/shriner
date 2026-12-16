# STATE — Shrine Bowl project (coupled-HMM edition)

Last updated: 2026-12-16 01:00 (PM)

## Phase

Phase 0 — canonicalize + audit — **DONE** (commit pending push). Next: Phase 1 (02_preprocess.py).

## Done

- 2026-12-15 22:08 — repo cloned: `github.com/conormalone/shriner` → `~/pose-project` (= `~/.openclaw/workspace/shriner`).
- 2026-12-15 22:11 — raw data symlinked: `~/data/shrine` → `/mnt/project_data/pose26`.
- 2026-12-15 22:15 — `TASK.md` (Conor's brief, verbatim) written; `DATA_NOTES.md` started.
- 2026-12-15 22:20 — venv on USB (`/mnt/project_data/shrine_venv`).
- 2026-12-15 22:38 — Conor answered Q2: leave-one-year-out folds exactly as briefed (D12).
- 2026-12-15 22:49 — Conor: body3d exists, will supply tomorrow (D18); laptop/notebook-first deliverable (D20).
- 2026-12-16 00:56 — Phase 0 built by coder: `src/00_canonicalize.py`, `src/01_audit.py`, `tests/test_checks.py` (21 tests OK), `run_all.sh`; canonical Parquet in `artifacts/`, `outputs/numbers.json`, `outputs/audit_report.md`. PM review + validation passed.

## Key facts about the data as supplied

- **One day only: 2026-01-25.** 3 periods (east pp 21 reps, east run pods 27, west 1on1 38), 86 reps, 143 clips (A 89 / B 54), cameras EZ 72 / EZ2 71. 57 reps have 2 clips, 29 have 1.
- All years in metadata (1,034 reps / 1,735 clips); pose/masks only for 2026-01-25.
- **No `videos/` or `body3d/` in the zip** (body3d promised 2026-12-16, D18). Present: `pose2d`, `pose2d_full`, `pose3d`, `masks` (field_lines 143, end_zone 64, jersey_numbers 143).
- fps 59.9401 per clip, no frame gaps. Pose frames 41,153 total (median 288/clip).
- `contact_frame` 114/143 clips (79.7%), 78/86 reps; missing 29. `rep_start`/`rep_end` missing 1 each. No snap column. contact−rep_start median 28 frames (0.467 s).
- 2D = 23 body/feet keypoints, pixels from top-left (1280×720, y down), `score` median 4.30; cleaned track has `_flag` 0/1/2/3 = 1.809M / 9.6k / 51.0k / 23.2k. 2D-full = 133 keypoints (23 body, 68 face, 42 hands, 6 feet), raw only. 3D = 26 joints, metres, pelvis-relative, standard-size body, vertical axis **y** (head above feet, increases downward); 3D conf median 0.886.
- Wrist usable share in contact window (flag∈{0,1} & conf≥0.5): A OL 92.0%, A DL 94.5%, B OL 85.6%, B DL 82.6%. Every contact clip has some usable wrist obs.
- Bone lengths: 2D CV 0.31–0.42 (projection); 3D near-rigid (CV 0.012–0.014) — 3D check weakly informative.
- Jitter (median RMS second diff): 2D wrists 5.2 px, shoulders 2.3–2.4; 3D wrists 0.0148 m, shoulders 0.0067 m.
- Identity-swap proxy: 415 crossing frames in 113/143 clips; jump proxy fires 0 [CHECK, proxy only].
- Player IDs: 51 resolved (OL 27 / DL 24; East 28 / West 23); 53/286 clip jersey rows blank; 32 rep-role disagreements; resolved per role 60/86 OL, 61/86 DL.
- Labels: charting outcome 226 rows (positive 64 / neutral 36 / negative 45 / blank 81); binary defined OL 57/86, DL 57/86, both 44/86; win rates OL 0.456, DL 0.404. grades.csv 0/86 overlap.
- field_lines masks 143/143 clips, 94.9% of frames have a line → metric scale plausible, not fitted yet [CHECK].

## Decisions (see `DATA_NOTES.md`)

- D1–D4 setup; D5 one day of pose; D6 missing videos/body3d; D7 label = charting; D8 grades unusable; D9 superseded; D10 clips-as-sequences; D11 identity problem.
- D12 (Conor): leave-one-year-out folds exactly as briefed; handle one-year degeneration without failing.
- D13 identity resolution; D14 label mapping PROVISIONAL_P1_v1; D15 long-table jersey/order; D16 3D pelvis origin_zero; D17 vertical axis + usable definition; D18 geometry feasibility/body3d pending; D19 swap proxy; D20 laptop/notebook-first; D21 bone-length check.

## Open with Conor

- P1 label mapping (provisional in force); P3 geometry (body3d expected 2026-12-16 — may change the cross-player geometry plan).

## Next

- Phase 1: 02_preprocess.py — confidence cut from observed distribution, bone-length invariance check, gap fill ≤3 frames, never drop contact-window frames wholesale, Butterworth 8/12/16 Hz, outputs `artifacts/clean_trajectories.parquet`, `artifacts/qc_report.json`.
- Laptop path: add a self-contained, Windows-safe notebook for each phase (D20).
