# STATE — Shrine Bowl project (coupled-HMM edition)

Last updated: 2026-12-21 (PM, D37 committed + body3d path reconciled; Phase 4 spec written)

## Phase

- **Population cycle (D37, 2026-12-18) — analysis population = clip-level set A only.**
  Conor: "Restrict to just A please" (15:48 GMT). Spec `POPULATION_A_SPEC.md`; rule in
  `src/analysis_population.py` (single source of truth); 01/02/03/04 load it, `01` writes the
  top-level `numbers.json["population"]` block and 02/03/04 rewrite it identically (02 also
  `qc_report.json["population"]`). Canonical tables and the audit stay all-sets (A-vs-B comparison
  kept, plus an "Analysis population (decision 2026-12-18)" section); every analytic artefact is
  A-only. Counts: clips 89/143, reps 59/86 (50 A-only + 9 mixed, 27 B-only out), labelled OL
  48/57, DL 41/57; per period 33/21/0, 14/11/16, 42/27/11. Cutoffs recomputed on A-only: 2D
  1.597656 (was 1.386719), 3D 0.153137 (was 0.085495), smoothing still 12 Hz; the drop rule now
  flags 0/53 evaluated reps (was 7/78). Outputs: feature rows 4,390 (was 6,298), n3d Q1 rows 318
  (was 468), b3d rows 6 (unchanged), 288 thresholds, 72 curves, 9 robustness variants.
  `outputs/numbers.json` sha256 `8b07711ae07bf3f6c477f5e0cf927128bca7184443ccf5ee70746c50fe0e865b`.
  Tests: **81/81** (72 before + 9 new: `TestAnalysisPopulation`), incl. the 6-period/1-period
  e2e synthetic gate (audit sees all clips, 02–04 see A only). Notebooks 01–04 print the
  POPULATION block. Commit: this cycle (see git log). Body3d root path reconciled 2026-12-21: the mount moved /mnt/project_data/ -> /mnt/projectdata/, so the recorded body3d root in numbers.json (features + q1_baseline) and q1_baseline.md was regenerated to /mnt/projectdata/body3d_sample; only that path string and the candidate list changed, the parquet artefacts are byte-identical. sha256 above is post-reconciliation.
- Phase 0 — canonicalize + audit — **DONE** (commit `ab98524`); re-run unchanged in the D37 cycle
  (audit covers both sets; `numbers.json["audit"]` byte-identical).
- Phase 1 — preprocess (`02`) — **DONE** (commit `cbab104`; 31/31 tests OK).
- Phase 2 — features (`03`) — **DONE** (2026-12-16, commit on master this cycle; **43/43 tests OK**,
  463 s incl. the 03 determinism rerun). Outputs `artifacts/features.parquet` (6,298 rows × 55 cols),
  `artifacts/outcomes.parquet` (1 row), `outputs/numbers.json["features"]`, `feature_definitions.md`,
  `outputs/contact_check_plot.png`, D20 notebook `notebooks/03_phase2_features.ipynb`.
- Phase 3 — Q1 static contact baseline (`04`) — **DONE** (2026-12-17, commit `b45c942`; **55/55 tests OK**, 897 s incl. the 04 determinism rerun; see Phase 3 facts below).
  `analysis_plan.md` (pre-registered, unchanged), `PHASE3_SPEC.md`, `src/04_q1_baseline.py`,
  `artifacts/q1_rows_b3d.parquet` (6 rows), `artifacts/q1_rows_n3d.parquet` (468 rows),
  `outputs/q1_thresholds.csv` (288 rows), `outputs/q1_curves.parquet` (72 curves × 201 points),
  `outputs/q1_baseline.md`, `outputs/q1_baseline_primary.png` (b3d), `outputs/q1_baseline_proxy.png`
  (n3d), `outputs/numbers.json["q1_baseline"]`, D20 notebook
  `notebooks/04_phase3_q1_baseline.ipynb`, `TestPhase3` (12 tests).
- **Next: Phase 4 (step 4) / step 5 coupled model** — Q1 is the static contact baseline the coupled
  model must beat out of sample (TASK.md step 5). Phase 4 STARTED this cycle: `PHASE4_SPEC.md`,
  `src/05_single_hmm.py`, `src/06_chmm.py`, planted-coupling recovery (green), `TestPlantedCoupling`
  + `TestPhase4` (85/85 tests). Next: run the full single-chain/coupled fits on the A-only data
  (`state_dictionary.csv` + model comparison), then step 5.


## Standing rule — notebook paths (D33, Conor 2026-12-17 16:56 GMT)

- **Every notebook in `notebooks/` carries one path cell at the top with explicit variables, each
  marked `your path/variable here`. No notebook searches the machine for the data** (no candidate
  lists, no env-var fallback in a notebook). Binding on all future PMs: new notebooks are written
  this way from the start.
- Variables: `repo` (folder holding `src/` and `analysis_plan.md`), `raw` (folder holding
  `keypoints.csv` and `joints3d.csv`), `art` (default `repo/artifacts`), `out` (default
  `repo/outputs`) and, where body3d is used, `body3d_root` (folder of `<clip_id>.npz`, `None` if
  none). The cell prints every value it was given and the existence of every required file, then
  raises naming the variable that is wrong.
- The scripts still read `SHRINE_*` env vars; the notebook run cell passes its path variables to
  the script through them, so `src/` is unchanged.
- Enforced by `TestPhase3.test_notebooks_explicit_paths` (globs every `notebooks/*.ipynb`).
- **On Conor's laptop:** `artifacts/` is gitignored, so a fresh clone has no Phase 0-2 artifacts.
  Run `01` → `02` → `03` once (each with its path cell filled), then `04`. If the artifacts are
  already on his machine, `04` alone is the notebook that produces the Q1 baseline.

## Done

- 2026-12-15 22:08 — repo cloned: `github.com/conormalone/shriner` → `~/pose-project` (= `~/.openclaw/workspace/shriner`).
- 2026-12-15 22:11 — raw data symlinked: `~/data/shrine` → `/mnt/project_data/pose26`.
- 2026-12-15 22:15 — `TASK.md` (Conor's brief, verbatim) written; `DATA_NOTES.md` started.
- 2026-12-15 22:20 — venv on USB (`/mnt/project_data/shrine_venv`).
- 2026-12-15 22:38 — Conor answered Q2: leave-one-year-out folds exactly as briefed (D12).
- 2026-12-15 22:49 — Conor: body3d exists, will supply tomorrow (D18); laptop/notebook-first deliverable (D20).
- 2026-12-16 00:56 — Phase 0 built: `src/00_canonicalize.py`, `src/01_audit.py`, `tests/test_checks.py`
  (21 tests OK), `run_all.sh`; canonical Parquet in `artifacts/`, `outputs/numbers.json`,
  `outputs/audit_report.md`. PM review + validation passed; committed `ab98524`.
- 2026-12-16 02:45 — Phase 1 built by the previous PM (run 7f01023f): `src/02_preprocess.py`,
  `PHASE1_SPEC.md`, 10 new tests, `run_all.sh`; wrote `artifacts/clean_trajectories.parquet` (126 MB)
  and `artifacts/qc_report.json`, merged `preprocess` into `outputs/numbers.json`. **That PM died
  before committing** — nothing reached git and STATE/DATA_NOTES were not updated.
- 2026-12-16 — Phase 1 recovered by PM: inspected code + artifacts against `PHASE1_SPEC.md`, ran
  `tests/test_checks.py` **31/31 OK (378 s)** including the 02 determinism rerun, added the missing
  D20 notebooks (Phase 0 + Phase 1, D25), updated STATE/DATA_NOTES/README, committed + pushed.
- 2026-12-16 17:44 — body3d sample arrived and staged at `/mnt/project_data/body3d_sample` (D24).
- 2026-12-16 19:04–22:15 — Phase 2 built by PM run `4f7a235b`: `PHASE2_SPEC.md`, `src/03_features.py`,
  `notebooks/03_phase2_features.ipynb`, `feature_definitions.md`, `TestPhase2` (10 tests), `run_all.sh`.
  **That PM died without a verdict** — the work was left uncommitted in the tree, STATE/DATA_NOTES
  not updated (same failure mode as Phase 1).
- 2026-12-16 23:00 — Phase 2 recovered by PM: inspected code + artifacts against `PHASE2_SPEC.md`,
  ran `tests/test_checks.py` **43/43 OK (463 s)** incl. the 02 and 03 determinism reruns, ran notebook
  03's code cells end-to-end (DONE, 78.5 s, peak RSS 711 MB, outputs content-identical except the
  timestamp), updated STATE/DATA_NOTES/README, committed + pushed (3caa279: Phase 3 spec + plan).
- 2026-12-17 — Phase 3 built by the previous PM run (only Part A landed: `src/04_q1_baseline.py`, the
  outputs on disk, `numbers.json["q1_baseline"]` merged, no tests / notebook / robustness / docs /
  commit), then finished by PM: implemented the missing **robustness** variant recomputation
  (9 variants, `recompute_rows` entry point), applied the analysis plan's direction rule to the
  hinge (D29.2 deviation), added the flat-curve `note` + "Reported caveats" section (D31),
  `TestPhase3` (12 tests), notebook 04, STATE/DATA_NOTES/README, `run_all.sh`; committed + pushed
  (`b45c942`). Notebook 04 run end-to-end: `DONE — Phase 3 complete`.

- 2026-12-17 16:56 (Conor) — **notebook path rule (D33)**: every notebook now has an explicit path
  cell with `your path/variable here` and no auto-discovery (notebooks 01-04); `TestPhase3.
  test_notebooks_explicit_paths` added; README/STATE/DATA_NOTES updated. Tests **56/56 OK (884.7 s)**;
  the four config cells executed on this machine resolve the same `repo`/`raw`/`art`/`out`/
  `body3d_root` as before, and unedited placeholders raise `FileNotFoundError` naming each variable.
  No script, analysis input or output changed.

## Phase 3 facts (from `outputs/numbers.json["q1_baseline"]`, Pi run, 1 body3d clip)

**These are the D28 all-sets facts (143 clips / 86 reps) and are superseded by the D37 population
cycle — see "Analysis population facts" below for the current numbers.**

- **Inputs:** clips 143, reps 86, feature rows 6,298 (bins 0/2/5: 684 rows, 114 clips), years [2026]
  → one fold, no held-out year (D12); labelled reps OL 57/86, DL 57/86; label mapping
  PROVISIONAL_P1_v1. body3d root `/mnt/project_data/body3d_sample`: **1/143 clips** (the Pi has
  one clip); Conor's laptop has all of body3d (D26).
- **Analysis rows:** b3d **6** rows (6 groups, 0 dropped: 1 clip × 2 roles × 3 times); n3d **468**
  rows (468 groups, 0 dropped). Per role/time cell: b3d 1 row (1 clip), n3d 78 rows (114 clip
  rows, 25 OL / 24 DL players), n_events 26 OL / 19 DL at every time.
- **Models:** 48 cells (2 blocks × 2 roles × 3 times × 4 headline predictors) × 6 threshold models
  = 288 CSV rows. b3d: every model `not_estimable` (n_rows = 1, no label) — reported, never faked.
  n3d hinge: 5/24 unadjusted and 7/24 adjusted `ok`, 4+4 `no_saturation`, 15+13
  `not_applicable_direction` (D29.2), 0 not estimable in the n3d block (n_rows 30–54 per cell).
  n3d marginal-gain: 10/24 unadjusted `ok` with CI.
- **Headline n3d enough values (unadjusted marginal-gain, time_bin 0 = contact):**
  OL wrist_elev −1.103997 CI [−1.104, −0.217] (n_rows 54, 26 events); OL elbow 90.623045
  CI [87.389, 98.720] (54, 26); DL wrist_elev −1.022127 CI [−1.022, −0.516] (52, 19); DL knee
  `not_reached`; OL and DL trunk_lean `not_applicable_direction` at contact. The exact per-cell
  status, enough and reason for all 48 cells are in `outputs/q1_thresholds.csv`.
- **Compensation:** interaction LRT reported per cell with n_rows/n_events (n3d n_rows 52–54);
  good-low vs bad-low 2×2 with player-clustered CI; b3d folding split available only for the one
  b3d clip (n=1 → not estimable), n3d folding split `applicable: false`.
- **Within-player:** per cell, e.g. n3d DL contact trunk_lean: 12 players, 28 rows, 12 events, 12
  players with variation, 18 rows excluded (no player_id).
- **Robustness:** 9 variants recomputed from source (`base`, `smoothing_8hz`, `smoothing_16hz`,
  `anchor_pose_dq025`, `anchor_pose_dq10`, `norm_alt`, `hand_centroid`, `jitter_noise` 10 reps,
  `drop_flag_excluded`); n3d records `applicable: false` for the 4 b3d-only variants. `base`
  reproduces the stored rows (≤1e-5). d_q05 0.37207 (= 03's d), d_q0.025 0.256224 (pose anchor 0/1),
  d_q0.10 0.601386 (1/1); J_b3d 0.020240 → sigma 0.008263; J_n3d 0.003120 → sigma 0.001274;
  drop_flag_excluded removed 0 b3d / 42 n3d rows (7 flagged reps × 3 × 2).
- **Validation:** label AUC (raw x + in-sample spline) and clip-level Spearman vs the objective
  outcomes, per cell with n and reason; analyst grades unavailable on this release (D8).
- **Reported caveats:** 4/20 marginal `ok` rows have a percentile CI excluding the point; 6/20 are
  flat-curve left-edge thresholds (gain_max < 0.01 per step) — noted in the model dict and in
  `q1_baseline.md` (D31).
- **Runtime:** 400.8 s, peak RSS 720 MB (170 s fitting + 225 s robustness). Tests incl. 04
  determinism rerun; notebook 04 runs end-to-end (`DONE — Phase 3 complete`).

## Analysis population facts (D37, Pi run 2026-12-18, set A clips only)

- **Declaration** (`outputs/numbers.json["population"]`, `qc_report.json["population"]`): id
  `set_A_clips`, level `clip`, set `A`, rule quoted in every report.
- **Population:** clips 89/143 (A 89 / B 54; excluded 54); reps 59/86 (excluded 27: 50 A-only +
  9 mixed + 27 B-only), mixed reps kept with their B clip dropped 9 (9 B clips). Labelled reps OL
  48/59 (57/86 all, 9 dropped), DL 41/59 (57/86 all, 16 dropped); 37 reps with both labels. Clips
  with `contact_frame` 75/114; reps with a contact clip 53/78. Per period (clips A/all, reps in/all,
  reps out, labelled OL in, labelled DL in): `_pp` 33/33, 21/21, 0, 21, 17; `_run_pods` 14/46,
  11/27, 16, 4, 7; `_west_1on1_ol_vs_dl` 42/64, 27/38, 11, 23, 17.
- **Phase 1 (A-only, `artifacts/qc_report.json`):** clean trajectories 2,639,042 rows (2D 1,238,734
  + 3D 1,400,308; no rows deleted); confidence cutoffs 2D **1.597656**, 3D **0.153137** (recomputed
  on A-only; were 1.386719 / 0.085495); contact-window wrist pass at cutoff 2D 0.9601, 3D 0.9498
  (at 0.65: 2D 1.0000, 3D 0.3549); 2D interpolation 14,543 of 1,238,734 frames (1.174%); drop rule
  `2d_wrist_contact_missing_gt_30pct`: 106 rep×role pairs over 53 reps evaluated, **0 breaches, 0
  reps dropped** (was 7/78) → `drop_2d_wrist_contact` is False everywhere; bone length unchanged in
  kind (2D 702/712 series fire, 3D 0/712); smoothing cutoff still **12 Hz** (table recomputed on
  A-only: 8 Hz fails 2D 0.9219, 12 Hz 2D 0.9789 / 3D 0.9386 passes, n_series 300 each source),
  lookahead 0.0667 s, margin 0.3333 s.
- **Phase 2 (A-only):** features **4,390 rows** (was 6,298) from 75 anchored clips (0 empty
  windows); b3d coverage **1/89** clips (set A only; 46 rows = 1.05%), n3d block finite on
  98.9–99.4 % of rows; `d` 0.37207 m unchanged (the one body3d clip is set A); `sep_threshold_m`
  1.875469 unchanged; outcomes 1 row; identity check unchanged.
- **Phase 3 Q1 (A-only):** b3d rows 6 (1 clip × 2 roles × 3 times) — every b3d model still
  `not_estimable` (n_rows = 1); n3d rows **318** (was 468); 288 threshold rows, 72 curves × 201 pts,
  9 robustness variants. Coverage per role/time cell: n3d 53 rows, n_events OL 21 / DL 16,
  n_clips 75, n_players 22. n3d statuses: hinge `ok` 5/24 unadjusted and 7/24 adjusted (unchanged),
  `no_saturation` 1 + 4, `not_applicable_direction` 18 + 13; marginal-gain `ok` **7/24** unadjusted
  (was 10/24) and **8/24** adjusted (was 10/24), `not_reached` 5 + 5, `not_applicable_direction`
  12 + 11. Headline n3d contact (unadjusted marginal-gain): OL wrist_elev enough −0.801990 CI
  [−1.103987, −0.243529], OL elbow enough 91.371683 CI [91.237993, 97.953289], DL wrist_elev
  −0.713433 CI [−1.022127, −0.357033], DL knee `not_reached`, OL/DL trunk_lean
  `not_applicable_direction` at contact. (All-sets run for comparison: OL wrist_elev −1.103997 CI
  [−1.104, −0.217], OL elbow 90.623045 CI [87.389, 98.720], DL wrist_elev −1.022127 CI
  [−1.022, −0.516].)
  Robustness: `base` reproduces the stored rows; `drop_flag_excluded` removes **0** rows (was 42);
  d_q05 0.37207, d_q0.025 0.256224, d_q0.10 0.601386; J_b3d 0.020240, J_n3d 0.003120.
  Runtime 04: 289 s (was 401 s), peak RSS 663 MB; 03: 35 s; 02: 130 s; 01: 58 s.
- **What changed because of the population:** every denominator; the two confidence cutoffs; the
  drop rule outcome (0 vs 7 reps); feature rows 6,298 → 4,390; n3d Q1 rows 468 → 318; marginal-gain
  `ok` cells 20 → 15; `drop_flag_excluded` 42 → 0 rows; b3d coverage 1/143 → 1/89; the set-B
  "how much do errors change the result" angle is dropped (D37).
- **Tests:** 80 tests (72 before + 8: `TestAnalysisPopulation`); full suite includes 00/01/02/03/04
  determinism reruns and the 6-period/1-period e2e synthetic gate (audit all clips, 02–04 A only).
- **Next:** Phase 4 / step 5 coupled model — unchanged (Q1 is still the static baseline to beat).

## Phase 2 facts (from `outputs/numbers.json["features"]`, Pi run)

- **Contact anchor:** 114/143 clips metadata (`clips.contact_frame`), 0 pose_body3d, 29/143 none
  (no bin rows); by set A 75/89, B 39/54. `d` = **0.37207 m** (5th pct of pooled 4-wrist
  wrist-to-opponent-torso-segment distance, 287 finite frames, 1 body3d clip); pose detector
  detected 1/1 body3d clip; vs supplied: pose **+8 frames later**, within 5 frames 0/1, within 15 1/1.
  `[CHECK]` (n=1 diagnostic on the fixture only).
- **Window/bins:** 114/143 clips with bins, 0 empty windows; **6,298 rows**, 3,149 distinct clip×bin,
  bins per clip 9/29/34 (min/median/max), bin index −3 … 30, frames per bin 1/6/6 — no minimum-frames
  gate (1-frame bins kept). `n_bins_by_index` recorded.
- **body3d coverage on this Pi: 1/143 clips** (A 1/89, B 0/54; 1/86 reps; 46/6,298 rows = 0.73 %),
  root `/mnt/project_data/body3d_sample`, keypoint names from `keypoints(1).csv`. `b3d_*` (22 cols)
  finite 44–46/6,298 rows; `n3d_*` (16 cols) finite 98.9–99.4 % of rows (all clips, pose3d smoothed).
  Conor's laptop has all of body3d (D26) → b3d coverage is expected to be much higher there; the
  script reports it per clip, never assumes it.
- **Smoothing (body3d):** 12 Hz (from `qc_report.json`), 420 series (1 clip × 2 players × 70 kp × 3 coords),
  0 skipped short. Identity check: 1 clip, 2,870 point-frames, median px error direct **13.24** vs
  swapped **467.05**, direct closer in 1/1 clip (diagnostic only).
- **Objective outcomes:** 1 clip (body3d + anchor + non-empty window); 0 degenerate axis;
  `sep_threshold_m` = **1.875469** (q75 of pooled separation over 130 window frames);
  `pair_displacement_m` 0.151 m, `rusher_passing_m` 1.375 m (passed 1/1), `time_to_separation_s`
  0.984 s (censored 0/1). Agreement with grades **not estimable** (n=1, one class) — reported with
  reason, not tuned.
- **No z-scoring in 03**; raw unscaled features only; all floats rounded 6 dp in `numbers.json`.
- **Runtime:** 78.5 s, peak RSS 711 MB on the Pi (1 body3d clip). Notebook 03 runs end-to-end:
  `DONE — Phase 2 complete`.

## Phase 1 facts (from `artifacts/qc_report.json`)

- Output: `artifacts/clean_trajectories.parquet` — 4,032,994 rows (2D 1,893,038 + 3D 2,139,956),
  **no rows deleted**, 286 row groups, `drop_2d_wrist_contact` flags the 7 dropped reps.
- Confidence cutoff = 1st percentile of finite conf: **2D 1.386719**, **3D 0.085495** (computed at
  runtime; spec's "expected 2D ≈1.206" was an estimate — computed value stands, see D23).
- Contact-window wrist confidence pass: 2D 0.9727 at cutoff vs 0.9980 at 0.65; **3D 0.9784 at cutoff
  vs 0.3231 at 0.65** — a fixed 0.65 would delete ~68% of 3D contact-window wrist rows.
- Gap fill ≤3 frames between observed frames: 2D 28,100 rows (1.484%), 3D 6,512 (0.304%).
  `flag==2` frames in 2D: 51,019 — refilled 28,088, lost 22,931.
- Drop rule `2d_wrist_contact_missing_gt_30pct`: 156 rep×role pairs over 78 reps with a contact clip;
  7 breaches (OL 4, DL 3); **7/78 reps dropped (8.97%)**; 8 reps have no contact (not evaluated,
  not dropped).
- Bone length: 2D 1,115/1,144 series fire (projection-dominated); 3D 0/1,144 (rigid by construction).
  `applied_as_gate=false`, `informative=false` both; nothing dropped on it.
- Smoothing: Butterworth order 4 zero-phase, cutoffs tested [8, 12, 16]; median contact-window wrist
  retention 8 Hz 0.927/0.891, 12 Hz 0.985/0.932, 16 Hz 0.986/0.948 (2D/3D) → **12 Hz chosen**
  (lowest passing the 0.95 / 0.90 floors).
- Lookahead **0.0667 s** (4 frames @ 59.9401 fps) → `early_window_margin_s` 0.3333 s; step-5 early
  window stays at contact + 0.4 s.
- Coverage: contact-window wrist finite share 2D 0.9011 → 0.9568 after interpolation; 3D 0.9784 → 0.9943.
- `outputs/numbers.json` now has `meta`, `label_mapping`, `audit`, `preprocess`.

## Key facts about the data as supplied

- **One day only: 2026-01-25.** 3 periods (east pp 21 reps, east run pods 27, west 1on1 38), 86 reps, 143 clips (A 89 / B 54), cameras EZ 72 / EZ2 71. 57 reps have 2 clips, 29 have 1.
- All years in metadata (1,034 reps / 1,735 clips); pose/masks only for 2026-01-25.
- **No `videos/` or `body3d/` in the zip** (body3d: sample arrived 2026-12-16, D24). Present: `pose2d`,
  `pose2d_full`, `pose3d`, `masks` (field_lines 143, end_zone 64, jersey_numbers 143).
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
- **body3d sample (D24):** one clip, `2026-01-25_west_1on1_ol_vs_dl_r037_EZ`, 287 frames; npz arrays
  `keypoints_3d (287,2,70,3)`, `keypoints_2d`, `camera_t (287,2,3)`, `focal_length (287,2)`, `shape`,
  `scale`, `body_pose`, `hand_pose`, `frame`; mesh `(287,2,18439,3)` float16 in `<clip>_mesh.npy`
  (63.5 MB), `faces.npy` (36,874,3), 70 keypoint names in `keypoints(1).csv`. Staged at
  `/mnt/project_data/body3d_sample`; zip kept. **USB free: 4.7 GB; a full day ≈ 9 GB** (143 clips).
- Phase 1 drops 7/78 evaluated reps (8.97%) on 2D wrist contact-window missingness >30%.

## Decisions (see `DATA_NOTES.md`)

- D1–D4 setup; D5 one day of pose; D6 missing videos/body3d; D7 label = charting; D8 grades unusable; D9 superseded; D10 clips-as-sequences; D11 identity problem.
- D12 (Conor): leave-one-year-out folds exactly as briefed; handle one-year degeneration without failing.
- D13 identity resolution; D14 label mapping PROVISIONAL_P1_v1; D15 long-table jersey/order; D16 3D pelvis origin_zero; D17 vertical axis + usable definition; D18 geometry feasibility/body3d pending (update: sample received 2026-12-16); D19 swap proxy; D20 laptop/notebook-first; D21 bone-length check; D22 Phase 0 validation.
- D23 Phase 1 preprocessing result (cutoffs, drops, smoothing 12 Hz, lookahead); D24 body3d sample received + disk flag; D25 D20 notebooks for Phases 0–1 (gap closed); D26 geometry settled — body3d shared frame is the plan of record (Conor has all of body3d); D27 Phase 2 features result + Pi body3d coverage (1/143 clips); D28 Phase 3 Q1 result; D29 the six spec-silent rulings (incl. the hinge direction-rule deviation); D30 robustness variants (missing in the unfinished run, added by PM); D31 CI/point oddity checked (honest reporting, not a bug); D32 TestPhase3; **D33 standing rule — explicit notebook paths, `your path/variable here`, no auto-discovery**; D34 Windows-safe `resource` + `SHRINE_BODY3D=""`; D35 e2e synthetic gate + no hardcoded cardinalities; D36 UTF-8 contract + ASCII-locale gate; **D37 analysis population = clip-level set A only (2026-12-18)**.

## Open with Conor

- **P1 label mapping** (provisional `PROVISIONAL_P1_v1` in force; D14) — unchanged.
- **CHECK items from Phase 2** (reported, not blockers): camera-up vertical; foot-floor pad-level
  proxy; torso line = hip-mid→shoulder-mid; d rule = pooled 5th pct; rush axis; "passing" = pelvis
  crossing at window end; separation threshold = pooled q75; body3d single-camera metre scale is
  approximate (README guessed lens) → features use ratios/normalisation.
- **body3d on the laptop:** Conor's run should show much higher b3d coverage than the Pi's 1/143;
  the notebook reports it per clip. Absolute metre scale caveat stands.
- **Phase 3 [CHECK] items:** hinge/spline functional form; n3d trunk lean / wrist elevation as
  proxies for "low" and "hands inside"; step units for degree predictors (3.6° = 0.02×180°).
- **Q1 is in-sample and descriptive** (one year → one fold); the out-of-sample claim belongs to
  step 7.

## Next

- Phase 4: run `src/05_single_hmm.py` (K ∈ {3,4,5,6}, 20 restarts, sticky Dirichlet) →
  `outputs/state_dictionary.csv` + `numbers.json["single_hmm"]`; then `src/06_chmm.py` (custom numpy
  EM, planted-coupling recovery already green, uncoupled/one-way/fully-coupled comparison) →
  `numbers.json["chmm"]` + `state_cards.md`. State names are `[CHECK]` until Conor confirms.
- Then step 5 (evaluation, `07_evaluate.py`): filtered-state-posterior features, outcome models,
  transition hypotheses, out-of-sample comparison vs the Q1 static baseline.
- Keep the D12 fold handling: leave-one-year-out, no crash on one year.

## Gate rule — end-to-end synthetic run every cycle (D35, Conor 2026-12-18)

- **Every cycle runs the end-to-end synthetic pipeline test** (`TestEndToEndSyntheticPipeline` in
  `tests/test_checks.py`): `00 → 01 → 02 → 03 → 04` on synthetic raw data shaped like Conor's
  laptop data, with **6 periods** and with **1 period**, `resource` blocked (simulated Windows),
  temp `SHRINE_RAW`/`SHRINE_ARTIFACTS`/`SHRINE_OUTPUTS`. It must be green before a cycle is signed
  off. Reason: the 2026-12-18 laptop failures (`No module named 'resource'`; period-sized group
  `index 14 out of bounds for axis 0 with size 12`) would both have been caught by it.
- **No hardcoded cardinalities.** Period/day/set/role/camera/team/year counts and keypoint/joint
  counts are derived from the loaded data or metadata, never written as literals; a static test
  (`TestNoHardcodedCardinality`) guards the 143/86/114 group constants and `range(12)` / `// 6` /
  `% 3` patterns. Dataset-schema constants (23/26/133 keypoints, OL/DL roles) stay, with explicit
  error messages when absent.

## Encoding rule (D36, Conor 2026-12-18)

- **Every text file read/write passes `encoding="utf-8"`** (writers also `newline="\n"`; CSV
  writer `newline=""`). Never rely on the locale default — Windows is cp1252 and crashes on `∈`
  in the audit report. `TestEncodingSafety` statically bans `read_text`/`write_text`/`read_csv`/
  `to_csv`/`to_json`/`read_json`/text `open` without `encoding=`, and behaviourally runs the
  pipeline under a forced non-UTF-8 codec.
