# DATA_NOTES — decisions, observations, open questions

Each decision gets an ID, a timestamp, who made it (Main or PM), the reason, and whether it is confirmed.

## Setup decisions (Main, 2026-12-15)

- **D1 — Data location.** `~/data/shrine` is a symlink to `/mnt/project_data/pose26` (USB). The zip arrived as `/mnt/project_data/data.zip`, was integrity-checked (`unzip -t` OK) and unpacked to `/mnt/project_data/pose26`. Raw data is read-only in practice: no script writes there. (The task's stated path `~/data/shrine/` did not exist; the data was in the zip Conor sent on 15 Dec at 21:56.)
- **D2 — Project location.** `~/pose-project` is a symlink to `/home/conormalone/.openclaw/workspace/shriner`, the clone of `github.com/conormalone/shriner` (Conor created the repo 15 Dec). All code, docs, outputs live there; git remote `origin` = SSH.
- **D3 — Python env.** venv at `/mnt/project_data/shrine_venv` (USB, because SD root has ~580 MB free). Not committed. Spec allows numpy, scipy, scikit-learn, statsmodels, matplotlib, pandas/pyarrow/duckdb for chunked Parquet. hmmlearn optional.
- **D4 — Artifacts location.** `artifacts/` in the repo is a symlink to `/mnt/project_data/shrine_artifacts/` (USB) and is gitignored. Small outputs (`outputs/`, `REPORT.md`, `submission/`) stay in the repo and are committed. Reason: intermediate Parquet can be large; SD is 92% full.
- **D5 — Only one day of pose exists in this release.** 2026-01-25: 3 periods (`2026-01-25_east_1on1_ol_vs_dl_pp`, `2026-01-25_east_1on1_ol_vs_dl_run_pods`, `2026-01-25_west_1on1_ol_vs_dl`), 86 reps, 143 clips (A 89 / B 54), cameras EZ and EZ2 only. `reps.csv`/`clips.csv` list five years (1,034 reps / 1,735 clips) but `pose2d/`, `pose2d_full/`, `pose3d/`, `masks/` exist only for that day. **All analysis therefore uses 2026-01-25 only**; anything requiring multi-year contrast is not estimable on this release.
- **D6 — Missing folders vs README.** The zip has no `videos/` and no `body3d/` (SAM 3D Body meshes, camera_t, focal_length). Analysis uses `pose2d` (and cleaned x/y in pose2d), `pose2d_full` (133 points), `pose3d` (NVIDIA, 26 joints?), and `masks`. Flagged to Conor 15 Dec.
- **D7 — Geometry.** README: NVIDIA `pose3d` is metres, relative to each player's own pelvis, along camera axes, with a standard-size body; it has no field position, no inter-player distance, no body size. Therefore: (a) within-player angles/orientation can come from 3D; (b) cross-player distances / opponent's body frame need a shared frame. Proposed: 2D pixel space (both players in the same image) with a per-clip metric scale from the field-line masks (painted marks at known spacing), NOT a projected shoulder-width normaliser (task forbids that). Logged as [CHECK] — awaiting Conor's preference / possible extra files.
- **D8 — Labels.** `grades.csv` (winner 1–5, two graders, plus rush move) has zero reps in common with 2026-01-25: its 201 rows are 2022-01-29 (120), 2022-01-30 (80), 2025-01-25 (1). `charting.csv` outcome (positive / neutral / negative, one row per charted player) covers 86/86 reps on the day (226 rows: 2 per rep plus extra OL in run pods; some rows blank outcome). Primary label for this release is therefore the charting outcome for the pose-tracked player(s), matched through side + jersey (`jerseys.csv`). Grades cannot be validated against on this release. Flagged to Conor.
- **D9 — Folds.** (Superseded interpretation, see D12.) Leave-one-year-out is impossible with pose on one day/year. Substitute proposed: player-disjoint grouped folds. Flagged to Conor 15 Dec.
- **D12 — Folds: Conor's answer (22:38, 15 Dec).** "just build it assuming there are full years." Implement the brief's fold scheme exactly as written: leave-one-year-out, player-disjoint assertion per fold, merge years if player IDs recur — NOT a player-grouped substitute. Code must handle the one-day sample without failing and report the degeneration plainly (one year in pose ⇒ a single fold with no held-out year; report n_folds=1 / not estimable, no crash). Confirmed: yes (Conor).
- **D10 — Clips.** Each rep has 1–2 clips (EZ/EZ2) — different camera views, not synchronised (README: align via rep_start_frame). Decision for canonicalisation: keep `clip_id` and `camera` in the canonical tables (as extra columns) and treat each clip as its own sequence; folds must keep clips of the same rep together (and player groups). Will be logged by PM when canonical schema is fixed.
- **D11 — Player identity.** No player-ID column exists. Identity = team + side + jersey (README: numbers repeat between East and West and between years). `jerseys.csv` has 286 day rows, 53 blank (jersey not read confidently); a rep's two clips may disagree. PM to decide how identity is assigned when blank (e.g. per-clip, carry-forward, or missing).

## Open questions put to Conor (15 Dec 22:12)

1. Label: use `charting.csv` outcome as the primary label for the 2026-01-25 release (grades unavailable)? Proposed yes.
2. Folds — **ANSWERED 22:38**: leave-one-year-out as written (D12).
3. Geometry: with no `body3d`/`camera_t`, 2D pixels + field-line scale for cross-player measures and 3D for within-player angles? Proposed yes.
4. Are the missing `videos/` and `body3d/` folders intentional for this release?

## Observations (data facts discovered during setup)

- 143 clips = 86 reps; 57 reps have 2 clips (EZ + EZ2), 29 have 1. (check counts in PM audit)
- `contact_frame` present for 114/143 clips, `NaN` for 29.
- Charting outcomes for the day: defense negative 19 / neutral 19 / positive 27; offense negative 26 / neutral 17 / positive 37 (row counts, includes blanks?).
- `pose2d` files: 35,388 rows for the west period; wide columns: `clip_id, frame, player, box_x1..y2`, 23 points with `_x/_y/_score`, then cleaned `_x_clean/_y_clean/_flag` per point.
- `pose3d` per period: same row count, joints listed in `joints3d.csv` (26 rows: pelvis + spine, head, clavicles, shoulders, elbows, wrists, hips, knees, ankles, foot, toe...), `<joint>_x/_y/_z/_conf` plus `pelvis_conf`.

## PM decisions — Phase 0 (2026-12-16)

- **D13 — Canonical identity resolution.** `team` = reps.team (East/West); `side` = pose `player` (offense/defense); `role` = OL/DL. Rep-level jersey: both clips agree → use; one non-blank → fill from it (`jersey_agree`=null, one reading only); both blank → NaN; the two clips disagree → rep-level NaN and no jersey label match (clip-level readings stay in the long tables). `player_id` = `{team}_{side}_{jersey}` (e.g. `east_offense_51`), NULL when jersey unresolved — never fabricated. Result: 60/86 OL and 61/86 DL reps resolved; 53/286 clip rows blank; 32 rep-role disagreements (OL 14, DL 18).
- **D14 — Label mapping `PROVISIONAL_P1_v1`.** Primary label = charting.csv outcome for the pose-tracked player, matched by rep+side+jersey; if jersey unresolved and the rep+side has exactly one charting row, use it (`unique_side`); otherwise unmatched (`none`). Binary win = 1 if `positive`, 0 if `neutral`/`negative`, null if blank/unmatched; 3-class outcome retained. Perspective = the charted player's own outcome. Funnel: OL 86→60 jersey→67 matched→57 outcome→57 binary; DL 86→61→77→57→57; both roles 44/86. Charting rows (226) include 81 blanks. Still awaiting Conor on P1 (grades unusable: 0/86 overlap, D8).
- **D15 — Long-table jersey/order.** pose2d/pose3d/pose2d_full carry the clip-level jersey reading (NaN where blank); `reps.parquet` carries rep-level resolved jersey/player_id; long-table `player_id` is rep-level (NULL when unresolved). Canonical row order: clip_id asc, player string asc (defense before offense), frame_idx asc, keypoint in keypoints.csv/joints3d.csv order. Deterministic (tested).
- **D16 — 3D pelvis.** Raw pose3d has only `pelvis_conf`, no pelvis x/y/z. Since the pose is pelvis-relative (README), the pelvis row is emitted at origin (0,0,0) with conf=`pelvis_conf`; recorded as `pelvis_handling: origin_zero`. Do not use the 3D pose for inter-player distance or body size.
- **D17 — Vertical axis and usable definition.** 3D vertical = **y**, head above feet, coordinate increases downward (median head−ankle −1.016 m; left-foot variance smallest on y 0.0124; head +0.380 m above pelvis). 2D pixel y also increases downward (nose above ankles 99.9%). "Usable" = 2D flag∈{0,1} & conf≥0.5; pose3d/pose2d_full: non-NaN & conf≥0.5 (no cleaning flag).
- **D18 — Geometry feasibility; body3d pending → RESOLVED 2026-12-16 (see D26).** Field-line masks exist for 143/143 clips (94.9% of frames have a line), end_zone 64 (all west), jersey_numbers 143 → a 2D pixel + field-line metric scale is plausible but NOT fitted in Phase 0 [CHECK]. Conor (22:49) says body3d exists and will be supplied 16 Dec — do not bake a 2D-only geometry design; keep ingest path open. **Update 2026-12-16: one-clip sample received and staged — see D24. Resolved by D26: Conor has all of body3d; body3d shared camera frame is the plan of record; the 2D + field-line fallback is a documented note only.**
- **D19 — Identity-swap audit is a proxy [CHECK].** No ground-truth identity. Jump >100 px/frame criterion fired 0 frames (uninformative); crossing proxy (x-order flip, midpoint distance <150 px) fired 415 frames in 113/143 clips (A 165/68 clips, B 250/45). Screening only.
- **D20 — Laptop-first deliverable (Conor, 22:38).** Deliverable must run on Conor's laptop: self-contained runnable notebook, Windows-safe (no POSIX-only probes), no arbitrary gates, provenance printed. `src/` + `run_all.sh` stay for reproducibility; the notebook is Conor's path.
- **D21 — Bone-length check.** 2D CV median 0.31–0.42 (perspective projection); 3D upper arm/forearm CV 0.012–0.014 (not exactly zero, standard-size body, weakly informative); torso 3D CV 0.046.
- **D22 — Phase 0 validation result (PM).** 7 canonical tables row counts match raw totals; `python tests/test_checks.py` 21/21 OK (113 s, includes determinism reruns); numbers.json valid JSON, no NaN/Inf; 00: 83 s / 400 MB RSS; 01: 58 s / 1.73 GB RSS.

## Conor's answers — 2026-12-15 22:38

- **Q2 (folds) — ANSWERED: "just build it assuming there are full years."** Implement the brief as written: leave-one-year-out folds, with the player-disjoint assertion and the "merge years when IDs recur" rule. Do NOT substitute player-grouped folds as the primary scheme. On the one-day sample the fold degenerates (a single year); the code must handle that without failing and say so plainly in the report (no arbitrary gate). Build so a full five-year drop of pose data runs unchanged.
- **Conor 2026-12-15 22:49 — body3d exists; he will supply it tomorrow.** Until it arrives: keep `body3d/` (SAM 3D Body keypoints, camera_t, focal_length) as the intended source for shared-frame 3D geometry; do not bake in a 2D-only geometry design. Audit should record what is present today and flag the gap, with the pipeline ready to ingest body3d when it lands.
- **Conor 2026-12-15 22:38 — "Build it to be finished on laptop."** The deliverable must run on Conor's laptop: notebook-first interface (a runnable, self-contained .ipynb; no CLI instructions for him), Windows-compatible (no POSIX-only calls, no POSIX-only memory probes), no arbitrary gates, provenance printed. The scripts in `src/` + `run_all.sh` remain for reproducibility, but Conor's path is the notebook. seed=42, same outputs.

## PM decisions — Phase 1 (2026-12-16, recovery run)

- **D23 — Phase 1 preprocess complete (02), result accepted.** Run on 2026-12-16 02:45 by the
  previous PM (run 7f01023f, which died before committing); recovered and signed off by PM after
  re-reading `PHASE1_SPEC.md`, `src/02_preprocess.py`, `artifacts/qc_report.json`, and running the
  full suite: **31/31 tests OK (378 s)** including the 02 determinism rerun. `clean_trajectories.parquet`
  4,032,994 rows (2D 1,893,038 + 3D 2,139,956, none deleted), 286 row groups, schema per spec.
  Numbers (all in `artifacts/qc_report.json["preprocess"]` = `outputs/numbers.json["preprocess"]`):
  - Confidence cutoff = 1st percentile of finite conf: **2D 1.386719** (1,878,663 finite of
    1,893,038 rows), **3D 0.085495** (2,125,032 of 2,139,956). *Deviation from the spec's expected
    value* ("2D ≈ 1.206"): the computed 1st percentile is 1.3867. Spec says compute, do not hard-code,
    so the computed value stands; the 1.206 in the spec was an estimate, not a requirement.
  - Contact-window wrist confidence pass: 2D 0.9727 at cutoff vs 0.9980 at 0.65 and 0.9983 at 0.5;
    3D 0.9784 at cutoff vs **0.3231 at 0.65** and 0.4757 at 0.5 (n=14,136 rows each). A fixed 0.65
    would have deleted ~68% of 3D contact-window wrist rows — the brief's warning, demonstrated.
  - Gap fill (≤3 frames between observed frames only): 2D 28,100 rows filled (1.484% of 1,893,038),
    3D 6,512 (0.304% of 2,139,956). flag==2 frames 51,019 in 2D: refilled 28,088, lost 22,931.
  - Drop rule `2d_wrist_contact_missing_gt_30pct`: 156 rep×role pairs evaluated over 78 reps with a
    contact clip; 7 breaches (OL 4, DL 3); **7 reps dropped of 78 evaluated (8.97%)**; 8 reps have no
    contact on any clip and are not evaluated (not dropped). All rows kept;
    `drop_2d_wrist_contact` marks them. No rows removed by confidence or bone length (0/0).
  - Bone length: 2D 1,115/1,144 series fire (median CV 0.309–0.384) → projection-dominated, not a
    gate; 3D 0/1,144 fire (median CV 0.012–0.014) → rigid by construction, uninformative.
    `applied_as_gate=false`, `informative=false` for both; nothing dropped on this.
  - Smoothing: 4th-order zero-phase Butterworth. Median contact-window wrist-speed retention:
    8 Hz 2D 0.927 / 3D 0.891 (both fail), 12 Hz 2D 0.985 / 3D 0.932 (both pass), 16 Hz 2D 0.986 /
    3D 0.948 (pass). **Chosen 12 Hz** (lowest passing both floors 0.95 / 0.90). n_series 456 per
    source; 0 series skipped (<16 finite frames).
  - Lookahead: **0.0667 s** (4 frames at 59.9401 fps); `early_window_margin_s` = 0.3333 s
    (0.4 − lookahead). The step-5 early window stays at contact + 0.4 s.
  - Coverage: output = input rows; contact-window wrist finite share 2D 0.9011 → 0.9568 after
    interpolation, 3D 0.9784 → 0.9943.
- **D24 — body3d sample received 2026-12-16 (D18 update); disk flag.** Conor, 17:45 GMT verbatim:
  "The body3d is on the way, this Is a tiny fraction of the full data, for a full day".
  `/mnt/project_data/body3d.zip` (52 MB) arrived 17:44, `unzip -t` OK, extracted by Main to
  `/mnt/project_data/body3d_sample` (staged; NOT copied into `~/data/shrine`, zip kept). Contents:
  ONE clip of the day, `2026-01-25_west_1on1_ol_vs_dl_r037_EZ` (1 of 143 clips in `clips.csv`,
  287 frames): `<clip>_mesh.npy` 63.5 MB (287,2,18439,3) float16, `<clip>.npz` 1.29 MB, `faces.npy`
  (36,874,3) int32, `keypoints(1).csv` (70 names: 15 body, 42 hands, 6 feet, 7 extra).
  NPZ arrays verified: `frame` (287,) int32, `keypoints_3d` (287,2,70,3) float32, `camera_t`
  (287,2,3), `focal_length` (287,2), `keypoints_2d` (287,2,70,2), `shape` (287,2,45), `scale`
  (287,2,28), `body_pose` (287,2,133), `hand_pose` (287,2,108). This is the shared-frame 3D source
  (camera_t + focal_length) that D7/D18 were waiting for; the geometry design is the NEXT cycle's
  question and was NOT implemented in Phase 1.
  **Disk:** USB (`/mnt/project_data`) has **4.7 GB free** (29G, 83% used). One clip's mesh is
  63.5 MB → a full day of 143 clips is roughly 9 GB. A full-day drop may not fit beside the current
  artifacts; needs a decision before it lands.
- **D25 — D20 notebook gap closed for Phases 0 and 1.** `notebooks/` did not exist: Phase 0 was
  signed off without the D20 laptop notebook. PM spec added to `PHASE1_SPEC.md` ("Notebook
  deliverables"); both notebooks built in this cycle
  (`notebooks/01_phase0_canonicalize_audit.ipynb`, `notebooks/02_phase1_preprocess.ipynb`): Run All,
  path discovery with every candidate printed, env overrides `SHRINE_REPO`/`SHRINE_RAW`/
  `SHRINE_ARTIFACTS`/`SHRINE_OUTPUTS`, runs the src scripts via `sys.executable`, prints headline
  QC numbers with denominators, no gates. Per-phase notebooks from Phase 2 onward are part of each
  phase's acceptance.

## PM decisions — Phase 2 (2026-12-16)

- **D26 — Geometry settled: Conor has all of body3d (2026-12-16 19:06 GMT, via Main).** Conor,
  verbatim: "I have all of body3d" — his laptop has body3d for the whole dataset (all 143 clips of
  the day and the other years). **Decision:** the body3d shared camera frame (`keypoints_3d +
  camera_t`, metres along camera axes; `focal_length` also present) is the plan of record for the
  brief's opponent-body-frame / 3D-distance features. The 2D-pixel + field-line metric-scale
  fallback is NOT the plan of record; it stays a documented note only in `feature_definitions.md`,
  and no feature ever normalises by a projected 2D shoulder span (TASK.md forbids it). Phase 2's
  03 script reads per-clip `<clip_id>.npz` from a body3d root (`SHRINE_BODY3D` or discovered
  candidates), reports coverage per clip with denominators, and treats missing body3d for a clip as
  reported coverage, not a crash. On the Pi the only body3d file is the dev fixture
  `/mnt/project_data/body3d_sample/2026-01-25_west_1on1_ol_vs_dl_r037_EZ.npz` (one clip, 287
  frames); the full day/full years come from Conor's laptop run. Confirmed: yes (Conor).
- **D27 — Phase 2 features result (2026-12-16, Pi run).** `src/03_features.py` writes
  `artifacts/features.parquet` (6,298 rows × 55 cols: 17 metadata + 22 `b3d_*` + 16 `n3d_*`),
  `artifacts/outcomes.parquet` (1 row), `outputs/numbers.json["features"]`, `feature_definitions.md`
  (generated from an in-code registry, all 38 columns named) and `outputs/contact_check_plot.png`.
  **Anchors:** 114/143 clips metadata (`clips.contact_frame`), 0 pose_body3d, 29/143 none (no bin
  rows). **d** = 0.37207 m = 5th percentile of pooled wrist-to-opponent-torso-segment distance over
  287 finite frames of the 1 body3d clip; pose detector found 1/1; pose anchor +8 frames later than
  supplied (within 15 frames 1/1, within 5 0/1) — `[CHECK]`, n=1 diagnostic. **Window/bins:**
  0.25 s before to +3 s cap, 100 ms bins; bin index −3…30; frames per bin 1–6; no minimum-frames
  gate; 3,149 distinct clip×bin, 114/143 clips with bins. **body3d coverage on the Pi: 1/143 clips**
  (A 1/89, B 0/54; 1/86 reps; 46/6,298 rows = 0.73 %), root `/mnt/project_data/body3d_sample`; the
  b3d block is NaN elsewhere (reported, never faked). On Conor's laptop (all of body3d, D26) coverage
  should be much higher; the run reports it per clip. **n3d block** (pose3d smoothed, all clips):
  98.9–99.4 % of rows finite per column. 03 does **no z-scoring** (later phases fit scalers per role
  inside training folds only). **Outcomes:** 1 clip; `sep_threshold_m` 1.875469 (q75 of pooled
  separation over 130 window frames); pair_displacement 0.151 m; rusher_passing 1.375 m (passed 1/1);
  time_to_separation 0.984 s (censored 0/1); agreement with grades not estimable (n=1, one class) —
  reported with reason. body3d smoothing 12 Hz (from `qc_report.json`), 420 series, 0 skipped.
  Identity check 1 clip / 2,870 point-frames: median px error direct 13.24 vs swapped 467.05, direct
  closer 1/1 (diagnostic only). Runtime 78.5 s, peak RSS 711 MB. Tests 43/43 OK (463 s, incl. 02 + 03
  determinism reruns); notebook 03 verified end-to-end (`DONE — Phase 2 complete`). No gates, no
  drops. [CHECK] items: camera-up vertical, foot-floor pad level, torso line, d rule, rush axis,
  "passing", separation threshold, single-camera metre scale. Labels still PROVISIONAL_P1_v1 (D14).

## PM decisions — Phase 3 (2026-12-17)

- **D28 — Phase 3 Q1 static contact baseline result (04).** `src/04_q1_baseline.py` writes
  `artifacts/q1_rows_b3d.parquet` (6 rows: 1 body3d clip × 2 roles × 3 times),
  `artifacts/q1_rows_n3d.parquet` (468 rows: 78 role-rep groups × 3 times × 2 roles),
  `outputs/q1_thresholds.csv` (288 rows = 48 block×role×time×predictor cells × 6 models),
  `outputs/q1_curves.parquet` (72 curves × 201 points), `outputs/q1_baseline.md`,
  `outputs/q1_baseline_primary.png` (b3d) and `outputs/q1_baseline_proxy.png` (n3d), and merges
  `numbers.json["q1_baseline"]` (`meta`, `label_mapping`, `audit`, `preprocess`, `features` byte-
  identical before and after). Runtime 400.8 s, peak RSS 720 MB on the Pi (1 body3d clip):
  170 s model fitting + 225 s robustness recomputation. Labels PROVISIONAL_P1_v1; one year → one
  fold → every Q1 number in-sample and descriptive (D12). No gates anywhere.
- **D29 — Six spec-silent rulings from the coder, resolved by the PM (each implemented as stated,
  none of them a new method).**
  1. *Bootstrap refits hold the point fit's knots fixed* (alternative reading: recompute the
     q10/q50/q90 knots per replicate). Reason: the registered CI is uncertainty in the location of
     the threshold on the fitted basis; re-deriving knots per replicate would move the basis under
     each replicate and make the percentile of `enough` compare different curves. The knots of the
     point fit are used in every replicate (recorded in `definition.marginal_gain`).
  2. *Hinge and the analysis plan's direction rule* — **explicit deviation from
     `PHASE3_SPEC.md` §4a.** The spec's hinge status vocabulary is `ok` / `no_saturation` only;
     `analysis_plan.md` (pre-registered, not edited) says "If the central 50% slope of the predictor
     is ≤ 0, the direction is reported and the threshold is not applicable — the hypothesis is not
     inverted." Applied to the hinge as well: the hinge's own `p(q75) − p(q25)` (≤ 0) now returns
     `status = not_applicable_direction`, `enough = null`, with breakpoint, slopes and profile CI
     kept. Effect on this run: 15/24 unadjusted and 13/24 adjusted hinge cells moved from
     `ok`/`no_saturation` to `not_applicable_direction`; 5 unadjusted / 7 adjusted hinge cells
     remain `ok`. Without it, 8 + 7 cells would have reported a saturation point on a decreasing
     curve. `analysis_plan.md` is unchanged; this entry is the deviation record.
  3. *`not_estimable(reason, n_rows, n_events, status)` signature* instead of the spec's single
     argument. Reason: the spec's own model dicts require `n_rows` and `n_events` on every
     non-estimable entry, which a one-argument helper cannot carry; the reason string still names
     the failing condition and the counts.
  4. *Duplicate quantile knots collapse* to the distinct set (3 knots at q10/q50/q90 → 2 distinct
     knots → linear basis `[x]`; 1 distinct → `degenerate_knots`). 0/48 spline fits collapsed here
     (reported in `qc_notes` with its denominator).
  5. *Determinism comparison of parquet tables is NaN-aware* — Arrow's `Table.equals` returns False
     when a float column has NaN (NaN != NaN), which would flag `q1_rows_n3d` purely from NaN
     asymmetry. `tests/test_checks.py` uses the existing `_tables_equal_nan` helper for both row
     tables and the curves file.
  6. *`qc_notes` embeds the body3d candidate list*, so it is environment-dependent: a rerun must
     resolve `SHRINE_BODY3D` the same way as the main run or the JSON hash differs on that string
     only. The determinism test sets `SHRINE_BODY3D` to the root recorded in
     `inputs.body3d.root`.
- **D30 — Robustness variants: first pass was missing them, PM implemented them.** The unfinished
  PM run had written `robustness: {}` and the `qc_notes` line "0 variants recorded". PM added the
  full variant recomputation from source (PHASE3_SPEC "Robustness" table): `base`,
  `smoothing_8hz`, `smoothing_16hz`, `anchor_pose_dq025`, `anchor_pose_dq10`, `norm_alt`,
  `hand_centroid`, `jitter_noise` (10 replicates), `drop_flag_excluded`; n3d records
  `applicable: false` + note for the four b3d-only variants. Recomputed in one pass over clips
  (2 passes over `clean_trajectories` per clip: pass 1 pooled delta quantiles + jitter sigma,
  pass 2 variant rows), reusing 03's helpers by import. Checked: the `base` variant reproduces the
  stored analysis rows to ≤ 1e-5 (float32 storage vs float64 recompute, tolerance 1e-4).
  Parameters this run: pooled d_q05 0.37207 (matches 03), d_q0.025 0.256224, d_q0.10 0.601386
  (pose anchor found 0/1 and 1/1 body3d clips; dq025 produced no 5-frame run below the cutoff —
  reported as 0 rows, not a failure); J_b3d 0.020240, sigma_b3d 0.008263; J_n3d 0.003120,
  sigma_n3d 0.001274; hand-centroid wrist fallback frames 0; drop_flag_excluded removed 0 b3d rows
  and 42 n3d rows (7 flagged reps × 3 times × 2 roles). `base` n3d and `smoothing_8hz` n3d differ
  (trunk_lean max |Δ| > 1e-6) as they must. **Recorded choice:** variant models are point
  estimates (bootstrap CI not recomputed, `n_boot = 0`, `ci_reason` says so) — the registered
  B = 500 player-clustered bootstrap is reported for the headline models only; 500 refits ×
  24 cells × 8 variants would be a different computation, not the pre-registered one.
- **D31 — Flagged CI/point oddity checked: honest reporting, not a bug.** DL, +0.50 s, `trunk_lean`,
  `marginal_spline`: `enough = 13.726394`, CI [25.790735, 35.857669] does not contain the point,
  `n_boot_ok = 62/500`. Checked: the fitted curve's per-step marginal gain over the whole observed
  range maxes at `gain_max = 0.005246`, i.e. below the 0.01 floor everywhere. By the pre-registered
  definition ("the smallest grid x such that g < 0.01 for every later grid x") the answer is
  therefore the left edge of the grid, `enough = x_min = 13.726394` — the point 13.73. The bootstrap
  (62 successful replicates of 500; the rest degenerate or not `ok`) yields `ok` thresholds
  scattered over 25–36, so the percentile CI sits above the point. Both are correct for the rule as
  written. **Resolution: report both, hide neither.** The code attaches a `note` to any `ok`
  marginal result whose `gain_max < 0.01` (enough is the grid's left edge; the criterion is already
  satisfied at the minimum) and emits a "Reported caveats" section in `q1_baseline.md` listing every
  `ok` marginal row whose CI excludes its point and every flat-curve row. On this run **4 of 20**
  marginal `ok` rows (unadjusted + adjusted) have a CI excluding the point; 3 of the 4 are the
  flat-curve left-edge case (DL +0.50 s trunk_lean unadjusted and adjusted, OL +0.25 s elbow
  adjusted); the fourth, DL +0.25 s `wrist_elev` adjusted, has enough −0.010723 with CI
  [−0.645123, −0.185717] (476/500 ok) — a skewed bootstrap distribution whose point lies above the
  interval, reported as computed. No code path was changed to "fix" a skewed interval.
- **D32 — Phase 3 tests.** `TestPhase3` added to `tests/test_checks.py` (12 tests, style of
  `TestPhase2`): rows schema + aggregation recomputed from `features.parquet`, derived definitions
  and opponent join, thresholds semantics (status vocabulary, `enough` recomputed from
  `q1_curves.parquet` within one grid step, profile CI contains the point, `no_saturation` has no
  `enough`), degenerate/synthetic signals (1 row, one class, constant x, empty; synthetic hinge
  recovers c = 0.30 within 0.05; purely decreasing → `not_applicable_direction`),
  `fit_logistic`/`rcs_basis`/LRT, `recompute_rows("base")` reproduces the stored rows, the
  robustness block (all 9 variants, n3d not-applicable notes, anchor d differs, 8 Hz differs,
  hand centroid differs, jitter sigma/n_ok, drop-flag row counts), validation + definitions,
  numbers/prior blocks + rounded floats, 04 determinism (`--no-stamp`, NaN-aware table compare),
  Windows-safe source, notebook 04 structure. Old 43 tests kept.

## PM decisions — notebooks (2026-12-17, Conor 16:56 GMT)

- **D33 — STANDING RULE (Conor): explicit paths in every notebook, no auto-discovery.** Conor
  (2026-12-17 16:56 GMT): *"Have the data locally now. Which notebook do I run? For this and all
  future notebook, have a note 'your path/variable here' don't try to find it yourself."*
  Every notebook in `notebooks/` now opens with an explicit path cell whose variables are each
  marked `your path/variable here`, and **no notebook (or helper in a notebook) searches the
  machine for the repo, the raw data, the artifacts, the outputs or body3d** — the candidate lists
  (`cwd`, `~/pose-project`, `~/data/shrine`, `repo/data/shrine`, `repo.parent/body3d`,
  `/mnt/project_data/body3d_sample`, env-var fallbacks) are removed. The variables are: `repo`
  (folder holding `src/` and `analysis_plan.md`), `raw` (folder holding `keypoints.csv` and
  `joints3d.csv`), `art` (default `repo/artifacts`), `out` (default `repo/outputs`) and, where the
  phase uses body3d, `body3d_root` (folder of `<clip_id>.npz`; `None` if none). Applies to
  notebooks `01`, `02`, `03`, `04`. The cell prints every value it was given and the existence of
  each required file before raising; a wrong value fails with an error that names the variable.
  Binding on all future PMs: **new notebooks are written this way from the start; no candidate
  discovery, no env-var fallback in a notebook.** Enforced mechanically by
  `TestPhase3.test_notebooks_explicit_paths` (globs every `notebooks/*.ipynb`, asserts the note is
  present in the config cell and that the discovery helpers are absent). The scripts in `src/`
  still accept `SHRINE_*` env vars — the notebook run cell passes its path variables to the script
  through those env vars, so the script contract is unchanged and analysis inputs/outputs are
  byte-identical. body3d on Conor's laptop (D26): set `body3d_root` to the folder holding the
  `<clip_id>.npz` files; the notebook prints the npz count it finds there and the run reports
  coverage per clip.
  Validated: 56/56 tests OK (884.7 s, incl. the 02/03/04 determinism reruns); the four config cells
  executed on this machine resolve the same `repo`, `raw`, `art`, `out`, `body3d_root` values as the
  old resolver, and leaving the placeholders unedited raises `FileNotFoundError` listing each
  variable it needs. `src/` untouched; no analysis input or output changed.

## PM decisions — Windows `resource` fix (2026-12-18)

- **D34 — Windows-safe `resource` + `SHRINE_BODY3D=""` = explicit none.** Conor (2026-12-18) hit
  `ModuleNotFoundError: No module named 'resource'` on his laptop. Two failure classes:
  (1) `src/00_canonicalize.py` and `src/01_audit.py` did a bare `import resource`, so notebook 01
  (which runs both as subprocesses) died at import on Windows. Both now use the same guarded
  `try: import resource / except Exception: resource = None` as 02/03/04, and `rss_mb()` returns
  `None` when `resource` is absent. (2) 02/03/04 guarded the import but still formatted
  `{rss_mb():.0f}` in log lines, which raises `TypeError` on `None` on Windows. All five scripts
  now have `rss_str()` — `f"{rss:.0f}"` on POSIX, `"n/a"` when `resource` is absent — and every
  `{rss_mb():.0f}` log interpolation was replaced with `{rss_str()}`; on Linux the log text is
  unchanged. Log/report formatting only: no value written to JSON/parquet/markdown changed.
  Separately, `src/03_features.py:resolve_body3d_root()` treated an unset-or-empty
  `SHRINE_BODY3D` as "discover", so notebooks 03/04 (which popped the env var when
  `body3d_root=None`) silently fell back to auto-discovery, contradicting D33. New env rule:
  `SHRINE_BODY3D` set and non-empty → that path only; set and empty (`""`) → explicitly none, no
  probing, returns `(None, [])`; unset → the existing candidate list unchanged and in the same
  order (kept for direct-script / `run_all.sh` reproducibility — it is what produced
  `numbers.json`'s root `/mnt/project_data/body3d_sample`). Notebooks 03 and 04 now set
  `env["SHRINE_BODY3D"] = ""` when `body3d_root is None`. `run_all.sh` keeps
  `/mnt/project_data/shrine_venv/bin/python` as first choice only when it is executable, else
  falls back to `python3`. Regression tests: new `TestWindowsSafe` in `tests/test_checks.py`
  (5 tests: all five `src/*.py` import and run via `runpy` with `resource` blocked through
  `sys.meta_path`; `rss_mb()`/`rss_str()` behaviour blocked and unblocked; `SHRINE_BODY3D=""`
  returns `(None, [])` and a non-empty dir is used with exactly one candidate; source and notebook
  token scans). Existing tests unchanged and not weakened. `outputs/numbers.json` sha256
  unchanged (`ed6a1f7db8aea4b20ea3ba4066506a7dc54371347b5255f5be74f7eb5a02ff2b`).

## D35 — catch-everything gate: end-to-end synthetic 6-period/1-period test + no hardcoded cardinalities (2026-12-18)

- Conor, 12:05: "Get the validator to check it all please"; 12:12: "I don't want to have to keep
  redoing this every time a new error comes up, this is the last one, catch everything."
- Standing gate: every cycle runs `TestEndToEndSyntheticPipeline` (`tests/test_checks.py`) —
  `00 → 01 → 02 → 03 → 04` on a minimal synthetic raw dataset built in a temp dir, with 6 periods
  (Conor's laptop shape) and 1 period (Pi-shaped degenerate case), `resource` blocked in the child
  process (Windows simulation), temp `SHRINE_RAW`/`SHRINE_ARTIFACTS`/`SHRINE_OUTPUTS`,
  `SHRINE_BODY3D=""`. Green is a condition of sign-off. Both 2026-12-18 laptop failures
  (`No module named 'resource'`; `index 14 is out of bounds for axis 0 with size 12` in
  `audit_pose2d_full`) would have been caught by it.
- No hardcoded cardinalities: period/day/set/role/camera/team/year and keypoint/joint counts are
  derived from data/metadata; `TestNoHardcodedCardinality` statically guards against 143/86/114
  literals and `range(12)` / `// 6` / `% 3` reappearing. Fixed in this cycle: `audit_pose2d_full`
  set list + conf_by_set keys, hand-window labels, kp block counts, mask/report note counts,
  `03_features.py` feature-definition mask counts, and the date/camera prose in `01_audit.py`.

## D36 — UTF-8 is the contract for every text file; ASCII-locale regression gate (2026-12-18)

- Conor, 15:10: `UnicodeEncodeError: 'charmap' codec can't encode character '\u2208' in position 12753`
  when notebook 01 wrote `outputs/audit_report.md` on Windows. Cause: `(OUT / "audit_report.md").write_text(report)`
  with no `encoding=`; Windows defaults to cp1252, which cannot encode `∈` (U+2208) in the report
  prose. Linux defaults to UTF-8, so every previous run passed. Same pattern existed in all five
  scripts, the test file and the notebooks.
- Fix: every text read/write in `src/*.py`, `tests/test_checks.py` and notebook code cells now
  passes `encoding="utf-8"` (`newline="\n"` on writers so bytes match across OSes; `newline=""` for
  the thresholds CSV writer; binary/parquet I/O untouched). `subprocess(..., text=True)` calls also
  pass `encoding="utf-8"`. Report text keeps its Unicode characters; no `errors=` swallowing.
- Gate: `TestEncodingSafety` has a static AST check (no text I/O call in src/tests/notebooks
  without `encoding=`) and a behavioural check that runs 00→04 on a 1-period synthetic dataset
  under a forced non-UTF-8 default codec (`LC_ALL=C PYTHONUTF8=0 PYTHONCOERCECLOCALE=0`), asserts
  the codec really is non-UTF-8, and asserts `audit_report.md` is valid UTF-8 containing U+2208.
  Reverting only the audit write in a temp copy reproduces the UnicodeEncodeError and fails the
  test. Also added this cycle (finishing D35): `TestEndToEndSyntheticPipeline` (6-period and
  1-period, `resource` blocked), `TestNoHardcodedCardinality`, `TestIdentitySwapProxySets`
  (unmapped sets → `unknown` bucket, no dropped frames), tests' 143/86/114 expectations derived
  from raw via `canonical_counts_from_raw()`, `by_set_anchor` keys and the report scope line
  derived from data.
- Evidence: full suite 72 tests OK (64 before + 8 new) including determinism reruns;
  `outputs/numbers.json`, `outputs/audit_report.md`, `outputs/q1_baseline.md`,
  `outputs/q1_thresholds.csv` sha256 unchanged.

## D37 — analysis population restricted to clip-level set A (2026-12-18)

- Conor, 15:36: "Depending on the population we might limit it to A"; 15:48: "Restrict to just A
  please" (POPULATION_A_SPEC.md). Read and confirmed with Main as **clip-level set A only**: the
  analysis population is clips with `set == "A"`. A rep is in the population iff it has at least one
  A clip; a mixed rep (clips in A and B) keeps its A clip(s) and loses its B clip(s); a rep with no
  A clip drops out.
- **One source of truth: `src/analysis_population.py`** — `ANALYSIS_SET = "A"`,
  `POPULATION_ID = "set_A_clips"`, `POPULATION_RULE`, `filter_clips`, `filter_population`,
  `population_record`. `01`, `02`, `03`, `04` all load that module by file path (works under
  `python src/0X.py`, `runpy.run_path` and importlib); there is no scattered `== "A"` filter in
  `02`/`03`/`04`. `filter_population` adds `n_clips_analysis`, `n_clips_pose_analysis` and
  `sets_present` to the rep rows and leaves the canonical `n_clips` / `n_clips_pose` meanings alone;
  analytic denominators use the A-only counts.
- **What stays all-sets:** the canonical tables (`clips`, `reps`, `players`, `pose2d`, `pose3d`,
  `pose2d_full`, `boxes2d`, `charting`), `src/00_canonicalize.py` (unchanged) and the Phase 0 audit
  (`01_audit.py`): it still sees both sets, and its A-vs-B comparison blocks are kept. The audit
  report gains an "Analysis population (decision 2026-12-18)" section; `numbers.json["population"]`
  is the recorded declaration and is rewritten identically by 02, 03 and 04 (and as
  `qc_report.json["population"]` by 02).
- **What is A-only:** `clean_trajectories.parquet`, `qc_report.json` preprocess numbers,
  `features.parquet`, `outcomes.parquet`, `q1_rows_b3d.parquet`, `q1_rows_n3d.parquet`,
  `q1_thresholds.csv`, `q1_curves.parquet`, `q1_baseline.md`, the plots and the
  `preprocess` / `features` / `q1_baseline` blocks of `outputs/numbers.json`. Set B is not cleaned,
  not feature-built, not modelled; the "how much do errors change the result" set-B angle is dropped.
- **Cutoffs recomputed on A-only.** The confidence cutoffs are 1st-percentile statistics of the
  analysis population: 2D **1.597656** (was 1.386719 on all sets), 3D **0.153137** (was 0.085495).
  The smoothing-cutoff table is recomputed on A-only too; 12 Hz is still chosen (the lowest passing
  the 0.95 / 0.90 retention floors). Consequence: the 2D wrist contact-window drop rule now flags
  **0 of 53** evaluated reps (was 7 of 78), so `drop_flag_excluded` removes 0 n3d rows (was 42) and
  `drop_2d_wrist_contact` is False on every clean row.
- Counts (all derived from the canonical tables by `population_record`; no literal in `src/` or
  `tests/`):

| quantity | all sets | set A (analysis) | dropped |
|---|---|---|---|
| clips | 143 (A 89 / B 54) | 89 | 54 B clips |
| reps | 86 | 59 (50 A-only + 9 mixed) | 27 B-only reps |
| B clips of mixed reps | — | kept reps lose 9 B clips | 9 |
| labelled reps OL (`win_offense`) | 57 | 48 (45 A-only + 3 mixed) | 9 |
| labelled reps DL (`win_defense`) | 57 | 41 (36 A-only + 5 mixed) | 16 |
| clips with `contact_frame` | 114 | 75 | 39 |
| reps with a contact clip | 78 | 53 | 25 |

  Per period (A clips / reps in / reps out / labelled OL in / labelled DL in):
  `..._pp` 33 / 21 / 0 / 21 / 17; `..._run_pods` 14 / 11 / 16 / 4 / 7; `..._west_1on1_ol_vs_dl`
  42 / 27 / 11 / 23 / 17.
- Q1 effect (same 288 threshold rows, same 72 curves, same 9 robustness variants): feature rows
  6,298 → 4,390; n3d analysis rows 468 → 318; b3d rows unchanged 6 (the one body3d clip on this Pi
  is a set A clip); b3d still `not_estimable` everywhere (1 clip); n3d hinge ok 5/24 unadjusted and
  7/24 adjusted (unchanged), marginal-gain ok 7/24 unadjusted (was 10/24) and 8/24 adjusted (was
  10/24) — thinner cells, reported with their n, no gate.
- Tests: `TestAnalysisPopulation` (new), Phase 1/2/3 expectations derived from the A-only
  population, the e2e synthetic gate asserts audit sees all clips while 02–04 see A only, and
  `TestNoHardcodedCardinality` bans the new count literals (89/54/59/48/41/27) alongside 143/86/114.

## D38 — set-A restriction deferred; working population = full data (2026-12-21)

- Conor (2026-12-21): defer the "analysis population = clip-level set A only" restriction (D37,
  commit afc3c80). Work on the **full data** (both sets A and B) for now; he may return to set-A
  later. D37 is therefore deferred, not deleted: the set-A rule and `POPULATION_A_SPEC.md` are kept
  intact and re-enableable with one line.
- **Switch:** `src/analysis_population.py` now has `POPULATION_MODE` — `"full"` (default) returns
  every canonical clip and rep of both sets; `"set_A"` restores the D37 clip-level set-A rule with
  no re-derivation. `ANALYSIS_SET = "A"`, the `filter_clips`/`filter_population`/`population_record`
  set-A branches and `POPULATION_A_SPEC.md` are unchanged. `population_record` derives its
  id (`full_clips` / `set_A_clips`), set (`A+B` / `A`) and rule from the current mode at call time,
  so the record is always consistent with `POPULATION_MODE`.
- **What is full-data now:** `clean_trajectories.parquet`, `qc_report.json` preprocess numbers,
  `features.parquet`, `outcomes.parquet`, `q1_rows_*.parquet`, `q1_thresholds.csv`,
  `q1_curves.parquet`, `q1_baseline.md`, the plots and the `preprocess`/`features`/`q1_baseline`
  blocks of `outputs/numbers.json`. Set B is cleaned, feature-built and modelled again. The
  canonical tables and the Phase 0 audit always covered both sets and are unchanged; the audit
  report's population section is mode-aware (title "Analysis population (decision 2026-12-21)").
- **Counts (full data, all derived by `population_record`; no literal in `src/`/`tests/`):**
  clips 143/143 (A 89 / B 54, excluded 0); reps 86/86 (A-only 50, mixed A and B 9, B-only 27,
  excluded 0); labelled reps OL 57/57, DL 57/57; both roles labelled 44; clips with `contact_frame`
  114; reps with a contact clip 78. Mixed reps keep both their A and B clips (no B clip dropped).
- **Cutoffs recomputed on full data.** Confidence cutoffs are 1st-percentile statistics of the
  full population (back to the all-sets values: 2D 1.386719, 3D 0.085495); smoothing cutoff still
  12 Hz; the 2D wrist contact-window drop rule flags 7 of 78 evaluated reps again, so
  `drop_flag_excluded` removes 42 n3d rows (as in the all-sets D28 run).
- Q1 effect (same 288 threshold rows, same 72 curves, same 9 robustness variants): feature rows
  4,390 → 6,298; n3d analysis rows 318 → 468; b3d rows unchanged 6 (one body3d clip, a set-A clip);
  headline n3d contact values return to the all-sets numbers (e.g. OL wrist_elev −1.103997,
  OL elbow 90.623045, DL wrist_elev −1.022127).
- Tests: `TestAnalysisPopulation` rewritten for full data (and keeps a `test_set_a_mode_still_reachable`
  switchability check); the e2e synthetic gate asserts 02–04 see all clips (both sets) while the
  audit still sees all clips; `TestNoHardcodedCardinality` bans the same count literals.


## D39 — Phase 4 (single-chain + coupled HMM) run on full data (2026-12-21)

- Ran `src/05_single_hmm.py` (custom numpy Baum-Welch, hmmlearn unused) and `src/06_chmm.py`
  (coupled EM) on the full data: 143 clips / 86 reps / **114 sequences** per role, one year
  (2026-01-25). 20 restarts per K, BW ≤ 200 iters tol 1e-4, sticky Dirichlet prior
  (α = 0.5, κ = 1.0 — spec-silent, flagged in "Open with Conor").
- **Defect found + fixed (PM):** `DataFrame.to_csv(..., newline="")` is rejected by pandas 3.1.2
  (`newline` is not a `to_csv` kwarg); the first 05 run crashed after all K fits, before writing
  `state_dictionary.csv`/`numbers.json`. Fixed to `lineterminator="\n"` (keeps the D36 UTF-8 + `\n`
  contract). One-line change in `src/05_single_hmm.py`; 06 unaffected (only `write_text`).
- **K selection (one year → one fold, D12 fallback):** no held-out year, so K = smallest K with
  restart ARI ≥ 0.6 and mean dwell ≥ 2 bins → **K = 3**. OL K=3 ari 0.975 / dwell 6.14; DL K=3
  ari 0.819 / dwell 4.74 (all K ∈ {3,4,5,6} passed both constraints for both roles).
- **Coupled model (3×3 = 9 joint states), in-sample comparison (descriptive only, D12):**
  uncoupled −10.7627, one-way DL-on-OL −10.7548, one-way OL-on-DL −10.7571, **coupled −10.7510**.
  Coupled beats uncoupled by +0.012 nats/obs **in-sample**; **no out-of-sample coupling claim**
  (TASK.md requires beating uncoupled out of sample; one year has no held-out split).
- **EM-monotonicity finding (documented, not a blocker):** the coupled EM's observed
  log-likelihood is not strictly monotonic on real data — max decrease ≈ 7.5e-4 nats/obs in the
  tail iterations (uncoupled −7.5e-4, coupled −2.7e-4, one-way OL-on-DL −0.6e-4; one-way DL-on-OL
  monotone). Cause: the M-step recomputes the forward–backward a second time (with the updated
  means) for the variance update, which breaks the strict EM monotonicity guarantee. Magnitude is
  ~1e-3 vs. the ~0.7 first-step gain and the ~0.01–0.02 coupling gap, so the converged models and
  the comparison are unaffected; recorded as a limitation (TASK.md "failures go to qc_notes").
- Real-fit checks (single-chain, both roles): no NaN/Inf in μ/σ²/T; transition rows sum to
  1 ± 1e-6 (max deviation 1.1e-16); every state ≥ 3 % of frames (23–42 %); no state > 40 % from
  one player (max 39.3 %, DL state 1). Planted-coupling recovery test green. Full test suite
  green (86 tests) before and after the D40 change.

## D40 — Conor forces K = 4 for both roles (2026-12-21)

- Conor (2026-12-21, via Main): use **K = 4** (not K = 3) for both OL and DL, overriding the D39
  one-year auto-selection. Re-run the full fit with K = 4.
- **Implementation:** added `--k N` to `src/05_single_hmm.py` — forces K for both roles and
  records `params["forced_K"]` + a `k_selection_note` ("K forced to 4 via --k (overrides one-year
  auto-selection)"). No-flag behaviour (full K ∈ {3,4,5,6} loop + D12 fallback) is unchanged.
- **05 --k 4:** chosen_K = {OL: 4, DL: 4}. OL K=4 best_ll −5.0284, ARI 0.998, dwell 4.97
  (n_iter 25); DL K=4 best_ll −5.1415, ARI 0.949, dwell 4.47 (n_iter 16). Both pass the
  ARI ≥ 0.6 / dwell ≥ 2 constraints.
- **06 (4×4 = 16 joint states), in-sample comparison (descriptive only, D12):** uncoupled
  −10.1689, one-way OL-on-DL −10.1600, one-way DL-on-OL −10.1587, **coupled −10.1507**. Fully
  coupled beats uncoupled by +0.018 nats/obs in-sample; the two one-way models also beat
  uncoupled (DL-on-OL +0.010, OL-on-DL +0.009). Still **no out-of-sample coupling claim**
  (one year, no held-out split).
- State names for K=4 (emission means, all `[CHECK]` until Conor confirms) are in
  `outputs/state_cards.md` with 3 skeleton-strip example clips per state. OL: long-arm reach,
  tight/coiled set, neutral/engaged, long/violent punch. DL: high-hand active, low-hand loaded,
  high-hand set/patient, low-hand violent counter.


## D41 — Conor's final K choice: OL = 3, DL = 4 (2026-12-21, supersedes D40)

- Conor (2026-12-21, via Main): the OL K=3 states looked good, so **keep OL at 3**; **K = 4
  applies to DL only**. (D40's "K = 4 for both" is superseded.)
- **Implementation:** `--k` in `src/05_single_hmm.py` now takes a per-role string — `--k N`
  (both) or `--k OL=3,DL=4` (per role) — parsed into `params["forced_K"]` and a per-role
  `k_selection_note`. No-flag behaviour unchanged.
- **05 --k OL=3,DL=4:** chosen_K = {OL: 3, DL: 4}. OL K=3 best_ll −5.3070, ARI 0.975, dwell 6.14;
  DL K=4 best_ll −5.1415, ARI 0.949, dwell 4.47. `state_dictionary.csv` = 7 rows (3 OL + 4 DL).
- **06 (3×4 = 12 joint states), in-sample comparison (descriptive only, D12):** see
  `numbers.json["chmm"]` — fully coupled vs. uncoupled vs. the two one-way models. Verdict in the
  PM report.
- **State names (all `[CHECK]`):** OL — extended punch, neutral/engaged, tight/coiled set.
  DL — high-hand active, low-hand loaded, high-hand set/patient, low-hand violent counter.
  (3 skeleton-strip example clips each, `outputs/state_cards.md`.)
- **State-sanity note (nuance):** ~30 % of frames have missing `player_id` (OL 24.7 %, DL 33.7 %).
  Treating missing `player_id` as one bucket, DL state "low-hand loaded" is 40.5 % "unknown-player"
  frames (marginally over the 40 % one-player threshold); among **identified** players no state
  exceeds ~10 % (DL) / ~29 % (OL). So this is a missing-data concentration in one state, not a
  single-player overfit — flagged for Conor rather than treated as a hard failure.

## D42 — Phase 4 notebooks + multi-year leave-one-year-out path (2026-12-21, PM)

- **Context:** Conor's interface is notebook-first (D20/D33); Phase 4 code (05/06) was pushed
  (8e80c51) with no notebooks, and the multi-year LOYO code path had never been verified (the Pi
  release has a single year, 2026, so only the D12 one-year fallback had ever run).
- **Notebooks added:** `notebooks/05_phase4_single_hmm.ipynb` and `notebooks/06_phase4_chmm.ipynb`,
  path-cell style identical to 01–04 (explicit `repo`/`raw`/`art`/`out` marked
  `your path/variable here`, no auto-discovery; `raw` is declared but 05/06 do not read it).
  Run All, no CLI; the run cell passes `SHRINE_*` to the script.
- **Finding (flag):** the multi-year LOYO path was **not implemented** — `05` K selection always
  applied the one-year fallback (smallest K with ARI ≥ 0.6 and dwell ≥ 2) and `06` always ran the
  comparison in-sample ("one year -> one fold"). Neither read `year` at all.
- **Fix:** (a) `05`: `build_sequences` now returns year labels; `select_K` builds inner
  leave-one-year-out folds and picks the smallest K within 1 SE of the best held-out-year
  log-likelihood (SE = std across years / √n_years, n_years ≥ 2), subject to ARI ≥ 0.6 and dwell
  ≥ 2; the D12 fallback triggers only when there is a single year. Decision logic is a pure
  `_decide_K` (unit-testable). (b) `06`: `run_comparison` runs the four-model comparison by
  held-out **year** on multi-year data (in-sample descriptive on one year). Both expose
  `n_restarts`/`n_iter` (defaults unchanged) so tests stay fast.
- **Tests:** `TestPhase4MultiYear` (6 tests) exercises LOYO K selection (1-SE rule, unstable-skip
  case) and the held-out-year comparison on synthetic multi-year data, plus `test_notebooks_phase4`;
  notebook count 4 → 6. Method unchanged (seed 42, windows-safe, no new methodology).


## D43 — Phase 4 EM vectorized + restart-parallelized, no methodology change (2026-12-26, PM)

- **Context:** Conor ran notebook 05 on the full multi-year data and it took ~3 days; notebook 06
  (coupled HMM, joint-state EM over K_OL x K_DL, four-model comparison, LOYO) is heavier still, so
  the per-sequence / per-timestep Python loops made it impractical.
- **Change (implementation only, identical results):** `src/05_single_hmm.py` and
  `src/06_chmm.py` now run the forward-backward recursion batched across all sequences
  (`_forward_backward_batch`), vectorize the E-step transition-count and emission-stat accumulation
  (einsum), vectorize the M-step transition updates, precompute role-specific log emissions once
  (removing a K_DL x / K_OL x redundant recompute in 06), and skip the unused xi pass in the
  variance M-step. `fit_single_multi` runs its >=20 restarts across cores (one left free, TASK.md
  line 21) via `multiprocessing`, gated to n_restarts>=20 and >=2000 obs rows so tiny/test fits stay
  serial. All spec defaults unchanged (20 restarts, <=200 iters, tol 1e-4, K in {3,4,5,6}, alpha
  0.5 / kappa 1.0, seed 42). The two-pass M-step (variance recomputed under updated means) is
  preserved exactly, so outputs match the previous code to ~1e-13.
- **Speed (Pi 1-day sample):** 05 single-chain K=6 fit, 20 restarts: 265.5 s -> 19.4 s (~13.7x);
  single restart 19.1 s -> 1.31 s (~14.6x). 06 coupled fit K=3x3: 8.33 s -> 0.75 s (~11.1x). Best
  log-likelihood and n_iter are identical.
- **Tests:** planted-coupling recovery, single-chain recovery, phase-4 multi-year and the 3 new
  `TestHmmVectorization` regression tests (batched FB vs naive; optimized EM vs reference) all pass.
  NOTE: the full 93-test suite's data-pipeline tests (loading the 100 MB+ canonical parquet) exceed
  the exec environment's ~1.4 GB memory budget on the Pi and are OOM-killed; they do not touch 05/06
  and are unchanged by this commit.

## D44 — Phase 5 (step 5) evaluation (`07_evaluate.py`, `hypotheses.md`) — 2026-12-26, PM

- **Scope:** TASK.md step 5. Pre-registered `hypotheses.md` (3 transition hypotheses, committed
  before the run) + `PHASE5_SPEC.md` (PM decisions D44.1–D44.13) + `src/07_evaluate.py` +
  `notebooks/07_step5_evaluation.ipynb` + `TestPhase5` (11 tests).
- **Spec-silent rulings (recorded, not re-derived):**
  - D44.1 K is forced (OL=3, DL=4, Conor D41); no K re-selection in step 5.
  - D44.2 prediction unit = (rep, role); two binary tasks (`win_offense`, `win_defense`); clips
    averaged to rep level (same rule as the Q1 baseline).
  - D44.3 static baseline = Q1 n3d contact-time (time_bin 0) own (7) + opponent (6) features.
  - D44.4 coupled-state features = forward-filtered (no backward pass) marginal posteriors:
    mean occupancy + posterior at window end + filtered-argmax off-diagonal transition counts
    (32 features for OL=3/DL=4).
  - D44.8 folds = leave-one-year-out with player-recurrence year merging (union-find); one year
    -> one fold -> in-sample/descriptive (D12).
  - D44.10 null = rep-level pairing shuffle (OL paired with a DIFFERENT rep's DL, same period+year,
    aligned at contact, >=500 deterministic shuffles); no frame-level permutation.
  - D44.12 player-clustered bootstrap on the hypothesis rates (wider of OL-/DL-clustered);
    D44.13 Holm across the 3 hypotheses.
- **Pi run (1 year, in-sample/descriptive):** 114 joint clip-sequences, 1 fold (no held-out year);
  OL n=54 labelled, DL n=52 labelled. Coupled-state features beat the static baseline in-sample for
  both roles (logistic: OL AUC 0.934 vs 0.786; DL 0.900 vs 0.738); combined highest (in-sample).
  Observed coupled-vs-uncoupled gain +0.0124 nats/obs in-sample. H1 direction (tight set -> violent
  counter) observed 0.090 vs marginal 0.260 -- i.e. LESS likely, a null result for H1 (full
  500-shuffle p in `numbers.json["evaluate"]`). All results in-sample; the out-of-sample claim
  belongs to Conor's multi-year laptop run.

## D45 — Phase 5 fold-construction fix (2026-12-27, PM)

- The LOYO fold builder in `src/07_evaluate.py` collapsed Conor's 5-year run to ONE fold (0
  training reps) because canonical `player_id` = `{team}_{side}_{jersey}` omits the year and
  jersey numbers repeat between years (README), so every year shared "player" ids transitively.
- Fix: year-scope the identity — merge/disjointness key on `(year, player_id)`. LOYO now yields
  one fold per year (5 folds); the genuine-recurrence union-find merge is kept (testable via
  `build_folds(..., cross_year_identity=True)`) and never fires on jersey collisions. Added
  `TestPhase5FoldScoping` (4 tests). See STATE.md D45.

## D46 — Phase 5 evaluation: degenerate held-out folds skipped, not a crash (2026-12-27, PM)

- **Bug:** after D45 (5 held-out-year folds), Conor's 07 re-run crashed on the Brier loss with
  a "0 sample" error — a held-out year with 0 (or single-class) labelled reps for OL/DL made
  `brier_score_loss`/`log_loss` raise on the empty/single-class pooled fold.
- **Fix (no methodology change):** skip degenerate folds (0 samples / single-class held-out /
  single-class train), record each as `None` with a note in
  `numbers.json["evaluate"]["folds"]["outcome_prediction_skips"]`, pool over non-degenerate
  folds only. `_metrics` returns `None` for empty/single-class instead of raising.
- **Tests:** `TestPhase5DegenerateFolds` (3); Phase5 + FoldScoping + static-guard subset green
  (21 tests). seed=42.

## D47 — Phase 5 evaluation: pose-derived objective outcome wired as the default LOYO label (2026-12-28, PM)

- **Context (Conor's multi-year run):** the charting win/loss label covers 2026 only (~93% of
  labels), so leave-one-year-out OUTCOME prediction degenerates with it (2022–2025 have 0
  labelled reps; the 2026 fold has a single-class training set). Conor has body3d for
  ~1,315/1,735 clips spanning all years, and 03 already writes objective pose-derived outcomes
  to `artifacts/outcomes.parquet` (one row per body3d clip). TASK.md step 2 mandates "1–3
  objective pose-based outcomes"; step 5 is the out-of-sample outcome prediction.
- **Wiring (`src/07_evaluate.py`, no methodology change beyond the outcome variable):** added
  `--outcome {pose,charting}` (default `pose`). `pose` reads `outcomes.parquet` and builds a
  rep-level binary outcome from `rusher_passed` (`rusher_passing_m > 0`: the rusher's (DL) pelvis
  passed the blocker's (OL) pelvis plane along the rush axis by the window end; rep-level = mean
  `rusher_passing_m` over the rep's clips > 0). DL win = rusher passed; OL win = not passed.
  `charting` keeps the analyst label PROVISIONAL_P1_v1 (2026 only) as the secondary/diagnostic
  path and reports its degenerate folds honestly (D46 skip logic, no crash).
  `numbers.json["evaluate"]["outcome_prediction"]` now records `outcome`, `outcome_note`,
  `pose_outcome` and per-task `n_labelled`.
- **Why non-degenerate:** the pose outcome exists for every body3d clip across years, so each
  year contributes labelled reps and LOYO yields non-empty, two-class folds.
- **Tests:** new `TestPhase5PoseOutcome` (2: clip→rep aggregation incl. missing; multi-year pose
  outcome in every year → 5 folds, no degenerate skips, non-null LOYO metrics). Phase5 +
  FoldScoping + DegenerateFolds + PoseOutcome + static guards (NoHardcodedCardinality,
  EncodingSafety, WindowsSafe) green (30 tests). seed=42.

## D48 — body3d root defaults to `<raw>/body3d` (2026-12-28, PM)

- **Conor (via Main):** “the folder is body3d and it is in the raw folder” — his body3d
  `<clip_id>.npz` files (~1,315) live at `<raw>/body3d`, inside the raw data folder. This
  **overrides the D33 explicit-path convention for body3d only**: he does not want a separate
  `body3d_root` path cell.
- **Change (path resolution only, no methodology change):** `src/03_features.py:resolve_body3d_root()`
  now treats `SHRINE_BODY3D` empty (`""`) as “default to `<raw>/body3d`” (used if it exists and
  holds ≥1 `.npz`) instead of “explicit none”. A non-empty `SHRINE_BODY3D` is unchanged (explicit
  override wins); the unset candidate list is unchanged (direct-script / `run_all.sh`
  reproducibility). Notebook 03's path cell now sets `body3d_root = raw / "body3d"` (derived from
  `raw`, not a hand-edited path) and degrades to None when that folder is absent, so Conor just
  runs all cells. 04 reuses 03's resolver, so Phase 3 inherits the same default.
- **Tests:** `TestWindowsSafe.test_body3d_default_and_explicit_override` (renamed from
  `test_body3d_explicit_none_env`) asserts the new default
  (empty `SHRINE_BODY3D` + a raw dir with a `body3d` subfolder resolves to `<raw>/body3d`, and a
  non-empty `SHRINE_BODY3D` still wins). Docstrings + `PHASE3_SPEC.md` note the default.
