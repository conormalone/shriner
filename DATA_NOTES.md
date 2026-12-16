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
