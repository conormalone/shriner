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

## Conor's answers — 2026-12-15 22:38

- **Q2 (folds) — ANSWERED: "just build it assuming there are full years."** Implement the brief as written: leave-one-year-out folds, with the player-disjoint assertion and the "merge years when IDs recur" rule. Do NOT substitute player-grouped folds as the primary scheme. On the one-day sample the fold degenerates (a single year); the code must handle that without failing and say so plainly in the report (no arbitrary gate). Build so a full five-year drop of pose data runs unchanged.
