# PHASE 0 SPEC — canonicalize + audit (src/00_canonicalize.py, src/01_audit.py)

Owner: PM. Binding inputs: `TASK.md` (Conor's brief), `DATA_NOTES.md` (D5–D11).
Coder: implement exactly this. Where this spec is silent, do not invent a substitute — stop and ask the PM.

## Scope (from TASK.md, step 0)

"0. Canonicalize and audit (00, 01). Don't assume a schema; discover it, then convert to canonical Parquet
(rep_id, player_id, role, year, frame_idx, t_ms, keypoint, x, y, z, conf, plus a reps table with IDs, year,
rep type, label) that all later code reads. Audit: reps by year and position; two players per rep; OL vs. DL;
rep type; player IDs and whether any player appears in more than one year; true sampling rate; snap/contact
marker; label encoding and coverage (define the exact mapping of the grades to win/loss and whose
perspective); keypoint order, units, confidence; vertical axis (infer it: foot keypoints vary least, head
above feet); missingness by group, especially wrists/hands in the contact window; bone-length stability;
identity swaps; jitter. ... Partial labels → use the labeled subset and report the funnel."

Data reality (D5/D6): only 2026-01-25 has pose/masks: 3 periods, 86 reps, 143 clips (set A 89 / B 54),
cameras EZ/EZ2. charting.csv covers 2026-01-23..25; only the 2026-01-25 rows are joinable to pose.
grades.csv has zero 2026-01-25 reps. No videos/, no body3d/.

Provisional defaults in force (proposed to Conor, not yet confirmed — label every use as PROVISIONAL):
P1 primary label = charting.csv outcome for the pose-tracked player, matched by side+jersey;
   binary win = outcome == "positive" vs neutral+negative; 3-class kept alongside.
P2 folds = the brief's own scheme: leave-one-year-out, player-disjoint assertion, merge years if player
   IDs recur (Conor, 22:38 15 Dec, D12). On the one-day sample this degenerates to one fold; Phase 1+
   must report that plainly and must not crash. Not used in Phase 0 except that the canonical tables must
   carry year, rep_id, player_id, team, side, jersey so the grouping is available.
P3 geometry = 2D pixel space with per-clip field-line-derived metric scale for cross-player measures;
   3D only for within-player angles/orientation. Phase 0 only audits feasibility (masks present, what
   they encode); no scale is fitted yet.

## Deliverables

1. `src/00_canonicalize.py` — reads raw, writes canonical Parquet to `artifacts/` (symlink, gitignored).
2. `src/01_audit.py` — reads canonical (+ raw where a cross-check is the point), writes:
   - `outputs/numbers.json` (section `audit`; see schema below)
   - `outputs/audit_report.md` (human-readable, every number traceable to numbers.json keys)
3. `tests/test_checks.py` — Phase 0 tests (see below).
4. `run_all.sh` — runs 00 then 01 (later phases append); `set -euo pipefail`, uses the venv python
   (`/mnt/project_data/shrine_venv/bin/python`, override via `$PY`), writes nothing to raw data.
5. PM updates `STATE.md` and `DATA_NOTES.md` with new decision IDs.

## Canonical schema (exact)

Long-format pose tables. All are written with explicit dtypes and deterministic row order
(sorted by clip_id, player, frame_idx, keypoint in the file's own order). No row-count filtering:
every row in the raw pose table for the 2026-01-25 clips is carried through, including all-NaN keypoints.
`z` is NaN for 2D; `x`,`y` NaN for 3D.

### artifacts/clips.parquet (143 rows)
`clip_id` str, `rep_id` str, `set` str, `period` str, `rep` int, `camera` str, `year` int,
`frames` int, `fps` float, `width` int, `height` int,
`pose_first_frame` int, `pose_last_frame` int,
`rep_start_frame` float (nullable), `contact_frame` float (nullable), `rep_end_frame` float (nullable),
`n_frames_pose` int (= pose_last - pose_first + 1),
`has_contact` bool, `has_rep_start` bool,
`t_start_rel_ms` float (rep_start - pose_first)/fps*1000, nullable,
`t_contact_rel_ms` float (contact - pose_first)/fps*1000, nullable,
`t_end_rel_ms` float (rep_end - pose_first)/fps*1000, nullable,
`n_players` int (distinct `player` in pose2d for the clip; must be 2 everywhere).

### artifacts/pose2d.parquet (23 keypoints × 2 players × 41,153 frames = 1,893,038 rows expected)
`clip_id` (dictionary-encoded str), `rep_id` str, `year` int, `player` str (`offense`/`defense`),
`role` str (= `OL` when player=offense, `DL` when defense), `player_id` str nullable (scheme below),
`jersey` float nullable (rep-level resolved jersey, see below),
`frame_idx` int32 (raw clip frame number), `t_ms` float32 (= (frame_idx - pose_first_frame)/fps*1000),
`keypoint` str (one of the 23 `body_and_feet` names from keypoints.csv, in keypoints.csv index order),
`x` float32 (cleaned `*_x_clean`), `y` float32 (cleaned `*_y_clean`),
`x_raw` float32 (`*_x`), `y_raw` float32 (`*_y`),
`conf` float32 (`*_score`), `flag` int8 (`*_flag`: 0 measured, 1 relabeled, 2 filled ≤0.25 s, 3 none),
`z` float32 = NaN.
Raw `box_x1..y2` are carried into a separate small table `artifacts/boxes2d.parquet`
(clip_id, player, frame_idx, box_x1, box_y1, box_x2, box_y2) — not melted, one row per player-frame.

### artifacts/pose3d.parquet (26 joints × 2 players × 41,153 frames = 2,139,956 rows expected)
Same columns as pose2d except no raw/x_raw/y_raw/flag; has `x`,`y`,`z` float32 from pose3d,
`conf` float32 from `<joint>_conf` (pelvis_conf for... see note). Keypoint = joint name from
joints3d.csv order (26 names: pelvis, spine_1..5, head, head_end, left_clavicle, left_shoulder,
left_elbow, left_wrist, right_clavicle, right_shoulder, right_elbow, right_wrist, left_hip, left_knee,
left_ankle, left_foot, left_toe, right_hip, right_knee, right_ankle, right_foot, right_toe).
NOTE: pose3d has `pelvis_conf` but no pelvis_x/y/z columns (verified). The pose is pelvis-relative by
README, so pelvis is the origin: emit the pelvis row with x=y=z=0, conf=pelvis_conf, and record this in
DATA_NOTES plus as `audit.keypoints.pelvis_handling` = "origin_zero" with the column list that was found.
Do not emit a pelvis row with conf from another joint.

### artifacts/pose2d_full.parquet (133 keypoints)
`clip_id` (dict), `rep_id` str, `player` str, `role` str, `frame_idx` int32, `t_ms` float32,
`keypoint` str (name from keypoints.csv `name`, 133 values), `x` float32, `y` float32, `conf` float32.
No cleaning columns in raw pose2d_full; `x`/`y` are the raw values. 10,946,698 rows expected
(133 × 2 × 41,153). Write in batches/clip-chunks; do not hold all rows in memory.

### artifacts/reps.parquet (86 rows)
`rep_id`, `period`, `rep`, `date`, `team` (practice squad: East/West), `drill`, `year`, `n_clips` int,
`n_clips_pose` int,
per role (`offense`, `defense`) wide columns:
`jersey_<role>` float nullable, `jersey_agree_<role>` bool nullable (both clips agree when 2 clips),
`player_id_<role>` str nullable, `position_<role>` str nullable (charted position, when matched),
`outcome_<role>` str nullable (positive/neutral/negative),
`win_<role>` float nullable (1.0 if outcome==positive, 0.0 if neutral/negative, NaN if no outcome),
`label_source_<role>` str (one of `jersey`, `unique_side`, `none`),
`n_chart_rows_<role>` int (how many charting rows that rep+side has).
Plus `outcome_combo` str nullable (e.g. `pos/neg` for (offense,defense), `NA` where either missing) and
`label_mapping_version` str = `PROVISIONAL_P1_v1`.

### artifacts/players.parquet
`player_id`, `team` (East/West), `role` (OL/DL), `side` (offense/defense), `jersey` float,
`n_reps` int, `n_clips` int, `periods` (comma-joined, sorted), `positions` (comma-joined unique charted
positions, blank if none).

## Player identity (D11)

- `team` = reps.team (East or West practice squad).
- `side` = pose `player` (offense/defense); `role` = OL/DL.
- Jersey per clip from `jerseys.csv` (player column offense/defense). Format as integer-valued float.
- Rep-level jersey: if both clips have a non-blank jersey for that player and they agree → use it,
  `jersey_agree_<role>`=True. If they disagree → log the rep in the audit (`jersey_disagreements`),
  use the clip-level value in the long table?? NO: for the rep table use NaN and `label_source`=
  `none`; clip-level jersey still kept in the long table where read. If one clip has a value and the
  other blank → fill from the non-blank one, `jersey_agree_<role>`=NaN (not two readings to compare).
  If both blank → NaN.
- `player_id` = `{team}_{side}_{jersey}` lowercased, e.g. `east_offense_51`. When jersey unresolved →
  player_id = NULL (no fabricated ID; these clips stay in the pose tables but cannot be grouped).
- Report: how many of 143 clips / 86 reps have a resolved jersey per role; blank counts raw vs filled;
  blank-by-clip-set (A/B) and by camera; jersey agreement between clips.

## Label matching (PROVISIONAL P1)

- For each rep and role: charting rows with `side == role` (offense/defense).
- Match on `charting.jersey == rep-level jersey_<role>` (exact, integer compare).
  `label_source`=`jersey`. If jersey resolved and 0 rows match → `none`.
- If jersey unresolved and the rep+side has exactly one charting row → `unique_side` (match that row).
- If jersey unresolved with >1 charting rows for that side → `none` (do not guess).
- `win_<role>` = 1 if outcome == "positive", else 0 for "neutral"/"negative"; NaN if outcome blank or
  unmatched. 3-class outcome retained.
- Audit the label funnel separately for offense and defense and for the binary label used downstream:
  reps(86) → jersey resolved → charting row matched → outcome non-blank → binary defined.
- Audit the joint offence×defence outcome table over matched reps; report how many reps have both.
- Attempt grades.csv join: must report 0/86 rows, and state grades cannot be used (D8).

## Audit computations (01_audit.py)

Every number: printed/written with its denominator. No arbitrary pass/fail gates; "n small / descriptive"
labels only. All audits run over the canonical artifacts (and raw only for cross-checks). Seed 42 where
random sampling is used (jitter/swap examples).

Required audit blocks (keys in numbers.json under `audit`):

1. `inventory` — counts: days with pose, periods, reps, clips, players; by period/camera/set; clips per rep
   (1 vs 2); reps with 2 clips. Check every clip yields exactly 2 players; count of players per clip.
2. `periods` — per period: reps, clips, set split, cameras, timestamps (min/max), drill names.
3. `players` — n unique player_ids resolved; by role/team; reps per player distribution; clips/reps with
   unresolved jersey; jersey disagreements; whether any player_id appears in >1 year (expect No, one
   year); positions charted per role counts (e.g. OT/OG/C/DT/DE/EDGE/...).
4. `timing` — fps (unique values, n), effective sampling rate from measured consecutive frame deltas
   (median, min, max, count of gaps ≠1 frame, per clip), frame-index monotonicity/duplicates; n_frames_pose
   stats; pose coverage relative to rep window; pose_first/last vs rep_start/contact/end; clip length stats.
5. `contact_marker` — n clips/reps with contact_frame; missing count and which period/camera/set they
   belong to; median/quartiles of (rep_start→contact) frames and seconds; contact inside pose range count;
   whether contact is before pose_first / after pose_last; rep_start availability; rep_end availability.
   Confirm no separate "snap" column exists.
6. `keypoints` — 2D: 23 names in order, index mapping from keypoints.csv; 3D: 26 joints in order (state
   pelvis handling); 2D-full: 133 names, count of hand/face/feet groups. State units: 2D = pixels from
   top-left (1280×720), 3D = metres, per-player pelvis-origin, camera axes, standard-size body (README).
   Confidence: `conf` distribution (quantiles, mean, min, max, share ≥ 0.5/0.65/0.9) per source (2d,
   2d_full, 3d); counts of missing score; flag distribution (0/1/2/3) overall and by keypoint group
   (wrists, hands, shoulders, lower body) and by set. 2D cleaning `_flag` vs `_score` relation (e.g. flag
   2/3 have NaN x_clean/y_clean? how much).
7. `units_vertical_axis` — empirical vertical-axis inference: (a) 3D: for each candidate axis, median
   (head - ankle) and median (head - foot) per frame across all clips/players, plus variance of foot
   keypoints per axis; pick the axis where head is above feet (and sign); report stats for all 3 axes so
   the choice is auditable. (b) 2D pixels: head y vs ankle y (note pixel y down; report sign/median).
   (c) pelvis-relative check: 3D pelvis absent or (0,0,0), median head height above origin ~ metres.
8. `missingness` — by source, role, set, period, keypoint: share of NaN x/y, share conf < threshold, share
   flag==3, over all core frames. Focus table for wrists (left_wrist,right_wrist), elbows, and hands
   (the hand keypoints in pose2d_full) in the CONTACT WINDOW vs BEFORE:
   contact window defined as [contact_frame, contact_frame + round(0.5*fps)] (report this definition
   verbatim); before = [pose_first_frame, contact_frame - 1]; also report ±0.25s window.
   Report per set A/B and per role, plus number of clips/reps with any wrist observation in window;
   "usable" definition = flag in {0,1} and conf ≥ 0.5 (report; also the same at 0.65 for context).
   Also missingness by frame relative to contact (e.g. 5-frame bins from -15 to +30) for wrists — compact.
9. `bone_length` — per clip×player: upper arm (shoulder-elbow) and forearm (elbow-wrist) lengths from
   2D cleaned coords (pixels) and 3D (metres). Report median and IQR of per-series coefficient of
   variation, share of frames with |len - median|/median > 20% per series and overall, counts of series
   with any observation; and whether 3D lengths are constant by construction (if CV ≈ 0 exactly, say the
   check is uninformative for 3D, per TASK). Also 2D shoulder width, torso length (midshoulder-midhip or
   shoulder-hip) stats in pixels and 3D metres (standard-size check).
10. `identity_swaps` — a stated proxy (the data has no ground-truth identity): per clip×player×keypoint
    check frame-to-frame position jump of shoulders/hips/wrists in 2D; also whether the two players'
    shoulder midpoints cross/jump. Define: a "swap-suspect frame" = either player's shoulder midpoint moves
    > 100 px in one frame OR both players' midpoints exchange relative order across the line joining them.
    Report counts by set A/B, affected clips list (top 20) with per-clip counts, and a simple alternative
    proxy if the above is uninformative (e.g. 2D poses crossing). Mark as proxy [CHECK].
11. `jitter` — second-difference (frame-to-frame acceleration) RMS/median for shoulders, hips, wrists in
    2D cleaned pixels and 3D metres, per set A/B, computed on frames with consecutive valid observations;
    report median per series, IQR, and the 2D/full pose score distributions. Also first-difference median
    (pixels/frame, m/frame) for context. No smoothing applied in Phase 0.
12. `labels` — charting rows for the day: row counts by side, outcome counts (blank counted), position
    distribution, jersey coverage; funnel per role (see above); matched outcome distribution; binary win
    rates per role; offense×defense combo table; inter-camera label consistency is by construction (one
    charting row per rep+player) — just state that labels are rep-level; grades overlap 0. Label mapping
    documented verbatim in numbers.json under `label_mapping`.
13. `masks` — presence of masks dirs; counts of field_lines / end_zone / jersey_numbers npz files and
    overlap with the 143 clip_ids; shape/dtype of a sample (packed bits; 360×640); for field_lines:
    per-clip frames covered vs clip frames (e.g. n mask frames), score stats, how many frames have any
    line; whether a per-clip metric scale looks derivable (e.g. sample of mask count/distribution) —
    descriptive only. 64 end_zone clips: which periods/cameras.
14. `qc_notes` — plain-text list of observations/caveats: e.g. pose stops before rep_end; contact missing
    for 29; any period with 2 cameras; set B share; one-year data so multi-year questions N/A.

Also write `outputs/audit_report.md`: sections mirroring the above with short tables and the headline
numbers, and a "What this means for Phase 1" section (3-6 bullets: contact marker 114/143, wrist/hand
missingness, vertical axis, geometry feasibility, label funnel).

## numbers.json structure

```
{
  "meta": {"generated_by": "src/01_audit.py", "seed": 42, "git_commit": "...", "generated_at_utc": "..."},
  "label_mapping": {"version": "PROVISIONAL_P1_v1", "definition": "...verbatim..."},
  "audit": { ... the 14 blocks above ... }
}
```
`numbers.json` must be valid JSON with no NaN/Inf (convert to null). Deterministic except
`generated_at_utc` and `git_commit` (exclude those from the determinism diff — provide
`--no-stamp` or compare all other keys). 01_audit.py must read `outputs/numbers.json` if present and
replace only `audit`/`label_mapping`/`meta` keys it owns, preserving other top-level keys for later phases.

## Tests (tests/test_checks.py, Phase 0 subset)

- schema: canonical tables exist, columns/dtypes as specified, expected row counts from raw metadata
  (pose2d: 23×2×Σn_frames_pose; pose3d: 26×2×Σn_frames_pose; pose2d_full: 133×2×Σn_frames_pose);
  one row per (clip, player, frame, keypoint), no duplicates; clips.parquet has 143 rows, reps 86;
  every clip has exactly 2 players.
- no fabrication: NaN counts in x/y match non-null raw counts (spot check 3 clips); pose3d pelvis handled
  per spec; no NaN/Inf in non-null x/y/z where raw finite.
- deterministic: re-running 00 on a subset (or full) produces byte-identical/row-identical artifacts
  (sort order checked); 01 numbers identical except stamp.
- labels: win_<role> ∈ {0,1} where not null; 0 overlap with grades rep_ids; counts by role identical
  between reps.parquet and audit numbers.

## Acceptance criteria (PM signs off only if all pass)

1. `python src/00_canonicalize.py` and `python src/01_audit.py` run from repo root with no args, exit 0,
   on the raw path `~/data/shrine`, write to `artifacts/` and `outputs/`. No writes to raw.
2. All four canonical tables + boxes exist; row counts match the expectations computed from raw.
3. numbers.json is valid JSON without NaN, contains all 14 audit blocks with the required sub-keys.
4. outputs/audit_report.md exists with headline numbers and the Phase-1 implications.
5. tests/test_checks.py passes (`python -m pytest -q tests/test_checks.py` or plain python runner).
6. Runtime reported; peak RSS reported; no single allocation of the full 133-keypoint table; chunked.
7. Commit + push with a clear message; STATE.md and DATA_NOTES.md updated.
8. Coder reports: files, runtime, row counts, headline numbers, anything that differed from this spec
   (with why), and any [CHECK] items.
