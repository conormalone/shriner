# PHASE 2 SPEC — features (src/03_features.py)

Owner: PM. Binding inputs: `TASK.md` step 2 (Conor's brief, quoted verbatim below), `DATA_NOTES.md`
(D5–D25), `PHASE1_SPEC.md`, `STATE.md`, artifacts in `artifacts/` (`clean_trajectories.parquet`,
`clips.parquet`, `reps.parquet`, `qc_report.json`), body3d sample at `/mnt/project_data/body3d_sample`.

Coder: implement exactly this. Where this spec is silent, do not invent a substitute — stop and ask
the PM. Do not commit or push: report back, PM reviews and commits.

## Scope — TASK.md step 2, verbatim

> "2. **Features (03)** → `artifacts/features.parquet`, `feature_definitions.md`.
>
> Compute at 60 Hz after smoothing, then aggregate into ~100 ms bins (mean for positions and angles, peak for speeds,
> so swat speed survives). Align every rep at contact. Contact = first frame a wrist stays within d of the opponent's
> torso line for ≥ 5 frames (d from the distance distribution); plot 25 random reps to check. Rep window: 0.25 s before
> contact to resolution (cap 3 s).
>
> Use the opponent's body frame (origin mid-shoulders, x along the shoulder line, y up, z forward) and 3D distances.
> Normalize by the owner's 3D shoulder width or torso+leg length.
>
> OL vector: hand width ÷ DL shoulder width; hand penetration L/R in the DL's frame (0 = midline, ±0.5 = his shoulders);
> elbow angle L/R and angular velocities; punch asymmetry |θL − θR|; pad-level differential (shoulder-midpoint height
> above ground, each ÷ own torso+leg length).
>
> DL vector: wrist elevation L/R relative to own shoulder midpoint ÷ own shoulder width; elbow angular velocities L/R;
> peak wrist speed; closing velocity (rate of change of shoulder-midpoint distance); hand penetration L/R into the
> OL's frame.
>
> For Q1, at contact, +0.25 s and +0.5 s: also knee flexion, hip flexion, trunk lean (sinking vs. folding at the waist),
> a balance proxy.
>
> Z-score per role inside training folds only.
>
> Outcomes: the analyst grade is primary. Also build 1–3 objective pose-based outcomes (pair displacement along the
> rush axis, rusher's pelvis passing the blocker's, time to separation) and check agreement with the grades."

Also binding: every result comes from a script; numbers go to `outputs/numbers.json` and
`feature_definitions.md`; `artifacts/` stays gitignored (symlink); scripts never write to raw; `src/` +
`run_all.sh` stay Windows-safe (D20): pathlib only, no POSIX-only module (`fcntl`, `pwd`, `termios`,
`os.fork`, `/proc`), `resource` only inside try/except; seed 42; chunk by clip, no full raw data in
memory; leave ~1 core free.

**Z-scoring belongs to later phases, not to 03.** `features.parquet` holds unscaled features. Later
phases fit z-scorers per role inside training folds only (leakage check there). 03 must not write a
scaler or a fitted statistic into `artifacts/`.

## Geometry decision — SETTLED by Conor (2026-12-16 19:06 GMT, via Main)

Conor, verbatim: **"I have all of body3d"** — his laptop has body3d for the whole dataset (all 143
clips of the day and the other years). So the shared camera frame from body3d is the plan of record
for Phase 2: `keypoints_3d + camera_t` (metres along camera axes) + `focal_length`, per the README.
The 2D-pixel + field-line-scale fallback is NOT the plan of record — keep it only as a one-paragraph
documented note in `feature_definitions.md` and never normalise by a projected 2D shoulder span
(TASK.md forbids it). On this Pi the only body3d file is the dev fixture
`/mnt/project_data/body3d_sample/2026-01-25_west_1on1_ol_vs_dl_r037_EZ.npz` (one clip, 287 frames,
2 players); the notebook must accept a body3d root and report coverage per clip ("n clips with
body3d / n clips"); missing body3d for a clip is reported, not a crash. Recorded as D26.

**Primary geometry = body3d (SAM 3D Body) shared camera frame.** `keypoints_3d +
camera_t` puts both players' 70 keypoints in ONE camera frame in metres (camera axes: x right, y down,
z away), which is what the brief's opponent body frame, 3D distances, penetration, pad-level
differential and closing velocity require. `pose3d`/`pose2d` cannot supply inter-player geometry
(pose3d is per-player pelvis-relative; 2D pixels have no metric scale — the brief forbids normalising
by a projected 2D shoulder span).
`artifacts/body3d` coverage is discovered at runtime per clip (`<clip_id>.npz` in the body3d root);
coverage is reported with denominators, never assumed. On the day: set A = 89/143 clips in this
release's metadata; the sample staged on this machine is one clip (r037_EZ), so the b3d block covers
1 clip here and 0 features are dropped or faked elsewhere. Whatever coverage the laptop run finds
(Conor says all of body3d) is simply reported per clip.

**Within-player block = NVIDIA pose3d from `clean_trajectories.parquet` (`*_smooth`, already 12 Hz
smoothed in Phase 1), computed for ALL clips.** These are exactly the brief's within-player features
(elbow angles/angular speeds, punch asymmetry, wrist elevation, wrist speed, knee/hip flexion, trunk
lean, balance proxy). They cannot supply opponent-frame/pad-level/penetration/closing features; those
stay NaN without body3d. The two blocks are separate column groups (`b3d_*`, `n3d_*`), never mixed
into one column.

**Documented note only, NOT implemented in 03:** a 2D-pixel + field-line metric-scale fallback for
clips without body3d. Conor's answer ("I have all of body3d", 2026-12-16 19:06) means this is not
the plan of record; it stays as a one-paragraph "Documented alternative (not implemented)" note in
`feature_definitions.md`: Phase 0 (D18) showed field-line masks exist for 143/143 clips (94.9% of
frames have a line), the metric scale was never fitted, and normalising by a projected 2D shoulder
span is forbidden by TASK.md. Do not implement it.

Other CHECK items this spec adopts (recorded in `numbers.json["features"]["definition"]` and in
`feature_definitions.md`, each with a `[CHECK]` marker):

- **Vertical = camera y.** body3d/pose3d y axis is down; "up" is taken as the camera `-y` axis
  (cameras are assumed level; no calibration exists). Pad level, trunk lean, wrist elevation and
  the body frame's y axis all use it.
- **Ground / pad level.** No ground plane exists in the data. `pad_level` uses the player's own
  foot-floor proxy: the lowest foot keypoint in that frame (`max` of camera-frame y over
  `left_ankle, right_ankle, left_heel, right_heel, left_big_toe_tip, right_big_toe_tip,
  left_small_toe_tip, right_small_toe_tip`). `[CHECK]`
- **Torso line** for pose-based contact = the 3D segment from the opponent's hip midpoint to his
  shoulder midpoint. `[CHECK]` (brief wording allows the shoulder line; the spine segment is the
  reading adopted).
- **d from the distance distribution** = the pooled 5th percentile of the per-frame wrist-to-
  opponent-torso-line distances (defined exactly below), computed at runtime. `[CHECK]`
- **Contact anchor**: supplied `clips.contact_frame` where present; otherwise the pose-based detector
  above (body3d clips only); otherwise no anchor (no bin rows). `[CHECK]`
- **Rush axis** = horizontal unit vector from the DL's shoulder midpoint toward the OL's shoulder
  midpoint at the window start frame (defined below). `[CHECK]`
- **"Passing"** = the DL's pelvis (hip midpoint) crosses the OL's pelvis plane along the rush axis
  by the window end. `[CHECK]`
- **Labels** remain PROVISIONAL_P1_v1 (D14); agreement between objective outcomes and the grades is
  reported, not used to tune anything. `[CHECK]`
- body3d depth/size come from one camera and a guessed lens (README) → absolute metre scale is
  approximate; features therefore lean on ratios and per-player normalisation, and the outcomes
  report metres as-is with that caveat. `[CHECK]`

## Inputs (read-only)

- `artifacts/clean_trajectories.parquet` — 4,032,994 rows; columns used: `source`, `clip_id`,
  `player`, `role`, `player_id`, `frame_idx`, `keypoint`, `x_smooth`, `y_smooth`, `z_smooth`,
  `drop_2d_wrist_contact` (source `"3d"` only for the n3d block; 2D `x,y` for the identity check).
- `artifacts/clips.parquet` — 143 rows: `clip_id, rep_id, year, period, camera, set, fps,
  pose_first_frame, pose_last_frame, contact_frame, rep_end_frame`.
- `artifacts/reps.parquet` — 86 rows: `rep_id, win_offense, win_defense, outcome_offense,
  outcome_defense, label_mapping_version, player_id_offense, player_id_defense`.
- `artifacts/qc_report.json` — only `preprocess.smoothing.chosen_cutoff_hz` (fallback 12 with a
  printed note if absent).
- **body3d root** (optional directory): per clip `<clip_id>.npz`, arrays `frame` (F,), `keypoints_3d
  (F,2,70,3)`, `camera_t (F,2,3)`, `keypoints_2d (F,2,70,2)`; player index 0 = offense, 1 = defense
  (README). Keypoint names from `<root>/keypoints.csv` if present, else the first sorted
  `keypoints*.csv` in the root (the staged sample has `keypoints(1).csv`), else the built-in
  70-name list (record which source was used). Never load `<clip_id>_mesh.npy` or `faces.npy`.
  Required b3d keypoint names: `nose, left_shoulder, right_shoulder, left_elbow, right_elbow,
  left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle,
  left_heel, right_heel, left_big_toe_tip, right_big_toe_tip, left_small_toe_tip,
  right_small_toe_tip`. If the names file is present but a required name is missing → raise
  `RuntimeError` naming the file and the missing names. If a present `<clip_id>.npz` cannot be read
  or lacks a required array → raise `RuntimeError` naming the path/array. A clip with no
  `<clip_id>.npz` is simply a clip without body3d (coverage, no failure).
- Required n3d joints (clean_trajectories source `"3d"`): `pelvis, left_shoulder, right_shoulder,
  left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee,
  left_ankle, right_ankle`. Missing → raise `RuntimeError` naming the missing joints.

### Path resolution (same style as 00/01/02)

- `SHRINE_RAW` (default `~/data/shrine`), `SHRINE_ARTIFACTS` (default `<repo>/artifacts`),
  `SHRINE_OUTPUTS` (default `<repo>/outputs`), `SHRINE_BODY3D` (optional) + `--no-stamp` flag
  (writes `null` for `git_commit` and `generated_at_utc` in `numbers.json["features"]["meta"]`).
- body3d root candidates, in order, all printed with `exists()`:
  `SHRINE_BODY3D` env if set (that one only); else `RAW/"body3d"`, `REPO/"body3d"`,
  `REPO.parent/"body3d"`, `Path("/mnt/project_data/body3d_sample")`,
  `Path.home()/"data"/"body3d_sample"`. First candidate that is a directory containing at least one
  `*.npz` is used. None found → body3d block empty, coverage 0/n, `body3d_coverage.root = null`,
  candidates listed; the script continues (no failure).
- Required inputs missing/unreadable → `FileNotFoundError`/`RuntimeError` naming every path tried and
  the env var to set (the only legitimate failures). List what was found before raising.
- Runtime, peak RSS (via optional `resource`), and row counts printed at the end in 02 style.

## Definitions (exact)

### Shared frame and body frame (body3d)

- Per clip with body3d, on the clip's frame grid `pose_first_frame..pose_last_frame`: map npz `frame`
  values to `frame_idx`; any grid frame absent from the npz is NaN; npz frames outside the grid are
  ignored (counted). Positions `P(p, kp, f) = keypoints_3d[f, p, kp, :] + camera_t[f, p, :]`, metres.
  `p = 0` offense (OL), `p = 1` defense (DL).
- **Body3d smoothing (done here):** identical rules to Phase 1, per (clip, player, keypoint)
  coordinate series on the frame grid: observed = finite x,y,z; linearly fill internal gaps of
  ≤ 3 frames between observed frames only; 4th-order zero-phase Butterworth
  `butter(4, fc/(fps/2), 'low')` + `filtfilt` at the chosen cutoff (from `qc_report.json`,
  expected 12 Hz) per coordinate; remaining NaNs linearly interpolated for the filter only and
  re-masked to NaN; series with < 16 finite frames copy the unfiltered value and are counted;
  `conf`/flags not applicable. Speeds are taken from the smoothed series. Report
  `n_series_total`, `n_series_skipped_short`, cutoff and cutoff source.
- Derived points per frame (all 3D, shared frame): `shoulder_mid = (left_shoulder+right_shoulder)/2`;
  `hip_mid = (left_hip+right_hip)/2` (**pelvis := hip_mid**; body3d has no pelvis keypoint);
  `ankle_mid = (left_ankle+right_ankle)/2`;
  `shoulder_width = |left_shoulder − right_shoulder|`;
  `torso_len = |shoulder_mid − hip_mid|`;
  `leg_len = 0.5·(|left_hip−left_ankle| + |right_hip−right_ankle|)`;
  `torso_leg_len = torso_len + leg_len`.
- **Body frame** of a player at frame t (opponent frame for penetration): origin = that player's
  `shoulder_mid`; `x = unit(left_shoulder − right_shoulder)` (towards the player's anatomical left);
  `u = (0,−1,0)` (camera up); `y = unit(u − (u·x)x)`; `z = x × y` (player's forward / facing).
  A wrist's lateral coordinate in a frame: `((P_wrist − shoulder_mid) · x) / shoulder_width`:
  0 = midline, +0.5 = the frame owner's left shoulder, −0.5 = his right shoulder.
- Units: metres unless stated; angles in degrees: angle at joint B between (A−B) and (C−B) =
  `degrees(arccos(clip(u·v/(|u||v|), −1, 1)))`, 180 = straight limb; NaN if either vector is zero.
- Speeds/angular velocities at 60 Hz from the smoothed per-frame series (forward difference,
  as in Phase 1): `v(t) = fps·(p(t+1) − p(t))` assigned to frame t; NaN when either frame is NaN;
  the last frame of the clip grid has no speed. Angular speed `|dθ/dt|` likewise
  `fps·|θ(t+1) − θ(t)|` deg/s. Closing velocity uses distance `d_sh(t) = |shoulder_mid_self −
  shoulder_mid_opp|`; `closing(t) = −fps·(d_sh(t+1) − d_sh(t))` m/s, positive = approaching.
- Body-frame x/y/z recomputed from smoothed keypoints at every frame (cheap).

### Contact anchor and pose-based contact detector

- Supplied anchor: `int(clips.contact_frame)` when finite (float column).
- **Pose-based detector (body3d clips only, smoothed positions):** for player `p` at frame t,
  `δ_p(t) = min` over his two wrists of the 3D distance from the wrist to the opponent's torso
  segment `[hip_mid_opp(t), shoulder_mid_opp(t)]` (point-to-segment Euclidean distance).
  `δ_clip(t) = min(δ_offense(t), δ_defense(t))` (the 4 wrists).
  `d = np.quantile(pooled δ_clip(t) over all grid frames of all clips with body3d available, 0.05,
  method="linear")` — one global scalar computed at runtime. `contact_frame_pose` = the first frame
  `f` on the clip grid such that `δ_clip(f), …, δ_clip(f+4)` are all finite and `≤ d`
  (5 consecutive frames); `None` if no such run. The detector never looks at `contact_frame`.
- **Agreement diagnostic** on clips with body3d where both supplied and pose-detected exist:
  `n_compared`, median signed difference (pose − supplied, frames), median |difference|, share
  |difference| ≤ 5 frames and ≤ 15 frames, share pose earlier / later (denominators reported).
- **Anchor rule:** `anchor_source = "metadata"` if supplied `contact_frame` finite; else
  `"pose_body3d"` if `contact_frame_pose` is not None (body3d clip); else no anchor → no bin rows.
  Counts by source and the list of clips without an anchor go to `numbers.json`.
- **Contact-check plot:** `outputs/contact_check_plot.png` — up to 25 body3d clips with an anchor,
  chosen by `np.random.default_rng(42).choice(sorted(clip_ids), size=min(25, n), replace=False)`;
  one panel per clip: `δ_clip(t)` vs frame, horizontal line at `d`, vertical lines at supplied and
  pose-detected contact. If n = 0, write nothing and record it. Deterministic.

### Window and bins

- `fps = clips.fps`, `c = anchor frame`.
- `f_start = max(pose_first_frame, c − round(0.25·fps))` (round to nearest int; 0.25·59.9401 →
  15 frames); `f_end = min(pose_last_frame, c + round(3.0·fps), rep_end_frame if finite else
  pose_last_frame)` (3 s cap; 3.0·59.9401 → 180 frames). If `f_end < f_start` → no bins for that
  clip (counted).
- `t_rel_ms(f) = (f − c)/fps·1000`; **`bin_index = floor(t_rel_ms/100)`** (integer; bin k covers
  `[k·100, (k+1)·100)` ms relative to contact). Bin −3 is partial (window starts at −0.25 s, 5
  frames at 59.94 fps); bins end at 29 for a full 3 s window. Bins with zero frames in the window
  do not appear. **No minimum-frames-per-bin gate**: a 1-frame bin is kept and `n_frames` carries
  the count.
- One row per `(clip, player, bin)` present in the window, both players, `role` = OL for offense
  and DL for defense. `n_frames` = frames of that clip×player in that bin.
- `t_bin_start_ms = 100·k`, `t_bin_end_ms = 100·(k+1)`.
- **Aggregation:** positions/angles/elevations/flexions/lean/balance/asymmetry = **mean** of the
  finite per-frame values in the bin; speeds/angular speeds/closing speed = **max** (peak) of the
  finite per-frame values in the bin. All-NaN bin for a feature → NaN (no imputation). No gate.

### b3d features (both roles computed symmetrically; "opp" = the other player)

Per-frame quantities; column = bin aggregate as noted (mean = M, peak max = P):

| column | agg | units | per-frame definition |
|---|---|---|---|
| `b3d_hand_width_rel_opp_shoulder` | M | 1 | `|P(left_wrist_self) − P(right_wrist_self)| / shoulder_width_opp` |
| `b3d_hand_pen_left` | M | 1 | left wrist lateral coordinate in opponent's body frame (0 = opponent midline, ±0.5 = his shoulders; + = opponent's left) |
| `b3d_hand_pen_right` | M | 1 | same for right wrist |
| `b3d_elbow_angle_left` | M | deg | angle at left_elbow between left_shoulder and left_wrist |
| `b3d_elbow_angle_right` | M | deg | same right |
| `b3d_elbow_angvel_left` | P | deg/s | `|dθ_left/dt|` |
| `b3d_elbow_angvel_right` | P | deg/s | `|dθ_right/dt|` |
| `b3d_punch_asymmetry` | M | deg | `|θ_left − θ_right|` |
| `b3d_pad_level` | M | 1 | `(foot_floor_y − shoulder_mid_y) / torso_leg_len_self`; `foot_floor_y = max y` (camera y, down) over the player's `left_ankle, right_ankle, left_heel, right_heel, left_big_toe_tip, right_big_toe_tip, left_small_toe_tip, right_small_toe_tip` |
| `b3d_pad_level_diff` | M | 1 | `pad_level_self − pad_level_opp` (so OL row = OL−DL, DL row = DL−OL) |
| `b3d_wrist_elev_left` | M | 1 | `((P(left_wrist) − shoulder_mid_self)·y_self) / shoulder_width_self` |
| `b3d_wrist_elev_right` | M | 1 | same right |
| `b3d_wrist_speed_left` | P | m/s | `|dP(left_wrist)/dt|` in the shared frame |
| `b3d_wrist_speed_right` | P | m/s | same right |
| `b3d_wrist_speed` | P | m/s | `max(wrist_speed_left, wrist_speed_right)` per frame, then max in bin |
| `b3d_closing_speed` | P | m/s | `closing(t)` as defined above (positive = approaching) |
| `b3d_knee_flexion_left` | M | deg | angle at left_knee between left_hip and left_ankle |
| `b3d_knee_flexion_right` | M | deg | same right |
| `b3d_hip_flexion_left` | M | deg | angle at left_hip between left_shoulder and left_knee |
| `b3d_hip_flexion_right` | M | deg | same right |
| `b3d_trunk_lean` | M | deg | angle between `(shoulder_mid − hip_mid)` and camera up `(0,−1,0)` |
| `b3d_balance_offset` | M | 1 | horizontal `(x,z)` distance `|hip_mid − ankle_mid|` (same player) ÷ `torso_leg_len` |

All b3d columns are NaN for a clip without body3d, and for a body3d clip where a keypoint is NaN
(mean/max over finite frames; all-NaN → NaN).

### n3d features (pose3d `*_smooth`, all clips, within-player only)

Same formulas on the same joint names from `clean_trajectories.parquet` source `"3d"` (x_smooth,
y_smooth, z_smooth; pelvis-relative metres; pelvis = origin). `shoulder_width`, `torso_leg_len`,
`y_body` (camera up orthogonalised against the shoulder line), hip/ankle midpoints as above.
Column set (same aggregations): `n3d_elbow_angle_left`, `n3d_elbow_angle_right`,
`n3d_elbow_angvel_left`, `n3d_elbow_angvel_right`, `n3d_punch_asymmetry`, `n3d_wrist_elev_left`,
`n3d_wrist_elev_right`, `n3d_wrist_speed_left`, `n3d_wrist_speed_right`, `n3d_wrist_speed`,
`n3d_knee_flexion_left`, `n3d_knee_flexion_right`, `n3d_hip_flexion_left`, `n3d_hip_flexion_right`,
`n3d_trunk_lean`, `n3d_balance_offset`.

Documented caveats in `feature_definitions.md`: `n3d_wrist_speed*` is the wrist speed relative to
the player's own pelvis (pose3d is pelvis-relative), not world speed; NVIDIA knees read more bent
than they are (README) — compare within a rep or between players; no shared frame → no hand width
vs opponent, no penetration, no pad level, no closing speed in this block. Not a substitute for
the b3d block.

### Objective pose-based outcomes (`artifacts/outcomes.parquet`)

Per clip with body3d AND an anchor AND `f_end ≥ f_start` (one row per clip; rusher = DL, blocker =
OL fixed regardless of role rows). Built from smoothed b3d shared-frame positions.

- `rush_axis` = horizontal (camera x,z) component of `shoulder_mid_OL(f_start) −
  shoulder_mid_DL(f_start)`, normalized to unit length (from rusher toward blocker at window
  start). If its norm < 1e-6 or positions NaN → axis NaN, outcomes NaN, counted.
- `pair_mid(t) = 0.5·(shoulder_mid_OL + shoulder_mid_DL)`.
- **`pair_displacement_m`** = `(pair_mid(f_end) − pair_mid(f_start)) · rush_axis` (metres; + = the
  pair moved along the rush axis, i.e. the blocker was driven back).
- **`rusher_passing_m`** = `(hip_mid_DL(f_end) − hip_mid_OL(f_end)) · rush_axis` (metres; negative =
  rusher still behind the blocker along the axis at window end); **`rusher_passed`** = bool
  (`rusher_passing_m > 0`; null when undefined).
- **`sep(t)`** = horizontal `(x,z)` distance `|hip_mid_DL(t) − hip_mid_OL(t)|`; **threshold
  `sep_threshold_m`** = `np.quantile(pooled sep(t) over all frames f_start..f_end of all clips in
  this table, 0.75, linear)` (one global value from the observed distribution, computed at
  runtime, reported). **`time_to_separation_s`** = `(first frame f ≥ contact_frame within the
  window with sep(f) ≥ threshold − contact_frame)/fps` (null if never reached);
  **`separation_censored`** = bool (never reached). Also `sep_max_m` = max sep(f) over the window.
- Labels from `reps.parquet`: `win_ol` = `win_offense`, `win_dl` = `win_defense`, `outcome_ol` =
  `outcome_offense`, `outcome_dl` = `outcome_defense`, `label_mapping_version`.
- **Agreement with the grades** (`numbers.json["features"]["outcomes"]["agreement"]`): for each of
  the 3 outcomes × each of `win_ol`, `win_dl`: `n` clips with both finite, `n_label_positive`,
  `auc` = Mann–Whitney AUC of the objective outcome as a score for the win label (tie-average
  ranks; `None` with a `reason` when n = 0, one class only, or the outcome is undefined);
  for the binary `rusher_passed`: contingency counts `n_passed_won`, `n_passed_lost`,
  `n_notpassed_won`, `n_notpassed_lost` in place of AUC. Report, do not tune. `[CHECK]` (labels
  provisional).

### `artifacts/features.parquet` — exact schema

Sorted by `clip_id` asc, `player` asc (`defense` before `offense`), `bin_index` asc. Deterministic.
One row per anchored (clip, player, bin) with ≥1 frame. Columns in this order:

| column | dtype | meaning |
|---|---|---|
| `clip_id` | string (dictionary) | |
| `rep_id` | string | |
| `year` | int16 | |
| `period` | string (dictionary) | from clips |
| `camera` | string (dictionary) | from clips |
| `set` | string (dictionary) | A/B |
| `player` | string | offense/defense |
| `role` | string | OL/DL |
| `player_id` | string nullable | from clean_trajectories (rep-level canonical) |
| `bin_index` | int16 | `floor(t_rel_ms/100)` |
| `t_bin_start_ms` | float32 | `100·bin_index` |
| `t_bin_end_ms` | float32 | `100·(bin_index+1)` |
| `n_frames` | int16 | frames of the clip×player in this bin |
| `has_body3d` | bool | clip has a body3d npz (block populated) |
| `anchor_source` | string (dictionary) | `metadata` / `pose_body3d` |
| `contact_frame` | int32 | anchor frame used |
| `drop_2d_wrist_contact` | bool | Phase 1 drop flag of the rep (carried, not applied here) |
| `b3d_*` (22 columns, table above) | float32 | NaN where unavailable |
| `n3d_*` (16 columns, table above) | float32 | NaN where unavailable |

### `artifacts/outcomes.parquet` — exact schema

One row per clip with body3d + anchor (sorted `clip_id` asc): `clip_id` (string dict), `rep_id`,
`year` (int16), `set` (string dict), `anchor_source` (string dict), `contact_frame` (int32),
`f_start` (int32), `f_end` (int32), `rush_axis_x` (float32), `rush_axis_z` (float32),
`pair_displacement_m`, `rusher_passing_m`, `rusher_passed` (bool nullable), `sep_threshold_m`,
`sep_max_m`, `time_to_separation_s` (float32 nullable), `separation_censored` (bool),
`win_ol` (float32 nullable), `win_dl` (float32 nullable), `outcome_ol` (string nullable),
`outcome_dl` (string nullable), `label_mapping_version` (string).

### `outputs/numbers.json` — merged `"features"` block (exact keys)

Read existing JSON, keep `meta`, `label_mapping`, `audit`, `preprocess` as loaded, add `features`.
All JSON valid, no NaN/Inf, floats rounded to 6 dp, every share with numerator/denominator.

```
"features": {
  "meta": {generated_by, seed: 42, git_commit: str|null, generated_at_utc: str|null},
  "definition": { strings: contact_anchor, contact_pose, d_rule, window, bins, bin_agg,
                  frames, normalisers, body_frame, b3d_smoothing, rush_axis, passing,
                  separation, outcomes_agreement, zscore_note },
  "inputs": { n_clips, n_reps, clean_trajectories_rows, clips_with_contact_frame,
              clips_with_contact_frame_by_set: {A:{with,total}, B:{...}},
              cutoff_hz_used, cutoff_source },
  "body3d_coverage": { root: str|null, candidates_tried: [{path, exists}],
                       keypoint_names_source: str, n_clips_with_body3d, n_clips_total,
                       share_clips_with_body3d, by_set: {A:{with,total,share}, B:{...}},
                       n_reps_with_any_body3d, n_reps_total,
                       n_reps_all_clips_body3d, clips_with_body3d: [clip_id...],
                       n_body3d_frames_missing_on_grid, n_body3d_frames_outside_grid },
  "anchor": { n_clips_total, n_metadata, n_pose_body3d, n_none,
              by_set: {A: {...}, B: {...}}, clips_no_anchor: [clip_id...],
              d_value, delta_n_frames, delta_quantiles: {q01,q05,q10,q25,q50},
              pose_detection: {n_detected, n_none},
              agreement: {n_compared, median_signed_diff_frames, median_abs_diff_frames,
                          share_within_5_frames, share_within_15_frames,
                          share_pose_earlier, share_pose_later} },
  "window_bins": { n_clips_with_bins, n_clips_window_empty, n_rows_features,
                   n_bins_total, bins_per_clip: {min, median, max},
                   n_frames_per_bin: {min, median, max}, n_bins_by_index: {"-3": n, ...},
                   n_rows_body3d, share_rows_body3d },
  "feature_coverage": { "<column>": {n_finite, n_rows, share}, ... all 38 columns ... },
  "smoothing_body3d": { cutoff_hz, n_series_total, n_series_skipped_short },
  "identity_check": { n_clips, n_points_compared, median_px_error_direct,
                      median_px_error_swapped, share_clips_direct_closer },
  "outcomes": { n_clips_outcomes, n_degenerate_axis, sep_threshold_m,
                pair_displacement_m: {n_defined, median, q25, q75},
                rusher_passing_m: {n_defined, median, q25, q75, share_passed},
                time_to_separation_s: {n_defined, n_censored, median},
                agreement: {... as above ...} },
  "qc_notes": [strings, each with denominators]
}
```

`identity_check`: per body3d clip, on frames where both body3d and 2D pose exist, compare
`keypoints_2d` (nose, left_shoulder, right_shoulder, left_hip, right_hip) with clean_trajectories 2D
`x,y` (any finite) for the direct assignment (b3d player 0 = offense, 1 = defense) and the swapped
assignment; report median Euclidean pixel error and the share of clips where direct < swapped.
Diagnostic only; no gate.

### `feature_definitions.md` (repo root, generated by 03, committed)

Generated by the script from an in-code feature registry so it cannot drift from the code: header
(phase, source script, seed, git commit, timestamp, cutoff, note that coverage numbers come from the
run that wrote the file); the contact-anchor/window/bin definitions; a table with one row per feature
column — `column | source block | aggregation | units | definition`; a coverage table from the run
(`n_finite / n_rows`, share) for every feature column; a "Documented alternative (not implemented)"
paragraph for the 2D pixel + field-line metric scale fallback; and the `[CHECK]` list (camera
vertical, foot-floor pad level, torso line, d rule, contact anchor, rush axis, passing, provisional
labels, body3d single-camera scale).

## Deliverables

1. `src/03_features.py` — runnable, no args; writes `artifacts/features.parquet`,
   `artifacts/outcomes.parquet`, merges `"features"` into `outputs/numbers.json`,
   writes `feature_definitions.md`, `outputs/contact_check_plot.png`.
2. `tests/test_checks.py` — extend with `TestPhase2` (keep 31 existing passing).
3. `run_all.sh` — append `"$PY" src/03_features.py` after 02.
4. `notebooks/03_phase2_features.ipynb` (D20, see below).
5. Produced artifacts on this machine (Pi, 1 body3d clip) + report to PM with numbers below.

## Tests to add (`TestPhase2`, unittest style like the existing file; keep 31 passing)

Add `FEATURES_COLS`, `OUTCOMES_COLS` (exact lists/dtypes from the schemas above).

1. `test_features_exists_schema`: file exists; exact columns/dtypes/order; sorted per
   `(clip_id, player, bin_index)`; no duplicate key; `t_bin_*`, `bin_index` arithmetic;
   `has_body3d` equals clip's body3d presence; `anchor_source ∈ {metadata, pose_body3d}`;
   `clips.contact_frame` matches `contact_frame` where `anchor_source == "metadata"`;
   `drop_2d_wrist_contact` matches clean_trajectories per rep.
2. `test_bins_match_trajectories`: for ≥3 anchored clips (incl. the body3d clip if present),
   recompute window frames and bin membership from `clean_trajectories.parquet` frame grid and
   `clips.parquet`; assert the set of `(player, bin_index)` rows and each `n_frames` match exactly;
   bins with zero frames absent; no minimum-frames filtering (a 1-frame bin present if it exists).
3. `test_b3d_features_recompute`: locate a body3d clip (same resolution rule + `SHRINE_BODY3D`;
   `skipTest` if none); independently recompute from the npz + `camera_t` (own smoothing: butter 4 /
   cutoff / filtfilt, ≤3-frame fill) for one clip, both players: `hand_width_rel_opp_shoulder`,
   `hand_pen_left/right`, `elbow_angle_left/right`, `pad_level`, `pad_level_diff`,
   `wrist_elev_left/right`, `closing_speed`, `wrist_speed` at a bin; assert match to ≤1e-3
   (absolute or relative) and that the non-body3d clips have NaN b3d columns.
4. `test_n3d_features_recompute`: for ≥3 clips recompute `n3d_elbow_angle_left`,
   `n3d_wrist_elev_left`, `n3d_trunk_lean`, `n3d_wrist_speed_left`, `n3d_punch_asymmetry` from
   `clean_trajectories` `3d_smooth` for a bin; assert match ≤1e-3.
5. `test_anchor_and_pose_detection`: `numbers.json["features"]["anchor"]` counts sum to
   `n_clips_total`; `anchor_source` counts match the parquet; recompute `d` from the pooled δ rule
   (same smoothing) or assert reported `d_value` matches the independent recomputation to 1e-4;
   recompute `contact_frame_pose` for a body3d clip and assert the anchor used (where
   `anchor_source == "pose_body3d"`) or the agreement block matches; clip with supplied contact
   always `metadata`.
6. `test_outcomes`: `outcomes.parquet` schema/order; recompute for the body3d clip `rush_axis`,
   `pair_displacement_m`, `rusher_passing_m`, `rusher_passed`, `time_to_separation_s` from the npz
   and assert match; `sep_threshold_m` equals the recomputed pooled q75 over the table's window
   frames; label columns match `reps.parquet`; agreement block has n and AUC/contingency for each
   outcome × label.
7. `test_feature_coverage_and_numbers`: `numbers.json["features"]` required keys present;
   `feature_coverage` recomputed from the parquet (n_finite, n_rows, share) equals reported for all
   38 columns; `window_bins` counts match; Phase 0/1 blocks intact (`n_reps == 86`, `audit` keys,
   `preprocess` keys); `feature_definitions.md` exists and names every feature column; no NaN
   tokens in JSON.
8. `test_03_deterministic`: `@unittest.skipIf(SKIP_DETERMINISM)` — rerun 03 with temp
   `SHRINE_ARTIFACTS`/`SHRINE_OUTPUTS` (symlink clean_trajectories/clips/reps), `--no-stamp`, same
   `SHRINE_BODY3D` root as the main run; compare `features` JSON hash and `pq.read_table(...).equals`
   of `features.parquet` and `outcomes.parquet` (NaN-equal).
9. `test_windows_safe_source`: same checks as 02 on `src/03_features.py`.
10. `test_notebooks_phase2`: `notebooks/03_phase2_features.ipynb` exists, valid JSON, nbformat 4,
    ≥1 markdown + ≥4 code cells, every code cell compiles, outputs cleared, no `%` / `!` tokens,
    no `fcntl|pwd|termios`, `os.fork`, `/proc`, `shell=True`; names `03_features.py` and
    `SHRINE_RAW`, `SHRINE_ARTIFACTS`, `SHRINE_OUTPUTS`, `SHRINE_BODY3D`, `sys.executable`.

## Notebook deliverables (D20 — Conor's laptop path)

`notebooks/03_phase2_features.ipynb` — nbformat-4 JSON, outputs cleared, plain Python code cells
only (no magics, no `!`, no ANSI/emoji). Required cells in order:

1. **Markdown** — phase 2, what it does, inputs (Phase 1 artifacts `clean_trajectories.parquet`,
   `clips.parquet`, `reps.parquet`, `qc_report.json`; optional body3d root), outputs
   (`artifacts/features.parquet`, `artifacts/outcomes.parquet`, `outputs/numbers.json`,
   `feature_definitions.md`, `outputs/contact_check_plot.png`), expected runtime and free disk,
   "Run all cells". Say that Phases 0–1 notebooks must have been run first.
2. **Provenance** — Python version, `platform.platform()`, `sys.executable`, UTC timestamp, cwd.
3. **Path resolution** (pathlib only) — repo/raw/artifacts/outputs exactly as the Phase 1 notebook,
   plus optional body3d root: `SHRINE_BODY3D` env if set; else candidates
   `[raw/"body3d", repo/"body3d", repo.parent/"body3d", Path("/mnt/project_data/body3d_sample"),
   Path.home()/"data"/"body3d_sample"]`; first existing dir containing `*.npz`; print every
   candidate with `exists()`. If none: print that b3d features will be empty (coverage 0) and
   continue — not an abort. Repo/raw resolution aborts (FileNotFoundError naming every candidate and
   the env var) only if not found. Check required input artifacts exist; if missing raise
   `FileNotFoundError` naming the path and the env var (`SHRINE_ARTIFACTS`) and say to run the
   Phase 0–1 notebooks first.
4. **Run** — `subprocess.run([sys.executable, str(repo/"src"/"03_features.py")], cwd=repo,
   text=True, capture_output=True, env={**os.environ, "SHRINE_RAW": ..., "SHRINE_ARTIFACTS": ...,
   "SHRINE_OUTPUTS": ..., and "SHRINE_BODY3D": str(body3d_root) if found})`. Print full
   stdout/stderr; on non-zero returncode raise `RuntimeError` showing command, returncode, tail.
5. **Summary** — read `outputs/numbers.json` (`features` block) and print, with denominators:
   body3d coverage (root, clips with body3d / total, by set, reps), anchor counts
   (metadata / pose_body3d / none, d_value), agreement stats, window/bins counts and n_rows,
   feature coverage (all columns or a compact table: column, n_finite/n_rows), outcomes counts,
   threshold, agreement table (n and AUC or "not estimable: reason"), qc_notes. Use `.get()`; a
   missing key prints `not present in <file>` and continues. **No gate or threshold branch.**
6. **Final** — print `DONE — Phase 2 complete` and the output paths with sizes.

Coder verification: execute the concatenated code cells of `03_phase2_features.ipynb` once with
cwd=repo (or run the script directly with the same env) and confirm it completes and leaves
`outputs/numbers.json["features"]`, `features.parquet`, `outcomes.parquet` byte-identical
(determinism). Report the outcome.

## Acceptance criteria (PM signs off only if all pass)

1. `python src/03_features.py` runs from repo root, exit 0, writes all outputs and merges
   `numbers.json["features"]`; nothing written under `~/data/shrine`; no `--stamp` requirement.
2. `features.parquet` and `outcomes.parquet` schema/order/sorting exactly as specified; one row per
   anchored (clip, player, bin); no minimum-frames gate; no drops.
3. Contact anchor rule + pose-based detector (d rule, 5-frame run, torso segment) implemented
   exactly; agreement stats and plot produced; d printed with its distribution.
4. b3d block computed from body3d shared frame exactly per table (22 columns); n3d block computed
   for all clips from pose3d smoothed (16 columns); both blocks NaN where undefined; coverage
   reported per column with denominators.
5. Objective outcomes (3) computed and agreement with labels reported (None/reason where not
   estimable).
6. Z-scoring NOT done here; raw features only.
7. All tests pass (31 old + new); `run_all.sh` updated; notebook 03 built and verified;
   `feature_definitions.md` names every column and documents the alternative + CHECKs.
8. Coder reports: files, runtime, peak RSS, row counts, coverage numbers (body3d clips/total, by
   set, rows with b3d features), anchor counts, d value, pose-vs-supplied agreement, outcomes
   agreement, and anything that differed from this spec (with why).
9. PM reviews code + outputs against this spec, runs the suite, updates STATE/DATA_NOTES/README,
   commits and pushes.

## Open with Conor (to be reported by PM to Main; not blockers for this phase)

1. ~~Geometry / body3d coverage~~ — **SETTLED 2026-12-16 19:06**: Conor has all of body3d; body3d
   shared camera frame is the plan of record, coverage reported per clip from his run.
2. P1 label mapping provisional (D14).
3. CHECK items above (camera-up vertical, foot-floor pad level, torso line, d rule, rush axis,
   passing, separation threshold).
