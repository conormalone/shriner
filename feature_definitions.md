# Feature definitions — Phase 2 (Shrine Bowl, OL vs DL 1-on-1)

- Phase: 2 (features)
- Source script: `src/03_features.py`
- Seed: 42
- Git commit: 5d83f2ba7afd79d361750d90e2e0c351ef0504a8
- Generated at (UTC): 2026-12-21T16:51:39Z
- Body3d smoothing cutoff: 12.0 Hz (source: qc_report.json:preprocess.smoothing.chosen_cutoff_hz)
- Analysis population: full data (both sets A and B, `full_clips`, rule in `src/analysis_population.py`): 143 clips of 143 all, 86 reps in of 86 all; every coverage denominator below is the full-data row count.
- Coverage numbers in this file come from the run that wrote it; re-running on a different body3d root updates the coverage table.

Raw, unscaled features: no z-scoring is done in Phase 2 (later phases fit z-scorers per role inside training folds only). `features.parquet` has one row per anchored (clip, player, ~100 ms bin); `outcomes.parquet` has one row per clip with body3d, an anchor and a non-empty window.

## Contact anchor, window and bins

- **contact_anchor**: anchor_source = 'metadata' when clips.contact_frame is finite (anchor = int(contact_frame)); else 'pose_body3d' when the pose-based detector returns a frame on a body3d clip; else no anchor and no bin rows for that clip. [CHECK]
- **contact_pose**: body3d clips only, smoothed shared-frame positions: for player p at frame t, delta_p(t) = min over his two wrists of the 3D distance from the wrist to the opponent's torso segment [hip_mid_opp(t), shoulder_mid_opp(t)] (point-to-segment); delta_clip(t) = min(delta_offense(t), delta_defense(t)) (the 4 wrists); contact_frame_pose = first frame f on the clip grid with delta_clip(f..f+4) all finite and <= d (5 consecutive frames), else None; the detector never looks at contact_frame. Torso line = hip midpoint to shoulder midpoint. [CHECK]
- **d_rule**: d = np.quantile(pooled delta_clip(t) over all grid frames of all clips with body3d available, 0.05, method='linear'); one global scalar computed at runtime. [CHECK]
- **window**: fps = clips.fps; c = anchor frame; f_start = max(pose_first_frame, c - round(0.25*fps)); f_end = min(pose_last_frame, c + round(3.0*fps), rep_end_frame if finite else pose_last_frame); f_end < f_start -> no bins for that clip.
- **bins**: t_rel_ms(f) = (f - c)/fps*1000; bin_index = floor(t_rel_ms/100) (integer; bin k covers [k*100, (k+1)*100) ms relative to contact); t_bin_start_ms = 100*bin_index, t_bin_end_ms = 100*(bin_index+1); bins with zero frames in the window do not appear; no minimum-frames-per-bin gate (a 1-frame bin is kept and n_frames carries the count); one row per (clip, player, bin) present in the window, both players, role = OL for offense and DL for defense.
- **bin_agg**: positions/angles/elevations/flexions/lean/balance/asymmetry = mean of the finite per-frame values in the bin; speeds/angular speeds/closing speed = max (peak) of the finite per-frame values in the bin; an all-NaN bin is NaN (no imputation); no gate.
- **frames**: per-frame quantities are computed at the clip fps grid (59.9401 Hz) on the clip frame grid pose_first_frame..pose_last_frame after smoothing; forward differences v(t) = fps*(p(t+1) - p(t)) and |dtheta/dt| = fps*|theta(t+1) - theta(t)| assigned to frame t, NaN when either frame is NaN, the last grid frame has no speed; vertical is camera y (y down) and 'up' is camera -y (0,-1,0) (cameras assumed level, no calibration exists); body3d positions are keypoints_3d + camera_t in metres along the camera axes. [CHECK] camera-up vertical
- **normalisers**: OL hand width is divided by the opponent (DL) 3D shoulder width; hand penetration is the wrist lateral coordinate in the opponent's body frame divided by the opponent's shoulder width (0 = opponent midline, +0.5 = his left shoulder, -0.5 = his right); wrist elevation is divided by the player's own shoulder width; pad level and balance are divided by the player's own torso+leg length (torso_len = |shoulder_mid - hip_mid|, leg_len = 0.5*(|left_hip - left_ankle| + |right_hip - right_ankle|), torso_leg_len = torso_len + leg_len); pen = hip_mid (body3d has no pelvis keypoint). [CHECK] foot-floor pad level: no ground plane exists, foot_floor_y = max camera y over left_ankle, right_ankle, left_heel, right_heel, left_big_toe_tip, right_big_toe_tip, left_small_toe_tip, right_small_toe_tip. [CHECK] body3d single-camera scale: depth/size come from one camera and a guessed lens, so absolute metre scale is approximate; features lean on ratios and per-player normalisation and outcomes report metres as-is.
- **body_frame**: body frame of a player at frame t from smoothed keypoints: origin = shoulder_mid; x = unit(left_shoulder - right_shoulder) (towards the player's anatomical left); u = (0,-1,0) camera up; y = unit(u - (u.x)x); z = x cross y (player's facing); recomputed every frame.
- **b3d_smoothing**: body3d positions smoothed here with the Phase 1 rules per (clip, player, keypoint) coordinate series on the frame grid: observed = finite x,y,z; linear fill of internal gaps <= 3 frames between observed frames only; 4th-order zero-phase Butterworth butter(4, fc/(fps/2)) + filtfilt per coordinate at the Phase 1 cutoff (from qc_report.json; source: qc_report.json:preprocess.smoothing.chosen_cutoff_hz; fallback 12 Hz when absent); remaining NaN gaps linearly interpolated for the filter only and re-masked to NaN; series with < 16 finite frames copy the unfiltered values and are counted.
- **rush_axis**: horizontal (camera x,z) component of shoulder_mid_OL(f_start) - shoulder_mid_DL(f_start), normalised to unit length (from rusher toward blocker at the window start); if the norm < 1e-6 or positions are NaN the axis and the outcomes are NaN (counted). [CHECK]
- **passing**: rusher_passed = (hip_mid_DL(f_end) - hip_mid_OL(f_end)) . rush_axis > 0 (the DL pelvis crossed the OL pelvis plane along the rush axis by the window end); rusher_passing_m is that signed distance in metres (negative = rusher still behind). [CHECK]
- **separation**: sep(t) = horizontal (camera x,z) distance |hip_mid_DL(t) - hip_mid_OL(t)|; sep_threshold_m = np.quantile(pooled sep(t) over all window frames f_start..f_end of all clips in the outcomes table, 0.75, linear); time_to_separation_s = (first frame f >= contact_frame in the window with sep(f) >= threshold - contact_frame)/fps, null if never reached (separation_censored = true); sep_max_m = max sep(f) over the window. [CHECK]
- **outcomes_agreement**: for each of pair_displacement_m, rusher_passing_m, time_to_separation_s x each of win_ol, win_dl: n clips with both finite, n_label_positive, Mann-Whitney AUC (tie-average ranks) of the objective outcome as a score for the win label, null with a reason when n = 0, one class only, or the outcome is undefined; for the binary rusher_passed: contingency counts n_passed_won, n_passed_lost, n_notpassed_won, n_notpassed_lost. Reported, not used to tune anything; labels are PROVISIONAL_P1_v1 (provisional). [CHECK]
- **zscore_note**: No z-scoring in Phase 2: features.parquet holds raw unscaled features; later phases fit z-scorers per role inside training folds only (leakage check there); 03 writes no scaler or fitted statistic into artifacts/.

## Feature columns

| column | source block | aggregation | units | definition |
|---|---|---|---|---|
| `b3d_hand_width_rel_opp_shoulder` | b3d | mean | 1 | \|left_wrist - right_wrist\| / opponent 3D shoulder width (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_hand_pen_left` | b3d | mean | 1 | left wrist lateral coordinate in the opponent's body frame: ((left_wrist - opponent shoulder_mid) . opponent x) / opponent shoulder width; 0 = opponent midline, +0.5 = opponent's left shoulder, -0.5 = his right (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_hand_pen_right` | b3d | mean | 1 | same for the right wrist in the opponent's body frame (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_elbow_angle_left` | b3d | mean | deg | angle at left elbow between left shoulder and left wrist (180 = straight arm) (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_elbow_angle_right` | b3d | mean | deg | angle at right elbow between right shoulder and right wrist (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_elbow_angvel_left` | b3d | max | deg/s | \|d(elbow_angle_left)/dt\| from forward differences at the clip fps (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_elbow_angvel_right` | b3d | max | deg/s | \|d(elbow_angle_right)/dt\| from forward differences at the clip fps (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_punch_asymmetry` | b3d | mean | deg | \|elbow_angle_left - elbow_angle_right\| (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_pad_level` | b3d | mean | 1 | (foot_floor_y - shoulder_mid_y) / own (torso_len + leg_len); foot_floor_y = max camera y (down) over left_ankle, right_ankle, left_heel, right_heel, left_big_toe_tip, right_big_toe_tip, left_small_toe_tip, right_small_toe_tip (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_pad_level_diff` | b3d | mean | 1 | pad_level_self - pad_level_opponent (OL row = OL - DL, DL row = DL - OL) (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_wrist_elev_left` | b3d | mean | 1 | ((left_wrist - own shoulder_mid) . own body-frame y) / own shoulder width (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_wrist_elev_right` | b3d | mean | 1 | ((right_wrist - own shoulder_mid) . own body-frame y) / own shoulder width (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_wrist_speed_left` | b3d | max | m/s | \|d(left_wrist)/dt\| from forward differences at the clip fps (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_wrist_speed_right` | b3d | max | m/s | \|d(right_wrist)/dt\| from forward differences at the clip fps (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_wrist_speed` | b3d | max | m/s | max(wrist_speed_left, wrist_speed_right) per frame, then max in bin (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_closing_speed` | b3d | max | m/s | -d(shoulder_mid distance between the two players)/dt, positive = approaching (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_knee_flexion_left` | b3d | mean | deg | angle at left knee between left hip and left ankle (180 = straight leg) (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_knee_flexion_right` | b3d | mean | deg | angle at right knee between right hip and right ankle (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_hip_flexion_left` | b3d | mean | deg | angle at left hip between left shoulder and left knee (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_hip_flexion_right` | b3d | mean | deg | angle at right hip between right shoulder and right knee (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_trunk_lean` | b3d | mean | deg | angle between (shoulder_mid - hip_mid) and camera up (0,-1,0) (body3d shared camera frame, keypoints_3d + camera_t) |
| `b3d_balance_offset` | b3d | mean | 1 | horizontal (x,z) distance \|hip_mid - ankle_mid\| / own (torso_len + leg_len) (body3d shared camera frame, keypoints_3d + camera_t) |
| `n3d_elbow_angle_left` | n3d | mean | deg | angle at left elbow between left shoulder and left wrist (180 = straight arm) (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_elbow_angle_right` | n3d | mean | deg | angle at right elbow between right shoulder and right wrist (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_elbow_angvel_left` | n3d | max | deg/s | \|d(elbow_angle_left)/dt\| from forward differences at the clip fps (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_elbow_angvel_right` | n3d | max | deg/s | \|d(elbow_angle_right)/dt\| from forward differences at the clip fps (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_punch_asymmetry` | n3d | mean | deg | \|elbow_angle_left - elbow_angle_right\| (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_wrist_elev_left` | n3d | mean | 1 | ((left_wrist - own shoulder_mid) . own body-frame y) / own shoulder width (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_wrist_elev_right` | n3d | mean | 1 | ((right_wrist - own shoulder_mid) . own body-frame y) / own shoulder width (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_wrist_speed_left` | n3d | max | m/s | \|d(left_wrist)/dt\| from forward differences at the clip fps (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_wrist_speed_right` | n3d | max | m/s | \|d(right_wrist)/dt\| from forward differences at the clip fps (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_wrist_speed` | n3d | max | m/s | max(wrist_speed_left, wrist_speed_right) per frame, then max in bin (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_knee_flexion_left` | n3d | mean | deg | angle at left knee between left hip and left ankle (180 = straight leg) (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_knee_flexion_right` | n3d | mean | deg | angle at right knee between right hip and right ankle (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_hip_flexion_left` | n3d | mean | deg | angle at left hip between left shoulder and left knee (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_hip_flexion_right` | n3d | mean | deg | angle at right hip between right shoulder and right knee (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_trunk_lean` | n3d | mean | deg | angle between (shoulder_mid - hip_mid) and camera up (0,-1,0) (NVIDIA pose3d, pelvis-relative, own-player only) |
| `n3d_balance_offset` | n3d | mean | 1 | horizontal (x,z) distance \|hip_mid - ankle_mid\| / own (torso_len + leg_len) (NVIDIA pose3d, pelvis-relative, own-player only) |

## Feature coverage (this run)

| column | n_finite | n_rows | share |
|---|---|---|---|
| `b3d_hand_width_rel_opp_shoulder` | 46 | 6298 | 0.0073 |
| `b3d_hand_pen_left` | 46 | 6298 | 0.0073 |
| `b3d_hand_pen_right` | 46 | 6298 | 0.0073 |
| `b3d_elbow_angle_left` | 46 | 6298 | 0.0073 |
| `b3d_elbow_angle_right` | 46 | 6298 | 0.0073 |
| `b3d_elbow_angvel_left` | 44 | 6298 | 0.0070 |
| `b3d_elbow_angvel_right` | 44 | 6298 | 0.0070 |
| `b3d_punch_asymmetry` | 46 | 6298 | 0.0073 |
| `b3d_pad_level` | 46 | 6298 | 0.0073 |
| `b3d_pad_level_diff` | 46 | 6298 | 0.0073 |
| `b3d_wrist_elev_left` | 46 | 6298 | 0.0073 |
| `b3d_wrist_elev_right` | 46 | 6298 | 0.0073 |
| `b3d_wrist_speed_left` | 44 | 6298 | 0.0070 |
| `b3d_wrist_speed_right` | 44 | 6298 | 0.0070 |
| `b3d_wrist_speed` | 44 | 6298 | 0.0070 |
| `b3d_closing_speed` | 44 | 6298 | 0.0070 |
| `b3d_knee_flexion_left` | 46 | 6298 | 0.0073 |
| `b3d_knee_flexion_right` | 46 | 6298 | 0.0073 |
| `b3d_hip_flexion_left` | 46 | 6298 | 0.0073 |
| `b3d_hip_flexion_right` | 46 | 6298 | 0.0073 |
| `b3d_trunk_lean` | 46 | 6298 | 0.0073 |
| `b3d_balance_offset` | 46 | 6298 | 0.0073 |
| `n3d_elbow_angle_left` | 6262 | 6298 | 0.9943 |
| `n3d_elbow_angle_right` | 6260 | 6298 | 0.9940 |
| `n3d_elbow_angvel_left` | 6235 | 6298 | 0.9900 |
| `n3d_elbow_angvel_right` | 6226 | 6298 | 0.9886 |
| `n3d_punch_asymmetry` | 6248 | 6298 | 0.9921 |
| `n3d_wrist_elev_left` | 6261 | 6298 | 0.9941 |
| `n3d_wrist_elev_right` | 6259 | 6298 | 0.9938 |
| `n3d_wrist_speed_left` | 6244 | 6298 | 0.9914 |
| `n3d_wrist_speed_right` | 6241 | 6298 | 0.9909 |
| `n3d_wrist_speed` | 6256 | 6298 | 0.9933 |
| `n3d_knee_flexion_left` | 6254 | 6298 | 0.9930 |
| `n3d_knee_flexion_right` | 6249 | 6298 | 0.9922 |
| `n3d_hip_flexion_left` | 6260 | 6298 | 0.9940 |
| `n3d_hip_flexion_right` | 6261 | 6298 | 0.9941 |
| `n3d_trunk_lean` | 6259 | 6298 | 0.9938 |
| `n3d_balance_offset` | 6231 | 6298 | 0.9894 |

`d` (contact distance threshold) for this run: 0.372070 m.

## Documented alternative (not implemented)

A 2D-pixel + field-line metric-scale fallback for clips without body3d is NOT implemented and is not the plan of record (Conor, 2026-12-16 19:06 GMT: he has all of body3d, so the body3d shared camera frame is the primary geometry). Phase 0 (D18) showed field-line masks exist for 143/143 canonical clips (all sets; 94.9% of frames have a line) so a metric scale is plausible, but it was never fitted, and normalising by a projected 2D shoulder span is forbidden by TASK.md. Clips without body3d simply have NaN b3d_* columns and are reported in the coverage block, never faked.

## CHECK items

- [CHECK] camera-up vertical: camera y is treated as down and camera -y as up; cameras are assumed level (no calibration exists).
- [CHECK] foot-floor pad level: no ground plane exists in the data; pad_level uses the player's own foot-floor proxy (max camera y over the eight foot keypoints).
- [CHECK] torso line: the pose-based contact detector uses the opponent's torso segment from hip midpoint to shoulder midpoint (the brief wording also allows the shoulder line).
- [CHECK] d rule: d = pooled 5th percentile of the per-frame wrist-to-opponent-torso-line distances, computed at runtime.
- [CHECK] contact anchor: supplied clips.contact_frame where present, else the pose-based detector on body3d clips, else no anchor (no bin rows).
- [CHECK] rush axis: horizontal unit vector from the DL shoulder midpoint toward the OL shoulder midpoint at the window start frame.
- [CHECK] passing: the DL hip midpoint crosses the OL hip midpoint plane along the rush axis by the window end.
- [CHECK] labels: provisional PROVISIONAL_P1_v1; outcome/grade agreement is reported, not used to tune anything.
- [CHECK] body3d single-camera scale: body3d depth/size come from one camera and a guessed lens (README); absolute metre scale is approximate, so features lean on ratios and per-player normalisation and outcomes report metres as-is.
