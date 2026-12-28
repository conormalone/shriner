# PHASE 3 SPEC — Q1 static contact baseline (src/04_q1_baseline.py)

Owner: PM. Binding inputs: `TASK.md` step 3 (quoted verbatim below), `analysis_plan.md` (the
pre-registered one-pager in this repo — read it first; this spec implements it exactly),
`DATA_NOTES.md` (D5–D27), `PHASE2_SPEC.md`, `STATE.md`, artifacts in `artifacts/`
(`features.parquet`, `outcomes.parquet`, `reps.parquet`, `clips.parquet`,
`clean_trajectories.parquet`, `qc_report.json`), body3d root (same discovery as 03).

Coder: implement exactly this. Where this spec is silent, do not invent a substitute — stop and ask
the PM. Do not commit or push: report back, PM reviews and commits.

## Scope — TASK.md step 3, verbatim

> "3. **Q1 baseline (04).** Write a one-page `analysis_plan.md` first (hypotheses, measurement times, bins, definition of "enough"), then run it. OL and DL separately, with the opponent's technique as covariates:
>
> - Win rate by quantile bin and a 2D surface (pad differential × inside offset); spline logistic models, including a within-player version.
> - "Enough" two ways: a hinge/change-point model, and the point where marginal gain falls below 1 percentage point per 0.02 normalized units. Compensation (interaction); good low vs. bad low.
> - Robustness: alternative d/smoothing/normalizers, wrists-only vs. hands, synthetic noise at the observed jitter. Validate against the grades.
> - The contact-time features are the "static contact baseline" for step 5."

`analysis_plan.md` is already written and committed by the PM — **do not edit it**. If the spec and
the plan disagree, stop and ask the PM.

## Non-negotiables (inherited: TASK.md, D12, D14, D20, D23, D26, D27)

- Seed 42 everywhere; deterministic; no z-scoring in 04 (all models use the raw normalised
  predictors; the only penalty is a fixed tiny ridge of 1e-6 on slopes, identical for every slope,
  no fitted scaling).
- **No arbitrary gates.** Never abort because a subset is small, coverage is thin, a fold
  degenerates, a fit is degenerate or one class is missing. Print the number with its denominator
  and continue; "descriptive only / not estimable" plus a `reason` is a valid result. Only
  legitimate failures: a required input file missing/unreadable (name every path tried and the env
  var to set), an unreadable file, a missing required column.
- Windows-safe source (D20): pathlib only, no `fcntl|pwd|termios`, no `os.fork`, no `/proc`, no
  `shell=True`; `resource` only inside `try/except`. No magics / `!` in the notebook.
- `artifacts/` is a gitignored symlink; never write to raw; nothing changes in
  `artifacts/features.parquet`, `outcomes.parquet`, `reps.parquet`, `clips.parquet`.
- Labels stay `PROVISIONAL_P1_v1` (D14); carry the version string into every output and mark it
  provisional. Do not re-map labels.
- `--no-stamp` flag: writes `null` for `git_commit` and `generated_at_utc` in
  `numbers.json["q1_baseline"]["meta"]` (determinism test).
- Run long jobs in the background, leave a core free, chunk by clip, no full raw data in memory.

## Paths and inputs

Env (same style as 00/01/02/03): `SHRINE_RAW` (default `~/data/shrine`), `SHRINE_ARTIFACTS`
(default `<repo>/artifacts`), `SHRINE_OUTPUTS` (default `<repo>/outputs`), `SHRINE_BODY3D`
(optional; same candidate list and printing as 03's `resolve_body3d_root`, reuse it by importing
03; when unset/empty, body3d defaults to `<raw>/body3d`). Body3d root candidates and every path tried are printed.

Required inputs (print each path and `exists()` before raising):
`artifacts/features.parquet`, `artifacts/outcomes.parquet`, `artifacts/reps.parquet`,
`artifacts/clips.parquet`, `artifacts/clean_trajectories.parquet`,
`outputs/numbers.json` (read + merge; if absent create with the `q1_baseline` block only and say so),
`artifacts/qc_report.json` (optional: smoothing cutoff for the smoothing variants; fallback 12 Hz
with a printed note, same as 03).
Missing/unreadable/unexpected-columns → `FileNotFoundError`/`RuntimeError` naming every path tried
and the env var to set. body3d root missing → b3d block coverage 0/n, everything else runs.

## Data assembly (analysis rows)

Read `features.parquet` (6,298 rows here). Keep `year` 2026 as-is; no year filtering.

### Measurement times

`TIME_BINS = {0: "contact", 2: "plus_0.25s", 5: "plus_0.50s"}` — Phase 2 bin indices 0, 2, 5
(bin 0 = [0,100) ms, bin 2 = [200,300) ms contains +0.25 s, bin 5 = [500,600) ms contains
+0.50 s). `time_label` uses exactly these three strings.

### Clip-level derived predictors (from `features.parquet` rows at `bin_index` ∈ {0,2,5})

Side-mean rule everywhere: `mean_finite(a, b)` = mean of the finite values; NaN if neither finite.

**b3d block** (`has_body3d == True` rows only; computed from the `b3d_*` columns):

| column | formula |
|---|---|
| `pad_level` | `b3d_pad_level` |
| `pad_level_diff` | `b3d_pad_level_diff` |
| `pad_adv` | `-b3d_pad_level_diff` (positive = self lower than opponent) |
| `inside_offset` | `0.5 - mean_finite(abs(b3d_hand_pen_left), abs(b3d_hand_pen_right))` |
| `hand_width` | `b3d_hand_width_rel_opp_shoulder` |
| `hand_pen_left`, `hand_pen_right` | as stored |
| `trunk_lean` | `b3d_trunk_lean` |
| `knee` | `mean_finite(b3d_knee_flexion_left, b3d_knee_flexion_right)` |
| `hip` | `mean_finite(b3d_hip_flexion_left, b3d_hip_flexion_right)` |
| `elbow` | `mean_finite(b3d_elbow_angle_left, b3d_elbow_angle_right)` |
| `wrist_elev` | `mean_finite(b3d_wrist_elev_left, b3d_wrist_elev_right)` |
| `balance` | `b3d_balance_offset` |
| `opp_pad_level`, `opp_trunk_lean`, `opp_knee`, `opp_hip`, `opp_elbow`, `opp_wrist_elev`, `opp_balance` | the opponent's (`role` flipped, same `clip_id` and `bin_index`) values of `pad_level`, `trunk_lean`, `knee`, `hip`, `elbow`, `wrist_elev`, `balance` computed the same way |

**n3d block** (all rows, `n3d_*` columns):

| column | formula |
|---|---|
| `trunk_lean` | `n3d_trunk_lean` |
| `knee` | `mean_finite(n3d_knee_flexion_left, n3d_knee_flexion_right)` |
| `hip` | `mean_finite(n3d_hip_flexion_left, n3d_hip_flexion_right)` |
| `elbow` | `mean_finite(n3d_elbow_angle_left, n3d_elbow_angle_right)` |
| `wrist_elev` | `mean_finite(n3d_wrist_elev_left, n3d_wrist_elev_right)` |
| `punch_asymmetry` | `n3d_punch_asymmetry` |
| `balance` | `n3d_balance_offset` |
| `opp_trunk_lean`, `opp_knee`, `opp_hip`, `opp_elbow`, `opp_wrist_elev`, `opp_balance` | the opponent's (role flipped, same `clip_id` and `bin_index`) values computed the same way |

Headline predictor lists (the ones that get bins/surfaces/spline/hinge/marginal/within-player):
- `b3d`: `["pad_adv", "inside_offset", "pad_level", "hand_width"]`
- `n3d`: `["trunk_lean", "wrist_elev", "elbow", "knee"]`

Surface / interaction / good-bad-low pair: `b3d` → (`pad_adv`, `inside_offset`); `n3d` →
(`trunk_lean`, `wrist_elev`). The secondary folding split (`trunk_lean`) is `b3d` only.

### Opponent join

Join own-role clip rows to the other role's clip rows on `(clip_id, bin_index)`. Provide the
`opp_*` columns listed above. Missing opponent row/NaN → NaN (no drop, no gate).

### Rep-level aggregation

Group the clip rows by `(role, rep_id, time_bin)` and take the mean of the finite clip values of
every predictor/covariate column (a rep with 2 clips contributes once; equal weight per clip; if
one clip is NaN and the other finite, the mean is over the finite one). Columns of each table:

common: `role` (dict string), `time_bin` (int16), `time_label` (dict string), `rep_id` (string),
`year` (int16), `player_id` (string, nullable; from the rep-role rows: the first non-null
`player_id` among the rep's clip rows for that role), `n_clips` (int8: number of clip rows in the
group), `n_clips_body3d` (int8: number of those clips with `has_body3d`), `label_win` (float32:
reps `win_offense` for OL, `win_defense` for DL; NaN where missing), `outcome3` (string: reps
`outcome_offense` / `outcome_defense`; empty where missing), `label_mapping_version` (string from
reps), `drop_2d_wrist_contact` (bool: any clip row of the group flagged).

then the block's derived/covariate columns (b3d table in the order listed above including `opp_*`;
n3d table likewise). All float columns float32.

Row inclusion: the `b3d` table has a row for a (role, rep, time_bin) group only if at least one
b3d predictor/covariate value is finite; the `n3d` table likewise. Report both counts and the
reason counts (how many groups were dropped by this rule). Sorting: `role` asc, `time_bin` asc,
`rep_id` asc. One row per (role, time_bin, rep_id) — assert unique.

Write `artifacts/q1_rows_b3d.parquet`, `artifacts/q1_rows_n3d.parquet` (gitignored).

## Models and statistics (exact)

### Fitting primitive

`fit_logistic(X, y, ridge=1e-6)`:
- design `[1, X]`, `X` is (n, p) float (may have p = 0 → intercept only).
- minimise `sum(log(1+exp(eta)) - y*eta) + ridge*sum(beta[1:]**2)`, `eta = design @ beta`, with
  `scipy.optimize.minimize(method="L-BFGS-B", jac=True, x0=zeros, options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})`; analytic gradient; clip `eta` to ±500 when evaluating the loss.
- return `{"beta": beta, "nll": pure negative log-likelihood (no ridge) at beta, "nll_penalized": ..., "converged": bool(result.success)}`.
- No scaling. Deterministic.

`not_estimable(reason)` helper returning `{"status": "not_estimable", "reason": reason, "n_rows": n, "n_events": n_events}`.

Estimability of a logistic model: rows with finite `y` (0/1) and finite predictors; needs
`n_rows >= 2`, both classes present, and at least 2 distinct x values. Otherwise
`status="not_estimable"` with a reason naming the condition and the counts. (This is an
estimability report, not a gate.)

### Restricted cubic spline

`rcs_basis(x, knots)` = Harrell restricted cubic spline with k knots → `k - 1` columns:
`[x, u_1, ..., u_{k-2}]` with
`u_j(x) = ( (x-t_j)_+^3 - (x-t_{k-1})_+^3 * (t_k - t_j)/(t_k - t_{k-1}) + (x-t_k)_+^3 * (t_{k-1} - t_j)/(t_k - t_{k-1}) ) / (t_k - t_1)^2`.
Knots = `np.quantile(x, [0.10, 0.50, 0.90], method="linear")`; if fewer than 2 distinct knots →
`not_estimable("degenerate_knots")` (report the knots). 3 knots → 2 basis columns.

`fit_spline(x, y, covariates=None, knots=None)`: logistic fit on `[rcs columns, covariates]`;
nll; in-sample AUC of the fitted curve (descriptive, label it so).
`curve(x, knots, beta, covariate_values, grid)` → p at the 201-point grid (covariates held at their
sample means for the adjusted curve; note this in the outputs).

### 1. Quantile bins

`quantile_bins(x, n_bins=5)`: rank-based equal-count bins. `order = np.argsort(x, kind="stable")`;
`bin = (rank_in_order * n_bins) // n`. Report per bin: `bin` (0 = lowest), `n`, `n_win`,
`n_events`, `win_rate` (None when n_win undefined), `min`, `max`, `n_players`, `ci_low`, `ci_high`
(player-clustered bootstrap of the win rate, B = 500, percentile 5/95; `None` + reason when no
resolved `player_id`). Fewer than n_bins distinct x values → use `min(n_bins, n_distinct)` bins and
say so in `bins_used`. (If `n_distinct == 1` → 1 bin.)

### 2. Surface

Terciles (rank-based, `n_bins=3`) of x1 and x2 on the rows where both are finite. 9 cells indexed
(i, j) with i = x1 tercile (0 low), j = x2 tercile (0 low). Per cell: `n`, `n_win`, `win_rate`,
x-range (min/max of each axis in the cell). Report `n_cells`, `n_empty_cells`, `n_rows`.
No CI per cell (n is small); say so.

### 3. Spline logistic

For each headline predictor, per role × time: unadjusted (`x` only) and adjusted (`x` + the
block's covariate list: b3d `[opp_pad_level, opp_trunk_lean, opp_knee, opp_hip, opp_elbow,
opp_wrist_elev, opp_balance]`; n3d `[opp_trunk_lean, opp_knee, opp_hip, opp_elbow, opp_wrist_elev,
opp_balance]`). Complete-case rows for the adjusted fit; report `n_rows`, `n_events`. Report the
knots, coefficients, pure NLL, in-sample AUC, `converged`.

### 4a. Hinge / change-point

`hinge_fit(x, y, covariates)`:
- candidate breakpoints: `np.quantile(x, np.linspace(0.10, 0.90, 40), method="linear")`, unique,
  kept only if strictly inside `(x_min, x_max)`.
- for each c: design `[x, max(0, x - c), covariates]`; fit; store pure NLL. Pick `c_hat` = candidate
  with the smallest NLL (ties → smallest c). `nll_min`.
- 90% profile-likelihood interval: min and max candidate c with `NLL <= nll_min + 1.353`.
- `slope_before` = `b1`; `slope_after` = `b1 + b2` (logit units per x unit); `converged`.
- status: `"ok"` if `b2 < 0` (slope falls after the break); `"no_saturation"` if `b2 >= 0`
  (report `enough = c_hat` anyway? No: for `no_saturation` report `enough = None`, `reason = "slope after the break is not lower than before (b2 >= 0)"`, but keep `breakpoint = c_hat`, slopes and CI in the dict).
- fewer than 2 candidates → `not_estimable("fewer than 2 breakpoint candidates")`.

### 4b. Marginal-gain point

Step units (`STEP_UNITS`): dimensionless predictors → `0.02`; degree predictors → `3.6`
(= 0.02 × 180). Degree predictors: `trunk_lean, knee, hip, elbow, punch_asymmetry`. All others 0.02.
`step = STEP_UNITS[predictor]`.

- grid = `np.linspace(x_min, x_max, 201)`; spline fit on the 3 knots; p on the grid (adjusted:
  covariates at sample means).
- `g_i = (p_{i+1} - p_i) * step / (grid_{i+1} - grid_i)` for i = 0..199.
- direction: central slope `p(q75) - p(q25)`; if `<= 0` → `status="not_applicable_direction"`,
  `enough=None`, direction `"decreasing"` or `"flat"`, reason string.
- else find the smallest index i such that `g_j < 0.01` for all j ≥ i; if none (`g_199 >= 0.01`
  or any later g ≥ 0.01) → `status="not_reached"`, `enough=None`. Else `status="ok"`,
  `enough=grid[i]`. Also report `gain_max`, `x_at_gain_max`.
- bootstrap CI of `enough`: B = 500 player-clustered replicates (`np.random.default_rng(42)`):
  draw `n_players` players with replacement from the distinct non-null `player_id`s of the fitting
  sample; rows of the drawn players form the replicate (a player drawn twice contributes twice);
  refit the same spline and recompute `enough`. Replicates with a failed/degenerate fit or a
  non-"ok" status are counted as failures; CI = 5th/95th percentiles of the successful replicates'
  `enough`; report `n_boot`, `n_boot_ok`. No resolved `player_id` → CI None with
  `reason="no resolved player_id for clustering"` (point estimate still reported).

### 5. Compensation

- Interaction model: centred `x1c = x1 - mean(x1)`, `x2c = x2 - mean(x2)`; design
  `[x1c, x2c, x1c*x2c, covariates]`; fit. LRT vs the model without the product:
  `stat = 2*(nll0 - nll1)`, `df = 1`, `p = chi2.sf(stat, 1)` (`scipy.stats.chi2`). Report
  `beta_int`, `stat`, `p`, `n_rows`, `n_events`, `converged`, and `status`.
- Good low vs bad low: median splits (median of the fitting sample) of x1 and x2 →
  `low1 = x1 > median(x1)` (b3d: pad advantage above median = lower than opponent; n3d: trunk lean
  above median = more bent = the "low" side). 4 cells (`low1` × `low2`), each `n`, `n_win`,
  `win_rate`. Contrast `good_low` (`low1 & low2`) minus `bad_low` (`low1 & !low2`) win rate with a
  player-clustered bootstrap CI (B = 500), `n_boot_ok`; report `n_good`, `n_bad`.
- b3d only, secondary: within `low1`, split by `trunk_lean` median (folding proxy, `[CHECK]`) →
  two win rates + counts; elsewhere `not_applicable`.

### 6. Within-player version

Rows with non-null `player_id`, restricted to players with ≥ 2 rows (with finite predictor and
label) in that role×time sample: `x_dm = x - mean(x over the player's rows)`. Fit hinge and
marginal-spline (unadjusted, on `x_dm`; the spline on demeaned values uses its own knots) → same
dicts. Report `n_players`, `n_rows`, `n_events`, `n_players_with_variation` (players whose x_dm is
not all zero). Fewer than 2 qualifiers → `status="not_estimable"`,
`reason="fewer than 2 players with >=2 labelled reps"`. Rows with no `player_id` are excluded and
counted.

### 7. Validation

- `label_auc`: per role × time × headline predictor: Mann-Whitney AUC (tie-average ranks, same as
  03's `mw_auc`) of raw x for `label_win`, plus in-sample AUC of the unadjusted spline fit; `n`,
  `n_events`, reason when not estimable.
- `objective`: clip-level join (`features` rows at the bin × `outcomes.parquet` on `clip_id`, rows
  with `has_body3d`): Spearman rank correlation between the clip-level predictor and each of
  `pair_displacement_m`, `rusher_passing_m`, `time_to_separation_s`, per role × time × headline
  predictor; `n`, `rho`, reason when not estimable (n < 3, constant, etc.). Descriptive, not tuned.
- Note in `definition`: analyst grades are unavailable on this release (D8) → validated against
  charting labels (provisional) and the objective outcomes.

## Robustness (variant recomputation)

Headline variants re-estimate the **unadjusted hinge and unadjusted marginal** for the four
headline predictors of the block, at all three times, both roles. Each variant rebuilds analysis
rows from source with the same aggregation rules as the base tables and then reuses the same
fit functions. Variant results go to `numbers.json["q1_baseline"]["robustness"][variant]`.

Reuse `src/03_features.py` as a module (`importlib.util.spec_from_file_location("f03", ...)`) for
`load_b3d_clip`, `smooth_b3d`, `within_features`, `b3d_extra_features`, `body_frame`,
`point_seg_dist`, `first_run_start`, `smooth_series`, `fill_short_gaps`, `within_features`,
`process_clip`, `resolve_body3d_root`, `resolve_b3d_names`. For the base variant the recomputed
predictors must equal the `features.parquet`-derived rows (test 7).

Variants (`VARIANT_NAMES`):

| variant | block | what changes |
|---|---|---|
| `base` | both | recompute from source with the base settings; must reproduce the base tables |
| `smoothing_8hz`, `smoothing_16hz` | both | smoothing cutoff 8 / 16 Hz instead of the Phase 1 cutoff. b3d: `smooth_b3d` with the override. n3d: re-smooth the raw `x, y, z` from `clean_trajectories` (`source=="3d"`) with the Phase 1 rules — `observed` = finite raw; `fill_short_gaps(obs, coords, 3)`; `smooth_series` per coordinate at the cutoff; < 16 finite frames → raw copy (counted) |
| `anchor_pose_dq025`, `anchor_pose_dq10` | b3d | d = pooled quantile 0.025 / 0.10 of `delta_clip` (same pooled definition as Phase 2, over all clips with body3d); recompute `contact_frame_pose` (5 consecutive frames ≤ d, never looking at the supplied anchor); use `contact_frame_pose` as the anchor for **every** body3d clip (supplied anchors ignored on purpose: this is the sensitivity of "enough" to the contact definition). Clips with `contact_frame_pose is None` produce no rows (counted). Report the variant `d_value` and anchor counts |
| `norm_alt` | b3d | `pad_level = (foot_floor_y - shoulder_mid_y) / shoulder_width_self`; `hand_pen_left/right = ((wrist - opp shoulder_mid) · opp_x) / torso_leg_len_opp`; `pad_adv = -(pad_level_self - pad_level_opp_alt)` computed with the alternative pad level; `inside_offset` from the alternative penetrations; `hand_width` unchanged |
| `hand_centroid` | b3d | replace the wrist point with the hand centroid = mean of the finite **20 finger keypoints of that side** (names matching `^(left|right)_(thumb|index|middle|ring|pinky)_(tip|first_joint|second_joint|third_joint)$`); fall back to the wrist when none is finite (counted). Use the centroid wherever the base formulas use a wrist (hand_width, penetration, inside_offset, wrist_elev, elbow angle, wrist speed) — pad level unaffected |
| `jitter_noise` | both | 10 replicates: add independent Gaussian noise to the smoothed per-frame positions used by the block (b3d: the required keypoints; n3d: its 13 joints), per coordinate, SD `sigma = J / sqrt(6)` where `J` = median over (clip, player, used keypoint, coordinate) of the RMS second difference of the smoothed per-frame series (computed on the base series; report `J` and `sigma`). RNG per replicate+clip: `np.random.default_rng(np.random.SeedSequence([42, replicate_idx, clip_rank]))`, clip_rank = position of `clip_id` in `sorted(all clip_ids)`. Report median and 5th/95th percentile of `enough` over successful replicates, `n_ok` of 10 |
| `drop_flag_excluded` | both | no recompute: drop the analysis rows with `drop_2d_wrist_contact == True`, refit. Report n rows removed |

Not applicable (recorded as `{"applicable": false, "note": ...}`): `anchor_pose_*`, `norm_alt`,
`hand_centroid` for the n3d block (no shared frame / no hand keypoints); the secondary folding
split is b3d only.

Recomputation mechanics (b3d): per clip with body3d, `load_b3d_clip` → optional noise →
`smooth_b3d` (cutoff override) → per-frame q1 quantities (`within_features` for the within-player
part + `b3d_extra_features` for pad level/penetration/hand width/closing; hand_centroid and norm_alt
override the relevant lines) → take the per-frame arrays at the clip's anchored window using
`clip_window`/`bin_index_array` and mean-aggregate per bin (Phase 2 rules), giving clip-level values
at bins 0, 2, 5 → then the same opponent join and rep aggregation as the base path. n3d: per clip
read the clip's `source=="3d"` rows from `clean_trajectories`, rebuild joint arrays on the clip
frame grid (same as 03's `clip_grid`), optionally re-smooth/noise, `within_features`, same binning.

Runtime note: the recompute reads `clean_trajectories` per clip; the jitter variant loops the 10
replicates **inside** the clip loop (read each clip once). Report per-variant runtime.

## Outputs (exact)

1. `artifacts/q1_rows_b3d.parquet`, `artifacts/q1_rows_n3d.parquet` — schemas above.
2. `outputs/q1_thresholds.csv` — columns exactly:
   `block, role, time_bin, time_label, predictor, model, n_rows, n_events, enough, ci_low, ci_high, slope_before, slope_after, direction, status, reason`
   - `model` ∈ `hinge`, `hinge_adjusted`, `marginal_spline`, `marginal_spline_adjusted`,
     `within_player_hinge`, `within_player_marginal_spline`.
   - one row per (block, role, time_bin, headline predictor, model); `enough`/`ci_*` empty when
     null; `status` ∈ `ok`, `no_saturation`, `not_reached`, `not_applicable_direction`,
     `not_estimable`; `direction` ∈ `increasing`, `decreasing`, `flat`, empty; `reason` text or
     empty; floats rounded to 6 dp. `slope_before`/`slope_after` only for hinge models.
3. `outputs/q1_curves.parquet` — columns `block, role, time_bin, predictor, model, x, p`; one
   201-point curve per (block, role, time_bin, headline predictor, model ∈ {marginal_spline,
   marginal_spline_adjusted, within_player_marginal_spline}) that has status `ok`/`not_reached`/
   `not_applicable_direction`.
4. `outputs/numbers.json` — merge `"q1_baseline"`, keep `meta`, `label_mapping`, `audit`,
   `preprocess`, `features` exactly as loaded; all JSON valid, no NaN/Inf tokens; floats rounded to
   6 dp; every share with numerator and denominator. Required keys:
   - `meta`: `{generated_by, seed: 42, git_commit: str|null, generated_at_utc: str|null}`
   - `inputs`: `{n_clips, n_reps, features_rows, n_years, years: [2026], label_mapping_version,
     n_reps_label_ol, n_reps_label_dl, folds: {scheme: "leave_one_year_out", n_folds, status,
     reason}, body3d: {root, n_clips_with_body3d, n_clips_total}}`
   - `definition`: strings `analysis_unit, measurement_times, blocks, predictors_b3d,
     predictors_n3d, covariates_b3d, covariates_n3d, quantile_bins, surface, spline, hinge,
     marginal_gain, step_units, compensation, good_low_bad_low, within_player, folds, uncertainty,
     robustness, validation, no_gating, labels_provisional`
   - `coverage`: `{b3d: {n_rows, by_role_time: {"OL": {"0": {n_rows, n_rows_with_label, n_events,
     n_players, n_clips}}, ...}}, n3d: {...}, groups_dropped_no_block_value: {b3d: n, n3d: n}}`
   - `models`: `{block: {role: {time_bin_str: {predictor: {hinge, hinge_adjusted,
     marginal_spline, marginal_spline_adjusted, spline, spline_adjusted, within_player}}}}}` where
     `within_player` = `{status, n_players, n_rows, n_events, hinge, marginal_spline}` and every
     model dict carries `status, n_rows, n_events, reason` plus its own fields (`enough, ci_low,
     ci_high, slope_before, slope_after, direction, n_boot, n_boot_ok` etc.)
   - `surfaces`: `{block: {role: {time_bin_str: {x1, x2, n_rows, n_cells, n_empty_cells,
     cells: [{i, j, n, n_win, win_rate, x1_min, x1_max, x2_min, x2_max}]}}}}`
   - `quintiles`: `{block: {role: {time_bin_str: {predictor: {n_bins, bins: [{bin, n, n_win,
     win_rate, min, max, ci_low, ci_high, n_players}]}}}}}`
   - `compensation`: `{block: {role: {time_bin_str: {x1, x2, interaction: {beta_int, stat, p, n_rows,
     n_events, status}, good_bad_low: {cells: [...], contrast: {diff, ci_low, ci_high, n_boot_ok,
     n_good, n_bad}}, folding_split: {...|not_applicable}}}}}`
   - `validation`: `{label_auc: {...}, objective: {...}}` as in section 7
   - `robustness`: `{variant: {applicable, note, block: {role: {time_bin_str: {predictor: {n_rows,
     n_events, hinge: {...}, marginal_spline: {...}}}}}}}` (for `jitter_noise`: `hinge`/`marginal_spline`
     dicts with `n_ok`, `median_enough`, `q05_enough`, `q95_enough`; for the other variants the
     model dicts as above; for `drop_flag_excluded` the same as base shape)
   - `thresholds`: the CSV rows as a list of dicts (same columns)
   - `static_baseline`: `{description, blocks, times: {"0": "contact", "2": "+0.25 s",
     "5": "+0.50 s"}, predictors: {b3d: [...], n3d: [...]}, thresholds_csv,
     curves_parquet, note}`
   - `qc_notes`: list of strings, each with its denominator
4. `outputs/q1_baseline.md` — generated results summary: what was run and on which inputs; coverage
   table (rows per role/time/block, n_events, n_players, clips with body3d); the "definition of
   enough" as implemented; per block × role × time tables of the headline enough values (hinge c +
   profile CI + status; marginal-gain point + bootstrap CI + status); quintile win-rate tables; the
   two surfaces; compensation results; within-player results; robustness table; validation;
   what is not estimable and why; the `[CHECK]` list (labels provisional; camera-up vertical;
   foot-floor pad level; torso line; d rule; rush axis; passing; separation threshold; body3d
   single-camera scale; hinge/spline functional form; n3d proxies for low/hands; fold degeneration).
   Every number with its denominator. Generated by the script (no hand edits).
5. `outputs/q1_baseline_primary.png` (b3d) and `outputs/q1_baseline_proxy.png` (n3d) — for each
   role at contact: 4 panels = quintile win rate (x1), quintile win rate (x2), 2D surface heatmap
   (annotated with n and win rate), spline curve with the enough point marked and the marginal-gain
   step indicated. When a panel is not estimable, draw text "not estimable: <reason>" in the axes
   (grid still saved). Titles name block/role/predictor/time and n. Deterministic (`rng=42` where
   randomness is used).
6. `tests/test_checks.py` — add `TestPhase3` (keep 43 existing).
7. `run_all.sh` — append `"$PY" src/04_q1_baseline.py` after 03.
8. `notebooks/04_phase3_q1_baseline.ipynb`.

## Tests to add (`TestPhase3`, unittest style like `TestPhase2`; keep 43 passing)

1. `test_q1_rows_schema_and_aggregation`: both tables exist; exact columns/dtypes/order; sorted
   `(role, time_bin, rep_id)`; unique key; `time_label` mapping; for ≥ 3 reps recompute the
   rep-level means from `features.parquet` (b3d and n3d blocks) and assert match ≤ 1e-4;
   `label_win`/`outcome3` match `reps.parquet`; `n_clips` matches; `drop_2d_wrist_contact` matches.
2. `test_q1_derived_definitions`: `pad_adv == -pad_level_diff`; `inside_offset == 0.5 -
   mean(|pen_left|, |pen_right|)`; `pad_level == b3d_pad_level`; side-mean columns; opponent columns
   equal the other role's clip value (spot-check 3 clip rows incl. the body3d clip if present).
3. `test_thresholds_semantics`: CSV columns/status vocabulary; `thresholds` in numbers equals the
   CSV rows; for every `marginal_spline*` row with status `ok`, recompute `enough` from
   `outputs/q1_curves.parquet` using the definition + step units and assert equality within one
   grid step; for hinge rows with status `ok`: `ci_low <= enough <= ci_high` and both `slope_*`
   finite; `no_saturation` rows have `enough` empty; statuses consistent with n_rows/n_events in
   `coverage`.
4. `test_degenerate_and_synthetic_signals`: import 04 as a module; call the analysis functions on
   synthetic frames: (a) 1 row, (b) all labels equal, (c) constant x, (d) empty frame → returns
   `status="not_estimable"` with a reason, no exception; (e) synthetic hinge data (n = 2000,
   y ~ Bernoulli(logit(a + b1*x + b2*max(0, x - 0.30))), b1 = 4, b2 = -4, x ~ U(0,1)) → hinge
   estimate within ±0.05 of 0.30 and status `ok`; (f) synthetic saturating data → marginal-gain
   point finite within the observed range, or `not_reached`, without error; (g) purely decreasing
   data → `status="not_applicable_direction"` and direction `decreasing`.
5. `test_logistic_and_basis`: `fit_logistic` recovers known coefficients on a synthetic linear
   logistic (n = 1000, ±0.15) and returns finite pure NLL; `rcs_basis` with 3 knots returns
   (n, 2) and is linear in x at the extreme knot behaviour; hinge design columns; LRT `p` in [0,1].
6. `test_base_variant_reproduces_rows`: call the variant recompute entry point
   `recompute_rows(variant="base", clip_ids=<3 clips>)` (04 must expose it) and compare the
   resulting predictor values with the stored `q1_rows_*` tables (per-clip table first, then
   aggregated for those reps) to ≤ 1e-4.
7. `test_robustness_block`: `robustness` has every `VARIANT_NAMES` entry with `applicable`;
   n3d `anchor_pose_*`/`norm_alt`/`hand_centroid` are `applicable: false` with a note;
   `anchor_pose_dq025` reports a `d_value` different from the base d (when body3d is present);
   `hand_centroid` inside_offset differs from base for the body3d clip (`skipTest` if no body3d);
   `smoothing_8hz` differs from `base` for a sample of n3d rows; `jitter_noise` reports `n_ok`
   and `sigma`; `drop_flag_excluded` removes exactly the flagged rows.
8. `test_validation_and_definitions`: `validation.label_auc` and `validation.objective` present
   for all blocks/roles/times/predictors with `n` and `reason` where null; `definition` has every
   required string; `static_baseline` block present and points at both CSVs; `folds.n_folds == 1`
   and `status == "not_estimable"` with a reason; labels flagged provisional in `definition`.
9. `test_q1_numbers_and_previous_blocks`: required `q1_baseline` keys; `coverage` counts equal the
   row counts of the parquet tables; `quintiles`/`surfaces`/`models` counts consistent with
   coverage; `outputs/q1_baseline.md` exists and names every headline predictor, the `[CHECK]`
   items and every `static_baseline` file; `q1_curves.parquet` schema; prior `numbers.json` blocks
   intact (`n_reps == 86`, `audit`, `preprocess`, `features` keys); no NaN/Inf tokens; floats
   rounded ≤ 6 dp.
10. `test_04_deterministic` (`@unittest.skipIf(SKIP_DETERMINISM)`): rerun 04 with temp
    `SHRINE_ARTIFACTS`/`SHRINE_OUTPUTS` (symlink the required inputs), `--no-stamp`, same
    `SHRINE_BODY3D` root; compare the `q1_baseline` JSON hash and `pq.read_table(...).equals` of
    both `q1_rows_*.parquet` and `q1_curves.parquet`, and the text of `q1_thresholds.csv`.
11. `test_windows_safe_source`: same checks as 02/03 on `src/04_q1_baseline.py`.
12. `test_notebooks_phase3`: `notebooks/04_phase3_q1_baseline.ipynb` exists, valid JSON, nbformat
    4, ≥ 1 markdown + ≥ 4 code cells, every code cell compiles, outputs cleared, no `%` / `!`
    tokens, no `fcntl|pwd|termios`, no `os.fork`, `/proc`, `shell=True`; names
    `04_q1_baseline.py`, `SHRINE_RAW`, `SHRINE_ARTIFACTS`, `SHRINE_OUTPUTS`, `SHRINE_BODY3D`,
    `sys.executable`, `analysis_plan.md`.

## Notebook deliverable (D20 — Conor's laptop path)

`notebooks/04_phase3_q1_baseline.ipynb`, same structure and style as
`notebooks/03_phase2_features.ipynb` (copy its provenance/path-resolution pattern):
1. **Markdown** — phase 3, what it does (Q1 static contact baseline), inputs (Phase 2 artifacts +
   `clean_trajectories.parquet` + optional body3d root), outputs (`outputs/q1_thresholds.csv`,
   `outputs/q1_baseline.md`, `outputs/q1_curves.parquet`, plots, `artifacts/q1_rows_*.parquet`,
   `numbers.json["q1_baseline"]`), expected runtime, free disk, "Run all cells", and: the b3d block
   needs body3d (full coverage on the machine that holds all of body3d; on this Pi it is 1/143
   clips, so the shared-frame Q1 numbers are reported as not estimable, never faked), and Phases
   0–2 notebooks must have been run first. Mention `analysis_plan.md`.
2. **Provenance** — python, platform, `sys.executable`, UTC, cwd.
3. **Path resolution** — repo/raw/artifacts/outputs/body3d root exactly as notebook 03; print
   every candidate and `exists()`. Required inputs missing → `FileNotFoundError` naming the path
   and env var and "run the Phase 0-2 notebooks first". A missing body3d root is not an abort.
4. **Run** — `subprocess.run([sys.executable, str(repo/"src"/"04_q1_baseline.py")], cwd=repo, ...)`
   with the env overrides; print stdout/stderr; raise `RuntimeError` on non-zero.
5. **Summary** — read `numbers.json["q1_baseline"]` and print with denominators: coverage
   (rows per role/time/block, n_events, n_players), for every block/role/time/predictor the two
   "enough" estimates with CI and status (or "not estimable: reason"), compensation interaction
   (stat, p, n), within-player (n players/rows), robustness variant table, validation,
   `qc_notes`. Use `.get()`; a missing key prints `not present in <file>` and continues. **No gate
   or threshold branch.**
6. **Final** — print `DONE — Phase 3 complete` and the output paths with sizes.

Coder verification: run the notebook's concatenated code cells once with cwd=repo and confirm it
completes and leaves the outputs unchanged (determinism).

## Acceptance criteria (PM signs off only if all pass)

1. `python src/04_q1_baseline.py` runs from repo root, exit 0, writes all outputs listed above and
   merges `numbers.json["q1_baseline"]`; nothing written under raw; `--no-stamp` works.
2. Both analysis-row tables, the thresholds CSV, the curves parquet, `q1_baseline.md` and both
   PNGs are written; schemas/columns exactly as specified; no arbitrary gates anywhere; every
   non-estimable item carries a reason and its n.
3. Both "enough" definitions implemented exactly (hinge profile + CI, marginal-gain point + step
   units + bootstrap CI), unadjusted and adjusted, plus within-player; compensation + good/bad low;
   quintiles; surfaces; validation.
4. Robustness variants implemented per the table, including recomputation from source
   (`smoothing_*`, `anchor_pose_*`, `norm_alt`, `hand_centroid`, `jitter_noise`,
   `drop_flag_excluded`) and the base variant reproducing the base rows.
5. No z-scoring; labels carry `PROVISIONAL_P1_v1`; `[CHECK]` items from Phase 2 that bear on Q1
   carried into the outputs and `q1_baseline.md`.
6. All tests pass (43 old + new `TestPhase3`); `run_all.sh` updated; notebook 04 built and
   verified end-to-end.
7. Coder reports: files, runtime, peak RSS, coverage numbers (rows/n_events per block×role×time,
   clips with body3d), the headline "enough" values with status on this machine (expected: b3d
   not estimable — 1 clip; n3d populated), robustness outcome, anything that differed from this
   spec and why.
8. PM reviews code + outputs against this spec and `analysis_plan.md`, runs the suite, updates
   STATE/DATA_NOTES/README, commits and pushes.

## Open with Conor (reported by PM to Main; not blockers)

1. P1 label mapping provisional (D14) — unchanged.
2. Phase 2 `[CHECK]` items carried: camera-up vertical, foot-floor pad-level proxy, torso line,
   d rule, rush axis, "passing", separation q75, single-camera metre scale.
3. New `[CHECK]`: hinge/spline functional form; n3d trunk lean / wrist elevation as proxies for
   "low" and "hands inside"; step units for degree predictors (3.6° = 0.02×180°).
4. Folds: one year ⇒ one fold, everything in-sample (D12); the out-of-sample claim is step 7's.
5. body3d coverage on the Pi is 1/143 clips, so the shared-frame Q1 thresholds will appear from
   Conor's laptop run; the notebook reports coverage, never assumes it.
