# PHASE 1 SPEC — preprocess (src/02_preprocess.py)

Owner: PM. Binding inputs: `TASK.md` step 1 (Conor's brief, quoted below), `DATA_NOTES.md`
(D5–D21, D13–D22 from Phase 0), `PHASE0_SPEC.md`, canonical artifacts in `artifacts/`.

Coder: implement exactly this. Where this spec is silent, do not invent a substitute — stop and ask
the PM. Do not commit or push: report back, PM reviews then commits.

## Scope — TASK.md step 1, verbatim

> "1. **Preprocess (02)** → `artifacts/clean_trajectories.parquet`, `artifacts/qc_report.json`.
> Quality gates with thresholds taken from the observed distributions: a confidence cutoff set from the
> low tail of the confidence distribution (a fixed 0.65 can delete most contact frames) and bone-length
> invariance for upper arm and forearm per player per rep, starting at ±20% on > 15% of frames. If bone
> lengths are rigid by construction, say the check is uninformative.
> Never drop contact-window frames wholesale: interpolate gaps ≤ 3 frames; drop a rep only if > 30% of
> its wrist keypoints are missing in the contact window. Log drop counts per rule.
> Zero-phase Butterworth low-pass (test 8/12/16 Hz; don't blur strikes). It looks ahead ~0.1 s, so the
> early-window prediction in step 5 ends at contact + 0.4 s."

Also: every result comes from a script; numbers go to `outputs/numbers.json`; `artifacts/` stays
gitignored (symlink); scripts never write to raw; `src/` + `run_all.sh` stay Windows-safe (D20):
use pathlib, no POSIX-only module (`fcntl`, `/proc`, `os.fork`…); optional `resource` import only inside
try/except (or skip RSS on Windows). Seed 42 (no randomness is needed here). Leave ~1 core free; chunk
by clip; no full raw data in memory.

## Inputs (read-only)

- `artifacts/pose2d.parquet` (1,893,038 rows; 23 keypoints × 2 players × 41,153 frames; cols incl.
  `x,y` cleaned, `conf` (`_score`), `flag` 0/1/2/3).
- `artifacts/pose3d.parquet` (2,139,956 rows; 26 joints × 2 players × 41,153 frames; `x,y,z`, `conf`;
  no flag).
- `artifacts/clips.parquet` (143 rows: `contact_frame`, `fps`, `pose_first_frame`, `pose_last_frame`,
  `rep_id`, `year`, …).
- `artifacts/reps.parquet` only for bookkeeping (86 reps).
- NOT touched here: `pose2d_full.parquet` (hands, raw only), masks. State this in `qc_notes`.

Path resolution: same env overrides as 00/01 — `SHRINE_RAW`, `SHRINE_ARTIFACTS` (default `<repo>/artifacts`),
`SHRINE_OUTPUTS` (default `<repo>/outputs`). `--no-stamp` flag: writes `null` for `generated_at_utc`
and `git_commit` (differs from 01: 02 gets no `meta` from 01, it writes its own meta inside
`qc_report.json`). Runtime/RSS printed at the end in `02` style.

## Definitions (exact)

- **Frame grid.** For each clip, the integer frame grid `pose_first_frame..pose_last_frame`
  (`n_frames_pose`). Reindex every clip×player×keypoint series onto that grid (missing rows → NaN).
  Frames are never added to or removed from the published table: the output has one row for every
  canonical (source, clip, player, frame, keypoint).
- **fps** = per-clip `clips.fps` (59.9401). Time `t_ms` copied from canonical (`(frame - pose_first)/fps*1000`).
- **Contact window** (same as Phase 0 audit): frames `f` with
  `contact_frame ≤ f ≤ contact_frame + round(0.5*fps)`. Rows of clips with `contact_frame` NaN have
  `t_rel_contact_ms = NaN`.
- **Observed (trusted measurement).**
  - 2D: `flag ∈ {0,1}` AND `conf ≥ cutoff_2d` AND `x,y` finite. `flag == 2` (tracker filled ≤0.25 s)
    and `flag == 3` are **not** observed — see interpolation.
  - 3D: `conf ≥ cutoff_3d` AND `x,y,z` finite. (No cleaning flag exists for 3D.)
- **cutoff per source** = the 1st percentile (`np.quantile(finite conf, 0.01)`, linear interpolation)
  of that source's finite `conf` over the full canonical table. NOT a fixed number (brief: "a fixed 0.65
  can delete most contact frames"). Report what 0.5/0.65 would keep in the contact window for context.
  Compute cutoffs from the canonical data at runtime (do not hard-code the values below; they are
  expected: 2D ≈ 1.206, 3D ≈ 0.0855).
- **Interpolation.** Per (clip, player, keypoint) series, after the confidence gate: linearly
  interpolate in frame index (time) **only gaps of ≤ 3 consecutive missing frames that lie strictly
  between two observed frames** (no extrapolation at series edges; no fill across a gap > 3 frames).
  Frames filled this way get `interpolated = True`; observed frames `observed = True, interpolated=False`;
  everything else is NaN in `x,y,z` (`observed=False, interpolated=False`).
  Do not use the tracker's `flag == 2` fill as a value; treat it as missing and re-fill only ≤ 3.
- **Smoothing.** Zero-phase 4th-order Butterworth (`scipy.signal.butter(4, cutoff/(fps/2), btype='low')`
  then `scipy.signal.filtfilt(b, a, series)` with default padlen), applied independently to each coordinate
  (2D: x,y; 3D: x,y,z) of each (clip, player, keypoint) series at the chosen cutoff (see choice rule
  below). Apply on the frame grid after interpolation. Remaining NaN gaps (>3 frames) are linearly
  interpolated **for the filter computation only** (limit_direction both at edges), then the filtered
  series is re-masked to NaN wherever `x` (resp. `y`, `z`) is NaN. If a series has fewer than 16 finite
  frames (≤ default padlen), skip the filter: `*_smooth = *` (copy the unsmoothed value) and count it in
  the report. `conf`, `flag`, `t_ms`, `observed`, `interpolated` are never smoothed.
- **Strike-speed preservation diagnostic** (used to choose the cutoff). For each clip×player×wrist series
  (left_wrist, right_wrist), on the frame grid:
  - `v[t] = fps * sqrt(Σ_i (p[t+1,i] − p[t,i])²)` over coordinates i (2D: x,y; 3D: x,y,z), over pairs
    where both frames are finite after the ≤3-frame interpolation.
  - `v_raw` from the pre-smoothing series, `v_sm` from the filtered series (same mask).
  - **contact-window peak** = `max v` over frames `f ∈ [contact − 0.25*fps, contact + 0.5*fps]`
    (the strike/contact period), for clips with `contact_frame`. Require ≥ 5 finite speed values in the
    window; series not meeting this are counted as excluded.
  - per-series **peak retention** = peak(v_sm)/peak(v_raw); report median, q10, share ≥ 0.9.
  - per-series **peak-time shift** = `|frame(argmax v_sm) − frame(argmax v_raw)|` in frames (median).
  - **jitter ratio** = per-series RMS(second difference over whole clip, finite triplets) of the smoothed
    series ÷ the raw series; report median and q75. (Jitter is also reported for all keypoints? no —
    wrists only for the cutoff choice; the general per-keypoint jitter is Phase 0's number.)
  - whole-clip peak retention reported as a secondary column.
  **Cutoff choice rule** (state verbatim in the report): *tested cutoffs = [8, 12, 16] Hz; a cutoff
  passes if the median per-series contact-window peak wrist-speed retention is ≥ 0.95 for 2D and ≥ 0.90
  for 3D (3D pose is noisier: even 16 Hz retains only ~0.94); the chosen cutoff is the lowest cutoff that
  passes both; if none passes, the highest cutoff is chosen and the failure is reported, no crash.*
  (Expected: 8 Hz fails, 12 Hz chosen.)
  **Lookahead:** compute the impulse response of the chosen `filtfilt` at the clip fps on a 121-sample
  grid and report the half-width containing 99% of the kernel energy in seconds (one-sided). Report
  `lookahead_s` and `early_window_margin_s = 0.4 − lookahead_s` (must be > 0; expected lookahead ~0.067 s,
  margin ~0.33 s). State that the step-5 window ends at contact + 0.4 s for this reason — do NOT change
  any later-phase code.
- **Bone-length invariance** (diagnostic only, not a gate — see below).
  - Measure per (clip_id, player) series from `observed` frames only (post confidence gate, pre-interpolation):
    upper arm left/right = |shoulder − elbow|; forearm left/right = |elbow − wrist|; 2D Euclidean in
    pixels on `x,y`; 3D Euclidean in metres on `x,y,z`. (Shoulder/elbow/wrist names: 2D
    `left_shoulder|left_elbow|left_wrist` etc.; 3D same names.)
  - Per series: median length, CV = std/mean of the series, and **outlier share** = share of observed
    frames with `|L − median(L)| / median(L) > 0.20`. A series **fires** if outlier share > 0.15
    ("±20% on >15% of frames").
  - Report per source, per measure: n series, n observed frames, median CV (q25/q75), median outlier
    share, share of series firing. Also rep-level: n of 86 reps whose any clip fires, by role.
  - **Verdict expected (must be computed, not assumed):** 2D CV ≈ 0.31–0.42, ~all series fire ⇒ the
    rule is projection-dominated and cannot be used as a gate; 3D CV ≈ 0.012–0.014, 0 series fire ⇒
    lengths are rigid by construction (standard-size body, README/D21) so the check is uninformative
    there. Therefore **no row or rep is dropped on bone length**; state `applied_as_gate: false` and a
    `verdict` string per source. Flag as `[CHECK]` in the report.
- **Drop rule (the only one).** Per `(rep_id, role)`:
  - Take all frames of all clips of that rep that have a `contact_frame` (clips without contact
    contribute nothing), restricted to the contact window; keypoints `left_wrist`, `right_wrist`,
    source **2D**.
  - `missing_share = 1 − (# frames with x,y finite after the ≤3-frame interpolation) / (# frames)`.
    (Interpolated ≤3-frame values count as present — that is the point of interpolation.)
  - Rep is **dropped** if `missing_share > 0.30` for at least one role; `rule =
    "2d_wrist_contact_missing_gt_30pct"`. Report evaluated rep×role count, per-role breaches, rep union,
    and the list `{rep_id, role, missing_share, n_frames, n_present}` of every breaching rep×role.
  - Reps with no contact frame on any clip are **not dropped** (rule not evaluable); report n and list.
  - No other drop rule exists. Report counts of what *would* have been removed by the confidence gate
    (rows) and the bone-length rule (series) for the log, but neither drops anything.
  - Rows are **never deleted** from `clean_trajectories.parquet`; drops are marked by a boolean column
    so downstream filters are explicit and auditable.

## Deliverables

1. `src/02_preprocess.py` — runnable, no args; writes `artifacts/clean_trajectories.parquet`,
   `artifacts/qc_report.json`, and merges a `preprocess` block into `outputs/numbers.json` (read existing
   JSON, keep `meta`, `label_mapping`, `audit` byte-for-byte as loaded; add `preprocess`).
2. `tests/test_checks.py` — extend with the Phase 1 tests below (keep the existing 21 passing).
3. `run_all.sh` — append `"$PY" src/02_preprocess.py` after 01.
4. `artifacts/qc_report.json` + `artifacts/clean_trajectories.parquet` produced.
5. Coder reports: files, runtime, peak RSS, row counts, the QC numbers (confidence cutoffs, bone-length
   verdict, gaps interpolated, drops, cutoff test table, lookahead), and anything that differed from
   this spec (with why).

## Output: artifacts/clean_trajectories.parquet (exact)

Long table, **all canonical rows, none dropped** (2D 1,893,038 + 3D 2,139,956 = 4,032,994 rows).
Row order: `source` ("2d" then "3d"), `clip_id` asc, `player` asc (defense before offense), `frame_idx`
asc, `keypoint` in canonical keypoints.csv / joints3d.csv order. Deterministic.

| column | dtype | meaning |
|---|---|---|
| `source` | string (dictionary) | `"2d"` or `"3d"` |
| `clip_id` | string (dictionary) | |
| `rep_id` | string | |
| `year` | int16 | |
| `player` | string | offense/defense |
| `role` | string | OL/DL |
| `player_id` | string nullable | canonical value (NULL when jersey unresolved) |
| `frame_idx` | int32 | |
| `t_ms` | float32 | canonical |
| `t_rel_contact_ms` | float32 nullable | `(frame_idx − contact_frame)/fps*1000`; NaN when clip has no contact |
| `keypoint` | string (dictionary) | 23 2D names / 26 3D joint names |
| `x`,`y`,`z` | float32 | gated + ≤3-frame-interpolated coords, pre-smoothing; 2D `z` = NaN; NaN where missing |
| `x_smooth`,`y_smooth`,`z_smooth` | float32 | Butterworth output at chosen cutoff; NaN exactly where `x`/`y`/`z` NaN; 2D `z_smooth` = NaN |
| `conf` | float32 | canonical raw conf (2D `_score`, 3D `_conf`) |
| `observed` | bool | trusted measurement after confidence gate |
| `interpolated` | bool | value from the ≤3-frame gap fill (False where observed or missing) |
| `drop_2d_wrist_contact` | bool | True for every row of a rep dropped by the only rule (both roles, both sources); False otherwise |

Notes: no `flag` column (observed/interpolated encode it; canonical `flag` stays in `pose2d.parquet`);
`pose2d_full` untouched.

## Output: artifacts/qc_report.json (exact keys)

```
{
 "meta": {"generated_by": "src/02_preprocess.py", "seed": 42, "git_commit": str|null,
          "generated_at_utc": str|null},
 "preprocess": {
   "definition": { strings: frame_grid, observed_2d, observed_3d, cutoff_rule, interpolation,
                   smoothing, cutoff_choice_rule, drop_rule, bone_length_rule, contact_window },
   "confidence": {
     "by_source": {"2d": {n_rows, n_finite_conf, quantiles: {q001,q01,q05,q10,q25,q50},
                          cutoff, cutoff_rule, share_conf_below_cutoff, share_below: {"0.5","0.65","0.9"},
                          gate_pass_share}, "3d": {...}},
     "contact_window_wrists": per source: {n_rows, share_pass_cutoff, share_pass_0_65, share_pass_0_5}
        (contact window, wrists, clips with contact; share of frames passing the confidence gate alone),
     "rows_removed_by_confidence_only": per source: {n_rows_below_cutoff, share}   (0 rows removed)
   },
   "bone_length": {"2d": {"verdict": str, "informative": bool, "applied_as_gate": false,
                          "measures": {upper_arm_left: {n_series, n_obs_frames, cv_median, cv_q25,
                                        cv_q75, outlier_share_median, outlier_share_q75,
                                        n_series_firing, share_series_firing}, ... 4 measures},
                          "rep_level": {n_reps_any_clip_fires, by_role: {OL: n, DL: n}}},
                   "3d": {...same...}},
   "interpolation": {"2d": {n_frames, n_observed, n_missing_after_gate, n_interpolated,
                            share_interpolated, n_gap_runs, gap_run_lengths: {le_3: n, gt_3: n,
                            max: int}, flag2_frames: n, flag2_refilled: n, flag2_lost: n},
                     "3d": {... no flag2 keys ...}},
   "drops": {"rules": [{"rule": "2d_wrist_contact_missing_gt_30pct", "definition": str,
                        "n_rep_roles_evaluated": int, "n_rep_roles_breach": int, "by_role": {OL: int, DL: int},
                        "n_reps_dropped": int, "share_reps_dropped_of_evaluated": float,
                        "breaches": [{rep_id, role, missing_share, n_frames, n_present}]}],
             "n_reps_total": 86, "n_reps_no_contact_not_evaluated": int,
             "reps_no_contact": [rep_id...],
             "dropped_reps": [rep_id...],
             "rows_dropped_on_confidence": 0, "rows_dropped_on_bone_length": 0},
   "smoothing": {"filter": "4th-order zero-phase Butterworth (butter(4, fc/(fps/2)) + filtfilt), per coordinate",
                 "cutoffs_tested": [8, 12, 16], "chosen_cutoff_hz": 12,
                 "selection_rule": str (verbatim rule above),
                 "table": {"8": {"2d": {n_series, median_peak_retention_contact, q10_peak_retention_contact,
                                 share_retention_ge_0_9, median_peak_time_shift_frames, median_jitter_ratio,
                                 median_peak_retention_whole_clip, passes: bool},
                                 "3d": {...}}, "12": {...}, "16": {...}},
                 "passes": {"8": {"2d": bool, "3d": bool}, ...},
                 "lookahead_s": float, "early_window_margin_s": float, "early_window_end_s": 0.4,
                 "n_series_skipped_short": {"2d": int, "3d": int},
                 "min_frames_to_filter": 16},
   "coverage": {"2d": {n_rows_input, n_rows_output, n_x_finite, share_x_finite,
                       share_x_finite_contact_window_wrists_before_interp,
                       share_x_finite_contact_window_wrists_after_interp},
                "3d": {...}},
   "qc_notes": [strings, each with its denominator]
 }
}
```

`outputs/numbers.json` gets `"preprocess"` = the `preprocess` dict above (same content; no meta inside).
All JSON valid, no NaN/Inf (use null / None). Round floats to 6 decimals (`round(x, 6)`) for stability.
Every share carries its numerator/denominator in the accompanying keys or notes.

## Tests to add (tests/test_checks.py; unittest style like the existing file; keep 21 existing passing)

Add `CLEAN_COLS` and a `TestPhase1(unittest.TestCase)`:

1. `test_clean_exists_schema_counts`: file exists; columns/dtypes exactly as above; total rows =
   canonical 2D rows + canonical 3D rows; per-source counts match; no duplicate
   (source, clip_id, player, frame_idx, keypoint); sorted per spec order.
2. `test_no_frames_dropped`: per-source row count equals canonical; every canonical (clip,player,frame)
   triple present (compare counts per clip/player); in the contact window of clips with contact, the
   number of rows equals n_window_frames × 2 players × n_keypoints (nothing dropped wholesale).
3. `test_observed_and_interpolation_rules`: independent recompute over ≥3 clips from canonical: observed
   mask = (2D flag∈{0,1} & conf ≥ cutoff_2d) / (3D conf ≥ cutoff_3d), finite coords; interpolated frames
   are only inside gap runs of length ≤ 3 between observed frames; no interpolated frame is at a series
   edge or inside a gap > 3; `x` is NaN exactly where not (observed|interpolated).
4. `test_smoothing_recompute`: for one clip×player×keypoint series per source, recompute
   butter/filtfilt (order 4, chosen cutoff, clip fps) and assert `x_smooth,y_smooth(,z_smooth)` match
   `x,y(,z)` to ≤1e-3; `*_smooth` NaN exactly where raw NaN; no NaN/Inf where input finite; smoothing
   is not a no-op (differs from raw) and `share x_smooth finite == share x finite`.
5. `test_qc_report_and_numbers`: qc_report.json valid JSON (no NaN tokens), required top keys present;
   `numbers.json["preprocess"]` == qc `preprocess`; `numbers.json` still has `audit` with its 14 blocks
   and `label_mapping` (Phase 0 numbers intact; sample assertions n_reps=86, clips=143).
6. `test_cutoffs_and_preservation`: cutoff per source equals the 1st percentile of finite conf (tol 1e-6);
   cutoffs_tested == [8,12,16]; chosen_cutoff_hz ∈ tested and passes both floors per the rule;
   `lookahead_s` < 0.4 and `early_window_margin_s` > 0; the table has 3 entries per source with
   n_series > 0.
7. `test_drops_rule`: independently recompute per (rep,role) wrist missing share in the contact window
   after interpolation for 2D; assert the set of breaching rep×roles (>0.30) equals the reported list;
   assert `n_reps_dropped` equals the union count; assert `drop_2d_wrist_contact` column is True exactly
   for rows of dropped reps; assert no other drop rule keys/counts > 0.
8. `test_bone_length_diagnostic`: block for both sources with 4 measures; `applied_as_gate` False for
   both; 3D fires on 0 series (n_series_firing == 0) and reports informative False; 2D reports the
   computed firing share and informative False; no row/reps dropped on bone length (drops block fields 0).
9. `test_02_deterministic`: `@unittest.skipIf(SKIP_DETERMINISM)` — rerun 02 with a temp
   `SHRINE_ARTIFACTS` (copy or symlink reads are fine) and temp `SHRINE_OUTPUTS`, `--no-stamp`; compare
   `preprocess` JSON hash and `pq.read_table(...).equals` of clean_trajectories.
10. `test_windows_safe_source`: read `src/02_preprocess.py` text; assert no POSIX-only imports/tokens
    (`fcntl`, `pwd`, `termios`, `os.fork`, `/proc`); `resource` only allowed inside try/except.

## Acceptance criteria (PM signs off only if all pass)

1. `python src/02_preprocess.py` runs from repo root, exit 0, writes the two artifacts + numbers.json;
   nothing written under `~/data/shrine`; no `--stamp` requirement (works with default args).
2. `clean_trajectories.parquet` schema/rows as specified; no frames removed; deterministic; chunked
   (peak RSS reported).
3. `qc_report.json` complete per schema; numbers.json has `preprocess` and Phase 0 `audit` intact.
4. Confidence cutoff computed from the observed distribution (per source, 1st percentile), retention
   at the cutoff vs 0.65 reported for contact-window wrists.
5. Bone-length check computed per spec for 2D and 3D, verdict + informative flag stated, not applied.
6. Drop rule implemented exactly; counts and lists logged; only rule.
7. Butterworth order 4 zero-phase, 8/12/16 Hz table computed for 2D and 3D wrists; chosen by the stated
   rule; lookahead measured; strike preservation reported.
8. All tests pass (old 21 + new); `run_all.sh` updated; STATE/DATA_NOTES updated by PM; commit + push.
9. Coder reports the numbers listed in Deliverables 5 and any deviation from this spec.

## Notebook deliverables (D20 — Conor's laptop path) — added 2026-12-16 (PM recovery)

Binding: D20. Conor's interface is a runnable, self-contained, Windows-safe notebook; no CLI steps.
Two notebooks, nbformat-4 JSON, committed with outputs cleared, code cells plain Python only (no
`%magics`, no `!shell`, no ANSI or emoji):

- `notebooks/01_phase0_canonicalize_audit.ipynb` — runs `src/00_canonicalize.py` then `src/01_audit.py`.
- `notebooks/02_phase1_preprocess.ipynb` — runs `src/02_preprocess.py`.

Required cells, in order, in each notebook:

1. **Markdown** — phase, what it does, inputs (raw data folder), outputs (`artifacts/…`,
   `outputs/numbers.json`), expected runtime and free disk, and "Run all cells".
2. **Provenance** — prints Python version, `platform.platform()`, `sys.executable`, UTC timestamp, cwd.
   No POSIX-only import (`resource`, `fcntl`, …).
3. **Path resolution** (pathlib only, no hard-coded OS paths, no `shell=True`):
   - repo: `SHRINE_REPO` env if set; else the first of
     `[Path.cwd(), Path.cwd()/"shriner", Path.cwd().parent, Path.home()/"pose-project",
     Path.home()/".openclaw"/"workspace"/"shriner"]` that contains `src/00_canonicalize.py`.
   - raw: `SHRINE_RAW` env if set; else the first of
     `[Path.home()/"data"/"shrine", repo/"data"/"shrine", repo.parent/"data"/"shrine"]`
     that contains both `keypoints.csv` and `joints3d.csv`.
   - artifacts: `SHRINE_ARTIFACTS` env if set, else `repo/"artifacts"`; outputs: `SHRINE_OUTPUTS` if
     set, else `repo/"outputs"`. `mkdir(parents=True, exist_ok=True)` if missing.
   - Print **every candidate tried** with `exists()`. If repo or raw is not found: `raise
     FileNotFoundError` naming every candidate tried and the env var to set (e.g.
     `Set SHRINE_RAW to the folder that contains keypoints.csv`). This is the only kind of abort.
4. **Run** — for each script, in order:
   `subprocess.run([sys.executable, str(repo/"src"/name)], cwd=str(repo), text=True,
   capture_output=True, env={**os.environ, "SHRINE_RAW": str(raw),
   "SHRINE_ARTIFACTS": str(art), "SHRINE_OUTPUTS": str(out)})`.
   Print the script's full stdout/stderr. If `returncode != 0`, raise `RuntimeError` showing the
   command, returncode and the tail of the output.
5. **Summary** — read the resolved outputs and print the headline numbers **with denominators**.
   Phase 1: both confidence cutoffs; contact-window wrist pass shares at cutoff / 0.65 / 0.5;
   cutoff table 8/12/16 × {2d,3d} median contact-window retention + `passes`; chosen cutoff;
   `lookahead_s` and `early_window_margin_s`; evaluated rep×roles, breaches, dropped reps and the
   list; interpolation shares; bone-length series firing (n of N) + verdict + `applied_as_gate`.
   Phase 0: per-table row counts, 86 reps / 143 clips, label funnel from
   `numbers.json["label_mapping"]`. Use `.get()`; a missing key prints `not present in <file>` and
   execution continues. **No gate, threshold branch or silent skip** — small n or zero survivors are
   printed and the notebook carries on.
6. **Final** — print `DONE — <phase> complete` and the output paths with their sizes.

Tests to add (`TestPhase1`, keep the 31 passing): both notebooks exist, valid JSON, `"nbformat": 4`,
≥1 markdown + ≥4 code cells, every code cell `compile()`s; no code cell contains `%`, `!` (as a
shell/magic escape), `fcntl`, `pwd`, `termios`, `os.fork`, `/proc` or `shell=True`; each notebook
names its scripts and `SHRINE_RAW` / `SHRINE_ARTIFACTS` / `SHRINE_OUTPUTS` / `sys.executable`.

Coder verification: execute the concatenated code cells of `02_phase1_preprocess.ipynb` once with
cwd=repo and confirm it completes and leaves `outputs/numbers.json["preprocess"]` and
`artifacts/qc_report.json` byte-identical (determinism). Run `01_phase0...` with temp
`SHRINE_ARTIFACTS`/`SHRINE_OUTPUTS` (or re-run 02 afterwards) so the real outputs are not clobbered.
Report both outcomes.
