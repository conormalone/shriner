# PHASE 4 SPEC — coupled HMM (src/05_single_hmm.py, src/06_chmm.py)

Owner: PM. Binding inputs: `TASK.md` step 4 (quoted verbatim below), `DATA_NOTES.md`
(D5–D37), `PHASE2_SPEC.md` (feature definitions), `feature_definitions.md` (exact columns),
`STATE.md`, `analysis_population.py` (set A only), artifacts in `artifacts/`
(`features.parquet`, `outcomes.parquet`, `reps.parquet`, `clips.parquet`,
`qc_report.json`).

Coder: implement exactly this. Where this spec is silent, do not invent a substitute — stop and
ask the PM. Do not commit or push: report back, PM reviews and commits.

## Scope — TASK.md step 4, verbatim

> "4. **Coupled HMM (05, 06).**
>
> Single-chain first. Diagonal-Gaussian HMM per role, K ∈ {3, 4, 5, 6}, sticky Dirichlet prior,
> ≥ 20 restarts per K, Baum-Welch (≤ 200 iterations, tol 1e-4). Choose K using training years only
> (inner leave-one-year-out): the smallest K within one standard error of the best held-out
> log-likelihood, with restart stability (ARI ≥ 0.6 between the best restarts) and mean dwell
> ≥ 2 bins. Export `state_dictionary.csv` (mean and std per feature per state).
>
> Coupled model, custom EM in numpy. Joint state (z, w) with K_OL × K_DL ≤ 36 joint states (use the
> K chosen above for each role; try ±1 if time). Emissions factorized: p(o_OL | z) · p(o_DL | w),
> diagonal Gaussian, missing features marginalized (skip NaN dimensions). Transitions:
> P(z', w' | z, w) = T_OL[z, w → z'] · T_DL[w, z → w'], so each player's next state depends on his
> own state and his opponent's current state. E-step: forward–backward over joint states (log-space
> or scaled).
>
> M-step: T_OL from expected joint transition counts summed over w', T_DL summed over z', each with
> Dirichlet smoothing (α = 0.5) plus a sticky self-transition prior; emissions from the marginal
> posteriors. Warm-start emissions from the single-chain fits and initialize transitions uncoupled.
> Before touching real data, simulate sequences with a planted coupling tensor and confirm the EM
> recovers it.
>
> Model comparison on held-out reps: uncoupled (two independent chains) vs. one-way (DL depends on
> OL) vs. one-way reverse vs. fully coupled, by held-out log-likelihood. Any claim about coupling
> requires a coupled or one-way model to beat uncoupled out of sample.
>
> Name the states from emission means plus 3 skeleton-strip examples each (`[CHECK]`)."

This spec implements step 4 only. Step 5 (evaluation, `07_evaluate.py`) is a later phase; 05/06
produce the fitted single-chain + coupled models and their outputs, not the outcome-prediction
models.

## Non-negotiables (inherited: TASK.md, D12, D14, D20, D26, D33, D34, D35, D36, D37)

- Seed 42 everywhere; deterministic. `np.random.default_rng(SEED)` seeded once per process; restarts
  draw from a `RandomState`/`Generator` derived from a per-restart seed (SEED + 1000*restart_index),
  so a rerun is byte-identical.
- **No arbitrary gates.** Never abort because a subset is small, coverage is thin, a fold
  degenerates (one year → one fold), a restart fails to converge, a state empties out, or K has no
  stable solution. Print the number with its denominator and continue; "not estimable / descriptive
  only" plus a `reason` is a valid result. Only legitimate failures: a required input file
  missing/unreadable (name every path tried and the env var to set), an unreadable file, a missing
  required column.
- Windows-safe source (D20/D34): pathlib only, no `fcntl|pwd|termios`, no `os.fork`, no `/proc`, no
  `shell=True`; `resource` only inside `try/except`; `rss_str()` not `{rss_mb():.0f}`.
- Encoding (D36): every text read/write passes `encoding="utf-8"` (writers also `newline="\n"`;
  CSV writer `newline=""`).
- Population (D37): all analytic inputs are set A only. Load canonical `clips`/`reps` and apply
  `analysis_population.filter_population`; filter `features.parquet` rows to the A clip ids
  defensively. `numbers.json["population"]` is refreshed identically.
- Memory: never load the full raw tracking into memory. Read only `features.parquet` (4,390 rows
  A-only — small), `reps.parquet`, `clips.parquet`; sequences are built per clip and are tiny. Leave
  one core free (honour `PYARROW_NUM_THREADS`, run long fits in the background).
- Labels stay `PROVISIONAL_P1_v1` (D14); 05/06 do not consume or alter labels (labels enter at step
  5).
- `--no-stamp` flag: writes `null` for `git_commit` and `generated_at_utc` in
  `numbers.json["single_hmm"]["meta"]` / `["chmm"]["meta"]` (determinism tests).
- NumPy/scipy/sklearn/statsmodels/matplotlib only. **hmmlearn is installed (0.3.3) but is NOT used:**
  it cannot honour the sticky Dirichlet transition prior nor NaN-dimensional marginalisation, both
  of which are step-4 requirements. The single-chain HMM is implemented in custom numpy and shares
  the coupled model's forward–backward / Baum-Welch machinery (one implementation, two scripts).
  This is a PM decision recorded here; it does not weaken the sticky-prior requirement.

## Paths and inputs

Env (same style as 00–04): `SHRINE_RAW` (default `~/data/shrine`), `SHRINE_ARTIFACTS` (default
`<repo>/artifacts`), `SHRINE_OUTPUTS` (default `<repo>/outputs`). 05/06 do **not** touch body3d or
raw tracking: they read only `artifacts/features.parquet`, `artifacts/reps.parquet`,
`artifacts/clips.parquet`, `artifacts/qc_report.json` (optional) and `outputs/numbers.json`
(read + merge; create with only the new block if absent). Print each required path and `exists()`
before raising.

Required inputs:
- `artifacts/features.parquet` — one row per (clip, player, bin); columns listed in
  `feature_definitions.md` (17 metadata + 22 `b3d_*` + 16 `n3d_*`).
- `artifacts/reps.parquet`, `artifacts/clips.parquet` — canonical, all sets (filter to A via
  `analysis_population.filter_population`).
- `outputs/numbers.json` — read + merge (add `single_hmm` and `chmm` blocks; keep everything else).

## Sequence assembly (from `features.parquet`)

- Population filter: `clips, reps = filter_population(canonical_clips, canonical_reps)`; keep only
  `features.parquet` rows whose `clip_id` is in the A clip ids (defensive; the file is already
  A-only). Report `n_clips`, `n_reps`, and the join counts with denominators.
- A **sequence** is one clip: the OL bin series and the DL bin series of that clip, aligned by
  `bin_index` (both players share the same contact anchor and bin grid). `role == "OL"` for
  `player == "offense"`, `role == "DL"` for `player == "defense"`. Sort each clip's rows by
  `bin_index` ascending. Drop bins where **both** the OL and the DL row are entirely NaN in their
  emission features (a bin with at least one finite feature on either side is kept; report the
  dropped-bin count with denominator). A clip with fewer than 2 usable bins contributes no sequence
  (report count, never raise).
- Both sequences of a clip are aligned (same `bin_index` list) so the joint state (z, w) at each
  bin pairs the OL observation with the DL observation at the same bin.
- Output: a list of sequences. Each sequence = dict with `clip_id`, `rep_id`, `year`,
  `ol` (T_ol × D_ol float array, NaN allowed), `dl` (T_dl × D_dl, NaN allowed), `bin_index`
  (T × 1). T_ol == T_dl for a clip (both roles present at each kept bin).

## Emission feature sets (PM decision; b3d excluded on this release)

TASK.md step 2 defines the OL vector and the DL vector. On this release body3d covers **1/89**
analysis clips (the `b3d_*` block is finite on ~1 % of rows), so the shared-frame b3d features
(hand width, hand penetration, pad-level differential, closing velocity) are ~99 % NaN. Fitting a
diagonal-Gaussian emission for a feature that is finite on one clip is numerically fragile and
uninformative; therefore **the HMM emission features are the n3d (within-player, all-clips) subset
of each step-2 vector**. The lists are module constants so they can be extended when body3d
coverage is full (Conor's laptop, D26); the NaN-marginalisation in the emission code makes that
extension safe. Recorded in `numbers.json` as `emission_features` (order is binding).

- `OL_FEATURES` (5): `n3d_elbow_angle_left`, `n3d_elbow_angle_right`, `n3d_elbow_angvel_left`,
  `n3d_elbow_angvel_right`, `n3d_punch_asymmetry`.
- `DL_FEATURES` (5): `n3d_wrist_elev_left`, `n3d_wrist_elev_right`, `n3d_elbow_angvel_left`,
  `n3d_elbow_angvel_right`, `n3d_wrist_speed`.
- Excluded (b3d-only, documented reason): `b3d_hand_width_rel_opp_shoulder`, `b3d_hand_pen_left`,
  `b3d_hand_pen_right`, `b3d_pad_level_diff`, `b3d_closing_speed`. The Q1-only extras
  (knee/hip flexion, trunk lean, balance — "For Q1 …" in step 2) are **not** HMM emissions.

Z-scoring: raw features are standardised per role and per feature **inside training folds only**
(D12 leakage rule). For the single-chain fit each role is z-scored independently with a scaler fit
on the training sequences of that role (mean/std over all finite values of the training bins, std
floor 1e-6). The same scalers are applied to the coupled model's observations. `numbers.json`
records the per-feature mean/std (the scaler) and whether the fit is in-sample (one year → one
fold).

## Single-chain HMM (`src/05_single_hmm.py`)

Fit one diagonal-Gaussian HMM **per role** (OL and DL independently) with custom numpy Baum-Welch.

Parameters and model:
- K ∈ {3, 4, 5, 6} (each K fitted for each role).
- Diagonal Gaussian emissions: per state z, mean μ_z (D,) and variance σ²_z (D,) (variance floor
  1e-4 of the feature scale after z-scoring, to avoid collapse). NaN feature dims are marginalized:
  log p(o | z) = Σ_{d : finite} log N(o_d ; μ_zd, σ²_zd); if no dim is finite, log p = 0 (a bin with
  no finite feature carries no emission evidence; such a bin is already dropped by the sequence
  rule above for the within-role case).
- Sticky Dirichlet transition prior: T[z, :] ∝ C[z, :] + α + κ·1[z' == z], with α (symmetric
  Dirichlet concentration) and κ (self-transition stickiness). **Spec-silent → flag:** the task
  names the prior but not α, κ. Defaults implemented (configurable): α = 0.5 (matches the coupled
  model's explicit α), κ = 1.0. Record the values in `numbers.json` and in the "Open with Conor"
  note.
- Baum-Welch: ≤ 200 iterations, convergence when the mean absolute change in the expected log-likelihood
  per observation is < 1e-4 (tol 1e-4). Run in log-space with scaling (the standard scaled
  forward–backward) to avoid underflow; `cscaling` reported.
- ≥ 20 restarts per K: each restart initialises transitions from a Dirichlet(1) draw (with the sticky
  prior already applied at init) and emission means from a k-means++-style seed on the role's
  finite observations, variances from the pooled variance; then runs Baum-Welch. Report the per-
  restart final log-likelihood, n_iters, converged flag. The best restart (highest training
  log-likelihood) is the fitted model.

Numerical checks (assert in tests): no NaN/Inf in emission means/vars or transition tensor; every
  transition row sums to 1 ± 1e-6; the EM objective never decreases (within tol); state sanity
  (every state ≥ 3 % of frames, no state > 40 % of frames from one player — computed from the
  Viterbi decoding). Failures go to `qc_notes`, not a crash.

### K selection (training years only, inner leave-one-year-out)

- Build inner folds: group sequences by `year`; leave-one-year-out. If there is exactly one year
  (the Pi release: 2026-01-25 only), there is no held-out year → the held-out log-likelihood
  criterion is **not estimable**. D12: report this plainly, do not crash. In that case K is chosen
  by the **smallest K that satisfies restart stability (ARI ≥ 0.6) and mean dwell ≥ 2 bins** on the
  full-data fits; if no K satisfies both, report the smallest K and the failing constraint(s) with
  reasons. (Multi-year drops run the full rule unchanged.)
- Multi-year rule (verbatim): for each K, fit on the training years and evaluate the held-out
  log-likelihood on each left-out year; the held-out score is the per-observation mean across
  held-out years. Choose the **smallest K whose mean held-out log-likelihood is within one standard
  error** (SE = std across years / √n_years, n_years ≥ 2) **of the best** (largest) mean held-out
  log-likelihood, subject to restart stability ARI ≥ 0.6 and mean dwell ≥ 2 bins. If the SE is
  undefined (n_years = 1), use the one-year fallback above.
- Restart stability ARI: decode the top-3 restarts (by training log-likelihood) with Viterbi;
  stability = mean pairwise adjusted Rand index of the three label sequences. Mean dwell of state
  z = 1 / (1 − T[z, z]). Report per-K: n_restarts, best_ll, held_out_ll (or "not_estimable: one
  year"), ari_stability, mean_dwell, chosen flag.
- Record the chosen K per role as `single_hmm.chosen_K = {"OL": k_ol, "DL": k_dl}`.

### `state_dictionary.csv`

One row per (role, state), columns: `role`, `state`, and for each emission feature `mean` and
`std` (the z-scored-space mean/std AND the raw-space mean/std reconstructed through the scaler —
report raw-space so the state card reads in football units). Also `share` (fraction of that role's
frames assigned to the state by Viterbi), `mean_dwell_bins`. Written with `encoding="utf-8"`,
`newline=""`. This is the step-4 "mean and std per feature per state" deliverable.

## Coupled HMM (`src/06_chmm.py`) — custom numpy EM

Joint state (z, w): z ∈ {0..K_OL−1} (OL), w ∈ {0..K_DL−1} (DL), K_OL × K_DL ≤ 36 (use the K chosen
by 05; if K_OL × K_DL > 36, reduce by the ±1 rule until ≤ 36, reported).

- Emissions factorized: p(o | z, w) = p(o_OL | z) · p(o_DL | w), each a diagonal Gaussian; missing
  dims marginalized (skip NaN dims), same as 05.
- Transitions: P(z', w' | z, w) = T_OL[z, w, z'] · T_DL[w, z, w']. `T_OL` has shape
  (K_OL, K_DL, K_OL), row (z, w) a distribution over z'; `T_DL` has shape (K_DL, K_OL, K_DL), row
  (w, z) a distribution over w'. Each player's next state depends on his own state and his
  opponent's current state.
- E-step: scaled forward–backward over the K_OL × K_DL joint states, in log-space (or scaled),
  computing the smoothed joint posterior γ[z, w] and the expected joint transition counts
  ξ[z, w, z', w'] per sequence (summed over sequences).
- M-step:
  - `C_OL[z, w, z'] = Σ_{w'} ξ[z, w, z', w']`; `T_OL[z, w, :] = (C_OL[z, w, :] + α + κ·1[z'=z]) / (Σ + α·K_OL + κ)`.
  - `C_DL[w, z, w'] = Σ_{z'} ξ[z, w, z', w']`; `T_DL[w, z, :] = (C_DL[w, z, :] + α + κ·1[w'=w]) / (Σ + α·K_DL + κ)`.
  - α = 0.5 (Dirichlet smoothing), κ = sticky self-transition prior (same spec-silent κ flag as 05;
    default κ = 1.0, recorded).
  - Emissions from the marginal posteriors: OL emission for state z from the OL observations
    weighted by γ_OL[z] = Σ_w γ[z, w]; DL emission for state w from γ_DL[w] = Σ_z γ[z, w].
  - Warm-start: OL/DL emission means and variances initialised from the single-chain fits (05);
    transitions initialised uncoupled (T_OL[z, w, z'] independent of w, T_DL[w, z, w'] independent
    of z — the single-chain transition matrices broadcast).
- Convergence: ≤ 200 iterations, tol 1e-4 on the mean absolute change in per-observation expected
  log-likelihood, with scaling. The EM objective (expected complete-data log-likelihood, or the
  observed log-likelihood) must never decrease (within tol) — asserted in tests.

### Planted-coupling simulation recovery test (BEFORE real data)

`src/06_chmm.py` ships a `simulate_coupled(...)` generator and a `recover` entry point, and
`tests/test_checks.py` has `TestPlantedCoupling` that runs the recovery **without reading any real
artifact**. It must pass before 06 ever fits real data.

- Plant a **one-way** coupling (DL depends on OL) — the simplest identifiable coupling: define
  K_OL, K_DL (e.g. 3 × 3), a true T_OL[z → z'] (independent of w), a true coupled T_DL[w, z → w']
  that genuinely varies with z, and true diagonal-Gaussian emissions per role. Draw N synthetic
  sequences (e.g. 30 of length 60) from this model, with a small fraction of NaN dims (e.g. 2 %
  dropped uniformly at random) to exercise marginalisation.
- Fit the fully coupled EM (06) with warm-start from the true single-chain fits (or random).
  Assert: (a) the EM observed log-likelihood never decreases (within tol); (b) every fitted
  transition row sums to 1 ± 1e-6; (c) the fitted coupled T_DL recovers the planted coupled tensor
  (mean |Δ| across the (w, z) rows < 0.1, i.e. the coupling is recovered, not just the marginals);
  (d) Viterbi-decoded joint states agree with the planted states (ARI > 0.8).
- The test uses `seed=42` and is deterministic; it never loads `features.parquet`.

### Model comparison (held-out reps)

Four models, all with factorized diagonal-Gaussian emissions; they differ only in the transition
parameterisation:
- **uncoupled**: P(z', w' | z, w) = T_OL[z → z'] · T_DL[w → w'] (two independent chains).
- **one-way (DL depends on OL)**: P(z', w' | z, w) = T_OL[z → z'] · T_DL[z, w → w'].
- **one-way reverse (OL depends on DL)**: P(z', w' | z, w) = T_OL[w, z → z'] · T_DL[w → w'].
- **fully coupled**: P(z', w' | z, w) = T_OL[z, w → z'] · T_DL[w, z → w'].

Fit each on training reps and score held-out reps by per-observation held-out log-likelihood.
Report a comparison table. **A coupling claim requires the fully coupled or a one-way model to
beat uncoupled out of sample**; otherwise the result is reported as "no out-of-sample coupling
effect" (a valid, non-headline result). On one year → one fold, the held-out comparison is
in-sample and reported as descriptive only (D12).

### State naming ([CHECK])

For each role, name each state from its emission means (raw-space) in football terms (e.g. an OL
state with high punch asymmetry and bent elbows → "late/wide punch"), and list 3 skeleton-strip
examples per state (clip ids + bin windows) into `outputs/state_dictionary.csv` or a companion
`outputs/state_cards.md`. Every name is `[CHECK]` until Conor confirms.

## Outputs (exact)

`05` writes:
- `outputs/state_dictionary.csv` (see above).
- `outputs/numbers.json` merged block `"single_hmm"` (and refresh `"population"`):
  `{meta, emission_features:{OL:[...],DL:[...]}, scalers:{OL:{mean:[...],std:[...]},DL:{...}},
  by_role:{OL:{K_fits:[{K, n_restarts, best_ll, held_out_ll, ari_stability, mean_dwell, chosen, ...}],
  chosen_K, ...}, DL:{...}}, qc_notes:[...]}`. All floats rounded 6 dp, no NaN/Inf.
`06` writes:
- `outputs/numbers.json` merged block `"chmm"` (and refresh `"population"`): `{meta, K_OL, K_DL,
  n_joint_states, n_restarts, best_ll, comparison:{uncoupled:{ll,...}, one_way_dl_on_ol:{...},
  one_way_ol_on_dl:{...}, coupled:{...}}, coupling_recovered:bool, qc_notes:[...]}`.
- `outputs/state_cards.md` (state names + 3 skeleton strips each, all `[CHECK]`).

## Tests to add (`TestPhase4` + `TestPlantedCoupling`, unittest style; keep all 80 passing)

- `TestPlantedCoupling` (as above; no real artifacts).
- Sequence assembly: `features.parquet` A-only join counts agree with `population_record`; every
  sequence's OL and DL share the same sorted `bin_index`; dropped all-NaN bins reported with
  denominator; clip ids are all set A (no B clip id appears).
- Single-chain: fit on synthetic data recovers planted diagonal-Gaussian means/transitions within
  tolerance; transition rows sum to 1 ± 1e-6; no NaN/Inf; EM objective non-decreasing; state sanity
  (≥ 3 % frames, < 40 % from one player); ≥ 20 restarts ran; K selection handles the one-year
  degeneration without raising; `state_dictionary.csv` schema (role, state, mean/std per feature,
  share, dwell).
- Coupled: the planted-coupling recovery passes; joint state count ≤ 36; warm-start uses the
  single-chain emissions; M-step Dirichlet α=0.5 + sticky κ applied; the four comparison models are
  all fit and the comparison table is complete; the coupling-claim gate (coupled/one-way must beat
  uncoupled out of sample) is enforced, else "no out-of-sample coupling effect".
- 05/06 determinism (`--no-stamp`, same style as 03/04): rerun in a temp dir reproduces the
  `single_hmm` / `chmm` blocks byte-identically (modulo the null stamp) given the same artifacts.
- Windows-safe source + encoding for both scripts (reuse the existing static checks).

## Acceptance criteria (PM signs off only if all pass)

1. `python tests/test_checks.py` green (80 + new tests) including the planted-coupling recovery and
   the 05/06 determinism reruns.
2. `TestPlantedCoupling` passes with zero reads of `features.parquet`/raw data.
3. `state_dictionary.csv` and `state_cards.md` written; every state name is `[CHECK]`.
4. `numbers.json["single_hmm"]` and `["chmm"]` valid, rounded 6 dp, no NaN/Inf; `population`
   unchanged.
5. K selection and the coupled comparison run on the Pi's one-year data without raising, reporting
   the degeneration plainly (D12).
6. No scope creep into step 5 (no outcome-prediction models, no leakage checks beyond the scaler/HMM
   training-fold rule).

## Open with Conor (reported by PM to Main; not blockers for the single-chain/coupled build)

1. **Sticky prior hyperparameters α, κ are not specified by the task** ("sticky Dirichlet prior").
   Defaults implemented: α = 0.5, κ = 1.0 (configurable). Confirm the values.
2. **Emission features**: b3d shared-frame features are excluded on this release (body3d 1/89 clips);
   the n3d subset of each step-2 vector is used. Confirm, and confirm the list is extended when
   body3d is full.
3. **Sequence unit = clip** (both players aligned per clip), per D10; a rep with two clips yields
   two coupled sequences. Confirm.
4. **K selection degenerates on one year** (no held-out year): falls back to smallest K with
   ARI ≥ 0.6 and dwell ≥ 2 bins; confirm this is the intended one-year behaviour.
