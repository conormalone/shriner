# PHASE 5 SPEC — evaluation (src/07_evaluate.py)

Owner: PM. Binding inputs: `TASK.md` step 5 (quoted verbatim below), `hypotheses.md`
(pre-registered), `DATA_NOTES.md` (D5–D43), `PHASE4_SPEC.md` (HMM machinery to reuse),
`feature_definitions.md`, `analysis_plan.md` (Q1 static contact baseline), `STATE.md`,
`src/analysis_population.py`, artifacts in `artifacts/` (`features.parquet`, `reps.parquet`,
`clips.parquet`, `q1_rows_n3d.parquet`) and `outputs/numbers.json` (the `single_hmm`/`chmm`
blocks supply the chosen K).

This spec implements step 5 only. Coder implements exactly this; where silent, the PM decisions
below are authoritative and are **not** to be re-derived.

## Scope — TASK.md step 5, verbatim

> "5. **Evaluation (07)** → `REPORT.md`.
>
> Folds: leave-one-year-out, and assert that no player ID (OL or DL) appears in both train and
> validation (if IDs recur across years, merge those years). Nested: fit scalers, single-chain
> models, coupled models and K on training reps only, then filter held-out reps.
>
> Outcome prediction without leakage: use only information up to contact + 0.4 s, from
> forward-filtered state posteriors (no backward pass, no Viterbi over the full rep): mean filtered
> occupancy per state over the window, filtered posterior at the window end, filtered-argmax
> transition counts. Models: regularized logistic regression and HistGradientBoostingClassifier.
> Report ROC-AUC, Brier and log-loss for the static contact baseline, the coupled-state features,
> and both combined. Claim a gain only if it holds out of fold. As a labeled diagnostic, also
> report the whole-rep Viterbi version.
>
> Transition hypotheses: after naming states, write ≤ 3 hypotheses in `hypotheses.md` … and commit
> before testing. Statistics: conditional DL transition rates given the OL state (from smoothed
> single-chain posteriors) and the held-out log-likelihood gain of the coupled model. Null: pair
> each OL sequence with the DL sequence of a different rep of the same type and year, aligned at
> contact, and recompute (≥ 500 shuffles). Player-clustered bootstrap intervals (resample players;
> report the wider of the OL- and DL-clustered intervals); Holm across the ≤ 3 tests; everything
> else exploratory. Don't use frame-level permutation p-values."

## Non-negotiables (inherited)

- Seed 42 everywhere; deterministic (`np.random.default_rng(SEED)`; per-shuffle/per-bootstrap
  streams derived from `SEED + 1000*i`). A rerun is byte-identical (`--no-stamp` for determinism
  tests).
- **No arbitrary gates.** Small n, one fold, thin coverage, one-class sample, a shuffle with no
  variance, or a fold with no held-out year produce "descriptive only / not estimable" plus a
  reason — never a crash. Only legitimate failures: a required input file missing/unreadable (name
  every path tried and the env var), an unreadable file, a missing required column.
- Windows-safe source (D20/D34): pathlib only, no `fcntl|pwd|termios`, no `os.fork`, no `/proc`,
  no `shell=True`; `resource` only in `try/except`; `rss_str()` not `{rss_mb():.0f}`.
- Encoding (D36): every text read/write passes `encoding="utf-8"` (writers `newline="\n"`; CSV
  writer `newline=""`).
- Memory: only `features.parquet`, `reps.parquet`, `clips.parquet`, `q1_rows_n3d.parquet` are
  read (all small); never the raw tracking. Leave one core free (parallel restarts already honour
  this in 05; 07 runs the shuffle-null and bootstrap serially or with `n_workers = cpu_count-1`).
- Labels stay `PROVISIONAL_P1_v1`; reported as provisional.

## PM decisions (spec-silent; authoritative)

- **D44.1 — K is forced (OL=3, DL=4).** Conor set K via `--k OL=3,DL=4` (D41); the step-4 models
  and state names use it. Step 5 does **not** re-run K auto-selection: the "fit K on training reps
  only" nesting is satisfied by fitting the single-chain and coupled models at the fixed K inside
  each fold. Recorded in `numbers.json["evaluate"]["K"]`.
- **D44.2 — Prediction unit = (rep, role).** Two binary tasks: predict `win_offense` and
  `win_defense` (from `reps.parquet`, cross-checked against `q1_rows_n3d.label_win`). The Q1
  static baseline is already per (rep, role) at time_bin 0 (its two clips are averaged per
  `analysis_plan.md`); coupled-state features are computed per clip and **averaged over the rep's
  clips** (same rule as Q1). A rep with no label for a role is dropped from that role's task.
- **D44.3 — static contact baseline = Q1 n3d features at time_bin 0.** From
  `q1_rows_n3d.parquet` (role, time_bin == 0): own-technique `trunk_lean, knee, hip, elbow,
  wrist_elev, punch_asymmetry, balance` plus opponent covariates `opp_trunk_lean, opp_knee,
  opp_hip, opp_elbow, opp_wrist_elev, opp_balance` (13 features). This is exactly the Q1 static
  contact baseline that step 5 must beat.
- **D44.4 — coupled-state features (forward-filtered, no backward pass, no full-rep Viterbi).**
  From the **coupled** model's forward filter over joint states (z, w); the marginal filtered
  posteriors over OL states and DL states are used. Per clip, over the window `bin_index ∈
  {0,1,2,3}` (= [0, +0.4 s); the forward filter runs from the clip's first bin so it is strictly
  causal):
  1. **mean filtered occupancy**: `mean_t P_OL(z | o_1:t)` per OL state (K_OL) and
     `mean_t P_DL(w | o_1:t)` per DL state (K_DL) over the window;
  2. **filtered posterior at window end**: the marginal filtered posterior at the last window bin
     (K_OL + K_DL);
  3. **filtered-argmax transition counts**: decode `argmax` of the joint filtered posterior per
     window bin, then count ordered off-diagonal transitions of the OL component (K_OL·(K_OL−1))
     and of the DL component (K_DL·(K_DL−1)).
  Total = K_OL + K_DL + K_OL + K_DL + K_OL(K_OL−1) + K_DL(K_DL−1) = 32 for (3,4). The same
  feature vector predicts both roles.
- **D44.5 — models.** (a) regularized logistic regression: `LogisticRegression(penalty='l2',
  C=1.0, solver='lbfgs', max_iter=1000)` on standardized features (StandardScaler fit on training
  reps only); (b) `HistGradientBoostingClassifier(random_state=42)`. Predictions are
  out-of-fold; on one year → one fold the metrics are in-sample/descriptive.
- **D44.6 — metrics.** ROC-AUC, Brier (mean squared error of `p(win)` vs label), and log-loss,
  per feature set (static / coupled-state / combined) and per role, pooled over folds with the
  fold, n and denominator reported.
- **D44.7 — labeled diagnostic (whole-rep Viterbi).** The same feature construction but from the
  **Viterbi path over the whole rep** (uses the full sequence, incl. beyond +0.4 s — leaky by
  design). Reported **separately** and labelled "leaky diagnostic — not a valid prediction".
- **D44.8 — folds.** Leave-one-year-out on `year`; per fold assert
  `set(train_players) ∩ set(val_players) == ∅` over OL and DL IDs separately. If any player ID
  recurs across two years, **merge those years into one fold** (repeat until no fold shares a
  player). Missing `player_id` rows are excluded from the assertion but kept in the data (reported
  count). One year → one fold, no held-out year, reported plainly (D12).
- **D44.9 — conditional transition rates.** From the **smoothed single-chain posteriors**
  (argmax of each role's single-chain gamma per bin): for each OL state z, the empirical DL
  transition matrix `w → w'` over within-clip consecutive bins where the OL argmax = z. Report the
  full (K_OL × K_DL × K_DL) table plus the per-(z, w') entry rates; the hypotheses read the
  entry rate `P(DL → w' | OL = z)`.
- **D44.10 — null (rep-level shuffle).** For each shuffle, pair every OL clip-sequence with the
  DL clip-sequence of a **different rep** of the **same period and year** (sampled without
  replacement; aligned at contact by shared `bin_index`, truncated to the shorter length).
  Recomputed ≥ 500 times (deterministic). Used for (a) the hypothesis conditional-rate null and
  (b) the coupled-vs-uncoupled log-likelihood-gain null (refit the coupled model on the shuffled
  pairings; the uncoupled model is pairing-invariant). **No frame-level permutation.**
- **D44.11 — coupled held-out LL gain.** Reuse the 06 four-model comparison (coupled vs
  uncoupled) by held-out year on multi-year data (in-sample/descriptive on one year). The gain is
  `LL_coupled − LL_uncoupled`; its null is the shuffle (D44.10b).
- **D44.12 — player-clustered bootstrap.** For each hypothesis rate, resample **players** (OL
  clusters and DL clusters separately, B = 500, seed 42); report both and the **wider** of the two
  intervals. Same clustering for the coupled-gain interval.
- **D44.13 — Holm.** Apply Holm–Bonferroni across the ≤ 3 hypothesis p-values (from the shuffle
  null, one-sided "more likely"); report raw and adjusted.

## Outputs (exact)

`07` writes `outputs/numbers.json["evaluate"]` (merge; refresh `population`) and
`outputs/evaluation.md` (the step-5 report text):

```
evaluate = {
  meta: {generated_by, seed, git_commit, generated_at_utc},
  K: {OL, DL},
  folds: {scheme, n_years, n_folds, per_fold: [{val_year(s), n_train_reps, n_val_reps,
         player_disjoint_ol, player_disjoint_dl, merged_years}]},
  outcome_prediction: {
    tasks: {OL: {n_labelled, ...}, DL: {...}},
    feature_sets: {static: {...dims}, coupled_state: {...dims}, combined: {...dims}},
    metrics: [{role, feature_set, model, roc_auc, brier, log_loss, n, fold_mode}],
    diagnostic_whole_rep_viterbi: {included: bool, note}
  },
  transition_rates: {conditional_DL_given_OL: [...], hypotheses: [
      {id, ol_state, dl_state, observed_rate, marginal_rate, shuffle_null_p,
       ci_ol_clustered, ci_dl_clustered, ci_reported, holm_adjusted_p}],
    null_shuffles: n_shuffles, seed},
  coupled_gain: {comparison: {...}, gain, null: {n_shuffles, p_value, ci}},
  qc_notes: [...]
}
```

All floats rounded 6 dp; no NaN/Inf. `evaluation.md` states plainly whether any gain is
out-of-fold and which hypotheses survive Holm.

## Tests to add (`TestPhase5`)

- Fold construction: synthetic multi-year ids → player-disjoint folds; years merged when a player
  recurs; one-year degeneration → n_folds=1, no crash.
- Leakage assertion: `set(train) ∩ set(val) == ∅` per role.
- No-leakage feature extraction: the forward filter uses no backward pass (a planted signal whose
  future alone distinguishes states yields uninformative window-end filtered posteriors; the
  whole-rep Viterbi diagnostic does separate it).
- Null-shuffle determinism: two runs with seed 42 give identical shuffle pairings.
- Static guards: transition rows sum to 1, no NaN/Inf in features/metrics, state sanity.

## Acceptance criteria (PM signs off only if all pass)

1. `python tests/test_checks.py` green (96 + new) — or, on the Pi's ~1.4 GB budget, the
   TestPhase5 + 05/06/07-relevant + static-guard tests green with the OOM data-pipeline tests
   reported as not-runnable.
2. `hypotheses.md` exists and was committed before the evaluation ran.
3. `numbers.json["evaluate"]` and `outputs/evaluation.md` written; floats rounded; no NaN/Inf.
4. One-year run on the Pi reports the degeneration plainly and does not claim an out-of-fold gain.
5. No scope creep into step 6/7.
