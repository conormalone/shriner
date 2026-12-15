# Shrine Bowl project: autonomous run (coupled-HMM edition)

You're my analyst. Run this end to end without waiting for me. Make decisions yourself using the defaults here and log each one in DATA_NOTES.md. Message me at the end of each phase (≤ 10 lines: findings, decisions, what's next), then keep going unless I send a change. Re-read this file and STATE.md at the start of every session and after any context reset.

## Goal

Draft entry for the East-West Shrine Bowl x SūmerSports analytics competition (Analysis Track): pose tracking (reported as 133 keypoints per player, 60 Hz, 3D) of OL vs. DL 1-on-1 practice reps over ~5 years, plus a film analyst's grades as labels (some clips not fully charted). Judged on football knowledge, analysis, and presentation. Entry: ~10-page HTML or PDF. Due Jan 10, 2027, 11:59:59 PM PT; internal deadline Jan 8. Finalists present live to NFL evaluators.

**Main question (coupled HMM):** Model each rep as two interacting sequences of hidden tactical states, one for the OL and one for the DL, where each player's next state depends on his own state and his opponent's current state. Do OL hand-placement states change the probability that the DL moves into a counter (swim, rip, club), and the odds of winning the rep?

**Baseline (Q1):** How low (pad level) and how far inside (hand placement) are enough to win, measured statically at contact? This is also the comparator the coupled model must beat out of sample.

**Optional (Q3, last):** Which prospects reliably play in the "enough" zone, and does technique predict later reps better than early results?

## Rules (the only ones)

- Raw data is `~/data/shrine/`. Never modify it; work in `~/pose-project/`.
- Every result comes from a script. Scripts write numbers to `outputs/numbers.json` and the submission is built from it. `run_all.sh` reproduces everything from raw data.
- No football claim the data can't back. Mark anything unverifiable `[CHECK]`. State names are yours, assigned from emission means, and stay `[CHECK]` until I confirm them.
- Keep `STATE.md` current (done, decisions, next).
- Raspberry Pi 5 (arm64, limited RAM): use a venv; never load the full raw tracking data into memory (process rep by rep or in chunks with DuckDB, Polars, Parquet); numpy, scipy, scikit-learn, statsmodels, matplotlib only (hmmlearn is fine for single-chain fits if it installs; the coupled model is custom; use HistGradientBoostingClassifier, not LightGBM); seed=42 everywhere; leave one core free; run long jobs in the background. If a step is slow, subsample or simplify and say so.

## Code layout

`src/00_canonicalize.py`, `01_audit.py`, `02_preprocess.py`, `03_features.py`, `04_q1_baseline.py`, `05_single_hmm.py`, `06_chmm.py`, `07_evaluate.py`, `08_scouting.py` (optional), `09_build_submission.py`; `tests/test_checks.py`; `run_all.sh`. Intermediate data in `artifacts/` as Parquet.

## Plan

0. **Canonicalize and audit (00, 01).** Don't assume a schema; discover it, then convert to canonical Parquet (rep_id, player_id, role, year, frame_idx, t_ms, keypoint, x, y, z, conf, plus a reps table with IDs, year, rep type, label) that all later code reads. Audit: reps by year and position; two players per rep; OL vs. DL; rep type; player IDs and whether any player appears in more than one year; true sampling rate; snap/contact marker; label encoding and coverage (define the exact mapping of the grades to win/loss and whose perspective); keypoint order, units, confidence; vertical axis (infer it: foot keypoints vary least, head above feet); missingness by group, especially wrists/hands in the contact window; bone-length stability; identity swaps; jitter. Adapt all geometry below to the actual dimensionality (never normalize by a projected 2D shoulder span). Defaults: hand keypoints unusable at contact → wrists and elbows. No snap marker → align on contact. Partial labels → use the labeled subset and report the funnel.

1. **Preprocess (02)** → `artifacts/clean_trajectories.parquet`, `artifacts/qc_report.json`.

Quality gates with thresholds taken from the observed distributions: a confidence cutoff set from the low tail of the confidence distribution (a fixed 0.65 can delete most contact frames) and bone-length invariance for upper arm and forearm per player per rep, starting at ±20% on > 15% of frames. If bone lengths are rigid by construction, say the check is uninformative.

Never drop contact-window frames wholesale: interpolate gaps ≤ 3 frames; drop a rep only if > 30% of its wrist keypoints are missing in the contact window. Log drop counts per rule.

Zero-phase Butterworth low-pass (test 8/12/16 Hz; don't blur strikes). It looks ahead ~0.1 s, so the early-window prediction in step 5 ends at contact + 0.4 s.

2. **Features (03)** → `artifacts/features.parquet`, `feature_definitions.md`.

Compute at 60 Hz after smoothing, then aggregate into ~100 ms bins (mean for positions and angles, peak for speeds, so swat speed survives). Align every rep at contact. Contact = first frame a wrist stays within d of the opponent's torso line for ≥ 5 frames (d from the distance distribution); plot 25 random reps to check. Rep window: 0.25 s before contact to resolution (cap 3 s).

Use the opponent's body frame (origin mid-shoulders, x along the shoulder line, y up, z forward) and 3D distances. Normalize by the owner's 3D shoulder width or torso+leg length.

OL vector: hand width ÷ DL shoulder width; hand penetration L/R in the DL's frame (0 = midline, ±0.5 = his shoulders); elbow angle L/R and angular velocities; punch asymmetry |θL − θR|; pad-level differential (shoulder-midpoint height above ground, each ÷ own torso+leg length).

DL vector: wrist elevation L/R relative to own shoulder midpoint ÷ own shoulder width; elbow angular velocities L/R; peak wrist speed; closing velocity (rate of change of shoulder-midpoint distance); hand penetration L/R into the OL's frame.

For Q1, at contact, +0.25 s and +0.5 s: also knee flexion, hip flexion, trunk lean (sinking vs. folding at the waist), a balance proxy.

Z-score per role inside training folds only.

Outcomes: the analyst grade is primary. Also build 1–3 objective pose-based outcomes (pair displacement along the rush axis, rusher's pelvis passing the blocker's, time to separation) and check agreement with the grades.

3. **Q1 baseline (04).** Write a one-page `analysis_plan.md` first (hypotheses, measurement times, bins, definition of "enough"), then run it. OL and DL separately, with the opponent's technique as covariates:

- Win rate by quantile bin and a 2D surface (pad differential × inside offset); spline logistic models, including a within-player version.
- "Enough" two ways: a hinge/change-point model, and the point where marginal gain falls below 1 percentage point per 0.02 normalized units. Compensation (interaction); good low vs. bad low.
- Robustness: alternative d/smoothing/normalizers, wrists-only vs. hands, synthetic noise at the observed jitter. Validate against the grades.
- The contact-time features are the "static contact baseline" for step 5.

4. **Coupled HMM (05, 06).**

Single-chain first. Diagonal-Gaussian HMM per role, K ∈ {3, 4, 5, 6}, sticky Dirichlet prior, ≥ 20 restarts per K, Baum-Welch (≤ 200 iterations, tol 1e-4). Choose K using training years only (inner leave-one-year-out): the smallest K within one standard error of the best held-out log-likelihood, with restart stability (ARI ≥ 0.6 between the best restarts) and mean dwell ≥ 2 bins. Export `state_dictionary.csv` (mean and std per feature per state).

Coupled model, custom EM in numpy. Joint state (z, w) with K_OL × K_DL ≤ 36 joint states (use the K chosen above for each role; try ±1 if time). Emissions factorized: p(o_OL | z) · p(o_DL | w), diagonal Gaussian, missing features marginalized (skip NaN dimensions). Transitions: P(z', w' | z, w) = T_OL[z, w → z'] · T_DL[w, z → w'], so each player's next state depends on his own state and his opponent's current state. E-step: forward–backward over joint states (log-space or scaled).

M-step: T_OL from expected joint transition counts summed over w', T_DL summed over z', each with Dirichlet smoothing (α = 0.5) plus a sticky self-transition prior; emissions from the marginal posteriors. Warm-start emissions from the single-chain fits and initialize transitions uncoupled. Before touching real data, simulate sequences with a planted coupling tensor and confirm the EM recovers it.

Model comparison on held-out reps: uncoupled (two independent chains) vs. one-way (DL depends on OL) vs. one-way reverse vs. fully coupled, by held-out log-likelihood. Any claim about coupling requires a coupled or one-way model to beat uncoupled out of sample.

Name the states from emission means plus 3 skeleton-strip examples each (`[CHECK]`).

5. **Evaluation (07)** → `REPORT.md`.

Folds: leave-one-year-out, and assert that no player ID (OL or DL) appears in both train and validation (if IDs recur across years, merge those years). Nested: fit scalers, single-chain models, coupled models and K on training reps only, then filter held-out reps.

Outcome prediction without leakage: use only information up to contact + 0.4 s, from forward-filtered state posteriors (no backward pass, no Viterbi over the full rep): mean filtered occupancy per state over the window, filtered posterior at the window end, filtered-argmax transition counts. Models: regularized logistic regression and HistGradientBoostingClassifier. Report ROC-AUC, Brier and log-loss for the static contact baseline, the coupled-state features, and both combined. Claim a gain only if it holds out of fold. As a labeled diagnostic, also report the whole-rep Viterbi version.

Transition hypotheses: after naming states, write ≤ 3 hypotheses in `hypotheses.md` (e.g. "after tight-strike OL states, DL transitions into rip/swim states are less likely") and commit before testing. Statistics: conditional DL transition rates given the OL state (from smoothed single-chain posteriors) and the held-out log-likelihood gain of the coupled model. Null: pair each OL sequence with the DL sequence of a different rep of the same type and year, aligned at contact, and recompute (≥ 500 shuffles). Player-clustered bootstrap intervals (resample players; report the wider of the OL- and DL-clustered intervals); Holm across the ≤ 3 tests; everything else exploratory. Don't use frame-level permutation p-values.

6. **Q3 (only if time) (08).** Share of each player's reps in the "enough" zone; odd/even split-half reliability (Spearman–Brown) with shrinkage for players with few reps; technique-only expected win probability vs. actual results.

7. **Submission (09).** `submission.html` (self-contained, images embedded, print-friendly, ≈ 10 pages: ≤ ~2,500 words, ≤ 8 figures) plus `submission.md`. Structure: the answer up front with numbers and uncertainty; why it matters for evaluating prospects; how hands and pad level are measured and validated; the coupled-model findings (state cards, transition results, out-of-sample comparison); the static Q1 thresholds; scouting application if built; limitations; appendix. Plain football language, correct terms, no model jargon in the main text. Also `qa_prep.md` (~15 hard questions an evaluator might ask, with answers pointing to outputs) and `REPRODUCE.md`.

8. **Freeze by Jan 8.** Clean run of `run_all.sh`; confirm `numbers.json` matches the submission.

## Checks (assert in `tests/test_checks.py`)

- No leakage: per fold, `set(train_players).isdisjoint(set(val_players))` over OL and DL IDs; scalers, HMMs and K selection use training reps only.
- Numerical stability: no NaN/Inf in features, emission variances, transition tensors; every transition row sums to 1 ± 1e-6; the EM objective never decreases (within tolerance).
- State sanity: every state holds ≥ 3% of frames and no state gets > 40% of its frames from one player.
- The planted-coupling recovery test passes.
- Failures go in the report as limitations; headline claims only cover what passed.

## Method must-haves

- Say "associated with", never "causes".
- Small K, many restarts, report stability.
- Intervals are player-clustered; never treat frames or reps as independent.

## Targets and cuts

Audit and canonicalization by Dec 17 · features and Q1 baseline Dec 21 · single-chain HMMs Dec 24 · coupled model and comparisons Dec 29 · evaluation and hypotheses Jan 1 · draft Jan 4 · freeze Jan 8. If behind, cut in this order without asking: Q3 → position splits → extra robustness. Never cut the audit, the static baseline, the coupled model with its out-of-sample comparisons, the leakage checks, or the reproducible run. If a result fails its checks, report that plainly with the diagnostics; don't hide it and don't headline it.

## Done

`REPORT.md` with (1) QC attrition summary, (2) state definitions from emission means, (3) conditional transition comparison table with null-based p-values and intervals, (4) cross-validated ROC-AUC/Brier/log-loss for the static baseline vs. coupled-state features vs. combined, with top predictive state sequences, (5) the Q1 thresholds. Plus `submission/` (HTML, md, figures, qa_prep.md), `REPRODUCE.md`, `run_all.sh`, and a final message with the headline findings and file paths.
