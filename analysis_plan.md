# Analysis plan — Q1 static contact baseline

> **Amendment (2026-12-18, D37) — analysis population restricted to clip-level set A.** Per Conor's
> decision of 2026-12-18 ("Restrict to just A please"), the analysis population is clip-level set A
> only (`clips.set == "A"`). A rep is in the population iff it has at least one A clip; a mixed rep
> (clips in both sets) keeps its A clip(s) and is averaged over them; a B-only rep is excluded.
> Set B is kept for the Phase 0 audit only, as an audit-only comparison — it is not cleaned,
> feature-built or modelled. Every Q1 denominator below is A-only. See `DATA_NOTES.md` D37 and
> `POPULATION_A_SPEC.md`.

Written 2026-12-16 by the PM, **before the run**. Implements `TASK.md` step 3. Any deviation from
this page goes in `DATA_NOTES.md` with its reason.

## Question

How low (pad level) and how far inside (hand placement) are enough to win a 1-on-1 rep, measured
statically at contact? OL and DL separately, with the opponent's technique as covariates. These
contact-time features are the "static contact baseline" that step 5's coupled model must beat out
of sample.

## Sample, unit, uncertainty

- **Unit:** one (rep, role) at one measurement time. A rep's two clips (EZ/EZ2) are averaged (mean of
  finite values) so a rep contributes once. Every coverage number is printed with its denominator.
- **Label:** `PROVISIONAL_P1_v1` binary win from the charting outcome (primary); the 3-class
  positive/neutral/negative outcome is reported alongside. Labels are provisional `[CHECK]`.
- **Folds:** leave-one-year-out as briefed (D12). This release has one year, so there is one fold
  and no held-out year: every Q1 number is **in-sample and descriptive**. No Q1 number is an
  out-of-sample claim; the out-of-sample comparison belongs to step 7.
- **Uncertainty:** player-clustered bootstrap, B = 500, seed 42 (rows with no resolved `player_id`
  are excluded from the bootstrap and counted). Frames and reps are never treated as independent.
  No frame-level p-values.
- **No gates:** a small n, thin coverage, a degenerate fold or a one-class sample produces
  "descriptive only / not estimable" plus the reason, never a crash.

## Blocks and predictors

- **Shared-frame block (`b3d_*`, primary; needs body3d):** *pad advantage* = −`b3d_pad_level_diff`
  (positive = self lower than opponent); *inside offset* = 0.5 − mean(|`b3d_hand_pen_left`|,
  |`b3d_hand_pen_right`|) (0 = hands on the opponent's shoulder line, 0.5 = on his midline; larger =
  further inside); also own `pad_level` and `hand_width` ÷ opponent shoulder width.
- **Within-player block (`n3d_*`, proxy; runs on every clip):** trunk lean (proxy for how low,
  `[CHECK]`), mean wrist elevation ÷ own shoulder width (proxy for hands up/into the frame,
  `[CHECK]`); also mean elbow angle and mean knee flexion. Hand placement inside the opponent's
  frame cannot be measured without a shared frame and is **not** approximated.
- **Opponent covariates** at the same time (same rep's other role): opponent pad level (b3d only),
  trunk lean, knee flexion, hip flexion, elbow angle, wrist elevation, balance offset.
- Coverage of the b3d block is reported per clip; on this machine it is thin (one body3d clip), so
  the shared-frame analyses will be "not estimable" until the laptop run.

## Measurement times and bins

Phase 2's ~100 ms bins, bin k = [100k, 100(k+1)) ms from contact. Measured in **bin 0 (contact),
bin 2 (+0.25 s), bin 5 (+0.50 s)** — the bins containing those instants.

## Hypotheses (written before the run)

- **H1** Win probability rises with pad advantage (self lower) and saturates — an "enough" pad
  advantage exists.
- **H2** Win probability rises with inside offset (hands further inside) and saturates — an
  "enough" inside offset exists.
- **H3** Compensation: each is worth less at high values of the other (interaction on the logit
  scale); a low pad level without hands inside ("bad low") wins less often than low-and-inside
  ("good low").
- **H4** The opponent's technique covariates attenuate, but do not remove, the own-technique
  association.

Sign is not assumed. If the central 50% slope of the predictor is ≤ 0, the direction is reported
and the threshold is "not applicable" — the hypothesis is not inverted.

## Analyses, per role × block × time × predictor

1. **Win rate by quintile** of the predictor (rank-based equal-count bins; edges, n, n_win, win
   rate, player-clustered CI). Fewer than 5 distinct values → fewer bins, stated.
2. **2D surface:** terciles of pad advantage (or lean) × terciles of inside offset (or wrist
   elevation), 9 cells, n and win rate; empty cells counted.
3. **Spline logistic:** restricted cubic spline, 3 knots at the 10th/50th/90th percentiles;
   unadjusted and covariate-adjusted; in-sample AUC of the fitted curve reported as descriptive.
4. **"Enough", two ways** (definitions below), unadjusted and adjusted.
5. **Compensation:** interaction product added to the main effects + covariates; likelihood-ratio
   test (df = 1). Plus the "good low vs bad low" 2×2 (pad advantage above/below its median ×
   inside offset above/below its median, win rate + player-clustered CI on the contrast); in the
   b3d block only, a secondary split of low reps by trunk lean (folding proxy, `[CHECK]`).
6. **Within-player version:** predictors demeaned within player over players with ≥ 2 labelled
   reps in that role×time (n players and rows reported); same spline and hinge fits. If fewer than
   2 such players → "not estimable" with the reason.
7. **Validation:** AUC of each predictor for the win label (in-sample, descriptive) and rank
   correlation with the objective pose outcomes (pair displacement, rusher passing, time to
   separation) at clip level. The analyst grades are unavailable on this release (D8), so
   "validate against the grades" is done against the charting labels and the objective outcomes,
   reported with n.

## Definition of "enough" (fixed before the run)

**(a) Hinge / change-point.** `logit p = a + b1·x + b2·max(0, x − c)`, fitted by maximum likelihood
with a small ridge (1e-6). `c` is profiled over 40 quantile-spaced candidates strictly inside the
observed range (10th–90th percentile). **Enough = c minimising the negative log-likelihood**, with
the 90% profile-likelihood interval `{c : NLL ≤ NLL_min + 1.353}`. If `b2 ≥ 0` (no slope reduction
after the break) → "no saturation detected". `[CHECK]` functional form.

**(b) Marginal-gain point.** From the spline curve p(x) on a 201-point grid over the observed
range, `g(x) = p(x + s) − p(x)` per step `s` = 0.02 normalized units (dimensionless predictors:
s = 0.02; degree predictors: s = 3.6° = 0.02 × 180°). **Enough = the smallest grid x such that
g(x') < 0.01 for every grid x' ≥ x** (1 percentage point per step); player-clustered bootstrap CI
(B = 500). If g never falls below 0.01 within the range → "not reached". If the central-50% slope
is ≤ 0 → "not applicable".

## Robustness

Re-estimate the headline "enough" values (unadjusted hinge and marginal-gain) under: contact
anchored by the pose detector at d = pooled 2.5th and 10th percentile of wrist–torso distance
instead of the supplied anchor; smoothing at 8 and 16 Hz instead of 12; alternative normalisers
(pad level ÷ own shoulder width; penetration ÷ opponent torso+leg length); hand centroid (mean of
the 20 finger keypoints) instead of the wrist; Gaussian noise at the observed jitter (σ = J/√6,
J = median RMS second difference; 10 replicates); and excluding the 7 reps flagged by Phase 1's 2D
drop rule. d, normalisers and hands apply to the shared-frame block only; the within-player block
has no shared frame and no hand keypoints — reported as not applicable.
