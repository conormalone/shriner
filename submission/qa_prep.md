# QA prep - Shrine Bowl 1-on-1 submission (anticipated evaluator questions)

Prepared for the East-West Shrine Bowl x SumerSports Analysis Track. Every answer points at an
output or source file so the answer can be checked against what was actually produced. Nothing
here invents a number; where a result is still pending (the multi-year out-of-sample run), that is
said plainly.

1. **Why is the analysis on a single day when the brief says five years?**
   Pose data (pose2d/pose2d_full/pose3d/masks) exists only for 2026-01-25 in this release; the
   metadata lists five years (1,735 clips / 1,034 reps) but the tracking files are present for one
   day only. See DATA_NOTES.md D5 and outputs/numbers.json["population"]. The multi-year run is
   Conor's laptop run (notebook 07).

2. **How are wins and losses defined, and can I trust the labels?**
   The primary label is PROVISIONAL_P1_v1: the film-charting outcome (positive / neutral /
   negative) for the tracked player, matched by side and jersey, mapped to a binary win
   (positive = 1, neutral/negative = 0). The analyst grades.csv has zero reps in common with the
   tracked day (D8), so the grades cannot validate the label on this release. The mapping is
   flagged provisional everywhere. See outputs/numbers.json["label_mapping"] and DATA_NOTES.md
   D8/D14.

3. **What exactly are the "enough" units?**
   Wrist elevation is the wrist height relative to the shoulder line, divided by the player's own
   shoulder width (so -1.0 = one shoulder-width below the shoulder line). Elbow angle is in
   degrees with 180 = a straight arm. Pad level is shoulder height above the floor as a share of
   the player's own torso-plus-leg length. Full definitions in feature_definitions.md.

4. **Why are the shared-frame (pad level / hand-inside) results "not estimable"?**
   The shared-camera 3D body reconstruction is available for 1 of 143 clips on the current sample
   (the device here holds one clip; the full body data is on Conor's laptop). With one clip the
   win-rate fits are not estimable, so they are reported as such, never faked. See
   outputs/q1_baseline.md (coverage block) and STATE.md D26/D27.

5. **Are any of these numbers out of sample, or is this all in-sample overfitting?**
   Everything headline in this document is in-sample on the single day (one year = one fold, no
   held-out year, D12). The out-of-sample test is leave-one-year-out on the multi-year data and is
   running on Conor's laptop; those slots are left as explicit placeholders. See
   outputs/numbers.json["evaluate"]["folds"] and outputs/evaluation.md.

6. **How were the posture states chosen and named, and are they validated against tape?**
   The blocker resolves into 3 postures and the rusher into 4 (chosen K = OL 3 / DL 4, set by
   Conor). Each state is the mean of its emission features; the names ("tight / coiled set", etc.)
   are analyst-assigned and are [CHECK] until confirmed against film. See
   outputs/state_cards.md, outputs/state_dictionary.csv, and outputs/numbers.json["single_hmm"].

7. **Does the two-player linkage actually beat the baseline out of sample?**
   That is the coupling verdict, and it is still pending the multi-year run (left as a
   placeholder). In-sample the coupled model beats the uncoupled model by about +0.012 nats/obs,
   but this is not distinguishable from chance under the rep-level shuffle null (p = 0.084). See
   outputs/numbers.json["chmm"] and outputs/numbers.json["evaluate"]["coupled_gain"].

8. **What is the null model for the transition and coupling tests?**
   A rep-level pairing shuffle: each blocker sequence is paired with a DIFFERENT rep's rusher
   sequence of the same period and year, aligned at contact, with at least 500 deterministic
   shuffles. No frame-level permutation p-values are used anywhere. See PHASE5_SPEC.md and
   outputs/evaluation.md.

9. **How are the uncertainty intervals computed, and why resample players?**
   Player-clustered bootstrap (resample players, not reps; B = 500), reporting the wider of the
   blocker- and rusher-clustered intervals. Reps and frames are never treated as independent, so a
   single dominant lineman cannot drive the result. See outputs/q1_baseline.md ("uncertainty") and
   the TASK.md "Method must-haves".

10. **Why does the blocker hand-height "enough" value have no sharp cutoff?**
    The win-rate curve is flat enough that the marginal gain from dropping lower never reaches one
    percentage point per step anywhere in the observed range; the "enough" value is therefore the
    left edge of the grid by the pre-registered rule, and it is reported honestly (with a note),
    not hidden or smoothed. See outputs/q1_baseline.md ("Reported caveats") and DATA_NOTES.md D31.

11. **What robustness checks were run on the static thresholds?**
    Nine variants, recomputed from source: smoothing at 8 and 16 Hz, alternative contact anchors,
    alternative normalisation, hand-centroid (vs wrist), synthetic jitter at the observed noise
    level, and drop-flag exclusion. The base variant reproduces the stored rows; the headline
    numbers are stable across variants. See outputs/numbers.json["q1_baseline"]["robustness"].

12. **How is the contact point determined, and is it validated?**
    The supplied contact_frame is used where present (114/143 clips); where missing, a pose-based
    detector finds the first frame a wrist stays within the contact distance of the opponent's
    torso for five frames. The detector lands within 15 frames of the hand-marked contact on the
    one clip where both exist. See outputs/contact_check_plot.png and feature_definitions.md.

13. **What leakage controls are in place for the prediction models?**
    Leave-one-year-out folds with a hard assertion that no blocker or rusher ID appears in both
    train and validation; scalers, single-chain fits, the coupled fit and K are fit on training
    reps only; the early-window features are forward-filtered (no backward pass, no full-rep
    Viterbi). The whole-rep Viterbi version is reported separately as a leaky diagnostic. See
    tests/test_checks.py and outputs/numbers.json["evaluate"]["outcome_prediction"].

14. **How do I read the 0-1 numbers (AUC) without model jargon?**
    A score of 0.5 is a coin flip and 1.0 is perfect separation of wins from losses. In-sample,
    the posture-sequence read separates wins from losses better than the single-contact snapshot
    for both roles. The full grid (logistic and gradient-boosted, ROC-AUC / Brier / log-loss) is
    in the appendix table. See submission.md sections 1 and 8.

15. **Why should a null result on the headline coupling hypothesis be taken seriously?**
    The pre-registered hypothesis was that a tight, coiled blocker set invites a violent rusher
    counter. The data show the counter is LESS likely after that set (9% observed vs 26% baseline,
    shuffle p = 1.0). A null is reported as a null: on this day the blocker's hand posture did not
    measurably push the rusher into a specific counter, which is itself a useful (if negative)
    scouting signal. See hypotheses.md and outputs/evaluation.md.
