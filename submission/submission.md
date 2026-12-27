# Low hands, elbows loaded: what pose tracking says about winning the 1-on-1 rep

*East-West Shrine Bowl x SumerSports - Analysis Track*

## 1. The answer, up front

The question is two-fold: in the offensive-line / defensive-line 1-on-1 pass-rush rep, how low
(pad level) and how far inside (hand placement) is enough to win - and does what the blocker does
with his hands change what the rusher does next?

The answer here is **preliminary**: it is fit and evaluated on a single practice day
(2026-01-25), in-sample, and the out-of-sample test on five years of data is still running.

- **Lower hands track with winning.** For the blocker, hand height about one shoulder-width below
  the shoulder line (a normalised wrist height of about -1.104) is where the win-rate
  payoff from dropping lower flattens out. For the rusher the same pattern sits at about
  -1.022. In both cases the win-rate curve is flat enough that there is **no sharp
  cutoff** - the threshold is pinned to the lowest hand position we observed, reported honestly.
- **The blocker's elbow is the cleaner cutoff.** Win-rate gain from a wider, straighter punch
  flattens at about 90.6 degrees of elbow bend (interval 87.4 to 98.7). Past a right-angle
  punch, more extension buys little.
- **Reading the rep as a sequence of postures beats a single snapshot**, in-sample. On a 0-1
  scale where 0.5 is a coin flip, the posture-sequence read separates wins from losses better
  than the single-contact posture read for the blocker (0.934 vs 0.786) and
  the rusher (0.9 vs 0.738).
- **The coupling hypothesis did not hold.** The specific idea that a tight, coiled blocker set
  invites a rusher counter came back negative - the counter was *less* likely after that set, not
  more.

Every number above is from one day and fit on that same day. Until the out-of-sample run lands,
treat all of it as preliminary.

## 2. Why it matters for evaluating prospects

The Shrine Bowl is a scouting event. Evaluators watch hundreds of 1-on-1 reps to separate who can
win a rep from who cannot, and two questions decide most of them: does the lineman get low enough,
and does he get his hands inside? Both are hard to answer reliably by eye at full speed, across a
whole practice. Pose tracking measures them directly, sixty times a second, on every rep, with no
grader in the loop. If hand height and hand placement at contact can be shown to track with
winning - and if that pattern holds on years the model has not seen - a scout gets a repeatable,
film-wide measure of "low enough" and "inside enough" to anchor the eye test, and a way to flag
prospects who consistently play in the winning zone. This entry answers the first links of that
chain and states plainly where the chain is still unproven.

## 3. How hands and pad level are measured, and how it is validated

Each rep is tracked from two sources: a 26-joint pose per player (pelvis-relative, for the
player's own angles) and, where available, a shared-camera 3D body reconstruction that places both
players in the same frame. Contact is where the two meet - the first frame a wrist stays within
reach of the opponent's torso for five straight frames. Each rep is then cut into tenth-of-a-second
bins, aligned to contact.

From the shared frame we measure the things the brief asked for directly: hand width against the
opponent's shoulder width, how far inside each hand is placed (lateral position across the
opponent's chest - 0 is dead centre, plus or minus 0.5 is over his shoulders), pad level (shoulder
height above the floor as a share of the player's own body length), and trunk, knee and hip bend.
From the own-player pose we measure wrist height (relative to the shoulder line, in
shoulder-widths), elbow angle and elbow speed, and punch symmetry.

**Validation.** The pose-based contact frame lands within 15 frames of the hand-marked one (one
clip on this sample). Win-rate curves carry uncertainty intervals that resample *players*, not
reps, so one dominant lineman cannot drive the result, and reps and frames are never treated as
independent. The analyst grades are unusable for this release (no overlap with the tracked day),
so the win label is the film charting (positive / neutral / negative) mapped to a win / loss -
provisional, and flagged as such throughout.

**Figure 2** - Contact detection check: wrist-to-opponent distance against the contact threshold

![Figure 2](../outputs/contact_check_plot.png)

**A coverage caveat up front.** The shared-camera 3D body is available for 1 of
143 clips on this sample (the device here holds a single day; the full body data sits
on the analyst's laptop). So the true pad-level and hand-inside thresholds are **not yet estimable
here** - the pad-level findings below come from the own-player pose proxies (wrist height, trunk
lean, elbow, knee), reported as proxies, not as the final answer.

## 4. Reading the rep as two sequences of postures

Instead of a single snapshot at contact, each rep is read as two running sequences of postures -
one for the blocker, one for the rusher - where each player's next posture depends on his own
current posture *and* his opponent's. The blocker resolves into 3 postures and the rusher
into 4. The names below are assigned from each posture's average measurements and are
**unconfirmed** [CHECK].

| | posture | share (1 day) | typical read |
|---|---|---|---|
| OL-0 | extended punch [CHECK] | 40.6% | elbows near-straight, fast punch, one arm leading |
| OL-1 | neutral / engaged [CHECK] | 36.1% | mid-bend, working hand placement |
| OL-2 | tight / coiled set [CHECK] | 23.2% | deep bend, slow, hands inside, waiting to strike |
| DL-0 | high-hand active [CHECK] | 27.7% | hands up, actively working |
| DL-1 | low-hand loaded [CHECK] | 16.5% | hands dropped low, loaded |
| DL-2 | high-hand set / patient [CHECK] | 29.5% | hands up, still, patient |
| DL-3 | low-hand violent counter [CHECK] | 26.3% | hands low, explosively fast |

**Does the blocker's hand posture move the rusher?** No - not measurably, on this day. The
headline check was whether a tight, coiled blocker set pushes the rusher into a violent counter;
after that set the rusher moved into the counter 9.0% of the time against a 26.0%
baseline - the counter was *less* likely, not more. Two further pre-registered checks (extended
punch into active hands; neutral posture into patient hands) also showed no effect beyond
baseline. The full numbers, with their shuffle-null p-values, are in the appendix.

**Does the posture sequence add predictive value?** Yes, in-sample: it separates wins from losses
clearly better than the single-contact snapshot for both roles (blocker 0.934 vs
0.786; rusher 0.9 vs 0.738). But the four-way test of whether the
two-player linkage itself helps - versus treating the two players as independent sequences - gains
only a sliver in-sample and is not distinguishable from chance under a shuffle test (p = 0.084).
Whether that linkage holds on years the model has not seen is the out-of-sample test now running:
[coupling out-of-sample verdict - does the coupled / one-way model beat uncoupled on held-out years].

## 5. The static thresholds - how low is enough

The static question is answered two ways: a hinge (find the bend where the win-rate curve stops
rising) and a marginal-gain rule (the point where going further buys less than one percentage
point of win probability per step). The numbers below are the marginal-gain answers **at contact**,
unadjusted, from the own-player pose proxies; the full grid (including +0.25 s and +0.5 s,
opponent-adjusted fits, and nine robustness variants) is in the appendix.

**Figure 1** - Static contact baseline (own-player pose): win rate by posture at contact

![Figure 1](../outputs/q1_baseline_proxy.png)

- **Blocker hand height: -1.104** (interval -1.104 to -0.217). Lower hands track with
  winning, but the curve is flat enough that there is no sharp "enough" - the threshold is pinned
  to the lowest observed hand position and reported honestly.
- **Blocker elbow: 90.6 degrees** (interval 87.4 to 98.7). A genuine bend point - a punch
  that stays bent at a right angle is where the payoff from a straighter punch runs out.
- **Rusher hand height: -1.022** (interval -1.022 to -0.516), with the same flat-curve
  caveat as the blocker.
- **Rusher knee and both trunk-lean measures**: no usable threshold at contact (the knee never
  reaches the gain floor; the lean curves slope the wrong way, so no threshold is claimed).

The headline numbers are stable across the robustness variants (smoothing frequency, contact
anchor, normalisation, synthetic jitter).

## 6. Scouting application

The prospect-screening application - which players reliably play in the "enough" zone, and whether
technique predicts later reps better than early results - is built only if time allows, and it was
not built for this entry. What this entry does offer a scout today is a measured, film-wide
baseline for "hands at or below the shoulder line" and "elbows loaded near a right angle", against
which a prospect's contact posture can be compared rep by rep.

## 7. Limitations

- **One day, in-sample.** Every headline number is fit and evaluated on the same practice day.
  The out-of-sample five-year test is running and will confirm or kill the predictive claims.
- **Proxies, not the real pad level.** The true shared-frame pad-level and hand-inside numbers
  need the 3D body data, available for one clip here; the thresholds reported are own-player pose
  proxies (wrist height, trunk lean, elbow, knee).
- **Provisional labels.** The analyst grades do not overlap the tracked day, so wins and losses
  come from film charting, mapped to a binary and flagged provisional.
- **Named postures are unconfirmed** [CHECK] - assigned from average measurements, not yet checked
  against tape.
- **Small samples, flat curves.** Several "enough" thresholds are the left edge of a nearly flat
  win-rate curve, not a real bend; they are reported as such, never smoothed over.
- **No causality.** Everything here is "associated with", never "causes".

## 8. Appendix

### Data funnel (full data, both sets)

- 143 clips, 86 reps, one day (2026-01-25).
- Labelled reps: OL 57, DL 57 (both labels on 44).
- 7 of 78 evaluated reps dropped for missing wrist data at contact.
- Shared-frame body coverage: 1 of 143 clips on this sample.

### Outcome prediction (in-sample, preliminary)

| role | signal | model | ROC-AUC | Brier | log-loss | n |
|---|---|---|---|---|---|---|
| OL | static | logistic | 0.786 | 0.183 | 0.541 | 54 |
| OL | static | gradient-boosted | 0.88 | 0.171 | 0.528 | 54 |
| OL | coupled_state | logistic | 0.934 | 0.106 | 0.334 | 54 |
| OL | coupled_state | gradient-boosted | 0.902 | 0.157 | 0.492 | 54 |
| OL | combined | logistic | 0.975 | 0.077 | 0.266 | 54 |
| OL | combined | gradient-boosted | 0.94 | 0.145 | 0.468 | 54 |
| DL | static | logistic | 0.738 | 0.192 | 0.563 | 52 |
| DL | static | gradient-boosted | 0.877 | 0.152 | 0.472 | 52 |
| DL | coupled_state | logistic | 0.9 | 0.128 | 0.403 | 52 |
| DL | coupled_state | gradient-boosted | 0.916 | 0.15 | 0.47 | 52 |
| DL | combined | logistic | 0.992 | 0.061 | 0.238 | 52 |
| DL | combined | gradient-boosted | 0.931 | 0.131 | 0.425 | 52 |

Out-of-sample (leave-one-year-out, five years): **[out-of-sample ROC-AUC / Brier / log-loss for static vs coupled vs combined, OL and DL - from 07 laptop run]**.

### Transition hypotheses (pre-registered; in-sample, preliminary)

| hypothesis | observed | baseline | p (shuffle) | Holm p |
|---|---|---|---|---|
| H1 | 9.0% | 26.0% | 1 | 1 |
| H2 | 27.4% | 28.5% | 0.5 | 1 |
| H3 | 26.6% | 30.3% | 0.86 | 1 |

Multi-year results: **[transition-hypothesis results on the multi-year data - from 07 laptop run]**.

### Coupled-vs-uncoupled log-likelihood gain (in-sample)

Observed gain 0.0124 nats/obs, shuffle-null p = 0.084 (null range -0.162 to 0.047).
Held-out gain and verdict: **[coupled-vs-uncoupled held-out log-likelihood gain and its null - from 07 laptop run]**.

### Static threshold grid (full)

The complete 288-cell grid (block x role x time x predictor x model), plus the nine robustness
variants, lives in outputs/q1_thresholds.csv and outputs/q1_baseline.md. Multi-year re-estimate:
**[Q1 static thresholds re-estimated on the multi-year data - from the laptop 01-04 run]**.

**Figure 3** - Shared-frame (body3d) baseline - not estimable on the one-clip sample

![Figure 3](../outputs/q1_baseline_primary.png)

### Reproduction

Every number above is written by a script into outputs/numbers.json, and this document is built
from that file by src/09_build_submission.py. To reproduce from raw data, follow REPRODUCE.md
(notebooks 01-09, in order).

