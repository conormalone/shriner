# Transition hypotheses — step 5 (pre-registered)

Written **before** the step-5 evaluation ran, from the named states in `outputs/state_cards.md`
(Phase 4). These are the ≤ 3 hypotheses that the evaluation tests; nothing here is tuned to a
result. Each hypothesis is a **conditional DL transition** claim: given the OL is in a specific
state, the DL is more likely to make a specific transition than it is at baseline (the DL's
marginal rate, unconditional on the OL state).

States (names `[CHECK]` until Conor confirms):

- **OL-0 "extended punch"** — long reach struck fast (elbows ~109/113°, ~295 °/s, asymmetric).
- **OL-1 "neutral / engaged"** — mid-flexion (~84/87°), engaged, working hands.
- **OL-2 "tight / coiled set"** — elbows tucked (~66/69°), slow, symmetric, loaded and waiting.
- **DL-0 "high-hand active"** — hands high, actively working (jab/feel).
- **DL-1 "low-hand loaded"** — deep hand drop, hands loaded low.
- **DL-2 "high-hand set / patient"** — hands high, slow, patient.
- **DL-3 "low-hand violent counter"** — explosive swim/rip launched from a low hand position.

---

## H1 — the coiled set invites the violent counter

After the OL's **tight / coiled set** (OL-2), the DL is **more** likely to transition **into the
low-hand violent counter** (DL-3) than at baseline.

*Football logic:* a loaded OL set that withholds the punch (elbows tucked, hands inside) gives the
DL no strike to react to, so the DL launches the explosive swim/rip from a low hand position to
force the issue.

*Test:* conditional rate P(DL → DL-3 | OL = OL-2) vs. the DL's marginal entry rate into DL-3.

## H2 — the extended punch forces the hands back up

After the OL's **extended punch** (OL-0), the DL is **more** likely to transition **into the
high-hand active** state (DL-0) than at baseline.

*Football logic:* against a long, fast one-arm reach the DL must get his hands back up and
actively re-establish inside position (jab/feel) rather than sit in a set.

*Test:* conditional rate P(DL → DL-0 | OL = OL-0) vs. the DL's marginal entry rate into DL-0.

## H3 — the engaged set is met with a patient high set

After the OL's **neutral / engaged** state (OL-1), the DL is **more** likely to transition **into
the high-hand set / patient** state (DL-2) than at baseline.

*Football logic:* when the OL is engaged but not striking (mid-flexion, working hands, no committed
punch), the DL settles into a patient, high-hand set and waits for the OL to commit.

*Test:* conditional rate P(DL → DL-2 | OL = OL-1) vs. the DL's marginal entry rate into DL-2.

---

## Statistical machinery (fixed before the run — see `PHASE5_SPEC.md`)

- Conditional rates come from **smoothed single-chain posteriors** (Viterbi/argmax of each
  single-chain HMM's smoothed gamma), counted over within-clip bin transitions.
- The **null** for each hypothesis is the rep-level pairing shuffle: pair each OL sequence with the
  DL sequence of a **different** rep of the same period and year, aligned at contact, and recompute
  the conditional rate (≥ 500 deterministic shuffles, seed 42). No frame-level permutation.
- Each hypothesis's rate gets a **player-clustered bootstrap** interval (resample players; report
  the **wider** of the OL-clustered and DL-clustered intervals).
- **Holm** correction is applied across the ≤ 3 hypothesis p-values.
- Sign is not assumed in the machinery, but these hypotheses are stated directionally (a one-sided
  "more likely" test against the shuffle null); a null result is reported as a null result.
