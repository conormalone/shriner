# State cards — single-chain HMM (Phase 4, step 4) — OL K=3, DL K=4

Fitted on the **full data** (both sets A+B, 114 clips / 86 reps, one year 2026-01-25).
Final K = **OL 3, DL 4**, set by Conor (2026-12-21, via `--k OL=3,DL=4`) — overriding the
one-year auto-selection (smallest K with restart ARI ≥ 0.6 and mean dwell ≥ 2 bins), which had
picked K = 3 for both. See `outputs/numbers.json["single_hmm"]["params"]["forced_K"]`.

Restart stability (mean pairwise ARI of the top-3 restarts): OL 0.975, DL 0.949.

Emission features (n3d, within-player subset of the step-2 vectors — PHASE4_SPEC):

- OL (5): elbow angle L/R (deg, 180 = straight arm), elbow angular velocity L/R (deg/s),
  punch asymmetry (deg, |L − R|).
- DL (5): wrist elevation L/R (normalized by own shoulder width, negative = below shoulder
  mid), elbow angular velocity L/R (deg/s), wrist speed (m/s).

All state names are **`[CHECK]`** until Conor confirms (TASK.md: state names are the
analyst's, assigned from emission means, unverified). Means are raw-space (reconstructed
through the per-role z-score scaler).

---

## OL states (K = 3)

### OL-0 — "extended punch" `[CHECK]`
Elbows near-straight (~109°/113°), high punch speed (~295 °/s), markedly asymmetric (~33°).
Reads as a long reach struck fast with one arm leading.

| feature | mean | std |
|---|---|---|
| elbow angle L / R (deg) | 109.1 / 112.6 | 30.0 / 25.6 |
| elbow angvel L / R (deg/s) | 306.3 / 284.4 | 237.3 / 211.9 |
| punch asymmetry (deg) | 33.2 | 21.4 |

share 40.6 % · mean dwell 7.3 bins

Skeleton-strip examples (clip → dominant bins):
- `2026-01-25_west_1on1_ol_vs_dl_r037_EZ` → bins −3..19
- `2026-01-25_west_1on1_ol_vs_dl_r014_EZ` → bins −3..30
- `2026-01-25_west_1on1_ol_vs_dl_r010_EZ2` → bins −3..10

### OL-1 — "neutral / engaged" `[CHECK]`
Mid flexion (~84°/87°), moderate punch speed (~172 °/s), near-symmetric (~15°).
Reads as the engaged working hand-placement between the strike and the set.

| feature | mean | std |
|---|---|---|
| elbow angle L / R (deg) | 84.4 / 87.4 | 15.8 / 12.8 |
| elbow angvel L / R (deg/s) | 183.9 / 161.0 | 112.5 / 96.3 |
| punch asymmetry (deg) | 15.0 | 10.1 |

share 36.1 % · mean dwell 4.3 bins

Skeleton-strip examples:
- `2026-01-25_west_1on1_ol_vs_dl_r010_EZ` → bins −3..13
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r002_EZ` → bins −3..13
- `2026-01-25_west_1on1_ol_vs_dl_r028_EZ2` → bins −3..13

### OL-2 — "tight / coiled set" `[CHECK]`
Deeply flexed elbows (~66°/69°), slow movement (~87 °/s), symmetric (~9°).
Reads as the loaded set — elbows tucked, hands inside, waiting to strike.

| feature | mean | std |
|---|---|---|
| elbow angle L / R (deg) | 65.6 / 69.0 | 10.6 / 9.1 |
| elbow angvel L / R (deg/s) | 83.4 / 90.6 | 46.5 / 51.1 |
| punch asymmetry (deg) | 9.1 | 6.5 |

share 23.2 % · mean dwell 6.8 bins

Skeleton-strip examples:
- `2026-01-25_west_1on1_ol_vs_dl_r006_EZ` → bins −3..16
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r007_EZ2` → bins 0..22
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r001_EZ2` → bins 0..21

---

## DL states (K = 4)

### DL-0 — "high-hand active" `[CHECK]`
Hands high (−0.25/−0.30, near shoulder mid), moderate elbows (~244 °/s) and hands (~3.3 m/s).
Reads as hands up and actively working (jab/feel).

| feature | mean | std |
|---|---|---|
| wrist elevation L / R (norm) | −0.248 / −0.304 | 0.363 / 0.393 |
| elbow angvel L / R (deg/s) | 238.6 / 249.7 | 135.9 / 138.8 |
| wrist speed (m/s) | 3.25 | 1.20 |

share 27.7 % · mean dwell 3.4 bins

Skeleton-strip examples:
- `2026-01-25_west_1on1_ol_vs_dl_r004_EZ2` → bins 7..19
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r027_EZ2` → bins 6..19
- `2026-01-25_east_1on1_ol_vs_dl_pp_r021_EZ2` → bins 8..18

### DL-1 — "low-hand loaded" `[CHECK]`
Lowest hands (−1.02/−0.97, a full shoulder-width below shoulder mid), moderate elbows
(~210 °/s) and hands (~2.4 m/s). Reads as the deep hand drop with the hands loaded low.

| feature | mean | std |
|---|---|---|
| wrist elevation L / R (norm) | −1.021 / −0.972 | 0.201 / 0.241 |
| elbow angvel L / R (deg/s) | 226.7 / 194.3 | 134.5 / 110.3 |
| wrist speed (m/s) | 2.42 | 1.12 |

share 16.5 % · mean dwell 4.3 bins

Skeleton-strip examples:
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r004_EZ` → bins 2..23
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r002_EZ` → bins 1..15
- `2026-01-25_west_1on1_ol_vs_dl_r010_EZ` → bins 2..13

### DL-2 — "high-hand set / patient" `[CHECK]`
Hands high (−0.30/−0.38), slow elbows (~97 °/s) and hands (~1.6 m/s).
Reads as the patient set with hands up, minimal motion.

| feature | mean | std |
|---|---|---|
| wrist elevation L / R (norm) | −0.304 / −0.383 | 0.276 / 0.330 |
| elbow angvel L / R (deg/s) | 92.2 / 102.0 | 52.5 / 55.4 |
| wrist speed (m/s) | 1.62 | 0.62 |

share 29.5 % · mean dwell 6.3 bins

Skeleton-strip examples:
- `2026-01-25_west_1on1_ol_vs_dl_r006_EZ` → bins −3..16
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r001_EZ2` → bins −2..21
- `2026-01-25_east_1on1_ol_vs_dl_run_pods_r021_EZ` → bins 4..27

### DL-3 — "low-hand violent counter" `[CHECK]`
Hands low (−0.72/−0.75), very fast elbows (~490 °/s) and hands (~5.2 m/s).
Reads as the explosive counter (swim/rip-type) launched from a low hand position.

| feature | mean | std |
|---|---|---|
| wrist elevation L / R (norm) | −0.716 / −0.753 | 0.336 / 0.331 |
| elbow angvel L / R (deg/s) | 518.8 / 461.3 | 310.6 / 266.9 |
| wrist speed (m/s) | 5.21 | 1.84 |

share 26.3 % · mean dwell 3.9 bins

Skeleton-strip examples:
- `2026-01-25_east_1on1_ol_vs_dl_pp_r009_EZ` → bins −3..11
- `2026-01-25_east_1on1_ol_vs_dl_pp_r014_EZ` → bins −3..13
- `2026-01-25_west_1on1_ol_vs_dl_r012_EZ2` → bins −2..8

---

## Note on sticky states (descriptive)

Mean dwell is 3.4–7.3 bins against a median clip length of ~29 bins (min 9 / max 34), and
many clips decode to a single state for their whole duration (the top example clips carry
share = 1.0). With the sticky self-transition prior (κ = 1.0, α = 0.5 — spec-silent, see
"Open with Conor") and short sequences, the model resolves mostly *between*-clip archetypes
rather than fine *within*-rep tactical phases. This limits the within-sequence transition
signal available to the coupled model (see `numbers.json["chmm"]`).
