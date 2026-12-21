# POPULATION_A_SPEC — restrict the analysis population to clip-level set A

Written 2026-12-18 by the PM (implementation spec for the A-only population cycle).

## Decision (Conor, 2026-12-18, verbatim)

- 15:36: "Depending on the population we might limit it to A"
- 15:48: "Restrict to just A please"

Read and confirmed with Main as: **clip-level set A only**. The analysis population is clips with
`set == "A"`. Mixed reps (clips in both A and B) keep their A clip(s); reps with no A clip drop out
of the analysis. Set B is audit-only comparison; it does not enter any analytic artefact or number.

Verified on this release (`artifacts/clips.parquet`, `artifacts/reps.parquet`):

| quantity | all sets | set A (analysis population) | dropped |
|---|---|---|---|
| clips | 143 (A 89 / B 54) | 89 | 54 B clips |
| reps | 86 | 59 (50 A-only + 9 mixed) | 27 B-only reps |
| reps dropped from mixed reps | — | 9 mixed reps keep A, lose their B clip | 9 B clips |
| labelled reps OL (`win_offense`) | 57 | 48 (45 A-only + 3 mixed) | 9 |
| labelled reps DL (`win_defense`) | 57 | 41 (36 A-only + 5 mixed) | 16 |
| clips with `contact_frame` | 114 | 75 | 39 |
| reps with a contact clip | 78 | 53 | 25 |

Per-period (A clips / reps in / reps out / labelled OL in / labelled DL in):
`..._pp` 33 / 21 / 0 / 21 / 17; `..._run_pods` 14 / 11 / 16 / 4 / 7; `..._west_1on1_ol_vs_dl`
42 / 27 / 11 / 23 / 17.

These numbers are **acceptance values for the validator**, derived from the data by the code (no
literal may be written into `src/` or `tests/`).

## Rule

- **Analysis population** = clips whose `set` column equals `"A"` (case as stored; compare as string).
  A rep is in the population iff it has at least one A clip.
- **Canonical tables stay complete** (`clips`, `reps`, `players`, `pose2d`, `pose3d`, `pose2d_full`,
  `boxes2d`, `charting`): `src/00_canonicalize.py` is unchanged, and the Phase 0 audit continues to
  see both sets so its A-vs-B comparison blocks are preserved.
- **Every analytic artefact is A-only:** `clean_trajectories.parquet`, `qc_report.json`
  preprocess numbers, `features.parquet`, `outcomes.parquet`, `q1_rows_b3d.parquet`,
  `q1_rows_n3d.parquet`, `q1_thresholds.csv`, `q1_curves.parquet`, `q1_baseline.md`, plots and
  all `preprocess` / `features` / `q1_baseline` blocks in `outputs/numbers.json`.
- **Drop the "clean set B / how much do errors change the result" angle.** Set B is not cleaned,
  not feature-built, not modelled. The audit's A-vs-B comparison stays (it reads canonical tables).
- **No arbitrary gates.** If a subgroup is thin, report it with its n and "descriptive only"; never
  raise on a small count. Only missing/unreadable files or missing columns may raise.

## Single source of truth: `src/analysis_population.py`

One module, no scattered `== "A"` filters in 02/03/04. Contents (names are binding; extra helpers
allowed):

- `ANALYSIS_SET = "A"`
- `POPULATION_ID = "set_A_clips"`
- `POPULATION_RULE` — one sentence with the clip-level rule and the mixed-rep handling, suitable for
  printing in reports and `numbers.json`.
- `POPULATION_SOURCE = "src/analysis_population.py"`
- `filter_clips(clips) -> DataFrame`: clips with `set == ANALYSIS_SET`, `clip_id`/`rep_id` cast to
  str, sorted by `clip_id`, index reset.
- `filter_population(clips, reps) -> (clips_a, reps_a)`: `clips_a = filter_clips(clips)`;
  `reps_a` = reps restricted to `rep_id` in `clips_a`, sorted by `rep_id`, index reset, with original
  columns untouched plus three derived columns: `n_clips_analysis` (distinct A clips of the rep),
  `n_clips_pose_analysis` (A clips with non-null `pose_first_frame`, matching the canonical
  definition of `n_clips_pose`), `sets_present` (sorted unique raw set codes of all the rep's
  clips joined with `+`, e.g. `"A"`, `"A+B"`, `"B"`). Do **not** mutate the canonical meanings of
  `n_clips` / `n_clips_pose`; downstream analysis denominators use `n_clips_analysis` or the
  filtered clips table, never the canonical `n_clips`.
- `population_record(clips, reps) -> dict`: the JSON-safe record below, computed from the canonical
  clips/reps tables (never hardcoded). Keys (all derived from data):

```
{
  "id": "set_A_clips",
  "set": "A",
  "level": "clip",
  "rule": <POPULATION_RULE>,
  "source": "src/analysis_population.py",
  "n_clips_all": int,
  "n_clips_by_set": {"A": int, "B": int, ...},        # sorted keys, derived from data
  "n_clips_analysis": int,
  "n_clips_excluded": int,
  "n_reps_all": int,
  "n_reps_analysis": int,
  "n_reps_excluded": int,
  "n_reps_by_clip_sets": {"A_only": int, "mixed_A_and_B": int, "B_only": int},
  "n_reps_kept_with_B_clip_dropped": int,             # mixed reps (9 on this release)
  "n_clips_excluded_from_mixed_reps": int,            # B clips of mixed reps (9)
  "by_period": {
     <period>: {
       "n_clips_all": int, "n_clips_A": int, "n_clips_B": int,
       "n_clips_excluded": int,
       "n_reps_all": int, "n_reps_analysis": int, "n_reps_excluded": int,
       "by_role": {
         "OL": {"n_reps_excluded": int, "labelled_all": int,
                "labelled_analysis": int, "labelled_excluded": int},
         "DL": {...}
       }
     }, ...
  },
  "by_role": {
     "OL": {"n_reps_all": int, "n_reps_analysis": int, "n_reps_excluded": int,
            "labelled_all": int, "labelled_analysis": int, "labelled_excluded": int,
            "unlabelled_analysis": int, "share_labelled_analysis": float|null,
            "share_labelled_all": float|null},
     "DL": {...}
  },
  "n_reps_both_roles_labelled_analysis": int,
  "label_columns": {"OL": "win_offense", "DL": "win_defense"}
}
```

  Label = `win_<side>` non-null in `reps.parquet` (the same definition as `audit.labels` /
  `label_mapping`). `share_*` = labelled / reps-analysed (null only when the denominator is 0).
  `by_period.by_role[*].n_reps_excluded` counts reps of that period excluded from the population
  (same for OL and DL; it is a per-role listing because the labelled counts differ by role).
- All four scripts (`01`, `02`, `03`, `04`) must work under: `python src/0X.py`, `runpy.run_path`
  from the repo root, and importlib loading from `tests/test_checks.py` (resolve the sibling module
  by file path or by inserting `Path(__file__).parent` on `sys.path`; no env var discovery).
- **`outputs/numbers.json` top-level `"population"`**: written by `01` (it has the canonical tables)
  and rewritten identically by `02`, `03`, `04` from `population_record(...)` on the canonical
  `clips.parquet` / `reps.parquet`. `02` also writes the same dict as `qc_report.json["population"]`.
  This is the recorded population declaration: `"set": "A"`, `"id": "set_A_clips"`.

## Script changes

### `01_audit.py` (audit keeps both sets)
- Do not filter anything in the audit blocks; the A-vs-B comparisons remain.
- Add the `"population"` block to `numbers.json` (top-level, beside `meta`, `label_mapping`,
  `audit`). It is not part of `audit`; do not change any existing audit value.
- `outputs/audit_report.md`: add a short section (after the Scope paragraph) titled
  **"Analysis population (decision 2026-12-18)"** stating the rule, and printing from the record:
  clips all / A / B / excluded, reps all / in / excluded with the A-only / mixed / B-only split,
  reps and clips dropped from mixed reps, labelled reps by role (all → analysis, dropped) and the
  per-period table (clips A of all, reps in of all, reps out, labelled OL/DL in). Make clear that
  the **audit itself covers both sets** and that 02/03/04 use A only. The existing scope line that
  says "89 set A / 54 set B" stays — it is the audit scope.
- No other audit number changes (numbers.json `audit`, `label_mapping` must stay byte-identical to
  HEAD except for the new top-level `population` block).

### `02_preprocess.py`
- Load canonical `clips`, `reps`; immediately `clips, reps = filter_population(clips, reps)` and use
  the filtered frames everywhere (confidence cutoffs, contact-window wrist pass, smoothing tables,
  drop rule, gap fill, interpolation, bone length). `clean_trajectories.parquet` contains only A
  clips; no row of a B clip is written. `clean_trajectories_rows` in the numbers block is the A-only
  row count.
- The confidence cutoffs and the smoothing cutoff are **recomputed on the A-only population** (they
  are 1st-percentile / retention statistics of the analysis population; no carry-over from the
  all-set run). State in `qc_notes` that cutoffs were computed on the set A population.
- `drops` block denominators become A-only (e.g. `n_reps_total` = 59, evaluated reps = reps with at
  least one A clip having `contact_frame` = 53, etc. — all derived, never literals).
- Add `"population"` to `qc_report.json` and `numbers.json` (see above).
- Add a `population` line/section in `outputs/qc_report.json` consumer text if 02 writes any
  markdown (it does not write a report; the notebook prints it).
- `source` row groups / ordering stay deterministic as before.

### `03_features.py`
- `clips, reps = filter_population(clips, reps)` right after loading canonical tables; everything
  downstream uses the filtered frames (body3d coverage, anchor, bins, features, outcomes,
  `feature_definitions.md` denominators, `numbers.json["features"]`). `by_set` blocks will therefore
  contain set `"A"` only — keep the structure, do not hardcode the set key.
- Never read a clean-trajectories row of a non-A clip (the clean file is already A-only; filter by
  the A clip ids defensively).
- `numbers.json["population"]` refreshed from the module (same dict). Add to `features["inputs"]` /
  the block where inputs are reported: `n_clips` and `n_reps` are the A-only counts.
- `feature_definitions.md`: regenerated; add one line near the top: population = set A clips
  (n clips of all, n reps in of all) quoting the record; all coverage denominators are the A-only
  row counts. Generated text, no literal counts.

### `04_q1_baseline.py`
- `clips, reps = filter_population(clips, reps)` after loading canonical tables (features/outcomes
  are already A-only; filter features/outcomes to the A clip ids defensively and report the join).
- Robustness recomputation from `clean_trajectories.parquet` uses A clips only.
- Everything (coverage, bins, spline/hinge models, compensation, within-player, validation,
  robustness, thresholds, curves, plots, `q1_baseline.md`, `numbers.json["q1_baseline"]`) is
  recomputed on the A-only population. Fold handling unchanged (D12: one year → one fold, reported).
- `q1_baseline.md`: the Scope/inputs section states the population (n clips, n reps, labelled OL/DL
  with denominators) and the dropped counts by role and by period; every table's n's are A-only.
- `numbers.json["population"]` refreshed from the module.
- `analysis_plan.md` is not rewritten. The PM adds a dated **Amendment** note at the top:
  population = set A only per Conor 2026-12-18; a rep's clips are averaged over its A clips; mixed
  reps contribute their A clip; B-only reps are excluded. (Coder: do not edit `analysis_plan.md`.)

### Notebooks `notebooks/01..04`
- Still run end-to-end as before (path cell rule D33 untouched: no discovery, `your path/variable
  here` preserved; `encoding="utf-8"` on every text I/O).
- Add a **POPULATION** print block to the summary cell of each of 01–04, reading
  `numbers.json["population"]` (and printing "not present" + continuing if absent): rule, clips
  all/A/B, clips excluded, reps all/in/out with the A-only/mixed/B-only split, labelled reps by role
  (all → analysis, dropped) with shares, per-period reps in/out and clips A. Print with denominators.
- Update notebook markdown that states an old all-set count (notebook 04 says "1 of 143 clips" →
  make it population-neutral, e.g. "a minority of the analysis clips on this Pi"). No old A+B
  headline in markdown prose.
- 02/03/04 summary cells print the numbers from `numbers.json` / `qc_report.json`, so they pick up
  the new denominators automatically; check the printed text still makes sense (e.g. 03 body3d
  coverage by set is `A` only).

### Docs (coder drafts; PM reviews)
- `DATA_NOTES.md`: new **D37** — Conor's decision (verbatim quotes, date/time), the reading
  (clip-level set A), the rule, where the filter lives (`src/analysis_population.py`, single source
  of truth), what is A-only vs audit-only-both, the counts table above (all derived; docs may quote
  the actual numbers), the fact that cutoffs/cutoff_hz were recomputed on A-only, and that the
  audit's A-vs-B comparison is kept.
- `STATE.md`: update Phase section/facts: new population, new headline Q1 numbers (from the run),
  test count, commit placeholder; note next phase unchanged.
- `README.md`: one bullet under layout/state: analysis population = set A (D37), audit reads all.

## Tests (`tests/test_checks.py`)

Keep every existing test meaningful; adapt expectations to derive from data (no hardcoded
population counts). Required:

1. Rename/extend the existing tests so the analytic-artefact expectations use the A-only population:
   `clean_trajectories` row counts == canonical A-clip pose rows (per source), no B clip id appears
   in `clean_trajectories`, `features`, `outcomes`, `q1_rows_*`, `q1_thresholds`/curves (clip ids
   covered by those artefacts are all A); tests that pick clips from canonical tables for
   clean-trajectory comparisons must restrict to A clips. All existing Phase 1/2/3 semantic checks
   stay (they may need A-derived denominators).
2. New `TestAnalysisPopulation` (tests to add):
   - `src/analysis_population.py` exists, `ANALYSIS_SET == "A"`.
   - no analytic artefact (`clean_trajectories`, `features`, `outcomes`, `q1_rows_b3d`,
     `q1_rows_n3d`, `q1_thresholds`, `q1_curves`) contains a clip id whose canonical `set != "A"`.
   - every rep present in `features`/`outcomes`/`q1_rows_*` has at least one A clip; a mixed rep
     (canonical clips in A and B) that is in the population appears with its A clip id only and its
     B clip id never appears. (Derive mixed reps from canonical clips; the Pi has 9, the synthetic
     fixture has one per rep.)
   - `numbers.json["population"]` equals `analysis_population.population_record(canonical clips,
     canonical reps)` exactly (dict equality) and `qc_report.json["population"]` equals it too;
     `numbers["population"]["set"] == "A"`.
   - counts derive from data: `n_clips_analysis == int((clips.set == "A").sum())`,
     `n_reps_analysis == number of reps with an A clip`, labelled counts equal the reps-table
     computation; `n_reps_kept_with_B_clip_dropped == n mixed reps`;
     `n_clips_excluded == n_clips_all - n_clips_analysis`; per-role/per-period sums add up.
   - every `features`/`q1_baseline` n denominator in `numbers.json` agrees with the A-only clip/reps
     counts (e.g. `features.inputs.n_clips == n_clips_analysis`, `q1_baseline.inputs.n_clips ==
     n_clips_analysis` where present) — use the keys that exist.
   - `analysis_plan.md` has the dated amendment line; `DATA_NOTES.md` has `D37`; the audit report
     has the "Analysis population" section and still carries the A-vs-B comparison.
3. `TestEndToEndSyntheticPipeline`: the synthetic fixture builds A and B per rep (keep it — it
   exercises the filter). Assert: audit still sees all clips (`n_clips = 4*n_periods`, both sets in
   `missingness`), while `preprocess`/`features`/`q1_baseline` see `n_clips = 2*n_periods`
   (= n_reps: one A clip per synthetic rep), `numbers["population"]["set"] == "A"`, no B clip id in
   `clean_trajectories`/`features`/`outcomes`, `clean_trajectories` rows equal canonical A-clip pose
   rows. Keep the 6-period and 1-period runs, `resource` blocked, `SHRINE_BODY3D=""`.
4. `TestNoHardcodedCardinality`: extend the banned integer list with the new population counts
   (`89, 54, 59, 48, 41, 27`)? Only if they do not already appear in `src/`/`tests/` as legitimate
   constants — check first; if a value is already legitimately used (e.g. 27 as a numeric constant),
   leave it out and say why. Never weaken the existing guards.
5. `TestEncodingSafety`, `TestWindowsSafe`, D33 notebook-path test, static no-hardcoded tests:
   must still pass unchanged (new code must satisfy them: `encoding=` on all text I/O, guarded
   `resource`, no `range(12)`/`// 6`/`% 3`, no 143/86/114 literals).

## Acceptance / validator checklist

1. Full suite green (`python tests/test_checks.py`), count reported before/after; all e2e gates
   (6-period, 1-period, resource-blocked, non-UTF-8) included.
2. `outputs/numbers.json`, `outputs/audit_report.md`, `outputs/qc_report.json` (in `artifacts/`),
   `outputs/feature_definitions.md`, `outputs/q1_baseline.md`, `outputs/q1_thresholds.csv`,
   `outputs/q1_curves.parquet`, `artifacts/*.parquet` regenerated by `01 → 04` on the Pi; give the
   sha256 of `outputs/numbers.json`.
3. Counts match the acceptance table: clips 89/143, reps 59/86 (50 + 9, 27 out), labelled OL 48/57,
   DL 41/57, clips with contact 75/114, reps with a contact clip 53/78; per-period as above;
   `numbers["population"]` block exact.
4. No A+B analytic numbers left: `grep` for 143 / 86 / 114 / 6,298 in `outputs/q1_baseline.md`,
   `feature_definitions.md`, the preprocess/features/q1 blocks of `numbers.json`, and the notebook
   summary/markdown cells must show none as population/denominator values (the audit's A/B
   comparison and the `population` block's own all-sets counts are the only permitted places, and
   must be labelled all-sets). Old `clips 143, reps 86, feature rows 6298` headline gone.
5. `outputs/numbers.json["audit"]` and `["label_mapping"]` and `["meta"]` (except the git commit /
   timestamp stamp) unchanged vs `5c643f6`.
6. Q1: new headline numbers reported vs old (n rows, n reps/clips per role, hinge/marginal
   enough where status ok; rate numbers; robustness applicability notes). Say what changed because
   of the population (cutoffs, drop rule, b3d coverage 1/89 etc.).
7. Docs: D37 in DATA_NOTES, STATE updated, analysis_plan amendment, README bullet; no rewrite of
   `TASK.md` (`git diff` must show `TASK.md` untouched).
8. Commit + push to `origin/main` by the PM after the validator passes.
