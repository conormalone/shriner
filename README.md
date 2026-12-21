# Shrine Bowl — coupled HMM analysis (East-West Shrine Bowl x SūmerSports, Analysis Track)

- **Brief:** `TASK.md` (binding; Conor's words, verbatim)
- **State:** `STATE.md` · **Decisions & data notes:** `DATA_NOTES.md`
- **Data:** `~/data/shrine` (read-only) · **Project:** `~/pose-project` (this repo)
- **Laptop path (D20, Conor's interface):** `notebooks/` — Run All, no CLI:
  - `notebooks/01_phase0_canonicalize_audit.ipynb` (runs `src/00_canonicalize.py`, `src/01_audit.py`)
  - `notebooks/02_phase1_preprocess.ipynb` (runs `src/02_preprocess.py`)
  - `notebooks/03_phase2_features.ipynb` (runs `src/03_features.py`; optional `body3d_root`, coverage
    is reported per clip, missing body3d is not an error)
  - `notebooks/04_phase3_q1_baseline.ipynb` (runs `src/04_q1_baseline.py` — the Q1 static contact
    baseline: quantile bins, 2D surface, spline logistic, hinge and marginal-gain "enough",
    compensation, within-player, validation and robustness; needs the Phase 2 artifacts and
    optionally body3d)
  - `notebooks/05_phase4_single_hmm.ipynb` (runs `src/05_single_hmm.py` — single-chain HMM per
    role, leave-one-year-out K selection, `outputs/state_dictionary.csv`)
  - `notebooks/06_phase4_chmm.ipynb` (runs `src/06_chmm.py` — the coupled model and the
    uncoupled / one-way / fully-coupled comparison, leave-one-year-out on multi-year data; needs
    notebook 05 first)
  - **Paths (standing rule, D33):** each notebook opens with one path cell holding explicit
    variables marked `your path/variable here` — `repo`, `raw`, `art` (default `repo/artifacts`),
    `out` (default `repo/outputs`) and, where body3d is used, `body3d_root` (folder of
    `<clip_id>.npz`, `None` if none). Nothing searches the machine for the data: edit the cell, then
    Run All. A wrong value stops the run with an error naming the variable.
- **Reproduce from scripts:** `run_all.sh`

Layout: `src/00..09`, `notebooks/`, `tests/test_checks.py`, `PHASE*_SPEC.md`, `artifacts/` (intermediate
Parquet, on USB), `outputs/numbers.json`, `submission/`.

**Analysis population (D38, Conor 2026-12-21): full data (both sets A and B).** The analysis
population is every canonical clip and rep of both sets; nothing is excluded. The rule lives in one
place, `src/analysis_population.py` (`POPULATION_MODE`); `02`, `03` and `04` and every artefact they
write use the full population, and `outputs/numbers.json["population"]` (also
`qc_report.json["population"]`) records the declaration. The clip-level set-A restriction
(D37, 2026-12-18) is deferred and remains switchable via `POPULATION_MODE = "set_A"`; see
`POPULATION_A_SPEC.md`.
