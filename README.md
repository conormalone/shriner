# Shrine Bowl — coupled HMM analysis (East-West Shrine Bowl x SūmerSports, Analysis Track)

- **Brief:** `TASK.md` (binding; Conor's words, verbatim)
- **State:** `STATE.md` · **Decisions & data notes:** `DATA_NOTES.md`
- **Data:** `~/data/shrine` (read-only) · **Project:** `~/pose-project` (this repo)
- **Laptop path (D20, Conor's interface):** `notebooks/` — Run All, no CLI:
  - `notebooks/01_phase0_canonicalize_audit.ipynb` (runs `src/00_canonicalize.py`, `src/01_audit.py`)
  - `notebooks/02_phase1_preprocess.ipynb` (runs `src/02_preprocess.py`)
  - `notebooks/03_phase2_features.ipynb` (runs `src/03_features.py`; optional body3d root via
    `SHRINE_BODY3D`, or auto-discovered — coverage is reported per clip, missing body3d is not an error)
  - `notebooks/04_phase3_q1_baseline.ipynb` (runs `src/04_q1_baseline.py` — the Q1 static contact
    baseline: quantile bins, 2D surface, spline logistic, hinge and marginal-gain "enough",
    compensation, within-player, validation and robustness; needs the Phase 2 artifacts and
    optionally body3d)
  - Set `SHRINE_RAW` if the raw data is not at `~/data/shrine`; `SHRINE_REPO`, `SHRINE_ARTIFACTS`,
    `SHRINE_OUTPUTS` override the other paths. The notebook prints every path it tried.
- **Reproduce from scripts:** `run_all.sh`

Layout: `src/00..09`, `notebooks/`, `tests/test_checks.py`, `PHASE*_SPEC.md`, `artifacts/` (intermediate
Parquet, on USB), `outputs/numbers.json`, `submission/`.
