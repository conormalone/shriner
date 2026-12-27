# REPRODUCE - Shrine Bowl 1-on-1 (coupled-HMM edition)

How to reproduce every number in the submission, from the raw data, in order. Nothing here writes
to the raw data folder; every result comes from a script that writes to outputs/numbers.json, and
the submission is built from that file.

## Environment

- Python 3, with numpy, scipy, scikit-learn, statsmodels, matplotlib, pandas, pyarrow (duckdb
  optional). A venv is recommended (the project has used
  /mnt/projectdata/shrine_venv/bin/python on the device).
- seed = 42 everywhere; outputs are deterministic across reruns.
- The raw data (read-only): pose2d, pose2d_full, pose3d, masks, reps.csv, clips.csv, charting.csv,
  jerseys.csv, and (on the laptop) the full body3d reconstruction.

## Notebook path (recommended, Conor's laptop)

Run the notebooks in order, each time editing the path cell first (the variables are marked
"your path/variable here"; no notebook searches the machine for data):

1. notebooks/01_phase0_canonicalize_audit.ipynb  (canonicalise + audit)
2. notebooks/02_phase1_preprocess.ipynb          (clean trajectories + QC)
3. notebooks/03_phase2_features.ipynb            (features + contact check)
4. notebooks/04_phase3_q1_baseline.ipynb         (Q1 static contact baseline)
5. notebooks/05_phase4_single_hmm.ipynb          (single-chain postures, K selection)
6. notebooks/06_phase4_chmm.ipynb                (coupled model + comparison)
7. notebooks/07_step5_evaluation.ipynb           (out-of-sample evaluation + hypotheses)
8. notebooks/09_build_submission.ipynb           (builds submission.html + submission.md)

On the laptop, set body3d_root in notebooks 03/04 to the folder of the per-clip .npz files; the
notebook prints the coverage it finds. The Q1 shared-frame (pad level / hand-inside) thresholds
and the multi-year out-of-sample evaluation are only estimable there.

## Script path (reproducibility)

The same work runs as scripts under src/ (00_canonicalize.py through 09_build_submission.py), each
reading SHRINE_RAW / SHRINE_ARTIFACTS / SHRINE_OUTPUTS (and SHRINE_BODY3D where body3d is used).
run_all.sh drives 00-04; the later steps are run individually:

    python src/05_single_hmm.py --k OL=3,DL=4
    python src/06_chmm.py
    python src/07_evaluate.py
    python src/09_build_submission.py

## What 09 produces

- submission/submission.html - self-contained (images embedded), print-friendly, roughly 10 pages,
  at most 2,500 words and 8 figures.
- submission/submission.md - the same report as markdown (figures as relative paths).
- submission/qa_prep.md - anticipated evaluator questions with answers pointing at outputs.

## Freeze check (before the Jan 8 freeze)

1. A clean run of the full pipeline; confirm outputs/numbers.json matches the submission
   (every number in the submission is read from numbers.json).
2. Run tests/test_checks.py green (leakage, determinism, encoding, no-hardcoded-counts, notebook
   path rules).
3. Confirm the out-of-sample placeholders in submission.md have been replaced by the multi-year
   run results (search for "from 07 laptop run").

## Note on the current (single-day) sample

This release ships one day of pose (2026-01-25), so every headline number is in-sample and
preliminary; the leave-one-year-out test and the full body3d thresholds depend on the multi-year
laptop run. The submission states this plainly and leaves those slots as placeholders until then.
