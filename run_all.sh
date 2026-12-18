#!/usr/bin/env bash
# Reproduce the pipeline from the raw data.  Raw data is read-only: nothing here writes to it.
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${PY:-}" ]; then
  if [ -x /mnt/project_data/shrine_venv/bin/python ]; then
    PY=/mnt/project_data/shrine_venv/bin/python
  else
    PY=python3
  fi
fi
export PYARROW_NUM_THREADS="${PYARROW_NUM_THREADS:-2}"

# Phase 0: canonicalize + audit
"$PY" src/00_canonicalize.py
"$PY" src/01_audit.py

# Phase 1: preprocess
"$PY" src/02_preprocess.py

# Phase 2: features
"$PY" src/03_features.py

# Phase 3: Q1 static contact baseline
"$PY" src/04_q1_baseline.py
