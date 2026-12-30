#!/usr/bin/env python
"""regenerate_q1_figure.py -- re-render Figure 1 (q1_baseline_proxy.png) from saved Q1 data.

04_q1_baseline.py's make_plot() now labels the pose axes with readable names via _pname()
(wrist height, elbow angle, trunk lean, knee bend) and no longer draws the old "enough=..."
annotation, but outputs/q1_baseline_proxy.png is still the old render because 04 has not been
re-run.

This script rebuilds -- with zero recomputation of the analysis -- the exact in-memory
structure make_plot() consumes for block "n3d", from the already-persisted results:

    outputs/numbers.json      -> q1_baseline.quintiles (the win-rate bars),
                                 q1_baseline.surfaces (the heatmap cells),
                                 q1_baseline.models.<block>.<role>.<time>.<pred>.marginal_spline
                                 (the "enough" threshold / status / step for the red line)
    outputs/q1_curves.parquet -> the evaluated spline curve rows (x, p), re-grouped back into
                                 the per-(predictor, model) curve objects make_plot expects

and re-renders outputs/q1_baseline_proxy.png.  It imports make_plot directly from
src/04_q1_baseline.py (no pipeline script is modified); it reads the full-data outputs and
never re-fits a model, so the bars, heatmap cells, curve and any "enough" threshold are
bit-for-bit the same numbers already stored.

Called by src/09_build_submission.py so notebook 09 embeds the refreshed figure (single entry
point, matching _render_body_models / _render_coupling_figure); also runnable standalone
(python src/regenerate_q1_figure.py).  Deterministic.  Never fails arbitrarily: a missing
numbers.json / q1_curves.parquet / required q1_baseline block is reported with the paths tried
and the figure is left untouched, never a crash.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

OUT_NAME = "q1_baseline_proxy.png"
BLOCK = "n3d"
TIME_BIN = 0
ROLES = ["OL", "DL"]  # mirrors src/04_q1_baseline.py ROLES


def log(msg):
    print(f"[regenerate_q1_figure] {msg}", flush=True)


def _load_make_plot():
    """Import make_plot (and its module globals) from src/04_q1_baseline.py by file path."""
    import importlib.util
    path = Path(__file__).resolve().parent / "04_q1_baseline.py"
    spec = importlib.util.spec_from_file_location("_q1_baseline_mod", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rebuild_analysis_block(qb, curves_df):
    """Rebuild analysis['n3d'] == {role: {'0': cell}} from the persisted results."""
    analysis_block = {}
    for role in ROLES:
        cell = {
            "quintiles": qb["quintiles"][BLOCK][role][str(TIME_BIN)],
            "surfaces": qb["surfaces"][BLOCK][role][str(TIME_BIN)],
            "models": qb["models"][BLOCK][role][str(TIME_BIN)],
            "curves": [],
        }
        sub = curves_df[(curves_df["block"] == BLOCK)
                        & (curves_df["role"] == role)
                        & (curves_df["time_bin"].astype(int) == TIME_BIN)]
        for (pred, model), g in sub.groupby(["predictor", "model"], sort=True):
            g = g.sort_values("x")
            cell["curves"].append({
                "block": BLOCK, "role": role, "time_bin": TIME_BIN,
                "predictor": pred, "model": model,
                "x": [float(v) for v in g["x"]],
                "p": [float(v) for v in g["p"]],
            })
        analysis_block[role] = {"0": cell}
    return analysis_block


def regenerate_q1_figure(out_dir=None, numbers_path=None, curves_path=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT
    numbers_path = (Path(numbers_path) if numbers_path is not None
                    else out_dir / "numbers.json")
    curves_path = (Path(curves_path) if curves_path is not None
                   else out_dir / "q1_curves.parquet")

    status = {"file": OUT_NAME, "block": BLOCK, "n_rendered": 0,
              "missing": [], "path": str(out_dir / OUT_NAME)}

    if not numbers_path.is_file():
        status["missing"].append(f"numbers.json not found at {numbers_path}")
        log(status["missing"][-1] + "; figure left untouched")
        return status
    if not curves_path.is_file():
        status["missing"].append(f"q1_curves.parquet not found at {curves_path}")
        log(status["missing"][-1] + "; figure left untouched")
        return status

    numbers = json.loads(numbers_path.read_text(encoding="utf-8"))
    qb = numbers.get("q1_baseline") or {}
    for key in ("quintiles", "surfaces", "models"):
        if key not in qb or BLOCK not in qb[key]:
            status["missing"].append(f"numbers.json has no q1_baseline.{key}.{BLOCK}")
            log(status["missing"][-1] + "; figure left untouched")
            return status
        for role in ROLES:
            if role not in qb[key][BLOCK] or str(TIME_BIN) not in qb[key][BLOCK][role]:
                status["missing"].append(
                    f"numbers.json has no q1_baseline.{key}.{BLOCK}.{role}.{TIME_BIN}")
                log(status["missing"][-1] + "; figure left untouched")
                return status

    curves_df = pd.read_parquet(curves_path)
    analysis_block = _rebuild_analysis_block(qb, curves_df)

    mod = _load_make_plot()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUT_NAME
    mod.make_plot(BLOCK, analysis_block, str(out_path))

    status["n_rendered"] = 1
    status["path"] = str(out_path)
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes); "
        f"block={BLOCK} roles={len(ROLES)}")
    return status


def main():
    ap = argparse.ArgumentParser(
        description="Re-render q1_baseline_proxy.png from saved Q1 results (no recompute).")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--numbers", default=None)
    ap.add_argument("--curves", default=None)
    args = ap.parse_args()
    status = regenerate_q1_figure(out_dir=args.out, numbers_path=args.numbers,
                                  curves_path=args.curves)
    log(f"done n_rendered={status['n_rendered']} missing={status['missing'] or 'none'}")
    return 0  # missing inputs are reported, not fatal


if __name__ == "__main__":
    raise SystemExit(main())
