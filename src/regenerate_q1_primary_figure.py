#!/usr/bin/env python
"""regenerate_q1_primary_figure.py -- re-render q1_baseline_primary.png (block "b3d").

Mirrors src/regenerate_q1_figure.py (which re-renders the n3d q1_baseline_proxy.png) but for
block "b3d": pad level / pad advantage / hand width / hand inside, measured from the shared
body3d reconstruction.  outputs/q1_baseline_primary.png already exists (04's make_plot for
block "b3d"); this script rebuilds it with zero recomputation of the analysis, from the
already-persisted results:

    outputs/numbers.json      -> q1_baseline.quintiles / surfaces / models.<block>...marginal_spline
    outputs/q1_curves.parquet -> the evaluated spline curve rows (x, p)

It imports make_plot directly from src/04_q1_baseline.py and never re-fits a model, so the bars,
heatmap cells, curve and any "enough" threshold are the same numbers already stored.

Called by src/09_build_submission.py so notebook 09 embeds the refreshed figure (single entry
point); also runnable standalone.  Deterministic.  Never fails arbitrarily: a missing
numbers.json / q1_curves.parquet / required q1_baseline block is reported with the paths tried
and the figure is left untouched, never a crash.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

OUT_NAME = "q1_baseline_primary.png"
BLOCK = "b3d"
TIME_BIN = 0
ROLES = ["OL", "DL"]  # mirrors src/04_q1_baseline.py ROLES


def log(msg):
    print(f"[regenerate_q1_primary_figure] {msg}", flush=True)


def _load_make_plot():
    import importlib.util
    path = Path(__file__).resolve().parent / "04_q1_baseline.py"
    spec = importlib.util.spec_from_file_location("_q1_baseline_mod", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rebuild_analysis_block(qb, curves_df):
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


def regenerate_q1_primary_figure(out_dir=None, numbers_path=None, curves_path=None):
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
        description="Re-render q1_baseline_primary.png from saved Q1 results (no recompute).")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--numbers", default=None)
    ap.add_argument("--curves", default=None)
    args = ap.parse_args()
    status = regenerate_q1_primary_figure(out_dir=args.out, numbers_path=args.numbers,
                                          curves_path=args.curves)
    log(f"done n_rendered={status['n_rendered']} missing={status['missing'] or 'none'}")
    return 0  # missing inputs are reported, not fatal


if __name__ == "__main__":
    raise SystemExit(main())
