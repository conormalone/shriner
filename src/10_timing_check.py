#!/usr/bin/env python
"""Phase 6.5 / step 8: timing-confound check on the coiled->patient / coiled->counter coupling.

Reads artifacts/state_paths.parquet (the deterministic Viterbi decode written by
src/decode_states.py, seed 42) and asks whether the headline coiled->patient link survives
when the analysis is matched on time-from-contact: if the gap only appears because both
postures tend to co-occur at a particular point in the rep, the link is a timing artifact,
not a directional read.  It also checks the reverse direction (does a patient rusher also
invite a coiled blocker?) -- a roughly symmetric reverse link means co-occurrence, not a
one-way causal story.

Writes numbers.json["coupling_timing"].  Idempotent and deterministic (seed 42).  Never
fails arbitrarily: a thin stratum / zero-count cell is reported with its denominator, and
the verdict degrades to "not_estimable" with a reason, never a crash.  Only legitimate
raises: missing state_paths.parquet (names the paths tried + SHRINE_ARTIFACTS) or a missing
required column.
"""
import argparse
import json
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import resource
except Exception:  # pragma: no cover - Windows
    resource = None

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42
N_BOOT = 500

# Canonical state identities (pinned in src/decode_states.py via canonicalize_single):
#   OL: 0=extended punch, 1=neutral/engaged, 2=tight/coiled set.
#   DL: 0=high-hand active, 1=high-hand set/patient, 2=low-hand counter, 3=low-hand loaded.
OL_COILED = 2
DL_PATIENT = 1
DL_COUNTER = 2

# Time strata from t_bin_start_ms (ms).  Contact = 0; the headline window is [0,400) ms
# (bins 0..3).  None means unbounded on that side.
STRATA = [
    (None, 0.0),
    (0.0, 100.0),
    (100.0, 200.0),
    (200.0, 300.0),
    (300.0, None),
]

REQUIRED_COLS = ["clip_id", "rep_id", "role", "player_id", "year", "bin_index",
                 "state", "t_bin_start_ms"]


def log(msg):
    print(f"[10] {msg}", flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str():
    rss = rss_mb()
    if rss is None:
        return "n/a"
    return f"{rss:.0f}"


def _round(v, nd=6):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, nd)


def _stratum_label(lo, hi):
    return f"[{'-inf' if lo is None else lo}, {'inf' if hi is None else hi})"


def _stratum_of(t_ms, lo, hi):
    if lo is not None and t_ms < lo:
        return False
    if hi is not None and t_ms >= hi:
        return False
    return True


def _ci(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (None, None)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return (float(lo), float(hi))


def _require_input(name):
    p = ART / name
    env = os.environ.get("SHRINE_ARTIFACTS", "(unset)")
    if not p.is_file():
        raise FileNotFoundError(
            f"missing {name}; tried: {p} (SHRINE_ARTIFACTS={env}); "
            f"set SHRINE_ARTIFACTS to the artifacts directory and re-run (run decode_states.py "
            f"first if state_paths.parquet is absent)")
    return p


def _load_decode():
    import importlib.util
    path = Path(__file__).resolve().parent / "decode_states.py"
    spec = importlib.util.spec_from_file_location("decode_states_timing", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_state_paths():
    """Ensure artifacts/state_paths.parquet exists by running the deterministic decode.

    decode_states.decode() is idempotent (it skips the re-fit when the cached parquet's
    embedded git_commit matches HEAD), so this is cheap on a second run.  Notebook 08 runs
    this script BEFORE 09, so the decode must happen here rather than relying on 09's
    _render_diagnostic_figures() to produce the file first.  A genuinely missing input
    (features.parquet / clips.parquet / reps.parquet) still raises FileNotFoundError naming
    the path, which is a legitimate failure.
    """
    ds = _load_decode()
    st = ds.decode()
    log(f"state_paths.parquet status={st.get('status')} rows={st.get('rows')}")
    return st


def build_transitions(sp):
    """Per-clip aligned OL/DL state sequences -> within-clip consecutive-bin transitions.

    Returns a list of dicts, one per (clip, t -> t+1) shared-bin pair:
      {ol_t, dl_t, ol_next, dl_next, t_ms, ol_pid, dl_pid, year}
    where t_ms is t_bin_start_ms of the source bin t."""
    records = []
    n_clips = 0
    for cid, g in sp.groupby("clip_id", sort=True):
        ol = g[g["role"] == "OL"].sort_values("bin_index")
        dl = g[g["role"] == "DL"].sort_values("bin_index")
        ol_bins = ol["bin_index"].to_numpy()
        dl_bins = dl["bin_index"].to_numpy()
        shared = np.intersect1d(ol_bins, dl_bins)
        if shared.size < 2:
            continue
        n_clips += 1
        ol = ol[ol["bin_index"].isin(shared)].sort_values("bin_index")
        dl = dl[dl["bin_index"].isin(shared)].sort_values("bin_index")
        ol_st = ol["state"].to_numpy()
        dl_st = dl["state"].to_numpy()
        ol_t = ol["t_bin_start_ms"].to_numpy(dtype=np.float64)
        ol_pid = ol["player_id"].iloc[0]
        dl_pid = dl["player_id"].iloc[0]
        ol_pid = None if (pd.isna(ol_pid)) else str(ol_pid)
        dl_pid = None if (pd.isna(dl_pid)) else str(dl_pid)
        year = int(ol["year"].iloc[0])
        for t in range(len(shared) - 1):
            records.append({
                "ol_t": int(ol_st[t]), "dl_t": int(dl_st[t]),
                "ol_next": int(ol_st[t + 1]), "dl_next": int(dl_st[t + 1]),
                "t_ms": float(ol_t[t]), "ol_pid": ol_pid, "dl_pid": dl_pid,
                "year": year,
            })
    return records, n_clips


def _count(records, fn):
    return sum(1 for r in records if fn(r))


def _rate(records, num_fn, den_fn):
    n = _count(records, num_fn)
    d = _count(records, den_fn)
    return (n / d) if d > 0 else None, d


def _cluster_bootstrap_ci(records, pid_key, num_fn, den_fn, n_boot, rng):
    clusters = defaultdict(list)
    for i, r in enumerate(records):
        key = pid_key(r)
        if key is None:
            key = (r["year"], "__missing__", i)
        clusters[key].append(r)
    keys = list(clusters.keys())
    # num_fn/den_fn return per-record weights (bool predicates count as 1.0/0.0); summing
    # the raw values supports the weighted matched-baseline num/den as well as plain counts.
    num_c = np.array([sum(num_fn(r) for r in clusters[k]) for k in keys], dtype=np.float64)
    den_c = np.array([sum(den_fn(r) for r in clusters[k]) for k in keys], dtype=np.float64)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, len(keys), size=len(keys))
        n = num_c[idx].sum()
        d = den_c[idx].sum()
        vals[b] = n / d if d > 0 else np.nan
    return _ci(vals)


def _bootstrap_ci_wider(records, num_fn, den_fn, n_boot, rng):
    ol_ci = _cluster_bootstrap_ci(records, lambda r: (r["year"], r["ol_pid"])
                                  if r["ol_pid"] is not None else None,
                                  num_fn, den_fn, n_boot, rng)
    dl_ci = _cluster_bootstrap_ci(records, lambda r: (r["year"], r["dl_pid"])
                                  if r["dl_pid"] is not None else None,
                                  num_fn, den_fn, n_boot, rng)
    if ol_ci[0] is None or ol_ci[1] is None:
        wider = dl_ci
    elif dl_ci[0] is None or dl_ci[1] is None:
        wider = ol_ci
    else:
        wider = ol_ci if (ol_ci[1] - ol_ci[0]) >= (dl_ci[1] - dl_ci[0]) else dl_ci
    return [_round(ol_ci[0]), _round(ol_ci[1])], [_round(dl_ci[0]), _round(dl_ci[1])], \
           [_round(wider[0]), _round(wider[1])]


def _rate_cell(records, num_fn, den_fn, n_boot, rng, with_ci=True):
    rate, n = _rate(records, num_fn, den_fn)
    cell = {"rate": _round(rate), "n": int(n)}
    if with_ci:
        ol_ci, dl_ci, wider = _bootstrap_ci_wider(records, num_fn, den_fn, n_boot, rng)
        cell["ci_ol"] = ol_ci
        cell["ci_dl"] = dl_ci
        cell["ci_reported"] = wider
    return cell


def _verdict(coiled_to_patient, baseline_patient, strata_gaps, patient_to_coiled,
             ol_marginal_coiled):
    """survives / timing_artifact / mixed / not_estimable, per the PM's rule:

    - "persists": the coiled->patient gap (coiled_to_patient minus the matched baseline) is
      positive pooled AND positive in a majority of strata that have >= 1 coiled transition.
    - "mirrored": the reverse direction (patient -> coiled blocker) is ALSO elevated above the
      OL marginal (roughly symmetric co-occurrence, not a one-way link).
    - survives = persists AND not mirrored; timing_artifact = does not persist;
      mixed = persists but mirrored; not_estimable = no coiled transitions at all."""
    if coiled_to_patient is None or baseline_patient is None:
        return "not_estimable"
    relevant = [(lab, gap, n) for lab, gap, n in strata_gaps if n is not None and n >= 1]
    if not relevant:
        return "not_estimable"
    pooled_gap = coiled_to_patient - baseline_patient
    n_pos = sum(1 for _, gap, _ in relevant if gap is not None and gap > 0)
    persists = pooled_gap > 0 and n_pos >= len(relevant) / 2.0
    mirrored = (patient_to_coiled is not None and ol_marginal_coiled is not None
                and patient_to_coiled > ol_marginal_coiled)
    if not persists:
        return "timing_artifact"
    if mirrored:
        return "mixed"
    return "survives"


def compute_timing_check(art_dir=None, n_boot=N_BOOT):
    art = Path(art_dir) if art_dir is not None else ART
    sp_path = art / "state_paths.parquet"
    if not sp_path.is_file():
        raise FileNotFoundError(
            f"missing state_paths.parquet; tried: {sp_path} "
            f"(SHRINE_ARTIFACTS={os.environ.get('SHRINE_ARTIFACTS', '(unset)')})")
    sp = pq.read_table(sp_path).to_pandas()
    missing = [c for c in REQUIRED_COLS if c not in sp.columns]
    if missing:
        raise KeyError(f"state_paths.parquet is missing required column(s) {missing}; "
                       f"found columns {list(sp.columns)}")
    records, n_clips = build_transitions(sp)
    rng = np.random.default_rng(SEED)

    # ---- unmatched (all strata pooled) recomputed Viterbi rates ----
    def ol_coiled(r):
        return r["ol_t"] == OL_COILED

    def dl_next_patient(r):
        return r["dl_next"] == DL_PATIENT

    def dl_next_counter(r):
        return r["dl_next"] == DL_COUNTER

    def any_record(r):
        return True

    coiled_to_patient = _rate_cell(records, lambda r: ol_coiled(r) and dl_next_patient(r),
                                   ol_coiled, n_boot, rng)
    coiled_to_counter = _rate_cell(records, lambda r: ol_coiled(r) and dl_next_counter(r),
                                   ol_coiled, n_boot, rng)
    marginal_patient = _rate_cell(records, dl_next_patient, any_record, n_boot, rng)
    marginal_counter = _rate_cell(records, dl_next_counter, any_record, n_boot, rng)

    # full conditional entry matrix P(DL next = w' | OL = z) and marginal
    ol_states = sorted({r["ol_t"] for r in records})
    dl_states = sorted({r["dl_t"] for r in records})
    entry = [[None for _ in dl_states] for _ in ol_states]
    n_obs_by_ol = [0 for _ in ol_states]
    for zi, z in enumerate(ol_states):
        den = _count(records, lambda r, z=z: r["ol_t"] == z)
        n_obs_by_ol[zi] = int(den)
        for wi, w in enumerate(dl_states):
            n = _count(records, lambda r, z=z, w=w: r["ol_t"] == z and r["dl_next"] == w)
            entry[zi][wi] = _round(n / den) if den > 0 else None
    marg_entry = []
    for w in dl_states:
        n = _count(records, lambda r, w=w: r["dl_next"] == w)
        d = len(records)
        marg_entry.append(_round(n / d) if d > 0 else None)

    # ---- per-stratum matched rates + baselines ----
    strata = []
    for lo, hi in STRATA:
        sub = [r for r in records if _stratum_of(r["t_ms"], lo, hi)]
        label = _stratum_label(lo, hi)
        n_coiled = _count(sub, ol_coiled)
        st_c2p = _rate_cell(sub, lambda r: ol_coiled(r) and dl_next_patient(r), ol_coiled,
                            n_boot, rng) if sub else {"rate": None, "n": 0,
                                                      "ci_reported": [None, None]}
        st_c2c = _rate_cell(sub, lambda r: ol_coiled(r) and dl_next_counter(r), ol_coiled,
                            n_boot, rng) if sub else {"rate": None, "n": 0,
                                                      "ci_reported": [None, None]}
        st_base_p = _rate_cell(sub, dl_next_patient, any_record, n_boot, rng) if sub else \
            {"rate": None, "n": 0, "ci_reported": [None, None]}
        st_base_c = _rate_cell(sub, dl_next_counter, any_record, n_boot, rng) if sub else \
            {"rate": None, "n": 0, "ci_reported": [None, None]}
        # per-(stratum, DL source posture w) matched analysis
        by_source = []
        for w in dl_states:
            c2p, n_w = _rate(sub, lambda r, w=w: ol_coiled(r) and r["dl_t"] == w
                             and dl_next_patient(r),
                             lambda r, w=w: ol_coiled(r) and r["dl_t"] == w)
            c2c, _ = _rate(sub, lambda r, w=w: ol_coiled(r) and r["dl_t"] == w
                           and dl_next_counter(r),
                           lambda r, w=w: ol_coiled(r) and r["dl_t"] == w)
            bp, n_all = _rate(sub, lambda r, w=w: r["dl_t"] == w and dl_next_patient(r),
                              lambda r, w=w: r["dl_t"] == w)
            bc, _ = _rate(sub, lambda r, w=w: r["dl_t"] == w and dl_next_counter(r),
                          lambda r, w=w: r["dl_t"] == w)
            by_source.append({
                "dl_source": int(w),
                "n_coiled": int(n_w),
                "n_baseline": int(n_all),
                "coiled_to_patient": _round(c2p),
                "coiled_to_counter": _round(c2c),
                "baseline_patient": _round(bp),
                "baseline_counter": _round(bc),
            })
        strata.append({
            "label": label,
            "lo_ms": None if lo is None else float(lo),
            "hi_ms": None if hi is None else float(hi),
            "n_coiled": int(n_coiled),
            "coiled_to_patient": st_c2p,
            "coiled_to_counter": st_c2c,
            "baseline_patient": st_base_p,
            "baseline_counter": st_base_c,
            "by_source": by_source,
        })

    # ---- reverse direction (OL transitions conditioned on DL state) ----
    def dl_patient(r):
        return r["dl_t"] == DL_PATIENT

    def dl_counter(r):
        return r["dl_t"] == DL_COUNTER

    def ol_next_coiled(r):
        return r["ol_next"] == OL_COILED

    patient_to_coiled = _rate_cell(records, lambda r: dl_patient(r) and ol_next_coiled(r),
                                   dl_patient, n_boot, rng)
    counter_to_coiled = _rate_cell(records, lambda r: dl_counter(r) and ol_next_coiled(r),
                                   dl_counter, n_boot, rng)
    ol_marginal_coiled = _rate_cell(records, ol_next_coiled, any_record, n_boot, rng)

    strata_gaps = [
        (s["label"],
         (s["coiled_to_patient"]["rate"] - s["baseline_patient"]["rate"])
         if (s["coiled_to_patient"]["rate"] is not None
             and s["baseline_patient"]["rate"] is not None) else None,
         s["n_coiled"])
        for s in strata
    ]
    verdict = _verdict(coiled_to_patient["rate"], marginal_patient["rate"], strata_gaps,
                       patient_to_coiled["rate"], ol_marginal_coiled["rate"])

    # ---- pooled matched baseline (W2): weighted mean over (time stratum, DL source w) cells ----
    # weight(r) = n_coiled(cell) / n_all(cell) for the (stratum, dl_t) cell r falls in; cells
    # with n_coiled==0 get weight 0 and drop out.  pooled matched baseline =
    # sum_cells n_coiled_cell * base_rate_cell / sum_cells n_coiled_cell, equivalently a
    # weighted num/den over records.
    def _stratum_index(t_ms):
        for si, (lo, hi) in enumerate(STRATA):
            if _stratum_of(t_ms, lo, hi):
                return si
        return -1

    cell_n_coiled = defaultdict(int)
    cell_n_all = defaultdict(int)
    cell_of = []
    for r in records:
        key = (_stratum_index(r["t_ms"]), int(r["dl_t"]))
        cell_of.append(key)
        if ol_coiled(r):
            cell_n_coiled[key] += 1
        cell_n_all[key] += 1
    for i, r in enumerate(records):
        n_all = cell_n_all[cell_of[i]]
        r["_matched_weight"] = (cell_n_coiled[cell_of[i]] / n_all) if n_all > 0 else 0.0

    def _w_patient_num(r):
        return r["_matched_weight"] if r["dl_next"] == DL_PATIENT else 0.0

    def _w_counter_num(r):
        return r["_matched_weight"] if r["dl_next"] == DL_COUNTER else 0.0

    def _w_den(r):
        return r["_matched_weight"]

    def _weighted_rate(num_fn):
        n = sum(num_fn(r) for r in records)
        d = sum(_w_den(r) for r in records)
        return (n / d) if d > 0 else None, d

    matched_baseline_patient, matched_n_coiled = _weighted_rate(_w_patient_num)
    matched_baseline_counter, _ = _weighted_rate(_w_counter_num)
    _, _, wider_patient = _bootstrap_ci_wider(records, _w_patient_num, _w_den, n_boot, rng)
    _, _, wider_counter = _bootstrap_ci_wider(records, _w_counter_num, _w_den, n_boot, rng)
    matched = {
        "matched_baseline_patient": _round(matched_baseline_patient),
        "matched_baseline_patient_ci": wider_patient,
        "matched_baseline_counter": _round(matched_baseline_counter),
        "matched_baseline_counter_ci": wider_counter,
        "matched_n_coiled": int(round(matched_n_coiled)),
        "pooled_coiled_to_patient": coiled_to_patient,
        "pooled_coiled_to_counter": coiled_to_counter,
        "note": ("pooled matched baseline: weighted mean over (time stratum, DL source posture) "
                 "cells with n_coiled>=1, weighted by n_coiled; the baseline patient/counter "
                 "entry rate within each cell is taken over ALL transitions with that DL source "
                 "posture in that stratum. CI = player-clustered bootstrap (OL vs DL, wider "
                 "reported)."),
    }

    return {
        "meta": {"generated_by": "src/10_timing_check.py", "seed": SEED,
                 "decode": "viterbi (src/decode_states.py)",
                 "n_clips": int(n_clips), "n_transitions": int(len(records)),
                 "n_ol_states": len(ol_states), "n_dl_states": len(dl_states)},
        "note": ("Recomputed from the Viterbi decode in state_paths.parquet; these rates may "
                 "differ slightly from 07's smoothed-argmax headline (different decode)."),
        "strata_def": [{"label": _stratum_label(lo, hi),
                        "lo_ms": None if lo is None else float(lo),
                        "hi_ms": None if hi is None else float(hi)} for lo, hi in STRATA],
        "headline_window_note": "contact = 0 ms; the headline window is [0,400) ms (bins 0..3).",
        "unmatched": {
            "coiled_to_patient": coiled_to_patient,
            "coiled_to_counter": coiled_to_counter,
            "marginal_patient": marginal_patient,
            "marginal_counter": marginal_counter,
            "conditional_DL_entry_given_OL": entry,
            "marginal_DL_entry": marg_entry,
            "n_obs_by_ol_state": n_obs_by_ol,
            "ol_states": ol_states, "dl_states": dl_states,
        },
        "strata": strata,
        "reverse": {
            "patient_to_coiled": patient_to_coiled,
            "counter_to_coiled": counter_to_coiled,
            "ol_marginal_coiled": ol_marginal_coiled,
        },
        "matched": matched,
        "verdict": verdict,
        "verdict_reason": _verdict_reason(verdict, coiled_to_patient, marginal_patient,
                                          patient_to_coiled, ol_marginal_coiled),
    }


def _verdict_reason(verdict, coiled_to_patient, marginal_patient, patient_to_coiled,
                    ol_marginal_coiled):
    cp = coiled_to_patient.get("rate")
    mp = marginal_patient.get("rate")
    ptc = patient_to_coiled.get("rate")
    omc = ol_marginal_coiled.get("rate")
    if verdict == "not_estimable":
        return ("no coiled transitions available to test the link (n="
                f"{coiled_to_patient.get('n', 0)}); the check is descriptive only")
    if verdict == "timing_artifact":
        return ("the coiled->patient gap does not persist within the time strata "
                f"(pooled coiled->patient {cp} vs baseline {mp}), so the link is consistent "
                "with a timing confound")
    if verdict == "mixed":
        return ("the coiled->patient gap persists within strata (pooled "
                f"{cp} vs baseline {mp}) but the reverse direction is also elevated "
                f"(patient->coiled {ptc} vs OL marginal {omc}); co-occurrence/timing, not a "
                "one-way causal link")
    return ("the coiled->patient gap persists within strata (pooled "
            f"{cp} vs baseline {mp}) and is not mirrored by the reverse direction "
            f"(patient->coiled {ptc} vs OL marginal {omc})")


def merge_numbers(block):
    num_path = OUT / "numbers.json"
    existing = {}
    if num_path.exists():
        try:
            existing = json.loads(num_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    if not isinstance(existing, dict):
        existing = {}
    new_obj = dict(existing)
    new_obj["coupling_timing"] = block
    num_path.parent.mkdir(parents=True, exist_ok=True)
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")
    log(f"wrote {num_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stamp", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    import time
    t0 = time.time()
    _ensure_state_paths()
    _require_input("state_paths.parquet")
    block = compute_timing_check(n_boot=args.n_boot)
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = None
    block["meta"]["git_commit"] = None if args.no_stamp else git_commit
    block["meta"]["generated_at_utc"] = (None if args.no_stamp else
                                         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    merge_numbers(block)
    log(f"verdict={block['verdict']} n_transitions={block['meta']['n_transitions']} "
        f"n_clips={block['meta']['n_clips']}")
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
