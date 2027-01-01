#!/usr/bin/env python
"""Deterministic re-fit + Viterbi decode -> per-bin canonical state labels.

Persists artifacts/state_paths.parquet: one row per (clip, role, bin) with the decoded
CANONICAL state (post-pin) plus the role's n3d emission feature values (NaN where a feature
does not apply to the role).  Reuses src/05_single_hmm.py by file-path import (pattern:
coupling_figure.py imports body_model_figs.py) so the re-fit reproduces the single-chain
fits exactly (seed 42): zscore -> fit_single_multi(K) -> canonicalize_single -> viterbi.

Idempotent: skips the re-fit when state_paths.parquet already exists and its embedded
schema-metadata git_commit equals the current HEAD (force flag overrides).  Only legitimate
raises: missing features.parquet (names the paths tried + SHRINE_ARTIFACTS) or a missing
required column.  Tiny n / zero sequences are reported and produce a (possibly empty) file,
never a crash.
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import resource
except Exception:  # pragma: no cover - Windows
    resource = None

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42
K_OL = 3
K_DL = 4
OUT_NAME = "state_paths.parquet"

# Column order of the persisted table.  The union of the OL and DL n3d emission features is
# 8 unique columns: OL_FEATURES (5) plus the 3 DL-only features (wrist_elev L/R, wrist_speed).
# n3d_elbow_angvel_left/right are shared by both roles, so they are listed once.
# (Spec notes "10 (OL 5 + DL 5)"; the true union is 8 because elbow_angvel L/R overlap.)
_BASE_COLUMNS = [
    "clip_id", "rep_id", "role", "player_id", "year", "bin_index",
    "state", "t_bin_start_ms",
]


def log(msg):
    print(f"[decode_states] {msg}", flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str():
    rss = rss_mb()
    if rss is None:
        return "n/a"
    return f"{rss:.0f}"


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _load_05():
    import importlib.util
    path = Path(__file__).resolve().parent / "05_single_hmm.py"
    spec = importlib.util.spec_from_file_location("s05_single_hmm", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def union_features(s05):
    """OL_FEATURES then the DL-only features, in 05's declared order (8 unique columns)."""
    ol = list(s05.OL_FEATURES)
    dl = list(s05.DL_FEATURES)
    return ol + [f for f in dl if f not in ol]


def _require_input(name):
    p = ART / name
    env = os.environ.get("SHRINE_ARTIFACTS", "(unset)")
    if not p.is_file():
        raise FileNotFoundError(
            f"missing {name}; tried: {p} (SHRINE_ARTIFACTS={env}); "
            f"set SHRINE_ARTIFACTS to the artifacts directory and re-run")
    return p


def _require_features():
    return _require_input("features.parquet")


def build_sequences():
    """Mirror 05.build_sequences, additionally tracking per-sequence metadata.

    Returns dicts keyed by role, each a list of per-sequence dicts:
        {arr, clip_id, bin_index, rep_id, player_id, year, t_bin_start_ms, feat_rows}
    where feat_rows holds the raw (un-scaled) union n3d feature values for that role's bins
    (the role's own features filled, the other role's features NaN).
    """
    s05 = _load_05()
    apop = s05.load_population_module()
    feats_path = _require_features()

    clips = pq.read_table(_require_input("clips.parquet")).to_pandas()
    reps = pq.read_table(_require_input("reps.parquet")).to_pandas()
    clips, reps = apop.filter_population(clips, reps)
    feats = pq.read_table(feats_path).to_pandas()

    union = union_features(s05)
    required = ["clip_id", "rep_id", "role", "player_id", "year", "bin_index",
                "t_bin_start_ms"] + union
    missing = [c for c in required if c not in feats.columns]
    if missing:
        raise KeyError(f"features.parquet is missing required column(s) {missing}; "
                       f"found columns {list(feats.columns)}")

    a_ids = set(clips["clip_id"].astype(str))
    feats = feats[feats["clip_id"].astype(str).isin(a_ids)]

    seqs = {"OL": [], "DL": []}
    dropped = 0
    n_clips = 0
    for cid, g in feats.groupby("clip_id", sort=True):
        n_clips += 1
        g = g.sort_values("bin_index")
        for role in ("OL", "DL"):
            sub = g[g["role"] == role].sort_values("bin_index")
            cols = s05.ROLE_FEATURES[role]
            arr = sub[cols].to_numpy(dtype=np.float64)
            if arr.shape[0] < 2:
                dropped += 1
                continue
            # raw union feature values: role's own features filled, other role's NaN
            feat_arr = np.full((arr.shape[0], len(union)), np.nan, dtype=np.float64)
            for j, col in enumerate(union):
                if col in cols:
                    feat_arr[:, j] = sub[col].to_numpy(dtype=np.float64)
            pid = sub["player_id"].iloc[0]
            seqs[role].append({
                "arr": arr,
                "clip_id": str(cid),
                "bin_index": sub["bin_index"].to_numpy(),
                "rep_id": str(sub["rep_id"].iloc[0]),
                "player_id": None if pd.isna(pid) else str(pid),
                "year": int(sub["year"].iloc[0]),
                "t_bin_start_ms": sub["t_bin_start_ms"].to_numpy(dtype=np.float64),
                "feat_arr": feat_arr,
            })
    meta = {"n_clips": n_clips, "dropped_short": dropped,
            "n_sequences": {r: len(seqs[r]) for r in ("OL", "DL")}}
    return seqs, meta, union


def _cached_commit(path):
    try:
        schema = pq.read_schema(str(path))
    except Exception:
        return None
    md = schema.metadata
    if not md:
        return None
    for key in (b"git_commit", "git_commit"):
        if key in md:
            v = md[key]
            return v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
    return None


def _count_rows(path):
    try:
        return int(pq.read_metadata(str(path)).num_rows)
    except Exception:
        return None


def decode(force=False):
    """Re-fit + Viterbi decode and persist state_paths.parquet.  Returns a status dict."""
    out_path = ART / OUT_NAME
    commit = _git_commit()

    if (not force) and out_path.is_file():
        cached = _cached_commit(out_path)
        if cached is not None and commit is not None and cached == commit:
            n = _count_rows(out_path)
            log(f"cache hit: {out_path} (git_commit={cached}) rows={n}; skipping re-fit")
            return {"path": str(out_path), "status": "cached", "rows": n,
                    "git_commit": commit}

    t0 = time.time()
    s05 = _load_05()
    seqs, meta, union = build_sequences()
    log(f"sequences OL={meta['n_sequences']['OL']} DL={meta['n_sequences']['DL']} "
        f"(dropped short {meta['dropped_short']})")

    rows = []
    n_by_role = {}
    for role in ("OL", "DL"):
        obs = [s["arr"] for s in seqs[role]]
        if not obs:
            log(f"{role}: zero sequences; no rows for this role")
            n_by_role[role] = 0
            continue
        K = K_OL if role == "OL" else K_DL
        scaled, mean, std = s05.zscore(obs)
        best, fits, stability, dwell = s05.fit_single_multi(scaled, K)
        best, perm = s05.canonicalize_single(best, mean, std, role)
        log(f"{role}: K={K} perm={list(perm)} stability={stability:.3f} "
            f"mean_dwell={dwell:.2f}")
        for s, o in zip(seqs[role], scaled):
            T = len(o)
            le = np.empty((T, K))
            for k in range(K):
                le[:, k] = s05.log_normal_diag(o, best["mu"][k], best["var"][k])
            path = s05.viterbi(np.log(best["start"] + s05.EPS),
                               np.log(best["T"] + s05.EPS), le)
            for t in range(T):
                row = {
                    "clip_id": s["clip_id"],
                    "rep_id": s["rep_id"],
                    "role": role,
                    "player_id": s["player_id"],
                    "year": s["year"],
                    "bin_index": int(s["bin_index"][t]),
                    "state": int(path[t]),
                    "t_bin_start_ms": float(s["t_bin_start_ms"][t]),
                }
                for j, col in enumerate(union):
                    row[col] = float(s["feat_arr"][t, j])
                rows.append(row)
        n_by_role[role] = sum(len(s["arr"]) for s in seqs[role])

    df = pd.DataFrame(rows, columns=_BASE_COLUMNS + union)
    df["state"] = df["state"].astype("int32")
    df["bin_index"] = df["bin_index"].astype("int64")
    df["year"] = df["year"].astype("int64")

    table = pa.Table.from_pandas(df, preserve_index=False)
    meta_dict = {
        "generated_by": "src/decode_states.py",
        "seed": str(SEED),
        "git_commit": commit or "",
        "K_OL": str(K_OL),
        "K_DL": str(K_DL),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    table = table.replace_schema_metadata(meta_dict)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path)

    log(f"wrote {out_path} ({len(df)} rows, {len(df.columns)} cols) "
        f"elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")
    return {"path": str(out_path), "status": "written", "rows": len(df),
            "git_commit": commit, "n_by_role": n_by_role,
            "n_sequences": meta["n_sequences"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    status = decode(force=args.force)
    log(f"done status={status['status']} rows={status.get('rows')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
