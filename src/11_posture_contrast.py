#!/usr/bin/env python
"""Phase 6.5 / step 8 (join the story): longest- vs shortest-lasting blockers' OL postures.

Reads artifacts/state_paths.parquet (OL role) + outputs/numbers.json's scouting
time_until_beaten players (falling back to outputs/players_time_until_beaten.csv), and for
each blocker with a time-until-beaten record AND >= 1 OL state row computes its OL state
share (fraction of bins in each of the 3 canonical OL states).  Blockers are split into the
longest (top half by median time_until_beaten) vs the shortest (bottom half) and the two
groups' mean shares are contrasted, answering "what does the guy who holds out longest do
differently with his hands?".

Writes numbers.json["scouting"]["posture_contrast"] + outputs/posture_contrast.png.
Deterministic (seed 42), memory-light (never loads pose tracking), never fails arbitrarily:
fewer than 2 blockers yields a thin report (n=..., no contrast), never a crash.  Only
legitimate raises: missing state_paths.parquet (names the paths tried + SHRINE_ARTIFACTS).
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
K_OL = 3
FIG_NAME = "posture_contrast.png"

# Canonical OL state names (mean elbow angle DESC), matching src/09_build_submission.py.
STATE_NAMES = ["extended punch", "neutral/engaged", "tight/coiled set"]


def log(msg):
    print(f"[11] {msg}", flush=True)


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


def _as_str_or_none(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _require_input(name):
    p = ART / name
    env = os.environ.get("SHRINE_ARTIFACTS", "(unset)")
    if not p.is_file():
        raise FileNotFoundError(
            f"missing {name}; tried: {p} (SHRINE_ARTIFACTS={env}); "
            f"set SHRINE_ARTIFACTS to the artifacts directory and re-run (run decode_states.py "
            f"first if state_paths.parquet is absent)")
    return p


def _load_time_until_beaten_players(out_dir):
    """time_until_beaten players -> dict (year, player_id) -> median_s, from numbers.json or CSV."""
    num_path = Path(out_dir) / "numbers.json"
    players = []
    if num_path.is_file():
        try:
            nums = json.loads(num_path.read_text(encoding="utf-8"))
            players = (((nums.get("scouting") or {}).get("time_until_beaten") or {})
                       .get("players") or [])
        except Exception:
            players = []
    if not players:
        csv_path = Path(out_dir) / "players_time_until_beaten.csv"
        if csv_path.is_file():
            try:
                df = pd.read_csv(csv_path, encoding="utf-8")
                players = df.to_dict("records")
            except Exception:
                players = []
    out = {}
    for p in players:
        pid = _as_str_or_none(p.get("player_id_offense"))
        if pid is None:
            continue
        median_s = p.get("median_s")
        if median_s is None:
            continue
        try:
            median_s = float(median_s)
        except (TypeError, ValueError):
            continue
        key = (p.get("year"), pid)
        if key not in out:
            out[key] = median_s
    return out


def compute_posture_contrast(art_dir=None, out_dir=None):
    art = Path(art_dir) if art_dir is not None else ART
    out = Path(out_dir) if out_dir is not None else OUT
    sp_path = art / "state_paths.parquet"
    if not sp_path.is_file():
        raise FileNotFoundError(
            f"missing state_paths.parquet; tried: {sp_path} "
            f"(SHRINE_ARTIFACTS={os.environ.get('SHRINE_ARTIFACTS', '(unset)')})")
    sp = pq.read_table(sp_path).to_pandas()
    ol = sp[sp["role"] == "OL"]

    blocker_median = _load_time_until_beaten_players(out)

    # per (year, player_id) blocker -> OL state counts (only blockers with a time record)
    per = defaultdict(list)
    for row in ol.itertuples(index=False):
        pid = _as_str_or_none(row.player_id)
        if pid is None:
            continue
        key = (row.year, pid)
        if key in blocker_median:
            per[key].append(int(row.state))

    n_blockers = len(per)
    base = {
        "n_long": None,
        "n_short": None,
        "n_blockers": n_blockers,
        "mean_share_long": None,
        "mean_share_short": None,
        "delta": None,
        "state_names": STATE_NAMES,
        "note": None,
        "method": ("OL state shares from the deterministic Viterbi decode "
                   "(state_paths.parquet, OL role) per year-scoped blocker with a "
                   "time-until-beaten record; blockers split into longest (top n//2 by median "
                   "time_until_beaten) vs shortest (bottom n//2); mean share per canonical OL "
                   f"state ({', '.join(f'{i}={n}' for i, n in enumerate(STATE_NAMES))})."),
    }
    if n_blockers < 2:
        base["note"] = (f"not estimable on this data (n_blockers={n_blockers} < 2 with both a "
                        f"time-until-beaten record and >= 1 OL state row)")
        return base

    keys = sorted(per.keys(), key=lambda k: (-blocker_median[k], str(k)))
    half = len(keys) // 2
    long_keys = keys[:half]
    short_keys = keys[half:]
    if not long_keys or not short_keys:
        base["note"] = "not estimable on this data (no usable split)"
        return base

    def _mean_share(group_keys):
        shares = []
        for k in group_keys:
            cnt = np.bincount(per[k], minlength=K_OL).astype(np.float64)
            shares.append(cnt / cnt.sum())
        return np.mean(np.vstack(shares), axis=0)

    mean_long = _mean_share(long_keys)
    mean_short = _mean_share(short_keys)
    delta = mean_long - mean_short

    base.update({
        "n_long": int(len(long_keys)),
        "n_short": int(len(short_keys)),
        "mean_share_long": [_round(x) for x in mean_long],
        "mean_share_short": [_round(x) for x in mean_short],
        "delta": [_round(x) for x in delta],
        "note": None,
    })
    return base


def write_figure(block, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir) if out_dir is not None else OUT
    path = out_dir / FIG_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    names = block.get("state_names") or STATE_NAMES
    ml = block.get("mean_share_long")
    ms = block.get("mean_share_short")
    if ml is not None and ms is not None:
        x = np.arange(K_OL)
        width = 0.38
        ax.bar(x - width / 2, ml, width, label=f"longest (n={block.get('n_long')})",
               color="tab:blue", alpha=0.85)
        ax.bar(x + width / 2, ms, width, label=f"shortest (n={block.get('n_short')})",
               color="tab:red", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylabel("mean share of rep")
        ax.set_title("OL posture shares: longest- vs shortest-lasting blockers")
        ax.legend()
        ax.set_ylim(0, 1)
    else:
        ax.text(0.5, 0.5, block.get("note") or "not estimable on this data",
                ha="center", va="center", transform=ax.transAxes, fontsize=9, wrap=True)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log(f"wrote {path}")
    return str(path)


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
    scouting = dict(new_obj.get("scouting") or {})
    scouting["posture_contrast"] = block
    new_obj["scouting"] = scouting
    num_path.parent.mkdir(parents=True, exist_ok=True)
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")
    log(f"wrote {num_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stamp", action="store_true")
    args = ap.parse_args()
    import time
    t0 = time.time()
    _require_input("state_paths.parquet")
    block = compute_posture_contrast()
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = None
    block["meta"] = {"generated_by": "src/11_posture_contrast.py", "seed": SEED,
                     "git_commit": None if args.no_stamp else git_commit,
                     "generated_at_utc": None if args.no_stamp else
                     datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    fig_path = write_figure(block, OUT)
    merge_numbers(block)
    log(f"posture_contrast: n_blockers={block['n_blockers']} n_long={block.get('n_long')} "
        f"n_short={block.get('n_short')}")
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB; fig={fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
