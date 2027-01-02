#!/usr/bin/env python
"""Phase 6 / step 8: player-level "time until beaten" (the "go watch this rep" deliverable).

Reads artifacts/outcomes.parquet (one row per body3d clip) + artifacts/reps.parquet, joins on
rep_id, and computes per-blocker (OL, year-scoped identity) how long he holds the rusher before
the DL-OL hip separation first reaches the separation threshold:

  time_until_beaten = time_to_separation_s (time after contact), censored -> capped at 3.0 s.

Blockers are ranked by median time_until_beaten (longer = better blocker), and the metric is
checked against the analyst film grade (win_offense) with a Spearman rank correlation plus the
winner-vs-loser mean.  Writes numbers.json["scouting"]["time_until_beaten"] +
outputs/players_time_until_beaten.csv + outputs/time_until_beaten.png.  Idempotent and
deterministic.  Never fails arbitrarily: a thin/empty outcomes table yields a thin/empty table
and "not estimable" correlation, never a crash.  Only legitimate raises: missing outcomes.parquet
/ reps.parquet (names paths tried + SHRINE_ARTIFACTS) or a missing required column.
"""
import argparse
import csv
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
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42
CAP_S = 3.0
MIN_REPS_PER_BLOCKER = 2
CSV_NAME = "players_time_until_beaten.csv"
FIG_NAME = "time_until_beaten.png"

OUTCOMES_REQUIRED = ["rep_id", "time_to_separation_s", "separation_censored"]
REPS_REQUIRED = ["rep_id", "year", "player_id_offense", "win_offense"]


def log(msg):
    print(f"[08] {msg}", flush=True)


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


def _as_float_or_none(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return float(v)


def player_label(pid):
    """Readable blocker label from the raw `{team}_{side}_{jersey}` player id.

    'west_offense_53' -> 'West OL #53' (side offence = OL, defence = DL).  Returns the
    raw string unchanged when it does not split into team_side_jersey."""
    if pid is None:
        return None
    s = str(pid)
    parts = s.split("_")
    if len(parts) >= 3:
        team, side = parts[0], parts[1]
        jersey = "_".join(parts[2:])
        side_label = {"offense": "OL", "defense": "DL"}.get(side, side)
        return f"{team.capitalize()} {side_label} #{jersey}"
    return s


def _ci_boot(vals):
    """2.5/97.5 percentile interval of finite values; (None, None) when none are finite."""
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
            f"set SHRINE_ARTIFACTS to the artifacts directory and re-run")
    return p


def build_rep_time_until_beaten(oc):
    """Clip-level time_to_separation_s -> rep-level time_until_beaten (pure, testable).

    `oc` is the outcomes.parquet DataFrame (one row per body3d clip).  Censored clips (never
    reached the separation threshold) are capped at CAP_S and flagged.  Rep-level = mean over
    the rep's clips (consistent with src/07_evaluate.py _pose_rep_labels).

    Returns (rep_rows, report) where rep_rows is a dict rep_id -> {mean_s, n_clips, n_censored,
    year, player_id_offense, win_offense}."""
    rep_rows = {}
    n_clips = 0
    n_censored_clips = 0
    for rep_id, g in oc.groupby("rep_id", sort=True):
        rid = str(rep_id)
        tts = []
        cens = 0
        for _, r in g.iterrows():
            n_clips += 1
            censored = bool(r.get("separation_censored", False))
            t = r.get("time_to_separation_s")
            if censored or pd.isna(t):
                t = CAP_S
                censored = True
            else:
                t = float(t)
            tts.append(t)
            if censored:
                cens += 1
                n_censored_clips += 1
        rep_rows[rid] = {
            "mean_s": float(np.mean(tts)) if tts else None,
            "n_clips": int(len(tts)),
            "n_censored": int(cens),
        }
    return rep_rows, {"n_clips": int(n_clips), "n_censored_clips": int(n_censored_clips)}


def compute_scouting(art_dir=None):
    art = Path(art_dir) if art_dir is not None else ART
    oc_path = art / "outcomes.parquet"
    reps_path = art / "reps.parquet"
    for name, p in (("outcomes.parquet", oc_path), ("reps.parquet", reps_path)):
        if not p.is_file():
            raise FileNotFoundError(
                f"missing {name}; tried: {p} "
                f"(SHRINE_ARTIFACTS={os.environ.get('SHRINE_ARTIFACTS', '(unset)')})")
    oc = pq.read_table(oc_path).to_pandas()
    reps = pq.read_table(reps_path).to_pandas()
    missing = [c for c in OUTCOMES_REQUIRED if c not in oc.columns]
    if missing:
        raise KeyError(f"outcomes.parquet is missing required column(s) {missing}")
    missing = [c for c in REPS_REQUIRED if c not in reps.columns]
    if missing:
        raise KeyError(f"reps.parquet is missing required column(s) {missing}")

    # separation threshold = q75 of the pooled DL-OL hip separation over the window
    # (already a column in outcomes.parquet; absent/all-NaN -> None, never a crash).
    sep_threshold_m = None
    if "sep_threshold_m" in oc.columns:
        vals = pd.to_numeric(oc["sep_threshold_m"], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            sep_threshold_m = float(np.median(vals))

    rep_rows, clip_report = build_rep_time_until_beaten(oc)

    # join outcomes -> reps by rep_id for year + blocker id + grade
    rep_meta = {}
    for _, r in reps.iterrows():
        rep_meta[str(r["rep_id"])] = {
            "year": r["year"],
            "player_id_offense": _as_str_or_none(r.get("player_id_offense")),
            "win_offense": _as_float_or_none(r.get("win_offense")),
        }
    for rid, row in rep_rows.items():
        m = rep_meta.get(rid, {})
        row["year"] = m.get("year")
        row["player_id_offense"] = m.get("player_id_offense")
        row["win_offense"] = m.get("win_offense")

    # per-blocker (year-scoped identity) aggregation
    per_blocker = defaultdict(list)
    for rid, row in rep_rows.items():
        if row["player_id_offense"] is None or row["mean_s"] is None:
            continue
        key = (row["year"], row["player_id_offense"])
        per_blocker[key].append(row)

    players = []
    for (year, pid), rows in per_blocker.items():
        mean_s = np.mean([r["mean_s"] for r in rows])
        median_s = float(np.median([r["mean_s"] for r in rows]))
        n_censored = int(sum(r["n_censored"] for r in rows))
        n_reps = int(len(rows))
        grades = [r["win_offense"] for r in rows if r["win_offense"] is not None]
        win_rate = float(np.mean(grades)) if grades else None
        players.append({
            "year": int(year) if year is not None else None,
            "player_id_offense": pid,
            "player_label": player_label(pid),
            "n_reps": n_reps,
            "ranked": bool(n_reps >= MIN_REPS_PER_BLOCKER),
            "median_s": median_s,
            "mean_s": float(mean_s),
            "n_censored": n_censored,
            "win_rate": win_rate,
        })

    # rank by median time_until_beaten desc (longer = better blocker); only blockers with
    # >= MIN_REPS_PER_BLOCKER reps are ranked (REPORTING, not a gate: thin players stay in
    # the table with rank=None).
    ranked_idx = [i for i, p in enumerate(players) if p["ranked"]]
    if ranked_idx:
        order = sorted(ranked_idx, key=lambda i: (-players[i]["median_s"],
                                                  str(players[i]["player_id_offense"])))
        for rank, i in enumerate(order, start=1):
            players[i]["rank"] = rank
    for p in players:
        p.setdefault("rank", None)
    players.sort(key=lambda p: (p["rank"] is None, p["rank"] if p["rank"] is not None
                                else len(players) + 1, str(p["player_id_offense"])))
    for p in players:
        p["median_s"] = _round(p["median_s"])
        p["mean_s"] = _round(p["mean_s"])
        p["win_rate"] = _round(p["win_rate"])

    # Spearman correlation (player-clustered) between time_until_beaten and win_offense
    graded_rows = [r for r in rep_rows.values()
                   if r["mean_s"] is not None and r["win_offense"] is not None]
    graded = [(r["mean_s"], r["win_offense"]) for r in graded_rows]
    spearman = _spearman_check_clustered(graded_rows)

    # mean time_until_beaten for graded winners vs losers (rep-level)
    winners = [s for s, w in graded if w > 0.0]
    losers = [s for s, w in graded if w <= 0.0]
    win_vs_lose = {
        "n_graded": int(len(graded)),
        "n_winners": int(len(winners)),
        "n_losers": int(len(losers)),
        "mean_s_winner": _round(float(np.mean(winners))) if winners else None,
        "mean_s_loser": _round(float(np.mean(losers))) if losers else None,
    }

    n_blockers_below_min_reps = int(sum(1 for p in players if not p["ranked"]))
    sep_str = (f"{sep_threshold_m:g}" if sep_threshold_m is not None else "n/a")
    return {
        "meta": {"generated_by": "src/08_scouting.py", "seed": SEED,
                 "cap_s": CAP_S, "min_reps_per_blocker": MIN_REPS_PER_BLOCKER,
                 "sep_threshold_m": _round(sep_threshold_m)},
        "definition": ("time_until_beaten = time_to_separation_s (time after contact until the "
                       "DL-OL hip separation first reaches the separation threshold); censored "
                       "clips are capped at 3.0 s and flagged. Rep-level = mean over clips. "
                       "Per blocker = median/mean over reps, ranked longest-first. "
                       f"separation threshold = q75 of the pooled DL-OL hip separation over the "
                       f"window; {sep_str} m. Blockers are ranked only with >= "
                       f"{MIN_REPS_PER_BLOCKER} reps (rank=None below that)."),
        "coverage": {
            "n_clips": int(len(oc)),
            "n_clips_with_time": clip_report["n_clips"],
            "n_censored_clips": clip_report["n_censored_clips"],
            "n_reps_with_time": int(len(rep_rows)),
            "n_blockers": int(len(players)),
            "n_blockers_below_min_reps": n_blockers_below_min_reps,
            "n_graded_reps": int(len(graded)),
        },
        "spearman_time_vs_grade": spearman,
        "winner_vs_loser": win_vs_lose,
        "players": players,
    }


def _spearman_check(graded):
    """Spearman(time_until_beaten, win_offense) among graded reps; not estimable when thin."""
    if len(graded) < 2:
        return {"estimable": False, "reason": f"n={len(graded)} < 2 graded reps",
                "rho": None, "p": None, "n": int(len(graded))}
    s = np.asarray([x for x, _ in graded], dtype=np.float64)
    w = np.asarray([x for _, x in graded], dtype=np.float64)
    if len(np.unique(w)) < 2:
        return {"estimable": False, "reason": "single outcome class (all graded reps share one "
                "win/loss label)", "rho": None, "p": None, "n": int(len(graded))}
    rho, p = stats.spearmanr(s, w)
    return {"estimable": True, "reason": None, "rho": _round(rho), "p": _round(p),
            "n": int(len(graded))}


def _spearman_check_clustered(graded):
    """Player-clustered Spearman(time_until_beaten, win_offense).

    `graded` is a list of dicts {mean_s, win_offense, year, player_id_offense} (one per
    graded rep).  Computes the rep-level Spearman rho as today (naive p kept as `p_naive`),
    then (a) a player-clustered PERMUTATION p-value -- permute the win outcomes across
    year-scoped blockers (block-permute by player identity, B=2000, seed 42), p = share of
    |rho_perm| >= |rho_obs|; and (b) a player-clustered bootstrap 95% CI of rho (resample
    blockers, seed 42, B=2000).  When n_blockers < 2 or a single outcome class, returns
    estimable=False with the reason -- never a crash."""
    B = 2000
    s = np.asarray([r["mean_s"] for r in graded], dtype=np.float64)
    w = np.asarray([r["win_offense"] for r in graded], dtype=np.float64)
    n_reps = int(len(graded))
    blockers = defaultdict(list)
    for i, r in enumerate(graded):
        pid = r.get("player_id_offense")
        key = (r.get("year"), pid) if pid is not None else ("__missing__", i)
        blockers[key].append(i)
    n_blockers = int(len(blockers))
    base = {"estimable": False, "rho": None, "p_naive": None, "p": None, "p_clustered": None,
            "ci_lo": None, "ci_hi": None, "n_reps": n_reps, "n": n_reps, "n_blockers": n_blockers}
    if n_reps < 2:
        base["reason"] = f"n={n_reps} < 2 graded reps"
        return base
    if len(np.unique(w)) < 2:
        base["reason"] = "single outcome class (all graded reps share one win/loss label)"
        return base
    rho, p_naive = stats.spearmanr(s, w)
    base["rho"] = _round(rho)
    base["p_naive"] = _round(p_naive)
    base["p"] = _round(p_naive)
    if n_blockers < 2:
        base["reason"] = f"n_blockers={n_blockers} < 2 (player clustering not estimable)"
        return base

    rng = np.random.default_rng(SEED)
    keys = sorted(blockers.keys(), key=str)
    order_idx = np.concatenate([blockers[k] for k in keys]).astype(np.int64)
    sizes = [len(blockers[k]) for k in keys]
    cum = np.cumsum(sizes)[:-1]
    flat = w[order_idx]
    blocks = np.split(flat, cum) if len(cum) else [flat]
    obs = abs(rho)

    # (a) block-permute the win outcomes across blockers
    perm_rhos = np.empty(B)
    for b in range(B):
        order = rng.permutation(len(keys))
        shuffled = np.concatenate([blocks[j] for j in order])
        w_perm = np.empty_like(w)
        w_perm[order_idx] = shuffled
        perm_rhos[b] = abs(stats.spearmanr(s, w_perm)[0])
    p_clustered = float((perm_rhos >= obs - 1e-12).mean())

    # (b) player-clustered bootstrap of rho (resample blockers)
    boot_rhos = np.empty(B)
    for b in range(B):
        j = rng.integers(0, len(keys), size=len(keys))
        rep_idx = np.concatenate([blockers[keys[jj]] for jj in j]).astype(np.int64)
        if len(np.unique(w[rep_idx])) < 2:
            boot_rhos[b] = np.nan
        else:
            boot_rhos[b] = stats.spearmanr(s[rep_idx], w[rep_idx])[0]
    ci_lo, ci_hi = _ci_boot(boot_rhos)

    base.update({"estimable": True, "reason": None, "p_clustered": _round(p_clustered),
                 "ci_lo": _round(ci_lo), "ci_hi": _round(ci_hi)})
    return base


def write_csv(players, out_dir):
    out_dir = Path(out_dir) if out_dir is not None else OUT
    path = out_dir / CSV_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["rank", "ranked", "year", "player_id_offense", "player", "n_reps",
                  "median_s", "mean_s", "n_censored", "win_rate"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for p in players:
            row = {"rank": p.get("rank"), "ranked": p.get("ranked"),
                   "year": p.get("year"),
                   "player_id_offense": p["player_id_offense"],
                   "player": p.get("player_label") or player_label(p["player_id_offense"]),
                   "n_reps": p["n_reps"],
                   "median_s": _round(p["median_s"]), "mean_s": _round(p["mean_s"]),
                   "n_censored": p["n_censored"], "win_rate": _round(p["win_rate"])}
            w.writerow(row)
    log(f"wrote {path} ({len(players)} rows)")
    return str(path)


def write_figure(players, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir) if out_dir is not None else OUT
    path = out_dir / FIG_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * max(len(players), 1) + 1.2)))
    if players:
        labels = [p.get("player_label") or player_label(p["player_id_offense"])
                  for p in players]
        vals = [p["median_s"] for p in players]
        y = np.arange(len(players))
        ax.barh(y, vals, color="tab:blue", alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("median time until beaten (s)")
        ax.set_title("Blockers ranked by median time until beaten (longer = better)")
    else:
        ax.text(0.5, 0.5, "no blockers with a body3d time-to-separation record (thin data)",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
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
    scouting["time_until_beaten"] = block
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
    _require_input("outcomes.parquet")
    _require_input("reps.parquet")
    block = compute_scouting()
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = None
    block["meta"]["git_commit"] = None if args.no_stamp else git_commit
    block["meta"]["generated_at_utc"] = (None if args.no_stamp else
                                         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    csv_path = write_csv(block["players"], OUT)
    fig_path = write_figure(block["players"], OUT)
    merge_numbers(block)
    log(f"coverage={block['coverage']}")
    log(f"spearman={block['spearman_time_vs_grade']}")
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB; "
        f"csv={csv_path} fig={fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
