#!/usr/bin/env python
"""Phase 5: evaluation (TASK.md step 5) -> numbers.json["evaluate"] + outputs/evaluation.md.

Outcome prediction without leakage (forward-filtered coupled-state posteriors up to
contact + 0.4 s) vs. the static Q1 contact baseline; transition-hypothesis tests
(conditional DL transition rates given the OL state, shuffle null, player-clustered
bootstrap, Holm); and the coupled-vs-uncoupled held-out log-likelihood gain with a
rep-level pairing-shuffle null.  No frame-level permutation p-values.

Reuses the single-chain (05) and coupled (06) numpy machinery by file-path import.
"""
import argparse
import importlib.util
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

try:
    import resource
except Exception:  # pragma: no cover - Windows
    resource = None

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SHRINE_RAW", str(Path.home() / "data" / "shrine")))
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42
N_SHUFFLES = 500
N_BOOT = 500
WINDOW_BINS = (0, 1, 2, 3)          # [contact, contact + 0.4 s): 100 ms bins 0..3
STATIC_OWN = ["trunk_lean", "knee", "hip", "elbow", "wrist_elev", "punch_asymmetry", "balance"]
STATIC_OPP = ["opp_trunk_lean", "opp_knee", "opp_hip", "opp_elbow", "opp_wrist_elev", "opp_balance"]
# The three pre-registered hypotheses: (ol_state, dl_state) -> "DL more likely to enter dl_state".
# Indices are CANONICAL (pinned) state identities, not raw EM indices:
#   OL (mean elbow angle desc):  0=extended punch, 1=neutral/engaged, 2=tight/coiled set.
#   DL (mean wrist elev desc):   0=high-hand active, 1=high-hand set/patient,
#                                2=low-hand counter, 3=low-hand loaded.
# The single-chain fits are reordered to this scheme in main() via f05.canonicalize_single.
HYPOTHESES = [
    {"id": "H1", "ol_state": 2, "dl_state": 2},   # tight/coiled set -> low-hand counter
    {"id": "H2", "ol_state": 0, "dl_state": 0},   # extended punch -> high-hand active
    {"id": "H3", "ol_state": 1, "dl_state": 1},   # neutral/engaged -> high-hand set/patient
]


def log(msg):
    print(f"[07] {msg}", flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str():
    rss = rss_mb()
    return "n/a" if rss is None else f"{rss:.0f}"


def load_f05():
    path = Path(__file__).resolve().parent / "05_single_hmm.py"
    spec = importlib.util.spec_from_file_location("f05_eval", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_f06():
    path = Path(__file__).resolve().parent / "06_chmm.py"
    spec = importlib.util.spec_from_file_location("f06_eval", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f05 = load_f05()
f06 = load_f06()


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


def _z(o, mean, std):
    return (o - mean) / np.maximum(std, 1e-6)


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


def _scoped_pid(year, pid):
    """Year-scoped player identity (TASK.md step 5; README "number + team + year").

    reps.parquet `player_id` is `{team}_{side}_{jersey}` (DATA_NOTES D13) and jersey numbers
    repeat between years (README), so the same string in two years is a DIFFERENT player.
    Scoping to (year, player_id) makes the cross-year leakage/merge rule correct.
    Returns None when pid is None.
    """
    if pid is None:
        return None
    return (year, pid)


# ----------------------------------------------------------------------------------
# Sequence assembly with metadata (clip/rep/year/period/player ids + bin_index)
# ----------------------------------------------------------------------------------
def build_joint_meta():
    """Returns (joint, population). joint is a list of dicts:
    {clip_id, rep_id, year, period, player_id_ol, player_id_dl, bin_index (T,), ol (T,D_OL),
     dl (T,D_DL)} -- OL and DL aligned on the shared bin_index grid."""
    apop = f05.load_population_module()
    clips = pq.read_table(ART / "clips.parquet").to_pandas()
    reps = pq.read_table(ART / "reps.parquet").to_pandas()
    clips, reps = apop.filter_population(clips, reps)
    population = apop.population_record(
        pq.read_table(ART / "clips.parquet").to_pandas(),
        pq.read_table(ART / "reps.parquet").to_pandas())
    feats = pq.read_table(ART / "features.parquet").to_pandas()
    a_ids = set(clips["clip_id"].astype(str))
    feats = feats[feats["clip_id"].astype(str).isin(a_ids)]
    rep_info = {}
    for _, r in reps.iterrows():
        rep_info[str(r["rep_id"])] = {
            "year": r["year"],
            "period": str(r["period"]),
            "player_id_offense": _as_str_or_none(r.get("player_id_offense")),
            "player_id_defense": _as_str_or_none(r.get("player_id_defense")),
        }
    joint = []
    for cid, g in feats.groupby("clip_id", sort=True):
        g = g.sort_values("bin_index")
        ol = g[g["role"] == "OL"].sort_values("bin_index")
        dl = g[g["role"] == "DL"].sort_values("bin_index")
        shared = np.intersect1d(ol["bin_index"].to_numpy(), dl["bin_index"].to_numpy())
        if shared.size < 2:
            continue
        ol = ol[ol["bin_index"].isin(shared)].sort_values("bin_index")
        dl = dl[dl["bin_index"].isin(shared)].sort_values("bin_index")
        rep_id = str(g["rep_id"].iloc[0])
        info = rep_info.get(rep_id, {})
        joint.append({
            "clip_id": str(cid),
            "rep_id": rep_id,
            "year": g["year"].iloc[0],
            "period": str(g["period"].iloc[0]),
            "player_id_ol": info.get("player_id_offense"),
            "player_id_dl": info.get("player_id_defense"),
            "bin_index": ol["bin_index"].to_numpy(),
            "ol": ol[f05.OL_FEATURES].to_numpy(dtype=np.float64),
            "dl": dl[f05.DL_FEATURES].to_numpy(dtype=np.float64),
        })
    return joint, population


# ----------------------------------------------------------------------------------
# Forward-only filter (no backward pass, no full-rep Viterbi)
# ----------------------------------------------------------------------------------
def forward_filter_joint(ol, dl, K_OL, K_DL, model):
    """Forward filter over joint states; returns (filt_ol (T,K_OL), filt_dl (T,K_DL),
    filt (T, K_OL*K_DL)). Strictly causal. Inputs are already z-scored."""
    S = K_OL * K_DL
    lt = f06._log_trans(model["T_OL"], model["T_DL"], K_OL, K_DL)
    log_start = np.log(model["start"] + f05.EPS)
    T = len(ol)
    le = np.empty((T, S))
    for z in range(K_OL):
        for w in range(K_DL):
            le[:, z * K_DL + w] = (
                f05.log_normal_diag(ol, model["mu_OL"][z], model["var_OL"][z])
                + f05.log_normal_diag(dl, model["mu_DL"][w], model["var_DL"][w]))
    alpha = np.empty((T, S))
    a = log_start + le[0]
    alpha[0] = a - f05.logsumexp(a)
    for t in range(1, T):
        a = f05.logsumexp(alpha[t - 1][:, None] + lt, axis=0) + le[t]
        alpha[t] = a - f05.logsumexp(a)
    filt = np.exp(alpha)
    filt4 = filt.reshape(T, K_OL, K_DL)
    return filt4.sum(axis=2), filt4.sum(axis=1), filt


def _off_diag_index(i, j, K):
    return i * (K - 1) + (j if j < i else j - 1)


def coupled_state_feature_names(K_OL, K_DL):
    names = [f"occ_ol_{z}" for z in range(K_OL)]
    names += [f"occ_dl_{w}" for w in range(K_DL)]
    names += [f"end_ol_{z}" for z in range(K_OL)]
    names += [f"end_dl_{w}" for w in range(K_DL)]
    for i in range(K_OL):
        for j in range(K_OL):
            if i != j:
                names.append(f"trans_ol_{i}_{j}")
    for i in range(K_DL):
        for j in range(K_DL):
            if i != j:
                names.append(f"trans_dl_{i}_{j}")
    return names


def coupled_state_features(ol, dl, bin_index, K_OL, K_DL, model, window_bins=WINDOW_BINS):
    """Per-clip forward-filtered coupled-state feature vector (no leakage). Inputs z-scored."""
    filt_ol, filt_dl, filt = forward_filter_joint(ol, dl, K_OL, K_DL, model)
    win_idx = np.where(np.isin(bin_index, window_bins))[0]
    if win_idx.size == 0:
        return None
    occ_ol = filt_ol[win_idx].mean(axis=0)
    occ_dl = filt_dl[win_idx].mean(axis=0)
    end_ol = filt_ol[win_idx[-1]]
    end_dl = filt_dl[win_idx[-1]]
    states = filt.argmax(axis=1)[win_idx]
    z_seq = states // K_DL
    w_seq = states % K_DL
    trans_ol = np.zeros(K_OL * (K_OL - 1))
    trans_dl = np.zeros(K_DL * (K_DL - 1))
    for i in range(1, len(win_idx)):
        z0, z1 = int(z_seq[i - 1]), int(z_seq[i])
        w0, w1 = int(w_seq[i - 1]), int(w_seq[i])
        if z0 != z1:
            trans_ol[_off_diag_index(z0, z1, K_OL)] += 1.0
        if w0 != w1:
            trans_dl[_off_diag_index(w0, w1, K_DL)] += 1.0
    return np.concatenate([occ_ol, occ_dl, end_ol, end_dl, trans_ol, trans_dl])


def _emit_matrix(obs, model):
    K = model["mu"].shape[0]
    le = np.empty((len(obs), K))
    for k in range(K):
        le[:, k] = f05.log_normal_diag(obs, model["mu"][k], model["var"][k])
    return le


def whole_rep_viterbi_features(ol, dl, bin_index, K_OL, K_DL, model_ol, model_dl,
                               window_bins=WINDOW_BINS):
    """Leaky diagnostic: Viterbi over the WHOLE rep, then the same window summary.

    Inputs z-scored. Uses the full sequence (future included) -> NOT a valid prediction."""
    ol_z = f05.viterbi(np.log(model_ol["start"] + f05.EPS), np.log(model_ol["T"] + f05.EPS),
                       _emit_matrix(ol, model_ol))
    dl_w = f05.viterbi(np.log(model_dl["start"] + f05.EPS), np.log(model_dl["T"] + f05.EPS),
                       _emit_matrix(dl, model_dl))
    win_idx = np.where(np.isin(bin_index, window_bins))[0]
    if win_idx.size == 0:
        return None
    z_seq = ol_z[win_idx]
    w_seq = dl_w[win_idx]
    occ_ol = _onehot_mean(z_seq, K_OL)
    occ_dl = _onehot_mean(w_seq, K_DL)
    end_ol = _onehot(z_seq[-1], K_OL)
    end_dl = _onehot(w_seq[-1], K_DL)
    trans_ol = np.zeros(K_OL * (K_OL - 1))
    trans_dl = np.zeros(K_DL * (K_DL - 1))
    for i in range(1, len(win_idx)):
        z0, z1 = int(z_seq[i - 1]), int(z_seq[i])
        w0, w1 = int(w_seq[i - 1]), int(w_seq[i])
        if z0 != z1:
            trans_ol[_off_diag_index(z0, z1, K_OL)] += 1.0
        if w0 != w1:
            trans_dl[_off_diag_index(w0, w1, K_DL)] += 1.0
    return np.concatenate([occ_ol, occ_dl, end_ol, end_dl, trans_ol, trans_dl])


def _onehot(s, K):
    v = np.zeros(K)
    v[int(s)] = 1.0
    return v


def _onehot_mean(s, K):
    v = np.zeros(K)
    for s_ in s:
        v[int(s_)] += 1.0
    return v / max(len(s), 1)


# ----------------------------------------------------------------------------------
# Static Q1 contact baseline (from q1_rows_n3d.parquet, time_bin 0)
# ----------------------------------------------------------------------------------
def build_static_baseline():
    """dict rep_id -> {static_ol (13,), static_dl (13,)} from the Q1 contact-time rows."""
    q1 = pq.read_table(ART / "q1_rows_n3d.parquet").to_pandas()
    q1 = q1[q1["time_bin"] == 0]
    out = {}
    for _, r in q1.iterrows():
        rep_id = str(r["rep_id"])
        row = out.setdefault(rep_id, {"static_ol": None, "static_dl": None})
        own = np.asarray([r[c] if not pd.isna(r[c]) else np.nan for c in STATIC_OWN], dtype=np.float64)
        opp = np.asarray([r[c] if not pd.isna(r[c]) else np.nan for c in STATIC_OPP], dtype=np.float64)
        feat = np.concatenate([own, opp])
        if str(r["role"]) == "OL":
            row["static_ol"] = feat
        else:
            row["static_dl"] = feat
    return out


# ----------------------------------------------------------------------------------
# Fold construction (leave-one-year-out with player-recurrence year merging)
# ----------------------------------------------------------------------------------
def build_folds(reps, cross_year_identity=False):
    """Group reps into leave-one-year-out folds (TASK.md step 5, line 76).

    Player identity is YEAR-SCOPED by default: reps.parquet `player_id` is
    `{team}_{side}_{jersey}` (DATA_NOTES D13) and jersey numbers repeat between years
    (README: "a player is a number plus team and year"), so the same string in two years is
    a DIFFERENT player. Leave-one-year-out therefore yields one fold per year and the
    player-disjoint assertion holds by construction; no cross-year merge is attempted.

    cross_year_identity=True treats `player_id` as a genuine cross-year roster id (used in
    tests to exercise the union-find merge rule): years sharing a player merge transitively.

    Returns (folds, report) where folds is a list of lists of rep_ids."""
    rep_year = {}
    rep_ol_player = {}
    rep_dl_player = {}
    for _, r in reps.iterrows():
        rid = str(r["rep_id"])
        rep_year[rid] = r["year"]
        rep_ol_player[rid] = _as_str_or_none(r.get("player_id_offense"))
        rep_dl_player[rid] = _as_str_or_none(r.get("player_id_defense"))
    years = sorted({y for y in rep_year.values()})
    parent = {y: y for y in years}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def merge_key(rid, pid):
        if pid is None:
            return None
        return pid if cross_year_identity else (rep_year[rid], pid)

    for pidset in (rep_ol_player, rep_dl_player):
        pid_years = {}
        for rid, y in rep_year.items():
            key = merge_key(rid, pidset.get(rid))
            if key is not None:
                pid_years.setdefault(key, set()).add(y)
        for ys in pid_years.values():
            ys = sorted(ys)
            for i in range(1, len(ys)):
                join(ys[0], ys[i])
    groups = defaultdict(list)
    for y in years:
        groups[find(y)].append(y)
    year_groups = [sorted(g) for g in groups.values()]
    folds = [[rid for rid, y in rep_year.items() if y in g] for g in year_groups]
    report = {
        "n_years": len(years),
        "year_groups": year_groups,
        "merged": [g for g in year_groups if len(g) > 1],
        "n_folds": len(year_groups),
        "identity": "cross_year_roster_id" if cross_year_identity else "year_scoped_jersey",
    }
    return folds, report


def assert_player_disjoint(folds, rep_year, rep_ol_player, rep_dl_player):
    """Per-fold player-disjointness with YEAR-SCOPED identity (TASK.md step 5, line 90).

    The same `player_id` string in two different years is a different player (jersey numbers
    repeat between years), so identity is `(year, player_id)`."""
    result = []
    for val_ids in folds:
        val = set(val_ids)
        train = {rid for f in folds if f is not val_ids for rid in f}
        ol_val = {_scoped_pid(rep_year.get(r), rep_ol_player.get(r)) for r in val}
        ol_train = {_scoped_pid(rep_year.get(r), rep_ol_player.get(r)) for r in train}
        dl_val = {_scoped_pid(rep_year.get(r), rep_dl_player.get(r)) for r in val}
        dl_train = {_scoped_pid(rep_year.get(r), rep_dl_player.get(r)) for r in train}
        ol_val.discard(None)
        ol_train.discard(None)
        dl_val.discard(None)
        dl_train.discard(None)
        result.append({
            "n_train_reps": len(train), "n_val_reps": len(val),
            "player_disjoint_ol": bool(ol_val.isdisjoint(ol_train)),
            "player_disjoint_dl": bool(dl_val.isdisjoint(dl_train)),
        })
    return result


def build_player_disjoint_folds(reps):
    """Within-year player-disjoint folds: GroupKFold grouped by year-scoped OL identity.

    Groups = `(year, player_id_offense)`; reps with no OL identity get a unique per-rep group
    so they are never merged.  n_splits = min(5, n_groups) so GroupKFold never raises on thin
    data (n_groups < 2 -> a single fold).  Returns (folds, report)."""
    from sklearn.model_selection import GroupKFold
    rep_ids = []
    group_labels = []
    group_keys = []
    seen = {}
    for _, r in reps.iterrows():
        rid = str(r["rep_id"])
        pid = _as_str_or_none(r.get("player_id_offense"))
        key = _scoped_pid(r["year"], pid) if pid is not None else ("__missing__", rid)
        if key not in seen:
            seen[key] = len(seen)
            group_keys.append(key)
        rep_ids.append(rid)
        group_labels.append(seen[key])
    n_groups = len(group_keys)
    if n_groups < 2:
        report = {"n_groups": n_groups, "n_folds": 1,
                  "groups": [str(g) for g in group_keys],
                  "note": "n_groups < 2 -> single fold (player-disjointness trivially holds)"}
        return [rep_ids], report
    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    X = np.arange(len(rep_ids))
    folds = [[rep_ids[i] for i in val_idx]
             for _, val_idx in gkf.split(X, groups=np.asarray(group_labels))]
    report = {"n_groups": n_groups, "n_folds": n_splits,
              "groups": [str(g) for g in group_keys]}
    return folds, report


def _date_str(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (datetime, date)):
        return v.strftime("%Y-%m-%d")
    s = str(v)
    return s[:10] if len(s) >= 10 else s


def build_leave_day_folds(reps):
    """One fold per distinct `date` (the YYYY-MM-DD of reps.date).  Returns (folds, report)."""
    day_reps = defaultdict(list)
    for _, r in reps.iterrows():
        day = _date_str(r.get("date"))
        day_reps[day if day is not None else "missing"].append(str(r["rep_id"]))
    days = sorted(day_reps.keys())
    folds = [day_reps[d] for d in days]
    report = {"n_days": len(days), "days": days}
    return folds, report


# ----------------------------------------------------------------------------------
# Single-chain smoothed posteriors -> conditional DL transition rates given OL state
# ----------------------------------------------------------------------------------
def single_chain_argmax(obs_list, model):
    """Argmax of each sequence's SMOTHED gamma (full forward-backward). Inputs z-scored."""
    out = []
    for o in obs_list:
        le = _emit_matrix(o, model)
        _, gamma, _ = f05.forward_backward(
            np.log(model["start"] + f05.EPS), np.log(model["T"] + f05.EPS), le)
        out.append(gamma.argmax(axis=1))
    return out


def conditional_dl_entry_rates(ol_states_by_clip, dl_states_by_clip, K_OL, K_DL):
    """P(DL next = w' | OL = z) from aligned argmax sequences.

    Returns (entry (K_OL,K_DL), trans (K_OL,K_DL,K_DL), n_obs (K_OL,))."""
    entry = np.zeros((K_OL, K_DL))
    trans = np.zeros((K_OL, K_DL, K_DL))
    n_obs = np.zeros(K_OL)
    for zs, ws in zip(ol_states_by_clip, dl_states_by_clip):
        T = min(len(zs), len(ws))
        for t in range(T - 1):
            z = int(zs[t])
            w = int(ws[t])
            wn = int(ws[t + 1])
            entry[z, wn] += 1.0
            trans[z, w, wn] += 1.0
            n_obs[z] += 1.0
    entry = entry / np.maximum(n_obs[:, None], 1e-9)
    denom = np.maximum(trans.sum(axis=2), 1e-9)
    trans = trans / denom[:, :, None]
    return entry, trans, n_obs


def marginal_dl_entry_rate(dl_states_by_clip, K_DL):
    n = np.zeros(K_DL)
    total = 0
    for ws in dl_states_by_clip:
        for t in range(len(ws) - 1):
            n[int(ws[t + 1])] += 1.0
            total += 1.0
    return n / max(total, 1)


# ----------------------------------------------------------------------------------
# Shuffle null (pair each OL sequence with a different rep's DL sequence)
# ----------------------------------------------------------------------------------
def shuffle_pairings(joint, rng):
    """List of (ol_clip, dl_clip) mismatched pairings, one per OL clip.

    Each OL clip is paired with a DL clip of a DIFFERENT rep, same period and year."""
    buckets = defaultdict(lambda: {"ol": [], "dl": []})
    for j in joint:
        buckets[(j["period"], j["year"])]["ol"].append(j)
        buckets[(j["period"], j["year"])]["dl"].append(j)
    pairs = []
    for key in buckets:
        ols = buckets[key]["ol"]
        dls = buckets[key]["dl"]
        if not ols or not dls:
            continue
        perm = rng.permutation(len(dls))
        for i, o in enumerate(ols):
            j = int(perm[i % len(dls)])
            d = dls[j]
            if d["rep_id"] == o["rep_id"] and len(dls) > 1:
                d = dls[(j + 1) % len(dls)]
            pairs.append((o, d))
    return pairs


def align_bins(ol_bins, dl_bins, ol_seq, dl_seq):
    """Align two sequences on shared bin_index; returns (ol_aligned, dl_aligned) or (None, None)."""
    common = np.intersect1d(np.asarray(ol_bins), np.asarray(dl_bins))
    if common.size < 2:
        return None, None
    oi = np.isin(np.asarray(ol_bins), common)
    di = np.isin(np.asarray(dl_bins), common)
    return np.asarray(ol_seq)[oi], np.asarray(dl_seq)[di]


def holm(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.empty(n)
    for rank, idx in enumerate(order):
        adjusted[idx] = min(1.0, p[idx] * (n - rank))
    running = 0.0
    for idx in order:
        running = max(running, adjusted[idx])
        adjusted[idx] = running
    return adjusted


# ----------------------------------------------------------------------------------
# Outcome-prediction models and metrics
# ----------------------------------------------------------------------------------
def _fit_predict(Xtr, ytr, Xva, model_name):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    imp = SimpleImputer(strategy="mean")
    Xtr = imp.fit_transform(Xtr)
    Xva = imp.transform(Xva)
    if model_name == "logistic":
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xva = sc.transform(Xva)
        # regularized (L2) logistic regression: L2 is the default in every sklearn version
        m = LogisticRegression(max_iter=2000)
    else:
        m = HistGradientBoostingClassifier(random_state=SEED)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)[:, 1], m


def _metrics(y, p):
    """(roc_auc, brier, log_loss); None where undefined (0 samples or a single outcome class).

    A degenerate fold (no samples, or a single outcome class) is reported as None instead of
    raising, per TASK.md step 5's "never fail arbitrarily" rule: a thin/empty fold is honest
    reporting, not a crash (sklearn raises "0 sample(s)" on empty input and "only one label" in
    log_loss on a single class)."""
    from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
    y = np.asarray(y)
    p = np.asarray(p)
    if y.size == 0:
        return None, None, None          # fold_degenerate (0 samples)
    if len(set(y.tolist())) < 2:
        return None, None, None          # single_class
    try:
        auc = float(roc_auc_score(y, p))
    except (ValueError, TypeError):
        auc = None
    try:
        brier = float(brier_score_loss(y, p))
    except (ValueError, TypeError):
        brier = None
    try:
        ll = float(log_loss(y, p))
    except (ValueError, TypeError):
        ll = None
    return auc, brier, ll


# ----------------------------------------------------------------------------------
# Pose-derived objective outcome (TASK.md step 2: "1-3 objective pose-based outcomes")
# ----------------------------------------------------------------------------------
def _pose_rep_labels(oc):
    """Clip-level objective outcomes -> rep-level pose labels (pure, testable).

    `oc` is a pandas DataFrame with `rep_id` and `rusher_passing_m` (the signed distance, in
    metres, of the rusher's (DL) pelvis past the blocker's (OL) pelvis plane along the rush
    axis at the window end, written by src/03_features.py; > 0 = passed). A rep may have more
    than one clip (EZ + EZ2); the signed distances are averaged and the rep is "rusher passed"
    iff the mean > 0 (the pass threshold), which matches the majority of the clip-level
    `rusher_passed` flags when clip distances are comparable.

    Returns (win_dl, win_ol, n_clips):
      win_dl[rep_id] = 1.0 if the rusher passed else 0.0  (DL win)
      win_ol[rep_id] = 1.0 - win_dl[rep_id]               (OL win = rusher did NOT pass)
    """
    win_dl, win_ol, n_clips = {}, {}, {}
    for rep_id, g in oc.groupby("rep_id", sort=True):
        v = pd.to_numeric(g["rusher_passing_m"], errors="coerce").to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        passed = float(np.mean(v) > 0.0)
        win_dl[str(rep_id)] = passed
        win_ol[str(rep_id)] = 1.0 - passed
        n_clips[str(rep_id)] = int(v.size)
    return win_dl, win_ol, n_clips


def _pose_bull_threshold(oc):
    """bull_threshold_m = q75(pooled |pair_displacement_m|) over all body3d clips.

    Analogous to the existing sep_threshold_m (q75 of pooled magnitude); used to define a
    bull rush as the rusher driving the blocker backwards at least this far without passing.
    Returns None when there are no finite displacement values."""
    v = pd.to_numeric(oc["pair_displacement_m"], errors="coerce").to_numpy(dtype=np.float64)
    v = np.abs(v[np.isfinite(v)])
    if v.size == 0:
        return None
    return float(np.percentile(v, 75))


def _pose_rep_labels_corrected(oc, bull_threshold_m):
    """Rep-level corrected pose labels: DL win = passed OR bull rush (pure, testable).

    passed = mean(rusher_passing_m) > 0; bull_rush = mean(pair_displacement_m) <
    -bull_threshold_m.  A bull rush that drives the blocker backwards WITHOUT the rusher
    passing is now correctly a DL win (previously it was wrongly an OL win).

    Returns (win_dl, win_ol, n_clips, bull, flipped):
      win_dl[rep_id]  = 1.0 if passed OR bull_rush else 0.0 (corrected DL win)
      win_ol[rep_id]  = 1.0 - win_dl[rep_id]
      n_clips[rep_id] = number of clips for the rep
      bull[rep_id]    = 1.0 if bull_rush else 0.0
      flipped[rep_id] = 1.0 if the OLD (passed-only) label was OL win but corrected is DL win
    """
    win_dl, win_ol, n_clips, bull, flipped = {}, {}, {}, {}, {}
    for rep_id, g in oc.groupby("rep_id", sort=True):
        p = pd.to_numeric(g["rusher_passing_m"], errors="coerce").to_numpy(dtype=np.float64)
        d = pd.to_numeric(g["pair_displacement_m"], errors="coerce").to_numpy(dtype=np.float64)
        p = p[np.isfinite(p)]
        d = d[np.isfinite(d)]
        if p.size == 0 and d.size == 0:
            continue
        passed = float(np.mean(p) > 0.0) if p.size else 0.0
        if bull_threshold_m is not None and d.size:
            is_bull = float(np.mean(d) < -bull_threshold_m)
        else:
            is_bull = 0.0
        corrected = float(passed > 0.0 or is_bull > 0.0)
        win_dl[str(rep_id)] = corrected
        win_ol[str(rep_id)] = 1.0 - corrected
        n_clips[str(rep_id)] = int(len(g))
        bull[str(rep_id)] = is_bull
        flipped[str(rep_id)] = float(passed == 0.0 and corrected == 1.0)
    return win_dl, win_ol, n_clips, bull, flipped


def build_pose_outcome_labels():
    """Corrected pose-derived objective binary outcome, read from artifacts/outcomes.parquet.

    03_features.py writes one row per body3d clip that has an anchor and a non-empty window,
    so this outcome is available for every clip that has body3d (across all years) once
    body3d_root is provided.  DL win = passed OR bull rush (see _pose_rep_labels_corrected).
    Returns (win_ol, win_dl, report).
    """
    path = ART / "outcomes.parquet"
    if not path.exists():
        return {}, {}, {"available": False,
                        "reason": f"missing {path} (run src/03_features.py with body3d_root set)"}
    oc = pq.read_table(path).to_pandas()
    oc["rep_id"] = oc["rep_id"].astype(str)
    bull_threshold_m = _pose_bull_threshold(oc)
    win_dl, win_ol, n_clips, bull, flipped = _pose_rep_labels_corrected(oc, bull_threshold_m)
    report = {
        "available": True,
        "source": str(path),
        "n_clips": int(len(oc)),
        "n_reps_with_pose_outcome": len(win_dl),
        "bull_threshold_m": _round(bull_threshold_m),
        "n_reps_bull_rush": int(sum(1 for v in bull.values() if v > 0.0)),
        "n_reps_flipped_ol_to_dl": int(sum(1 for v in flipped.values() if v > 0.0)),
        "definition": ("corrected pose outcome: DL win = rusher passed OR bull rush. "
                       "rusher_passed: the rusher's (DL) pelvis passed the blocker's (OL) "
                       "pelvis plane along the rush axis by the window end (mean "
                       "rusher_passing_m > 0). bull_rush: mean pair_displacement_m < "
                       "-bull_threshold_m (the rusher drove the blocker backwards at least the "
                       "q75 pooled |pair_displacement_m| without passing). rep-level = mean over "
                       "the rep's clips."),
        "labels": {"OL": "1 - (passed OR bull_rush)", "DL": "passed OR bull_rush"},
    }
    return win_ol, win_dl, report


def build_pose_grade_agreement(pose_win_dl, pose_win_ol, grade_win_ol, grade_win_dl):
    """Agreement between the corrected pose outcome and the analyst film grade.

    On reps that have BOTH a pose outcome and a film grade, `agreement_*` is the share where
    the binary pose winner matches the binary grade winner (DL: pose DL-win vs grade DL-win>0;
    OL: pose OL-win vs grade OL-win>0).  A degenerate pair (0 both-labelled reps, or a single
    class in either label) reports agreement=None and n=0 -- never a crash.

    Returns a dict with agreement_dl / n_both_dl / agreement_ol / n_both_ol / contingency_dl.
    """
    def _pair(pose_win, grade_win):
        both = [rid for rid in pose_win if grade_win.get(rid) is not None]
        n = len(both)
        contingency = None
        if n == 0:
            return None, 0, None
        pv = [1.0 if pose_win[rid] > 0.5 else 0.0 for rid in both]
        gv = [1.0 if grade_win[rid] > 0.0 else 0.0 for rid in both]
        contingency = {
            "pose_win_grade_win": int(sum(1 for p, g in zip(pv, gv) if p == 1 and g == 1)),
            "pose_win_grade_loss": int(sum(1 for p, g in zip(pv, gv) if p == 1 and g == 0)),
            "pose_loss_grade_win": int(sum(1 for p, g in zip(pv, gv) if p == 0 and g == 1)),
            "pose_loss_grade_loss": int(sum(1 for p, g in zip(pv, gv) if p == 0 and g == 0)),
        }
        if len(set(pv)) < 2 or len(set(gv)) < 2:
            return None, 0, contingency   # single-class -> not estimable
        agree = sum(1 for p, g in zip(pv, gv) if p == g)
        return round(agree / n, 6), n, contingency

    agreement_dl, n_both_dl, contingency_dl = _pair(pose_win_dl, grade_win_dl)
    agreement_ol, n_both_ol, _ = _pair(pose_win_ol, grade_win_ol)
    return {
        "agreement_dl": agreement_dl,
        "n_both_dl": n_both_dl,
        "agreement_ol": agreement_ol,
        "n_both_ol": n_both_ol,
        "contingency_dl": contingency_dl,
        "note": "corrected pose (passed OR bull rush) vs analyst film grade, on reps with both",
    }


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stamp", action="store_true")
    ap.add_argument("--outcome", choices=["pose", "charting"], default="pose",
                    help="deprecated/ignored: both outcomes are always computed (grades PRIMARY "
                         "via win_offense/win_defense (the analyst film grade); corrected pose "
                         "SECONDARY)")
    ap.add_argument("--n-shuffles", type=int, default=N_SHUFFLES)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    import time
    t0 = time.time()
    for p in (ART / "features.parquet", ART / "reps.parquet", ART / "clips.parquet",
              ART / "q1_rows_n3d.parquet"):
        if not p.exists():
            raise FileNotFoundError(f"missing {p} (set SHRINE_ARTIFACTS)")

    K_OL, K_DL = 3, 4
    num_path = OUT / "numbers.json"
    if num_path.exists():
        try:
            sh = json.loads(num_path.read_text(encoding="utf-8")).get("single_hmm") or {}
            K_OL = int(sh.get("chosen_K", {}).get("OL", 3))
            K_DL = int(sh.get("chosen_K", {}).get("DL", 4))
        except Exception:
            pass
    log(f"K_OL={K_OL} K_DL={K_DL} (forced by Conor; no K re-selection)")

    joint, population = build_joint_meta()
    log(f"population {population['id']}: {len(joint)} joint clip-sequences")

    reps = pq.read_table(ART / "reps.parquet").to_pandas()
    rep_ol_player = {}
    rep_dl_player = {}
    rep_year = {}
    charting_win_ol = {}
    charting_win_dl = {}
    for _, r in reps.iterrows():
        rid = str(r["rep_id"])
        rep_year[rid] = r["year"]
        rep_ol_player[rid] = _as_str_or_none(r.get("player_id_offense"))
        rep_dl_player[rid] = _as_str_or_none(r.get("player_id_defense"))
        charting_win_ol[rid] = _as_float_or_none(r.get("win_offense"))
        charting_win_dl[rid] = _as_float_or_none(r.get("win_defense"))

    # ---- outcome variables (both computed: grades PRIMARY, corrected pose SECONDARY) ----
    # charting = the analyst film grade (2026 only) -- PRIMARY (Conor: "go against the grades").
    # pose = corrected objective body3d-derived "passed OR bull rush" (spans all years) -- SECONDARY.
    if args.outcome != "pose":
        log(f"--outcome={args.outcome}: ignored; both outcomes are always computed "
            "(charting primary, pose secondary)")
    charting_years = sorted({rep_year[rid] for rid in charting_win_ol
                             if charting_win_ol.get(rid) is not None
                             or charting_win_dl.get(rid) is not None})
    n_lab_ol = int(sum(1 for v in charting_win_ol.values() if v is not None))
    n_lab_dl = int(sum(1 for v in charting_win_dl.values() if v is not None))
    pose_win_ol, pose_win_dl, pose_report = build_pose_outcome_labels()
    log(f"outcome=charting (PRIMARY): {n_lab_ol} OL / {n_lab_dl} DL labelled reps "
        f"(years {charting_years})")
    log(f"outcome=pose (SECONDARY): {pose_report.get('n_reps_with_pose_outcome', 0)} reps "
        f"({pose_report.get('n_clips', 0)} body3d clips; bull_threshold_m="
        f"{pose_report.get('bull_threshold_m')}; n_bull_rush="
        f"{pose_report.get('n_reps_bull_rush')}; n_flipped="
        f"{pose_report.get('n_reps_flipped_ol_to_dl')})")

    folds, fold_report = build_folds(reps)
    fold_disjoint = assert_player_disjoint(folds, rep_year, rep_ol_player, rep_dl_player)
    n_folds = len(folds)
    log(f"folds: n_years={fold_report['n_years']} n_folds={n_folds} "
        f"merged={fold_report['merged']}")

    # ---- descriptive single-chain fits (full data) + conditional transition rates ----
    ol_seqs = [j["ol"] for j in joint]
    dl_seqs = [j["dl"] for j in joint]
    ol_scaled, ol_mean, ol_std = f05.zscore(ol_seqs)
    dl_scaled, dl_mean, dl_std = f05.zscore(dl_seqs)
    sc_ol, _, _, _ = f05.fit_single_multi(ol_scaled, K_OL)
    sc_dl, _, _, _ = f05.fit_single_multi(dl_scaled, K_DL)
    # Pin the (otherwise unlabeled) state identity so the transition-hypothesis indices
    # are stable across runs / data states (the EM may emit postures in a different order).
    sc_ol, _perm_ol = f05.canonicalize_single(sc_ol, ol_mean, ol_std, "OL")
    sc_dl, _perm_dl = f05.canonicalize_single(sc_dl, dl_mean, dl_std, "DL")
    ol_argmax = single_chain_argmax(ol_scaled, sc_ol)
    dl_argmax = single_chain_argmax(dl_scaled, sc_dl)
    entry, trans, n_obs = conditional_dl_entry_rates(ol_argmax, dl_argmax, K_OL, K_DL)
    marg_entry = marginal_dl_entry_rate(dl_argmax, K_DL)

    # ---- coupled model + shuffle null ----
    rng = np.random.default_rng(SEED)
    n_shuffles = args.n_shuffles
    warm_ol = {"mu": sc_ol["mu"].copy(), "var": sc_ol["var"].copy()}
    warm_dl = {"mu": sc_dl["mu"].copy(), "var": sc_dl["var"].copy()}
    joint_scaled = list(zip(ol_scaled, dl_scaled))
    uncoupled_model = f06.fit_coupled(joint_scaled, K_OL, K_DL, coupling="uncoupled",
                                      warm_OL=warm_ol, warm_DL=warm_dl, rng=rng)
    uncoupled_ll = uncoupled_model["ll"]
    coupled_model = f06.fit_coupled(joint_scaled, K_OL, K_DL, coupling="coupled",
                                    warm_OL=warm_ol, warm_DL=warm_dl, rng=rng)
    observed_gain = coupled_model["ll"] - uncoupled_ll
    log(f"observed coupling gain (in-sample): {observed_gain:.6f}")

    hyp_null = {h["id"]: np.zeros(n_shuffles) for h in HYPOTHESES}
    gain_null = np.zeros(n_shuffles)
    for s in range(n_shuffles):
        pairs = shuffle_pairings(joint, rng)
        ol_st = []
        dl_st = []
        shuf_joint = []
        for o, d in pairs:
            o_arg = single_chain_argmax([_z(o["ol"], ol_mean, ol_std)], sc_ol)[0]
            d_arg = single_chain_argmax([_z(d["dl"], dl_mean, dl_std)], sc_dl)[0]
            oa, da = align_bins(o["bin_index"], d["bin_index"], o_arg, d_arg)
            if oa is None:
                continue
            ol_st.append(oa)
            dl_st.append(da)
            o_sc = _z(o["ol"], ol_mean, ol_std)
            d_sc = _z(d["dl"], dl_mean, dl_std)
            oa_sc, da_sc = align_bins(o["bin_index"], d["bin_index"], o_sc, d_sc)
            if oa_sc is not None:
                shuf_joint.append((oa_sc, da_sc))
        e_null, _, _ = conditional_dl_entry_rates(ol_st, dl_st, K_OL, K_DL)
        for h in HYPOTHESES:
            hyp_null[h["id"]][s] = e_null[h["ol_state"], h["dl_state"]]
        if shuf_joint:
            m_shuf = f06.fit_coupled(shuf_joint, K_OL, K_DL, coupling="coupled",
                                     warm_OL=warm_ol, warm_DL=warm_dl, rng=rng)
            gain_null[s] = m_shuf["ll"] - uncoupled_ll
        if (s + 1) % 100 == 0:
            log(f"shuffle {s + 1}/{n_shuffles}")

    hyp_results = []
    raw_p = []
    for h in HYPOTHESES:
        obs = float(entry[h["ol_state"], h["dl_state"]])
        p = float((hyp_null[h["id"]] >= obs - 1e-12).mean())
        raw_p.append(p)
        hyp_results.append({"id": h["id"], "ol_state": h["ol_state"],
                            "dl_state": h["dl_state"], "observed_rate": _round(obs),
                            "marginal_rate": _round(marg_entry[h["dl_state"]]),
                            "shuffle_null_p": _round(p), "n_shuffles": n_shuffles})
    holm_p = holm(raw_p)
    for i, h in enumerate(hyp_results):
        h["holm_adjusted_p"] = _round(holm_p[i])

    for h in hyp_results:
        h["ci_ol_clustered"], h["ci_dl_clustered"], h["ci_reported"] = \
            _bootstrap_rate(joint, ol_argmax, dl_argmax, h["ol_state"], h["dl_state"],
                            K_OL, K_DL, args.n_boot)

    gain_p = float((gain_null >= observed_gain - 1e-12).mean()) if n_shuffles > 0 else None
    gain_ci = _ci(gain_null) if n_shuffles > 0 else [None, None]

    # ---- outcome prediction (both outcomes: grades primary, corrected pose secondary) ----
    static = build_static_baseline()
    feat_names = coupled_state_feature_names(K_OL, K_DL)
    rep_coupled_full = _coupled_features_by_fold(joint, folds, K_OL, K_DL,
                                                 ol_mean, ol_std, dl_mean, dl_std,
                                                 prefit_coupled=coupled_model)
    rep_coupled = _coupled_features_by_fold(joint, folds, K_OL, K_DL,
                                            ol_mean, ol_std, dl_mean, dl_std,
                                            prefit_coupled=coupled_model if n_folds <= 1 else None)
    charting_metrics_in_sample = _run_outcome_prediction_in_sample(
        joint, static, rep_coupled_full, charting_win_ol, charting_win_dl, feat_names)
    charting_metrics_loyo, charting_fold_skips = _run_outcome_prediction(
        joint, static, rep_coupled, charting_win_ol, charting_win_dl, folds, n_folds, feat_names)
    pose_metrics_loyo, pose_fold_skips = _run_outcome_prediction(
        joint, static, rep_coupled, pose_win_ol, pose_win_dl, folds, n_folds, feat_names)

    # ---- within-2026 held-out grade schemes (grades are 2026-only, so LOYO degenerates) ----
    folds_pd, pd_report = build_player_disjoint_folds(reps)
    folds_ldo, ldo_report = build_leave_day_folds(reps)
    rep_coupled_pd = _coupled_features_by_fold(
        joint, folds_pd, K_OL, K_DL, ol_mean, ol_std, dl_mean, dl_std,
        prefit_coupled=coupled_model if len(folds_pd) <= 1 else None)
    rep_coupled_ldo = _coupled_features_by_fold(
        joint, folds_ldo, K_OL, K_DL, ol_mean, ol_std, dl_mean, dl_std,
        prefit_coupled=coupled_model if len(folds_ldo) <= 1 else None)
    charting_metrics_pd, charting_skips_pd = _run_outcome_prediction(
        joint, static, rep_coupled_pd, charting_win_ol, charting_win_dl, folds_pd,
        len(folds_pd), feat_names, fold_mode_label="player_disjoint")
    charting_metrics_ldo, charting_skips_ldo = _run_outcome_prediction(
        joint, static, rep_coupled_ldo, charting_win_ol, charting_win_dl, folds_ldo,
        len(folds_ldo), feat_names, fold_mode_label="leave_day_out")
    pose_grade_agreement = build_pose_grade_agreement(pose_win_dl, pose_win_ol,
                                                      charting_win_ol, charting_win_dl)
    pose_grade_agreement["bull_threshold_m"] = _round(pose_report.get("bull_threshold_m"))
    log(f"player_disjoint folds: n_groups={pd_report['n_groups']} n_folds={pd_report['n_folds']}")
    log(f"leave_day_out folds: n_days={ldo_report['n_days']}")

    pose_years = sorted({rep_year[rid] for rid in pose_win_ol if rid in rep_year})
    diagnostic = _viterbi_diagnostic(joint, pose_win_ol, pose_win_dl, sc_ol, sc_dl,
                                     ol_mean, ol_std, dl_mean, dl_std, K_OL, K_DL)

    qc_notes = _qc_checks(fold_disjoint, sc_ol, sc_dl, coupled_model, ol_argmax, dl_argmax)

    try:
        git_commit = __import__("subprocess").check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=__import__("subprocess").DEVNULL).strip()
    except Exception:
        git_commit = None
    block = {
        "meta": {"generated_by": "src/07_evaluate.py", "seed": SEED,
                  "git_commit": None if args.no_stamp else git_commit,
                  "generated_at_utc": None if args.no_stamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "K": {"OL": K_OL, "DL": K_DL},
        "folds": {"scheme": "leave_one_year_out", "n_years": fold_report["n_years"],
                  "n_folds": n_folds, "year_groups": fold_report["year_groups"],
                  "merged": fold_report["merged"], "per_fold": fold_disjoint,
                  "outcome_prediction_skips": pose_fold_skips,
                  "identity": fold_report["identity"],
                  "identity_note": "player_id is {team}_{side}_{jersey} (omits the year); jersey "
                                   "numbers repeat between years (README), so identity is year-scoped "
                                   "and years are player-disjoint by construction"},
        "outcome_prediction": {
            "outcome": "charting_primary_pose_secondary",
            "outcome_note": ("PRIMARY = the analyst film grade (2026 only; "
                             "Conor: 'just go against the grades'); SECONDARY = corrected "
                             "objective pose outcome (passed OR bull rush, all years)"),
            "pose_outcome": pose_report,
            "pose_grade_agreement": pose_grade_agreement,
            "outcomes": {
                "charting": {
                    "note": "PRIMARY: the analyst film grade.",
                    "label": {"OL": "win_offense", "DL": "win_defense"},
                    "coverage": {
                        "n_reps_label_ol": n_lab_ol,
                        "n_reps_label_dl": n_lab_dl,
                        "years": charting_years,
                        "note": "grades exist only in the year(s) listed; every other year has 0 labels",
                    },
                    "metrics_in_sample": charting_metrics_in_sample,
                    "metrics_loyo": charting_metrics_loyo,
                    "fold_skips_loyo": charting_fold_skips,
                    "metrics_player_disjoint": charting_metrics_pd,
                    "fold_skips_player_disjoint": charting_skips_pd,
                    "metrics_leave_day_out": charting_metrics_ldo,
                    "fold_skips_leave_day_out": charting_skips_ldo,
                },
                "pose": {
                    "note": "SECONDARY: corrected objective pose outcome (passed OR bull rush).",
                    "coverage": {"n_reps": len(pose_win_ol), "years": pose_years},
                    "metrics_loyo": pose_metrics_loyo,
                    "fold_skips_loyo": pose_fold_skips,
                },
            },
            "tasks": {"OL": {"label": "win_offense", "n_labelled": n_lab_ol},
                      "DL": {"label": "win_defense", "n_labelled": n_lab_dl}},
            "feature_sets": {"static": {"n_features": len(STATIC_OWN) + len(STATIC_OPP),
                                        "columns": STATIC_OWN + STATIC_OPP},
                             "coupled_state": {"n_features": len(feat_names),
                                               "columns": feat_names},
                             "combined": {"n_features": len(STATIC_OWN) + len(STATIC_OPP) + len(feat_names)}},
            "window_bins": list(WINDOW_BINS),
            "metrics": pose_metrics_loyo,
            "diagnostic_whole_rep_viterbi": {"included": True,
                                             "note": "leaky (whole rep incl. future); not a valid prediction",
                                             "metrics": diagnostic},
        },
        "transition_rates": {
            "conditional_DL_entry_given_OL": [[_round(entry[z, w]) for w in range(K_DL)]
                                              for z in range(K_OL)],
            "marginal_DL_entry": [_round(marg_entry[w]) for w in range(K_DL)],
            "n_obs_by_ol_state": [_round(n_obs[z]) for z in range(K_OL)],
            "hypotheses": hyp_results,
            "null_shuffles": n_shuffles,
        },
        "coupled_gain": {
            "observed_gain_in_sample": _round(observed_gain),
            "uncoupled_ll": _round(uncoupled_ll),
            "coupled_ll": _round(coupled_model["ll"]),
            "null": {"n_shuffles": n_shuffles, "p_value": _round(gain_p),
                     "null_95_range": [_round(gain_ci[0]), _round(gain_ci[1])]},
        },
        "qc_notes": qc_notes,
    }
    _merge_numbers(block)
    _write_report(block)
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


# ----------------------------------------------------------------------------------
# Outcome-prediction helpers
# ----------------------------------------------------------------------------------
def _coupled_features_by_fold(joint, folds, K_OL, K_DL, ol_mean, ol_std, dl_mean, dl_std,
                            prefit_coupled=None):
    """Per-rep coupled-state features; refits single-chain + coupled per training fold.

    When prefit_coupled is given (single fold / no held-out year), training = all reps and
    the already-fitted coupled model (z-scored by the passed scalers) is reused."""
    clip_by_rep = defaultdict(list)
    for j in joint:
        clip_by_rep[j["rep_id"]].append(j)
    rep_coupled = {}
    if prefit_coupled is not None:
        for j in joint:
            v = coupled_state_features(_z(j["ol"], ol_mean, ol_std), _z(j["dl"], dl_mean, dl_std),
                                       j["bin_index"], K_OL, K_DL, prefit_coupled)
            if v is not None:
                rep_coupled.setdefault(j["rep_id"], []).append(v)
        for rid, vs in rep_coupled.items():
            rep_coupled[rid] = np.mean(np.vstack(vs), axis=0)
        return rep_coupled
    rng = np.random.default_rng(SEED)
    for val_ids in folds:
        val_set = set(val_ids)
        tr_clips = [j for j in joint if j["rep_id"] not in val_set]
        if not tr_clips:
            continue
        tr_ol = [j["ol"] for j in tr_clips]
        tr_dl = [j["dl"] for j in tr_clips]
        ol_sc, om, osd = f05.zscore(tr_ol)
        dl_sc, dm, dsd = f05.zscore(tr_dl)
        w_ol, _, _, _ = f05.fit_single_multi(ol_sc, K_OL)
        w_dl, _, _, _ = f05.fit_single_multi(dl_sc, K_DL)
        cm = f06.fit_coupled(list(zip(ol_sc, dl_sc)), K_OL, K_DL, coupling="coupled",
                             warm_OL={"mu": w_ol["mu"].copy(), "var": w_ol["var"].copy()},
                             warm_DL={"mu": w_dl["mu"].copy(), "var": w_dl["var"].copy()},
                             rng=rng)
        for rid in val_ids:
            per_clip = []
            for j in clip_by_rep.get(rid, []):
                v = coupled_state_features(_z(j["ol"], om, osd), _z(j["dl"], dm, dsd),
                                           j["bin_index"], K_OL, K_DL, cm)
                if v is not None:
                    per_clip.append(v)
            if per_clip:
                rep_coupled[rid] = np.mean(np.vstack(per_clip), axis=0)
    return rep_coupled


def _outcome_feature_rows(joint, static, rep_coupled, role, fset, label_fn, fold_of,
                          reps_in_data):
    """Build (X_rows, y, fo) for one (role, feature_set): the shared feature-matrix builder."""
    X_rows, y, fo = [], [], []
    for rid in reps_in_data:
        lab = label_fn.get(rid)
        if lab is None:
            continue
        st = static.get(rid)
        cp = rep_coupled.get(rid)
        if fset == "static":
            v = st["static_ol"] if (role == "OL" and st) else (st["static_dl"] if st else None)
        elif fset == "coupled_state":
            v = cp
        else:
            s = (st["static_ol"] if (role == "OL" and st) else (st["static_dl"] if st else None))
            v = None if (s is None or cp is None) else np.concatenate([s, cp])
        if v is None or np.isnan(v).any():
            continue
        X_rows.append(v)
        y.append(lab)
        fo.append(fold_of.get(rid, -1))
    return X_rows, y, fo


def _run_outcome_prediction_in_sample(joint, static, rep_coupled, win_ol, win_dl, feat_names):
    """Fit logistic + HGB on ALL labelled reps and evaluate in-sample (descriptive).

    This is the primary "does the posture sequence predict the grade" number: no train/test
    split, so it is a descriptive in-sample fit, never an out-of-sample claim.  Degenerate
    inputs (0 labelled reps, or a single outcome class) are reported as not_estimable, never
    a crash."""
    metrics = []
    reps_in_data = sorted({j["rep_id"] for j in joint})
    fold_of = {rid: -1 for rid in reps_in_data}
    for role in ("OL", "DL"):
        label_fn = win_ol if role == "OL" else win_dl
        for fset in ("static", "coupled_state", "combined"):
            X_rows, y, _fo = _outcome_feature_rows(joint, static, rep_coupled, role, fset,
                                                   label_fn, fold_of, reps_in_data)
            if len(X_rows) == 0 or len(set(y)) < 2:
                for mn in ("logistic", "hgb"):
                    metrics.append({"role": role, "feature_set": fset, "model": mn,
                                    "roc_auc": None, "brier": None, "log_loss": None,
                                    "n": len(X_rows), "fold_mode": "not_estimable"})
                continue
            X = np.vstack(X_rows)
            y = np.asarray(y)
            for mn in ("logistic", "hgb"):
                proba, _ = _fit_predict(X, y, X, mn)
                auc, brier, ll = _metrics(y, proba)
                metrics.append({"role": role, "feature_set": fset, "model": mn,
                                "roc_auc": _round(auc), "brier": _round(brier),
                                "log_loss": _round(ll), "n": int(len(y)),
                                "fold_mode": "in_sample"})
    return metrics


def _run_outcome_prediction(joint, static, rep_coupled, win_ol, win_dl, folds, n_folds, feat_names,
                            fold_mode_label="leave_one_year_out"):
    """Nested leave-one-year-out outcome prediction; degenerate folds are skipped, never a crash.

    A held-out fold with 0 labelled samples, a single outcome class in the held-out set, or a
    single class in the training set is DEGENERATE: it is recorded in `fold_skips` (role x
    feature_set x fold, with the reason) and excluded from the pooled out-of-fold metric, per
    TASK.md step 5's "never fail arbitrarily" rule. Returns (metrics, fold_skips)."""
    metrics = []
    fold_skips = []
    reps_in_data = sorted({j["rep_id"] for j in joint})
    fold_of = {}
    for fi, fl in enumerate(folds):
        for rid in fl:
            fold_of[rid] = fi
    for role in ("OL", "DL"):
        label_fn = win_ol if role == "OL" else win_dl
        for fset in ("static", "coupled_state", "combined"):
            X_rows, y, fo = [], [], []
            for rid in reps_in_data:
                lab = label_fn.get(rid)
                if lab is None:
                    continue
                st = static.get(rid)
                cp = rep_coupled.get(rid)
                if fset == "static":
                    v = st["static_ol"] if (role == "OL" and st) else (st["static_dl"] if st else None)
                elif fset == "coupled_state":
                    v = cp
                else:
                    s = (st["static_ol"] if (role == "OL" and st) else (st["static_dl"] if st else None))
                    v = None if (s is None or cp is None) else np.concatenate([s, cp])
                if v is None or np.isnan(v).any():
                    continue
                X_rows.append(v)
                y.append(lab)
                fo.append(fold_of.get(rid, -1))
            if len(X_rows) == 0 or len(set(y)) < 2:
                for mn in ("logistic", "hgb"):
                    metrics.append({"role": role, "feature_set": fset, "model": mn,
                                    "roc_auc": None, "brier": None, "log_loss": None,
                                    "n": len(X_rows), "fold_mode": "not_estimable"})
                continue
            X = np.vstack(X_rows)
            y = np.asarray(y)
            fo = np.asarray(fo)
            fold_status = []   # (fi, n_val, reason, note); degenerate = skipped, not a crash
            if n_folds > 1:
                for fi in range(n_folds):
                    tr = fo != fi
                    va = fo == fi
                    n_val = int(va.sum())
                    if n_val == 0:
                        fold_status.append((fi, 0, "fold_degenerate", "0 held-out samples"))
                    elif len(set(y[tr])) < 2:
                        fold_status.append((fi, n_val, "fold_degenerate", "training set single class"))
                    elif len(set(y[va])) < 2:
                        fold_status.append((fi, n_val, "single_class", "held-out set single class"))
                    else:
                        fold_status.append((fi, n_val, "ok", ""))
                for fi, n_val, reason, note in fold_status:
                    if reason != "ok":
                        fold_skips.append({"role": role, "feature_set": fset,
                                           "fold": fi, "reason": reason, "note": note,
                                           "n_val": n_val})
            for mn in ("logistic", "hgb"):
                if n_folds <= 1:
                    proba, _ = _fit_predict(X, y, X, mn)
                    auc, brier, ll = _metrics(y, proba)
                    metrics.append({"role": role, "feature_set": fset, "model": mn,
                                    "roc_auc": _round(auc), "brier": _round(brier),
                                    "log_loss": _round(ll), "n": int(len(y)),
                                    "fold_mode": "in_sample_single_fold"})
                else:
                    preds = np.full(len(y), np.nan)
                    for fi, _n_val, reason, _note in fold_status:
                        if reason != "ok":
                            continue
                        tr = fo != fi
                        va = fo == fi
                        proba, _ = _fit_predict(X[tr], y[tr], X[va], mn)
                        preds[va] = proba
                    ok = ~np.isnan(preds)
                    if int(ok.sum()) == 0:
                        metrics.append({"role": role, "feature_set": fset, "model": mn,
                                        "roc_auc": None, "brier": None, "log_loss": None,
                                        "n": 0, "fold_mode": "all_folds_degenerate"})
                        continue
                    auc, brier, ll = _metrics(y[ok], preds[ok])
                    metrics.append({"role": role, "feature_set": fset, "model": mn,
                                    "roc_auc": _round(auc), "brier": _round(brier),
                                    "log_loss": _round(ll), "n": int(ok.sum()),
                                    "fold_mode": fold_mode_label})
    return metrics, fold_skips


def _viterbi_diagnostic(joint, win_ol, win_dl, sc_ol, sc_dl, ol_mean, ol_std, dl_mean, dl_std,
                        K_OL, K_DL):
    metrics = []
    for role in ("OL", "DL"):
        label_fn = win_ol if role == "OL" else win_dl
        per_rep = defaultdict(list)
        for j in joint:
            v = whole_rep_viterbi_features(_z(j["ol"], ol_mean, ol_std),
                                           _z(j["dl"], dl_mean, dl_std),
                                           j["bin_index"], K_OL, K_DL, sc_ol, sc_dl)
            if v is not None:
                per_rep[j["rep_id"]].append(v)
        feats = {rid: np.mean(np.vstack(vs), axis=0) for rid, vs in per_rep.items() if vs}
        X_rows, y = [], []
        for rid, v in feats.items():
            lab = label_fn.get(rid)
            if lab is None:
                continue
            X_rows.append(v)
            y.append(lab)
        if len(X_rows) == 0 or len(set(y)) < 2:
            metrics.append({"role": role, "model": "logistic", "roc_auc": None,
                            "brier": None, "log_loss": None, "n": len(X_rows)})
            continue
        X = np.vstack(X_rows)
        y = np.asarray(y)
        for mn in ("logistic", "hgb"):
            proba, _ = _fit_predict(X, y, X, mn)
            auc, brier, ll = _metrics(y, proba)
            metrics.append({"role": role, "model": mn, "roc_auc": _round(auc),
                            "brier": _round(brier), "log_loss": _round(ll), "n": int(len(y))})
    return metrics


# ----------------------------------------------------------------------------------
# Bootstrap + QC
# ----------------------------------------------------------------------------------
def _bootstrap_rate(joint, ol_argmax, dl_argmax, z_hyp, w_hyp, K_OL, K_DL, n_boot):
    ol_pid = [(j["year"], j["player_id_ol"]) for j in joint]
    dl_pid = [(j["year"], j["player_id_dl"]) for j in joint]
    rng = np.random.default_rng(SEED)

    def _compute(idx):
        e, _, _ = conditional_dl_entry_rates([ol_argmax[i] for i in idx],
                                             [dl_argmax[i] for i in idx], K_OL, K_DL)
        return e[z_hyp, w_hyp]

    def _cluster_boot(pids):
        clusters = defaultdict(list)
        for i, (year, p) in enumerate(pids):
            clusters[(year, p) if p is not None else (year, "__missing__", i)].append(i)
        keys = list(clusters.keys())
        vals = np.zeros(n_boot)
        for b in range(n_boot):
            idx = [i for k in rng.choice(len(keys), size=len(keys), replace=True)
                   for i in clusters[keys[k]]]
            vals[b] = _compute(idx) if idx else np.nan
        return vals

    ol_ci = _ci(_cluster_boot(ol_pid))
    dl_ci = _ci(_cluster_boot(dl_pid))
    wider = ol_ci if (ol_ci[1] - ol_ci[0]) >= (dl_ci[1] - dl_ci[0]) else dl_ci
    return [_round(ol_ci[0]), _round(ol_ci[1])], [_round(dl_ci[0]), _round(dl_ci[1])], \
           [_round(wider[0]), _round(wider[1])]


def _ci(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.nan, np.nan)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return (float(lo), float(hi))


def _qc_checks(fold_disjoint, sc_ol, sc_dl, coupled_model, ol_argmax, dl_argmax):
    notes = []
    for i, fd in enumerate(fold_disjoint):
        notes.append(f"fold {i}: n_train={fd['n_train_reps']} n_val={fd['n_val_reps']} "
                     f"disjoint_ol={fd['player_disjoint_ol']} disjoint_dl={fd['player_disjoint_dl']}")
    for name, model in (("OL single-chain", sc_ol), ("DL single-chain", sc_dl)):
        fin = bool(np.isfinite(model["mu"]).all() and np.isfinite(model["var"]).all()
                   and np.isfinite(model["T"]).all())
        rowsum = float(np.abs(model["T"].sum(axis=1) - 1.0).max())
        notes.append(f"{name}: finite={fin}; transition row-sum max dev={rowsum:.2e}")
    for name in ("T_OL", "T_DL"):
        T = coupled_model[name]
        rowsum = float(np.abs(T.sum(axis=-1) - 1.0).max())
        notes.append(f"coupled {name}: finite={bool(np.isfinite(T).all())}; "
                     f"row-sum max dev={rowsum:.2e}")
    for role, argmax, K in (("OL", ol_argmax, sc_ol["mu"].shape[0]),
                            ("DL", dl_argmax, sc_dl["mu"].shape[0])):
        lab = np.concatenate(argmax) if argmax else np.array([], dtype=int)
        shares = [float((lab == k).mean()) if lab.size else 0.0 for k in range(K)]
        notes.append(f"{role} state shares: {[_round(s) for s in shares]}")
    return notes


def _merge_numbers(block):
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
    new_obj["evaluate"] = block
    num_path.parent.mkdir(parents=True, exist_ok=True)
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")
    log(f"wrote {num_path}")


def _write_report(block):
    rep_path = OUT / "evaluation.md"
    lines = ["# Step 5 evaluation — Shrine Bowl (coupled-HMM)", "",
             f"- generated_by: {block['meta']['generated_by']}",
             f"- seed: {block['meta']['seed']}",
             f"- K: OL={block['K']['OL']}, DL={block['K']['DL']} (forced by Conor)",
             f"- folds: {block['folds']['n_folds']} fold(s) over {block['folds']['n_years']} year(s)"
             f" (merged: {block['folds']['merged']})",
             f"- fold identity: {block['folds'].get('identity')} — "
             f"{block['folds'].get('identity_note', '')}",
             f"- outcome: {block['outcome_prediction'].get('outcome')} "
             f"({block['outcome_prediction'].get('outcome_note', '')})",
             f"- window: bins {block['outcome_prediction']['window_bins']} (contact .. +0.4 s)", ""]

    def _metrics_table(metrics):
        header = ["| role | feature set | model | ROC-AUC | Brier | log-loss | n | fold mode |",
                  "|---|---|---|---|---|---|---|---|"]
        for m in metrics:
            header.append(f"| {m['role']} | {m['feature_set']} | {m['model']} | {m['roc_auc']} "
                          f"| {m['brier']} | {m['log_loss']} | {m['n']} | {m['fold_mode']} |")
        return header

    outcomes = block["outcome_prediction"].get("outcomes") or {}
    charting = outcomes.get("charting") or {}
    pose = outcomes.get("pose") or {}

    # fall back to the backward-compat top-level `metrics` when the outcomes block is absent
    legacy_metrics = block["outcome_prediction"].get("metrics") or []

    cov = charting.get("coverage") or {}
    lines += ["## Outcome prediction — grades (PRIMARY, the analyst film grade)", "",
              f"- coverage: OL {cov.get('n_reps_label_ol')} / DL {cov.get('n_reps_label_dl')} "
              f"labelled reps; years {cov.get('years')}",
              f"- note: {cov.get('note', '')}", "",
              "### In-sample (descriptive; fit on all labelled reps)", ""]
    lines += _metrics_table(charting.get("metrics_in_sample") or [])
    lines += ["", "### Leave-one-year-out (out-of-sample; degenerate folds reported, never a crash)", ""]
    lines += _metrics_table(charting.get("metrics_loyo") or [])
    n_skip = len(charting.get("fold_skips_loyo") or [])
    lines.append(f"- charting LOYO degenerate fold skips: {n_skip}")
    lines += ["", "### Player-disjoint (GroupKFold by year-scoped OL identity, within-year held-out)", ""]
    lines += _metrics_table(charting.get("metrics_player_disjoint") or [])
    n_skip_pd = len(charting.get("fold_skips_player_disjoint") or [])
    lines.append(f"- charting player-disjoint degenerate fold skips: {n_skip_pd}")
    lines += ["", "### Leave-day-out (one fold per date)", ""]
    lines += _metrics_table(charting.get("metrics_leave_day_out") or [])
    n_skip_ldo = len(charting.get("fold_skips_leave_day_out") or [])
    lines.append(f"- charting leave-day-out degenerate fold skips: {n_skip_ldo}")
    lines += ["", "## Outcome prediction — corrected pose (SECONDARY, passed OR bull rush, all years)", ""]
    pr = block["outcome_prediction"].get("pose_outcome") or {}
    lines.append(f"- pose outcome: {pr.get('n_reps_with_pose_outcome')} reps; "
                 f"bull_threshold_m={pr.get('bull_threshold_m')}; "
                 f"n_reps_bull_rush={pr.get('n_reps_bull_rush')}; "
                 f"n_reps_flipped_ol_to_dl={pr.get('n_reps_flipped_ol_to_dl')}")
    lines += ["", "### Leave-one-year-out (out-of-sample robustness)", ""]
    pose_metrics = pose.get("metrics_loyo") if pose else legacy_metrics
    lines += _metrics_table(pose_metrics or [])
    n_skip_pose = len(pose.get("fold_skips_loyo") or [])
    lines.append(f"- pose LOYO degenerate fold skips: {n_skip_pose}")

    pga = block["outcome_prediction"].get("pose_grade_agreement") or {}
    lines += ["", "## Pose<->grade agreement (corrected pose vs analyst film grade, on reps with both)", ""]
    lines.append(f"- DL: agreement={pga.get('agreement_dl')} (n_both={pga.get('n_both_dl')}); "
                 f"OL: agreement={pga.get('agreement_ol')} (n_both={pga.get('n_both_ol')})")

    lines += ["", "## Transition hypotheses (pre-registered in hypotheses.md)", "",
              "| id | OL state | DL state | observed | marginal | p (shuffle) | Holm p | CI (wider) |",
              "|---|---|---|---|---|---|---|---|"]
    for h in block["transition_rates"]["hypotheses"]:
        lines.append(f"| {h['id']} | {h['ol_state']} | {h['dl_state']} | {h['observed_rate']} "
                     f"| {h['marginal_rate']} | {h['shuffle_null_p']} | {h['holm_adjusted_p']} "
                     f"| {h['ci_reported']} |")
    cg = block["coupled_gain"]
    lines += ["", "## Coupled-vs-uncoupled log-likelihood gain", "",
              f"- observed gain (in-sample): {cg['observed_gain_in_sample']}",
              f"- null (rep-level pairing shuffle, n={cg['null']['n_shuffles']}): "
              f"p={cg['null']['p_value']}, null 95% range {cg['null']['null_95_range']}", "",
              "## QC notes", ""]
    for n in block["qc_notes"]:
        lines.append(f"- {n}")
    lines.append("")
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log(f"wrote {rep_path}")


if __name__ == "__main__":
    main()
