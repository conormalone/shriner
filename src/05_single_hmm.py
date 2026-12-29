#!/usr/bin/env python
"""Phase 4a: single-chain diagonal-Gaussian HMM per role (OL, DL).

Implements TASK.md step 4 (single-chain first). Custom numpy Baum-Welch (hmmlearn is
installed but not used: it cannot honour the sticky Dirichlet prior nor NaN marginalisation).
K in {3,4,5,6}, >=20 restarts per K, sticky Dirichlet transition prior, BW <=200 iters tol 1e-4.
K chosen on training years only (inner leave-one-year-out); one year -> one fold (reported).
"""
import argparse
import hashlib
import json
import os
import sys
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
RAW = Path(os.environ.get("SHRINE_RAW", str(Path.home() / "data" / "shrine")))
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42
K_RANGE = (3, 4, 5, 6)
N_RESTARTS = 20
N_ITER = 200
TOL = 1e-4
ALPHA = 0.5   # symmetric Dirichlet transition concentration (spec-silent, flagged)
KAPPA = 1.0   # sticky self-transition prior (spec-silent, flagged)
MIN_DWELL = 2.0
ARI_MIN = 0.6
VAR_FLOOR = 1e-6
EPS = 1e-300

OL_FEATURES = [
    "n3d_elbow_angle_left", "n3d_elbow_angle_right", "n3d_elbow_angvel_left",
    "n3d_elbow_angvel_right", "n3d_punch_asymmetry",
]
DL_FEATURES = [
    "n3d_wrist_elev_left", "n3d_wrist_elev_right", "n3d_elbow_angvel_left",
    "n3d_elbow_angvel_right", "n3d_wrist_speed",
]
ROLE_FEATURES = {"OL": OL_FEATURES, "DL": DL_FEATURES}


def log(msg):
    print(f"[05] {msg}", flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str():
    rss = rss_mb()
    if rss is None:
        return "n/a"
    return f"{rss:.0f}"


def logsumexp(a, axis=None):
    a = np.asarray(a, dtype=np.float64)
    if axis is None:
        m = a.max()
        m = m if np.isfinite(m) else 0.0
        return m + np.log(np.exp(a - m).sum() + EPS)
    m = a.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.log(np.exp(a - m).sum(axis=axis) + EPS) + m.squeeze(axis)


def log_normal_diag(x, mu, var):
    """Diagonal-Gaussian log density with NaN dims marginalized (skipped)."""
    var = np.maximum(var, 1e-8)
    z = x - mu
    lp = -0.5 * (np.log(2 * np.pi * var) + z * z / var)
    lp = np.where(~np.isnan(x), lp, 0.0)
    return lp.sum(axis=-1)


def forward_backward(log_start, log_trans, log_emiss):
    """Scaled forward-backward. Returns (loglike, gamma (T,S), xi (T-1,S,S))."""
    T, S = log_emiss.shape
    log_alpha = np.empty((T, S))
    scale = np.zeros(T)
    a = log_start + log_emiss[0]
    m = a.max(); a = a - m
    scale[0] = m + np.log(np.exp(a).sum() + EPS)
    log_alpha[0] = a
    for t in range(1, T):
        a = logsumexp(log_alpha[t - 1][:, None] + log_trans, axis=0) + log_emiss[t]
        m = a.max(); a = a - m
        scale[t] = m + np.log(np.exp(a).sum() + EPS)
        log_alpha[t] = a
    loglike = scale.sum()
    log_beta = np.zeros((T, S))
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(log_trans + (log_emiss[t + 1] + log_beta[t + 1])[None, :], axis=1)
    gamma = np.empty((T, S))
    for t in range(T):
        g = log_alpha[t] + log_beta[t]
        g = g - g.max()
        gamma[t] = np.exp(g); gamma[t] /= gamma[t].sum() + EPS
    xi = np.zeros((T - 1, S, S))
    for t in range(T - 1):
        x = log_alpha[t][:, None] + log_trans + (log_emiss[t + 1] + log_beta[t + 1])[None, :]
        x = x - x.max(); x = np.exp(x); x /= x.sum() + EPS
        xi[t] = x
    return loglike, gamma, xi


# ----------------------------------------------------------------------------------
# Batched (vectorized) EM primitives.  Numerically equivalent to the per-sequence
# implementations above (same scaling, same logsumexp, same two-pass M-step), but they
# run the forward-backward recursion over ALL sequences at once, removing the
# per-sequence / per-timestep Python-loop overhead that dominates the slow path.
# ----------------------------------------------------------------------------------

def _pad_sequences(obs_list):
    """Pad a list of (T,D) arrays to (N, T_max, D) with NaN.

    Returns (obs_pad, mask, lengths); mask[i, t] == 1.0 iff t < length[i].
    """
    n = len(obs_list)
    t_max = max(len(o) for o in obs_list)
    d = obs_list[0].shape[1]
    obs_pad = np.full((n, t_max, d), np.nan, dtype=np.float64)
    lengths = np.zeros(n, dtype=np.int64)
    for i, o in enumerate(obs_list):
        obs_pad[i, : len(o)] = o
        lengths[i] = len(o)
    mask = (np.arange(t_max)[None, :] < lengths[:, None]).astype(np.float64)
    return obs_pad, mask, lengths


def _emit_batch(obs_pad, mu, var):
    """Batched diagonal-Gaussian log density (N, T_max, K); NaN dims marginalized.

    Matches log_normal_diag exactly, evaluated for every sequence/state at once; padded
    positions (all-NaN rows) contribute 0.
    """
    var = np.maximum(var, 1e-8)
    z = obs_pad[:, :, None, :] - mu[None, None, :, :]
    lp = -0.5 * (np.log(2.0 * np.pi * var)[None, None, :, :] + z * z / var[None, None, :, :])
    lp = np.where(~np.isnan(obs_pad)[:, :, None, :], lp, 0.0)
    return lp.sum(axis=-1)


def _forward_backward_batch(log_start, log_trans, le, mask, need_xi=True):
    """Batched scaled forward-backward (seq x time x state).

    le: (N, T_max, S) log emissions (padded entries are 0).  mask: (N, T_max) float.
    Returns (total_ll, gamma (N,T_max,S), C (S,S), C0 (S)).  When need_xi is False the
    transition-count pass (xi) is skipped (the variance M-step only needs gamma).
    """
    n, t_max, s = le.shape
    alpha = np.empty((n, t_max, s), dtype=np.float64)
    scale = np.zeros((n, t_max), dtype=np.float64)
    a = log_start[None, :] + le[:, 0, :]
    m = a.max(axis=1, keepdims=True)
    a = a - m
    scale[:, 0] = (m[:, 0] + np.log(np.exp(a).sum(axis=1) + EPS)) * mask[:, 0]
    alpha[:, 0] = a * mask[:, 0, None]
    for t in range(1, t_max):
        a = logsumexp(alpha[:, t - 1, :, None] + log_trans[None, :, :], axis=1) + le[:, t, :]
        m = a.max(axis=1, keepdims=True)
        a = a - m
        scale[:, t] = (m[:, 0] + np.log(np.exp(a).sum(axis=1) + EPS)) * mask[:, t]
        alpha[:, t] = a * mask[:, t, None]
    total_ll = float(scale.sum())
    log_beta = np.zeros((n, t_max, s), dtype=np.float64)
    for t in range(t_max - 2, -1, -1):
        b = logsumexp(log_trans[None, :, :] + (le[:, t + 1, :] + log_beta[:, t + 1, :])[:, None, :], axis=2)
        log_beta[:, t] = b * mask[:, t, None]
    g = alpha + log_beta
    gm = g.max(axis=2, keepdims=True)
    g = np.exp(g - gm)
    g = g / (g.sum(axis=2, keepdims=True) + EPS)
    gamma = g * mask[:, :, None]
    c0 = gamma[:, 0, :].sum(axis=0)
    c = np.zeros((s, s), dtype=np.float64)
    if need_xi:
        trans_mask = mask[:, :-1] * mask[:, 1:]
        for t in range(t_max - 1):
            x = alpha[:, t, :, None] + log_trans[None, :, :] + (le[:, t + 1, :] + log_beta[:, t + 1, :])[:, None, :]
            xm = x.max(axis=(1, 2), keepdims=True)
            x = np.exp(x - xm)
            x = x / (x.sum(axis=(1, 2), keepdims=True) + EPS)
            x = x * trans_mask[:, t, None, None]
            c += x.sum(axis=0)
    return total_ll, gamma, c, c0


def log_likelihood(log_start, log_trans, log_emiss):
    """Scaled forward pass only; returns the sequence log-likelihood (sum of scale factors)."""
    T, S = log_emiss.shape
    scale = np.zeros(T)
    a = log_start + log_emiss[0]
    m = a.max(); a = a - m
    scale[0] = m + np.log(np.exp(a).sum() + EPS)
    log_alpha = a
    for t in range(1, T):
        a = logsumexp(log_alpha[:, None] + log_trans, axis=0) + log_emiss[t]
        m = a.max(); a = a - m
        scale[t] = m + np.log(np.exp(a).sum() + EPS)
        log_alpha = a
    return scale.sum()


def viterbi(log_start, log_trans, log_emiss):
    T, S = log_emiss.shape
    delta = np.empty((T, S)); psi = np.zeros((T, S), dtype=np.int64)
    delta[0] = log_start + log_emiss[0]
    for t in range(1, T):
        d = delta[t - 1][:, None] + log_trans
        psi[t] = d.argmax(axis=0)
        delta[t] = d[psi[t], np.arange(S)] + log_emiss[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def fit_single(obs_list, K, alpha=ALPHA, kappa=KAPPA, n_iter=N_ITER, tol=TOL, rng=None):
    """One Baum-Welch fit (single restart), vectorized across all sequences.

    Numerically equivalent to the previous per-sequence EM: identical scaling, identical
    two-pass M-step (variance recomputed with updated means), identical sticky Dirichlet
    transition update.  Only the loop structure is batched.
    """
    rng = rng or np.random.default_rng(SEED)
    D = obs_list[0].shape[1]
    allf = np.vstack(obs_list)
    n_fin = np.isfinite(allf).sum(axis=1)
    pickable = np.where(n_fin == D)[0]
    if len(pickable) < K:
        pickable = np.arange(len(allf))
    idx = rng.choice(pickable, size=K, replace=False)
    mu = allf[idx].astype(np.float64).copy()
    var = np.full((K, D), 1.0)
    T = np.full((K, K), 1.0 / K)
    start = np.full(K, 1.0 / K)

    obs_pad, mask, lengths = _pad_sequences(obs_list)
    total_len = max(int(lengths.sum()), 1)
    obs_clean = np.nan_to_num(obs_pad, nan=0.0)
    fin = ~np.isnan(obs_pad)

    prev = None
    for it in range(n_iter):
        log_start = np.log(start + EPS)
        log_trans = np.log(T + EPS)
        le = _emit_batch(obs_pad, mu, var)
        total_ll, gamma, C, C0 = _forward_backward_batch(log_start, log_trans, le, mask, need_xi=True)
        gcnt = gamma.sum(axis=(0, 1))
        gsum = np.einsum('ntk,ntd->kd', gamma, obs_clean)
        for k in range(K):
            if gcnt[k] > 1e-9:
                mu[k] = gsum[k] / gcnt[k]
        # variance pass: gamma-only forward-backward under the updated means
        le2 = _emit_batch(obs_pad, mu, var)
        _, gamma2, _, _ = _forward_backward_batch(log_start, log_trans, le2, mask, need_xi=False)
        diff = obs_clean[:, :, None, :] - mu[None, None, :, :]
        g2 = np.einsum('ntk,ntkd->kd', gamma2, np.where(fin[:, :, None, :], diff * diff, 0.0))
        var = np.maximum(g2 / np.maximum(gcnt, 1e-9)[:, None], VAR_FLOOR)
        T = C + alpha + kappa * np.eye(K)
        T = T / T.sum(axis=1, keepdims=True)
        start = (C0 + alpha) / (C0 + alpha).sum()
        cur = total_ll / total_len
        if prev is not None and abs(cur - prev) < tol:
            break
        prev = cur
    return {"mu": mu, "var": var, "T": T, "start": start, "ll": prev, "n_iter": it + 1}


def _n_workers():
    """Number of parallel workers: all cores minus one (TASK.md line 21)."""
    try:
        import os
        return max(1, (os.cpu_count() or 1) - 1)
    except Exception:  # pragma: no cover
        return 1


_mp_obs = None
_mp_K = None
_mp_n_iter = None


def _mp_fit_restart(r):
    """One restart, run in a forked worker (reads module-level state)."""
    rng = np.random.default_rng(SEED + 1000 * r + 17 * _mp_K)
    return fit_single(_mp_obs, _mp_K, n_iter=_mp_n_iter, rng=rng)


def _run_restarts(obs_list, K, n_restarts, n_iter):
    """Run n_restarts independent fits with deterministic per-restart seeds.

    Parallelised only for the real >=20-restart case on non-trivial data: forking a pool is
    not worth the COW memory cost when the data (or restart count) is small, and the fork
    can push a memory-heavy test process over its budget.
    """
    global _mp_obs, _mp_K, _mp_n_iter
    total_rows = sum(len(o) for o in obs_list)
    use_parallel = n_restarts >= 20 and total_rows >= 2000 and _n_workers() > 1
    if not use_parallel:
        return [fit_single(obs_list, K, n_iter=n_iter, rng=np.random.default_rng(SEED + 1000 * r + 17 * K))
                for r in range(n_restarts)]
    try:
        import multiprocessing as mp
        _mp_obs, _mp_K, _mp_n_iter = obs_list, K, n_iter
        ctx = mp.get_context("fork")
        with ctx.Pool(_n_workers()) as pool:
            return pool.map(_mp_fit_restart, range(n_restarts))
    except Exception:
        return [fit_single(obs_list, K, n_iter=n_iter, rng=np.random.default_rng(SEED + 1000 * r + 17 * K))
                for r in range(n_restarts)]


def fit_single_multi(obs_list, K, n_restarts=N_RESTARTS, n_iter=N_ITER):
    """Restarts (parallel); returns (best_model, fits, stability, mean_dwell)."""
    fits = _run_restarts(obs_list, K, n_restarts, n_iter)
    fits.sort(key=lambda m: m["ll"], reverse=True)
    best = fits[0]
    # stability: pairwise ARI of the top-3 restarts' Viterbi decodings
    from sklearn.metrics import adjusted_rand_score
    decodings = []
    for m in fits[:3]:
        labels = []
        for o in obs_list:
            le = np.empty((len(o), K))
            for k in range(K):
                le[:, k] = log_normal_diag(o, m["mu"][k], m["var"][k])
            path = viterbi(np.log(m["start"] + EPS), np.log(m["T"] + EPS), le)
            labels.append(path)
        decodings.append(np.concatenate(labels))
    aris = []
    for i in range(len(decodings)):
        for j in range(i + 1, len(decodings)):
            aris.append(adjusted_rand_score(decodings[i], decodings[j]))
    stability = float(np.mean(aris)) if aris else 0.0
    dwell = 1.0 / np.maximum(1.0 - np.diag(best["T"]), 1e-9)
    mean_dwell = float(np.mean(dwell))
    return best, fits, stability, mean_dwell


# ----------------------------------------------------------------------------------
# Sequence assembly
# ----------------------------------------------------------------------------------
def load_population_module():
    import importlib.util
    path = Path(__file__).resolve().parent / "analysis_population.py"
    spec = importlib.util.spec_from_file_location("analysis_population", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_sequences():
    """Returns (sequences_by_role, years_by_role, population, meta).

    sequences_by_role[role] = list of (T,D) arrays; years_by_role[role] is the parallel
    list of year labels (from features.year) so leave-one-year-out folds can be built.
    """
    apop = load_population_module()
    clips = pq.read_table(ART / "clips.parquet").to_pandas()
    reps = pq.read_table(ART / "reps.parquet").to_pandas()
    clips, reps = apop.filter_population(clips, reps)
    population = apop.population_record(
        pq.read_table(ART / "clips.parquet").to_pandas(),
        pq.read_table(ART / "reps.parquet").to_pandas())
    feats = pq.read_table(ART / "features.parquet").to_pandas()
    a_ids = set(clips["clip_id"].astype(str))
    feats = feats[feats["clip_id"].astype(str).isin(a_ids)]
    seqs = {"OL": [], "DL": []}
    years = {"OL": [], "DL": []}
    dropped = 0
    n_clips = 0
    for cid, g in feats.groupby("clip_id", sort=True):
        n_clips += 1
        g = g.sort_values("bin_index")
        year = g["year"].iloc[0]
        for role in ("OL", "DL"):
            sub = g[g["role"] == role].sort_values("bin_index")
            cols = ROLE_FEATURES[role]
            arr = sub[cols].to_numpy(dtype=np.float64)
            if arr.shape[0] < 2:
                dropped += 1
                continue
            seqs[role].append(arr)
            years[role].append(year)
    return seqs, years, population, {"n_clips": n_clips, "dropped_short": dropped}


def zscore(obs_list):
    """Fit mean/std scaler on all finite values; return (scaled_list, mean, std)."""
    allf = np.vstack(obs_list)
    mean = np.nanmean(allf, axis=0)
    std = np.nanstd(allf, axis=0)
    std = np.maximum(std, 1e-6)
    scaled = [(o - mean) / std for o in obs_list]
    return scaled, mean, std


def score_single(obs_list, model):
    """Per-observation log-likelihood of obs_list under a fitted single-chain model."""
    mu = model["mu"]; var = model["var"]; T = model["T"]; start = model["start"]
    log_start = np.log(start + EPS); log_trans = np.log(T + EPS)
    total_ll = 0.0; total_T = 0
    for o in obs_list:
        le = np.empty((len(o), mu.shape[0]))
        for k in range(mu.shape[0]):
            le[:, k] = log_normal_diag(o, mu[k], var[k])
        total_ll += log_likelihood(log_start, log_trans, le)
        total_T += len(o)
    return total_ll / max(total_T, 1)


# ----------------------------------------------------------------------------------
# Canonical state ordering (pin the otherwise-unlabeled EM state identity)
# ----------------------------------------------------------------------------------
# The HMM states are unlabeled: the EM may emit the same postures in a different order
# between runs (e.g. when more clips are added), so a raw index is not a stable identity
# (observed as an OL neutral/coiled label-switch).  These helpers re-order each fitted
# chain by a role-specific reference emission feature so that index 0 always names the
# same posture, and the transition-hypothesis (ol_state, dl_state) indices stay stable.
#
#   OL: mean elbow angle (deg, 180 = straight arm), descending -> index 0 = most-extended
#       arm ("extended punch"), ... last = most-flexed ("tight/coiled set").
#   DL: mean wrist elevation (normalized by own shoulder width, negative = below shoulder
#       mid), descending -> index 0 = highest hands; wrist speed breaks elevation ties.
OL_REF_FEATURES = ("n3d_elbow_angle_left", "n3d_elbow_angle_right")
DL_REF_FEATURES = ("n3d_wrist_elev_left", "n3d_wrist_elev_right")
DL_TIE_FEATURE = "n3d_wrist_speed"


def _raw_means(mu, scaler_mean, scaler_std):
    """Reconstruct raw-space emission means from z-scored means + per-feature scaler."""
    mu = np.asarray(mu, dtype=np.float64)
    mean = np.asarray(scaler_mean, dtype=np.float64)
    std = np.asarray(scaler_std, dtype=np.float64)
    return mu * std + mean


def canonical_state_permutation(mu, scaler_mean, scaler_std, role):
    """Deterministic state permutation pinning a fitted chain's state identity.

    Returns `perm` (int array) such that canonical state j is fitted state perm[j];
    i.e. reordered arrays are `x[perm]`.
    """
    mu_raw = _raw_means(mu, scaler_mean, scaler_std)
    K = mu_raw.shape[0]
    if role == "OL":
        cols = [ROLE_FEATURES["OL"].index(f) for f in OL_REF_FEATURES]
        ref = mu_raw[:, cols].mean(axis=1)              # mean elbow angle
        order = sorted(range(K), key=lambda k: -ref[k])  # most-extended = index 0
    elif role == "DL":
        elev = [ROLE_FEATURES["DL"].index(f) for f in DL_REF_FEATURES]
        speed = ROLE_FEATURES["DL"].index(DL_TIE_FEATURE)
        ref = mu_raw[:, elev].mean(axis=1)              # mean wrist elevation
        spd = mu_raw[:, speed]                          # wrist speed (tiebreak)
        order = sorted(range(K), key=lambda k: (-ref[k], -spd[k]))  # highest = index 0
    else:
        raise ValueError(f"unknown role {role!r}")
    return np.asarray(order, dtype=np.int64)


def reorder_single_model(model, perm):
    """Return a copy of a single-chain model with its states reordered by `perm`."""
    out = dict(model)
    out["mu"] = np.asarray(model["mu"])[perm].copy()
    out["var"] = np.asarray(model["var"])[perm].copy()
    out["T"] = np.asarray(model["T"])[np.ix_(perm, perm)].copy()
    out["start"] = np.asarray(model["start"])[perm].copy()
    return out


def canonicalize_single(model, scaler_mean, scaler_std, role):
    """Reorder a single-chain model into canonical state order; returns (model, perm)."""
    perm = canonical_state_permutation(model["mu"], scaler_mean, scaler_std, role)
    return reorder_single_model(model, perm), perm


def _decide_K(fits_by_k, ho, forced_k):
    """Pure K decision (TASK.md step 4). ho: K -> list of per-year held-out log-likelihoods.

    ho empty -> D12 one-year fallback.  Returns (chosen_K, fits_by_k, note).
    """
    fits = list(fits_by_k)
    n_years = len(ho[next(iter(ho))]) if ho else 0
    if forced_k is not None:
        chosen = forced_k
        note = f"K forced to {forced_k} via --k (overrides auto-selection)"
    elif ho:
        best_K = max(fits, key=lambda f: f["held_out_ll"])["K"]
        se_best = float(np.std(ho[best_K]) / np.sqrt(len(ho[best_K])))
        threshold = float(np.mean(ho[best_K])) - se_best
        within = [f["K"] for f in fits if float(np.mean(ho[f["K"]])) >= threshold]
        chosen = None
        for K in sorted(within):
            f = next(x for x in fits if x["K"] == K)
            if f["ari_stability"] >= ARI_MIN and f["mean_dwell"] >= MIN_DWELL:
                chosen = K
                break
        if chosen is None:
            chosen = sorted(within)[0]
        note = (f"leave-one-year-out ({n_years} folds): smallest K within 1 SE of best held-out "
                f"year ll (best K={best_K}), ARI>=0.6 and dwell>=2")
    else:
        chosen = None
        for f in fits:
            if f["ari_stability"] >= ARI_MIN and f["mean_dwell"] >= MIN_DWELL:
                chosen = f["K"]
                break
        if chosen is None:
            chosen = fits[0]["K"]
        note = "one year -> no held-out year (D12): smallest K with ari>=0.6 and dwell>=2"
    for f in fits:
        f["chosen"] = bool(f["K"] == chosen)
    return chosen, fits, note


def select_K(obs_list, years, k_range, forced_k=None, n_restarts=N_RESTARTS, n_iter=N_ITER):
    """Choose K for one role (TASK.md step 4 K selection).

    n_years == 1 -> D12 one-year fallback: smallest K with restart stability ARI >= 0.6
    and mean dwell >= 2 bins (full-data fits).  n_years >= 2 -> inner leave-one-year-out:
    for each K fit on the training years and score each left-out year; choose the smallest
    K whose mean held-out-year log-likelihood is within one standard error of the best,
    subject to ARI >= 0.6 and mean dwell >= 2 bins.  Returns (chosen_K, fits_by_k, note).
    """
    obs = list(obs_list)
    yrs = list(years)
    n_years = len(set(yrs))
    fits_by_k = []
    _ho = {}  # K -> list of per-year held-out per-observation log-likelihoods (unrounded)
    for K in k_range:
        best, fits, stability, mean_dwell = fit_single_multi(zscore(obs)[0], K, n_restarts=n_restarts, n_iter=n_iter)
        entry = {"K": K, "n_restarts": len(fits), "best_ll": round(best["ll"], 6),
                 "ari_stability": round(stability, 6), "mean_dwell": round(mean_dwell, 6),
                 "n_iter": best["n_iter"], "chosen": False}
        if n_years >= 2:
            per_year = []
            for y in sorted(set(yrs)):
                tr_idx = [i for i, yy in enumerate(yrs) if yy != y]
                ho_idx = [i for i, yy in enumerate(yrs) if yy == y]
                tr = [obs[i] for i in tr_idx]
                ho = [obs[i] for i in ho_idx]
                tr_scaled, tmean, tstd = zscore(tr)
                ho_scaled = [(o - tmean) / tstd for o in ho]
                m, _, _, _ = fit_single_multi(tr_scaled, K, n_restarts=n_restarts, n_iter=n_iter)
                per_year.append(score_single(ho_scaled, m))
            _ho[K] = per_year
            entry["held_out_ll"] = round(float(np.mean(per_year)), 6)
            entry["held_out_ll_per_year"] = [round(float(v), 6) for v in per_year]
            entry["held_out_ll_se"] = round(float(np.std(per_year) / np.sqrt(len(per_year))), 6)
        else:
            entry["held_out_ll"] = "not_estimable: one year"
        fits_by_k.append(entry)
        ho_repr = "not_estimable: one year" if isinstance(entry["held_out_ll"], str) else f"{entry['held_out_ll']:.4f}"
        log(f"K={K} best_ll={best['ll']:.4f} ari={stability:.3f} dwell={mean_dwell:.2f} held_out_ll={ho_repr}")

    return _decide_K(fits_by_k, _ho, forced_k)


def parse_forced_k(spec):
    """Parse --k: '4' -> {OL:4, DL:4}; 'OL=3,DL=4' -> {OL:3, DL:4}."""
    if spec is None:
        return None
    if "=" in spec:
        out = {}
        for part in spec.split(","):
            r, k = part.split("=")
            out[r.strip()] = int(k)
        return out
    return {"OL": int(spec), "DL": int(spec)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stamp", action="store_true")
    ap.add_argument("--k", type=str, default=None,
                    help="force K: 'N' for both roles, or 'OL=3,DL=4' per role (override auto-selection)")
    args = ap.parse_args()
    forced = parse_forced_k(args.k)
    t0 = __import__("time").time()
    log(f"start artifacts={ART} (SHRINE_ARTIFACTS={'set' if os.environ.get('SHRINE_ARTIFACTS') else 'default'})")
    for p in (ART / "features.parquet", ART / "reps.parquet", ART / "clips.parquet"):
        if not p.exists():
            raise FileNotFoundError(f"missing {p} (set SHRINE_ARTIFACTS)")
    seqs, years, population, meta = build_sequences()
    log(f"population {population['id']}: clips {population['n_clips_analysis']}/{population['n_clips_all']} "
        f"reps {population['n_reps_analysis']}/{population['n_reps_all']}; sequences OL={len(seqs['OL'])} DL={len(seqs['DL'])} "
        f"years OL={sorted(set(years['OL']))} DL={sorted(set(years['DL']))} "
        f"(dropped short {meta['dropped_short']})")
    try:
        git_commit = __import__("subprocess").check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=__import__("subprocess").DEVNULL).strip()
    except Exception:
        git_commit = None
    block = {
        "meta": {"generated_by": "src/05_single_hmm.py", "seed": SEED,
                  "git_commit": None if args.no_stamp else git_commit,
                  "generated_at_utc": None if args.no_stamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "emission_features": ROLE_FEATURES,
        "params": {"K_range": list(K_RANGE), "forced_K": forced, "n_restarts": N_RESTARTS, "n_iter": N_ITER, "tol": TOL,
                   "alpha": ALPHA, "kappa": KAPPA, "min_dwell": MIN_DWELL, "ari_min": ARI_MIN},
    }
    by_role = {}
    chosen = {}
    for role in ("OL", "DL"):
        obs_list = seqs[role]
        if len(obs_list) == 0:
            by_role[role] = {"reason": "no sequences"}
            continue
        mean, std = zscore(obs_list)[1:]
        forced_k = forced.get(role) if forced else None
        k_range = [forced_k] if forced_k is not None else list(K_RANGE)
        sel, fits_by_k, note = select_K(obs_list, years[role], k_range, forced_k=forced_k)
        chosen[role] = sel
        by_role[role] = {"scaler_mean": [round(x, 6) for x in mean], "scaler_std": [round(x, 6) for x in std],
                         "fits_by_K": fits_by_k, "chosen_K": sel,
                         "k_selection_note": note}
    block["chosen_K"] = chosen
    block["by_role"] = by_role
    # state dictionary (raw-space) for the chosen K
    rows = []
    for role in ("OL", "DL"):
        if role not in chosen or len(seqs[role]) == 0:
            continue
        K = chosen[role]
        scaled, mean, std = zscore(seqs[role])
        best, fits, stability, dwell = fit_single_multi(scaled, K)
        best, _perm = canonicalize_single(best, mean, std, role)  # pin state identity
        mu_raw = best["mu"] * std + mean
        var_raw = best["var"] * std * std
        # decode for share + dwell
        labels = []
        for o in scaled:
            le = np.empty((len(o), K))
            for k in range(K):
                le[:, k] = log_normal_diag(o, best["mu"][k], best["var"][k])
            labels.append(viterbi(np.log(best["start"] + EPS), np.log(best["T"] + EPS), le))
        lab = np.concatenate(labels)
        d = 1.0 / np.maximum(1.0 - np.diag(best["T"]), 1e-9)
        for k in range(K):
            r = {"role": role, "state": k, "share": round(float((lab == k).mean()), 6),
                 "mean_dwell_bins": round(float(d[k]), 6)}
            for j, col in enumerate(ROLE_FEATURES[role]):
                r[f"{col}_mean"] = round(float(mu_raw[k, j]), 6)
                r[f"{col}_std"] = round(float(np.sqrt(var_raw[k, j])), 6)
            rows.append(r)
    sd = pd.DataFrame(rows)
    sd_path = OUT / "state_dictionary.csv"
    sd.to_csv(sd_path, index=False, encoding="utf-8", lineterminator="\n")
    log(f"wrote {sd_path} ({len(sd)} rows)")
    # merge into numbers.json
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
    new_obj["population"] = population
    new_obj["single_hmm"] = block
    num_path.parent.mkdir(parents=True, exist_ok=True)
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    log(f"wrote {num_path}")
    log(f"done elapsed={__import__('time').time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()
