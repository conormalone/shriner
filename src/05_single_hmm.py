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
    """One Baum-Welch fit (single restart). obs_list: list of (T,D) arrays, NaN allowed."""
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
    prev = None
    for it in range(n_iter):
        total_ll = 0.0
        C = np.zeros((K, K)); C0 = np.zeros(K)
        gsum = np.zeros((K, D)); g2 = np.zeros((K, D)); gcnt = np.zeros(K)
        for o in obs_list:
            le = np.empty((len(o), K))
            for k in range(K):
                le[:, k] = log_normal_diag(o, mu[k], var[k])
            ll, gamma, xi = forward_backward(np.log(start + EPS), np.log(T + EPS), le)
            total_ll += ll
            C += xi.sum(axis=0); C0 += gamma[0]; gcnt += gamma.sum(axis=0)
            fin = ~np.isnan(o)
            for k in range(K):
                w = gamma[:, k][:, None]
                gsum[k] += np.where(fin, w * np.nan_to_num(o, nan=0.0), 0.0).sum(axis=0)
        for k in range(K):
            if gcnt[k] > 1e-9:
                mu[k] = gsum[k] / gcnt[k]
        for o in obs_list:
            le = np.empty((len(o), K))
            for k in range(K):
                le[:, k] = log_normal_diag(o, mu[k], var[k])
            ll, gamma, xi = forward_backward(np.log(start + EPS), np.log(T + EPS), le)
            fin = ~np.isnan(o)
            for k in range(K):
                w = gamma[:, k][:, None]
                diff = np.nan_to_num(o, nan=0.0) - mu[k]
                g2[k] += np.where(fin, w * diff * diff, 0.0).sum(axis=0)
        for k in range(K):
            var[k] = np.maximum(g2[k] / max(gcnt[k], 1e-9), VAR_FLOOR)
        for k in range(K):
            row = C[k] + alpha + kappa * np.eye(K)[k]
            T[k] = row / row.sum()
        start = (C0 + alpha) / (C0 + alpha).sum()
        cur = total_ll / max(sum(len(o) for o in obs_list), 1)
        if prev is not None and abs(cur - prev) < tol:
            break
        prev = cur
    return {"mu": mu, "var": var, "T": T, "start": start, "ll": prev, "n_iter": it + 1}


def fit_single_multi(obs_list, K, n_restarts=N_RESTARTS, n_iter=N_ITER):
    """Restarts; returns (best_model, fits, stability, mean_dwell)."""
    fits = []
    for r in range(n_restarts):
        rng = np.random.default_rng(SEED + 1000 * r + 17 * K)
        m = fit_single(obs_list, K, n_iter=n_iter, rng=rng)
        fits.append(m)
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
