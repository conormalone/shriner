#!/usr/bin/env python
"""Phase 4b: coupled HMM (custom numpy EM) + planted-coupling recovery + model comparison.

TASK.md step 4 (coupled model). Joint state (z,w), K_OL x K_DL <= 36; factorized diagonal-
Gaussian emissions; transitions P(z',w'|z,w) = T_OL[z,w->z'] * T_DL[w,z->w']; E-step
forward-backward over joint states; M-step with Dirichlet alpha=0.5 + sticky self-transition.
"""
import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import resource
except Exception:
    resource = None

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SHRINE_RAW", str(Path.home() / "data" / "shrine")))
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42
N_ITER = 200
TOL = 1e-4
ALPHA = 0.5
KAPPA = 1.0
MAX_JOINT = 36
EPS = 1e-300


def log(msg):
    print(f"[06] {msg}", flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str():
    rss = rss_mb()
    if rss is None:
        return "n/a"
    return f"{rss:.0f}"


def load_f05():
    path = Path(__file__).resolve().parent / "05_single_hmm.py"
    spec = importlib.util.spec_from_file_location("f05", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f05 = load_f05()


def simulate_coupled(K_OL, K_DL, T_OL, T_DL, mu_OL, var_OL, mu_DL, var_DL, start_OL, start_DL,
                     n_seq=40, length=80, nan_frac=0.02, rng=None):
    """Plant a coupling tensor (T_DL depends on the OL state z) and draw sequences."""
    rng = rng or np.random.default_rng(SEED)
    seqs = []
    for _ in range(n_seq):
        z = int(rng.choice(K_OL, p=start_OL))
        w = int(rng.choice(K_DL, p=start_DL))
        ol = np.empty((length, mu_OL.shape[1]))
        dl = np.empty((length, mu_DL.shape[1]))
        for t in range(length):
            ol[t] = rng.normal(mu_OL[z], np.sqrt(var_OL[z]))
            dl[t] = rng.normal(mu_DL[w], np.sqrt(var_DL[w]))
            z, w = int(rng.choice(K_OL, p=T_OL[z])), int(rng.choice(K_DL, p=T_DL[w, z]))
        if nan_frac > 0:
            ol[rng.random(ol.shape) < nan_frac] = np.nan
            dl[rng.random(dl.shape) < nan_frac] = np.nan
        seqs.append((ol, dl))
    return seqs


def _log_trans(T_OL, T_DL, K_OL, K_DL):
    """Build joint (S x S) log transition from T_OL[z,w,z'] and T_DL[w,z,w']."""
    S = K_OL * K_DL
    lto = np.log(T_OL + EPS); ltd = np.log(T_DL + EPS)
    lt = np.empty((S, S))
    for z in range(K_OL):
        for w in range(K_DL):
            s = z * K_DL + w
            for zp in range(K_OL):
                for wp in range(K_DL):
                    lt[s, zp * K_DL + wp] = lto[z, w, zp] + ltd[w, z, wp]
    return lt


def fit_coupled(seqs, K_OL, K_DL, coupling="coupled", alpha=ALPHA, kappa=KAPPA,
                n_iter=N_ITER, tol=TOL, warm_OL=None, warm_DL=None, rng=None, track_ll=False):
    """Coupled / one-way / uncoupled EM (differ only in the transition parameterisation).
    warm_OL/warm_DL: dict(mu, var) from the single-chain fit (warm-start)."""
    rng = rng or np.random.default_rng(SEED)
    D_OL = seqs[0][0].shape[1]; D_DL = seqs[0][1].shape[1]
    S = K_OL * K_DL
    if warm_OL is not None:
        mu_OL = warm_OL["mu"].copy(); var_OL = np.maximum(warm_OL["var"], 1e-6)
    else:
        allol = np.vstack([o for o, _ in seqs])
        idx = rng.choice(len(allol), K_OL, replace=False)
        mu_OL = allol[idx].copy(); var_OL = np.ones((K_OL, D_OL))
    if warm_DL is not None:
        mu_DL = warm_DL["mu"].copy(); var_DL = np.maximum(warm_DL["var"], 1e-6)
    else:
        alldl = np.vstack([d for _, d in seqs])
        idx = rng.choice(len(alldl), K_DL, replace=False)
        mu_DL = alldl[idx].copy(); var_DL = np.ones((K_DL, D_DL))
    # init transitions uncoupled
    T_OL = np.full((K_OL, K_DL, K_OL), 1.0 / K_OL)
    T_DL = np.full((K_DL, K_OL, K_DL), 1.0 / K_DL)
    start = np.full(S, 1.0 / S)
    prev = None
    lls = []
    for it in range(n_iter):
        lt = _log_trans(T_OL, T_DL, K_OL, K_DL)
        total_ll = 0.0
        C = np.zeros((S, S)); C0 = np.zeros(S)
        g_ol = np.zeros((K_OL, D_OL)); c_ol = np.zeros(K_OL)
        g_dl = np.zeros((K_DL, D_DL)); c_dl = np.zeros(K_DL)
        for ol, dl in seqs:
            le = np.empty((len(ol), S))
            for z in range(K_OL):
                for w in range(K_DL):
                    le[:, z * K_DL + w] = f05.log_normal_diag(ol, mu_OL[z], var_OL[z]) + f05.log_normal_diag(dl, mu_DL[w], var_DL[w])
            ll, gamma, xi = f05.forward_backward(np.log(start + EPS), lt, le)
            total_ll += ll
            C += xi.sum(axis=0); C0 += gamma[0]
            fin_ol = ~np.isnan(ol); fin_dl = ~np.isnan(dl)
            for z in range(K_OL):
                gz = gamma[:, z * K_DL:(z + 1) * K_DL].sum(axis=1)
                c_ol[z] += gz.sum()
                g_ol[z] += np.where(fin_ol, gz[:, None] * np.nan_to_num(ol, nan=0.0), 0.0).sum(axis=0)
            for w in range(K_DL):
                gw = gamma[:, w::K_DL].sum(axis=1)
                c_dl[w] += gw.sum()
                g_dl[w] += np.where(fin_dl, gw[:, None] * np.nan_to_num(dl, nan=0.0), 0.0).sum(axis=0)
        C4 = C.reshape(K_OL, K_DL, K_OL, K_DL)  # [z,w,z',w']
        # transitions per coupling mode
        if coupling in ("coupled", "one_way_ol_on_dl"):
            C_OL = C4.sum(axis=3)  # [z,w,z']
        else:
            C_OL = C4.sum(axis=(1, 3))  # [z,z'] (sum over w,w')
        if coupling in ("coupled", "one_way_dl_on_ol"):
            C_DL = C4.sum(axis=2).transpose(1, 0, 2)  # [w,z,w']
        else:
            C_DL = C4.sum(axis=(0, 2))  # [w,w'] (sum over z,z')
        if coupling in ("coupled", "one_way_ol_on_dl"):
            for z in range(K_OL):
                for w in range(K_DL):
                    row = C_OL[z, w] + alpha + kappa * np.eye(K_OL)[z]
                    T_OL[z, w] = row / row.sum()
        else:
            for z in range(K_OL):
                row = C_OL[z] + alpha + kappa * np.eye(K_OL)[z]
                T_OL[z, :, :] = (row / row.sum())[None, :]
        if coupling in ("coupled", "one_way_dl_on_ol"):
            for w in range(K_DL):
                for z in range(K_OL):
                    row = C_DL[w, z] + alpha + kappa * np.eye(K_DL)[w]
                    T_DL[w, z] = row / row.sum()
        else:
            for w in range(K_DL):
                row = C_DL[w] + alpha + kappa * np.eye(K_DL)[w]
                T_DL[w, :, :] = (row / row.sum())[None, :]
        for z in range(K_OL):
            mu_OL[z] = g_ol[z] / max(c_ol[z], 1e-9)
        for w in range(K_DL):
            mu_DL[w] = g_dl[w] / max(c_dl[w], 1e-9)
        # variances (recompute with updated means)
        g2_ol = np.zeros((K_OL, D_OL)); g2_dl = np.zeros((K_DL, D_DL))
        for ol, dl in seqs:
            le = np.empty((len(ol), S))
            for z in range(K_OL):
                for w in range(K_DL):
                    le[:, z * K_DL + w] = f05.log_normal_diag(ol, mu_OL[z], var_OL[z]) + f05.log_normal_diag(dl, mu_DL[w], var_DL[w])
            ll, gamma, xi = f05.forward_backward(np.log(start + EPS), lt, le)
            fin_ol = ~np.isnan(ol); fin_dl = ~np.isnan(dl)
            for z in range(K_OL):
                gz = gamma[:, z * K_DL:(z + 1) * K_DL].sum(axis=1)
                d = np.nan_to_num(ol, nan=0.0) - mu_OL[z]
                g2_ol[z] += np.where(fin_ol, gz[:, None] * d * d, 0.0).sum(axis=0)
            for w in range(K_DL):
                gw = gamma[:, w::K_DL].sum(axis=1)
                d = np.nan_to_num(dl, nan=0.0) - mu_DL[w]
                g2_dl[w] += np.where(fin_dl, gw[:, None] * d * d, 0.0).sum(axis=0)
        for z in range(K_OL):
            var_OL[z] = np.maximum(g2_ol[z] / max(c_ol[z], 1e-9), 1e-6)
        for w in range(K_DL):
            var_DL[w] = np.maximum(g2_dl[w] / max(c_dl[w], 1e-9), 1e-6)
        start = (C0 + alpha) / (C0 + alpha).sum()
        cur = total_ll / max(sum(len(o) for o, _ in seqs), 1)
        lls.append(cur)
        if prev is not None and abs(cur - prev) < tol:
            break
        prev = cur
    out = {"mu_OL": mu_OL, "var_OL": var_OL, "mu_DL": mu_DL, "var_DL": var_DL,
           "T_OL": T_OL, "T_DL": T_DL, "start": start, "ll": prev, "n_iter": it + 1}
    if track_ll:
        out["ll_history"] = lls
    return out


def score_coupled(seqs, K_OL, K_DL, model):
    """Per-observation held-out log-likelihood of joint sequences under a fitted model."""
    S = K_OL * K_DL
    lt = _log_trans(model["T_OL"], model["T_DL"], K_OL, K_DL)
    log_start = np.log(model["start"] + EPS)
    total_ll = 0.0; total_T = 0
    for ol, dl in seqs:
        le = np.empty((len(ol), S))
        for z in range(K_OL):
            for w in range(K_DL):
                le[:, z * K_DL + w] = (f05.log_normal_diag(ol, model["mu_OL"][z], model["var_OL"][z])
                                       + f05.log_normal_diag(dl, model["mu_DL"][w], model["var_DL"][w]))
        total_ll += f05.log_likelihood(log_start, lt, le)
        total_T += len(ol)
    return total_ll / max(total_T, 1)


def build_joint_sequences():
    """Joint (OL, DL) sequences aligned by clip, with year labels.

    Returns (joint, years, population): joint is a list of (ol, dl) arrays and years the
    parallel list of year labels (from features.year), for leave-one-year-out folds.
    """
    import pyarrow.parquet as pq
    import pandas as pd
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
    joint = []
    years = []
    for cid, g in feats.groupby("clip_id", sort=True):
        g = g.sort_values("bin_index")
        ol = g[g["role"] == "OL"].sort_values("bin_index")[f05.OL_FEATURES].to_numpy(dtype=np.float64)
        dl = g[g["role"] == "DL"].sort_values("bin_index")[f05.DL_FEATURES].to_numpy(dtype=np.float64)
        n = min(len(ol), len(dl))
        if n >= 2:
            joint.append((ol[:n], dl[:n]))
            years.append(g["year"].iloc[0])
    return joint, years, population


def run_comparison(joint, years, K_OL, K_DL, n_restarts=f05.N_RESTARTS, n_iter=N_ITER):
    """Four-model comparison: uncoupled / one-way (DL on OL) / one-way reverse / fully coupled.

    Multi-year: leave-one-year-out (held-out year) -- fit each model on the training years
    and score the left-out year; the reported score is the mean held-out-year per-observation
    log-likelihood.  One year: in-sample, descriptive (D12).  Returns (comparison, note,
    coupling_claim).
    """
    couplings = ("uncoupled", "one_way_dl_on_ol", "one_way_ol_on_dl", "coupled")
    n_years = len(set(years))
    rng = np.random.default_rng(SEED)
    if n_years <= 1:
        ol_scaled, _, _ = f05.zscore([o for o, _ in joint])
        dl_scaled, _, _ = f05.zscore([d for _, d in joint])
        joint_scaled = list(zip(ol_scaled, dl_scaled))
        warm_OL, _, _, _ = f05.fit_single_multi(ol_scaled, K_OL, n_restarts=n_restarts, n_iter=n_iter)
        warm_DL, _, _, _ = f05.fit_single_multi(dl_scaled, K_DL, n_restarts=n_restarts, n_iter=n_iter)
        comparison = {}
        for coupling in couplings:
            r = fit_coupled(joint_scaled, K_OL, K_DL, coupling=coupling,
                            warm_OL=warm_OL, warm_DL=warm_DL, rng=rng, n_iter=n_iter)
            comparison[coupling] = {"ll": round(r["ll"], 6), "n_iter": r["n_iter"]}
            log(f"{coupling}: ll/obs={r['ll']:.4f} n_iter={r['n_iter']}")
        note = "one year -> one fold: comparison is in-sample/descriptive (D12)"
    else:
        per_year = {c: [] for c in couplings}
        for y in sorted(set(years)):
            tr_idx = [i for i, yy in enumerate(years) if yy != y]
            ho_idx = [i for i, yy in enumerate(years) if yy == y]
            tr = [joint[i] for i in tr_idx]
            ho = [joint[i] for i in ho_idx]
            ol_tr, ol_mean, ol_std = f05.zscore([o for o, _ in tr])
            dl_tr, dl_mean, dl_std = f05.zscore([d for _, d in tr])
            tr_scaled = list(zip(ol_tr, dl_tr))
            ho_scaled = list(zip([(o - ol_mean) / ol_std for o, _ in ho],
                                 [(d - dl_mean) / dl_std for _, d in ho]))
            warm_OL, _, _, _ = f05.fit_single_multi(ol_tr, K_OL, n_restarts=n_restarts, n_iter=n_iter)
            warm_DL, _, _, _ = f05.fit_single_multi(dl_tr, K_DL, n_restarts=n_restarts, n_iter=n_iter)
            for coupling in couplings:
                r = fit_coupled(tr_scaled, K_OL, K_DL, coupling=coupling,
                                warm_OL=warm_OL, warm_DL=warm_DL, rng=rng, n_iter=n_iter)
                per_year[coupling].append(score_coupled(ho_scaled, K_OL, K_DL, r))
        comparison = {}
        for coupling in couplings:
            vals = per_year[coupling]
            comparison[coupling] = {
                "held_out_ll": round(float(np.mean(vals)), 6),
                "n_folds": n_years,
                "per_year": {str(y): round(float(v), 6) for y, v in zip(sorted(set(years)), vals)},
            }
            log(f"{coupling}: held-out ll/obs (mean over {n_years} years)={np.mean(vals):.4f}")
        note = (f"leave-one-year-out (held-out year): {n_years} folds; coupling claim requires "
                f"coupled/one-way to beat uncoupled out of sample")

    def _beats(c):
        a = comparison[c]
        b = comparison["uncoupled"]
        if "held_out_ll" in a:
            return a["held_out_ll"] > b["held_out_ll"]
        return a["ll"] > b["ll"]

    coupling_claim = _beats("coupled") or _beats("one_way_dl_on_ol") or _beats("one_way_ol_on_dl")
    return comparison, note, coupling_claim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stamp", action="store_true")
    args = ap.parse_args()
    import time
    t0 = time.time()
    for p in (ART / "features.parquet", ART / "reps.parquet", ART / "clips.parquet"):
        if not p.exists():
            raise FileNotFoundError(f"missing {p} (set SHRINE_ARTIFACTS)")
    joint, years, population = build_joint_sequences()
    log(f"population {population['id']}: clips {population['n_clips_analysis']} "
        f"joint sequences {len(joint)} years {sorted(set(years))}")
    # chosen K from numbers.json single_hmm (fallback to 3)
    K_OL = K_DL = 3
    num_path = OUT / "numbers.json"
    if num_path.exists():
        try:
            sh = json.loads(num_path.read_text(encoding="utf-8")).get("single_hmm") or {}
            K_OL = int(sh.get("chosen_K", {}).get("OL", 3))
            K_DL = int(sh.get("chosen_K", {}).get("DL", 3))
        except Exception:
            pass
    # enforce K_OL * K_DL <= 36
    while K_OL * K_DL > MAX_JOINT:
        if K_OL >= K_DL:
            K_OL -= 1
        else:
            K_DL -= 1
    log(f"coupled K_OL={K_OL} K_DL={K_DL} joint={K_OL * K_DL}")
    comparison, note, coupling_claim = run_comparison(joint, years, K_OL, K_DL)
    try:
        git_commit = __import__("subprocess").check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=__import__("subprocess").DEVNULL).strip()
    except Exception:
        git_commit = None
    block = {
        "meta": {"generated_by": "src/06_chmm.py", "seed": SEED,
                  "git_commit": None if args.no_stamp else git_commit,
                  "generated_at_utc": None if args.no_stamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "K_OL": K_OL, "K_DL": K_DL, "n_joint_states": K_OL * K_DL,
        "comparison": comparison,
        "coupling_claim_out_of_sample": bool(coupling_claim),
        "note": note,
        "qc_notes": [
            f"joint sequences {len(joint)}; years {sorted(set(years))} (n_years {len(set(years))}); "
            f"K_OL={K_OL} K_DL={K_DL} (<=36); "
            f"warm-start from single-chain; alpha={ALPHA} kappa={KAPPA}; "
            "coupling claim requires coupled/one-way to beat uncoupled (out of sample when folds exist)."],
    }
    num_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if num_path.exists():
        try:
            existing = json.loads(num_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    new_obj = dict(existing)
    new_obj["population"] = population
    new_obj["chmm"] = block
    num_path.write_text(json.dumps(new_obj, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    log(f"wrote {num_path}")
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()
