#!/usr/bin/env python
"""Five diagnostic figures for the coupled-HMM submission (Phase 7 helper).

Renders five PNGs to outputs/ from the persisted per-bin state labels
(artifacts/state_paths.parquet, via src/decode_states.py) plus persisted inputs
(outputs/numbers.json, outputs/state_dictionary.csv, artifacts/reps.parquet).  Never
re-fits on its own; never fails arbitrarily (no min-count gates - thin/zero cells are
printed with their denominator and the figure is still produced).  Matplotlib Agg, seed 42,
memory-light.

Figures:
  1. coupling_heatmap.png  - conditional DL-entry given OL (3x4) vs marginal, DL columns
     reordered to CANONICAL order by deriving the DL permutation from state_dictionary.csv
     emission means (wrist-elev DESC, tiebreak wrist-speed DESC).
  2. state_dwell.png       - run-length (consecutive-bin) distribution per state, by role.
  3. state_raster.png      - 2-3 real clips as timelines coloured by canonical state, with a
     hand-height (or elbow) line beneath and an explicit win/loss perspective.
  4. state_win_rate.png    - win rate by dominant decoded state per (rep, role), descriptive.
  5. state_embedding.png   - 2D PCA of each role's n3d emission features, coloured by state.

Called by src/09_build_submission.py so notebook 09 embeds the figures; each renderer is also
runnable standalone.
"""
import argparse
import json
import os
import sys
from pathlib import Path

try:
    import resource
except Exception:  # pragma: no cover - Windows
    resource = None

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42

OL_FEATURES = [
    "n3d_elbow_angle_left", "n3d_elbow_angle_right", "n3d_elbow_angvel_left",
    "n3d_elbow_angvel_right", "n3d_punch_asymmetry",
]
DL_FEATURES = [
    "n3d_wrist_elev_left", "n3d_wrist_elev_right", "n3d_elbow_angvel_left",
    "n3d_elbow_angvel_right", "n3d_wrist_speed",
]

# Canonical (post-pin) state names.  OL: mean elbow angle DESC ->
# 0=extended punch, 1=neutral/engaged, 2=tight/coiled set.  DL: mean wrist elevation DESC
# (tiebreak wrist speed DESC) -> 0=high-hand active, 1=high-hand set/patient,
# 2=low-hand violent counter, 3=low-hand loaded.  Matches 09's STATE_NAME_FALLBACK.
CANONICAL_NAMES = {
    "OL": {0: "extended punch", 1: "neutral / engaged", 2: "tight / coiled set"},
    "DL": {0: "high-hand active", 1: "high-hand set / patient",
           2: "low-hand violent counter", 3: "low-hand loaded"},
}
# Shared, distinct colours (tab10) keyed by (role, state).
STATE_COLORS = {
    ("OL", 0): "#1f77b4", ("OL", 1): "#ff7f0e", ("OL", 2): "#2ca02c",
    ("DL", 0): "#d62728", ("DL", 1): "#9467bd", ("DL", 2): "#8c564b", ("DL", 3): "#e377c2",
}

FIGURES = [
    "coupling_heatmap.png", "state_dwell.png", "state_raster.png",
    "state_win_rate.png", "state_embedding.png",
]


def log(msg):
    print(f"[diag_figs] {msg}", flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str():
    rss = rss_mb()
    if rss is None:
        return "n/a"
    return f"{rss:.0f}"


def _load_decode():
    import importlib.util
    path = Path(__file__).resolve().parent / "decode_states.py"
    spec = importlib.util.spec_from_file_location("decode_states", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_state_paths(art_dir):
    p = Path(art_dir) / "state_paths.parquet"
    if not p.is_file():
        return None
    return pq.read_table(str(p)).to_pandas()


def _load_reps(art_dir):
    p = Path(art_dir) / "reps.parquet"
    if not p.is_file():
        return None
    df = pq.read_table(str(p)).to_pandas()
    df["rep_id"] = df["rep_id"].astype(str)
    return df


def _render_no_data(out_dir, out_name, title):
    """Render a labelled 'no data' placeholder panel for an empty state_paths.parquet."""
    fig, ax = plt.subplots(figsize=(9, 4), dpi=130)
    ax.axis("off")
    ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center",
            fontsize=18, color="#777777")
    ax.set_title(title, fontsize=11)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    log(f"{out_name}: state_paths.parquet has 0 rows; wrote 'no data' placeholder "
        f"({out_path.stat().st_size} bytes)")
    return {"file": out_name, "rendered": True, "no_data": True,
            "reason": "state_paths.parquet has 0 rows"}


def _state_color(role, state):
    return STATE_COLORS.get((role, int(state)), "#888888")


# --------------------------------------------------------------------------------------
# 1. coupling heatmap
# --------------------------------------------------------------------------------------

def _dl_permutation_from_dictionary(sd):
    """Derive the DL raw->canonical permutation from state_dictionary.csv emission means.

    Returns a list perm such that canonical column j = raw column perm[j] (mirrors
    canonicalize_single: sort by mean wrist-elev L/R DESC, tiebreak wrist-speed DESC).
    """
    dl = sd[sd["role"] == "DL"].sort_values("state").reset_index(drop=True)
    if len(dl) == 0:
        return None
    elev = (dl["n3d_wrist_elev_left_mean"] + dl["n3d_wrist_elev_right_mean"]) / 2.0
    spd = dl["n3d_wrist_speed_mean"]
    order = sorted(range(len(dl)), key=lambda k: (-float(elev.iloc[k]), -float(spd.iloc[k])))
    return order


def render_coupling_heatmap(out_dir=None, art_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT
    out_name = "coupling_heatmap.png"

    num_path = out_dir / "numbers.json"
    if not num_path.is_file():
        log(f"coupling_heatmap: missing {num_path}; figure not rendered")
        return {"file": out_name, "rendered": False, "reason": "numbers.json missing"}
    sd_path = out_dir / "state_dictionary.csv"
    if not sd_path.is_file():
        log(f"coupling_heatmap: missing {sd_path}; figure not rendered")
        return {"file": out_name, "rendered": False, "reason": "state_dictionary.csv missing"}

    nums = json.loads(num_path.read_text(encoding="utf-8"))
    tr = ((nums.get("evaluate") or {}).get("transition_rates") or {})
    cm = tr.get("conditional_DL_entry_given_OL")
    mm = tr.get("marginal_DL_entry")
    if not cm or not mm:
        log("coupling_heatmap: transition rates unavailable in numbers.json")
        return {"file": out_name, "rendered": False, "reason": "transition rates missing"}

    sd = pd.read_csv(sd_path, encoding="utf-8")
    perm = _dl_permutation_from_dictionary(sd)
    if perm is None:
        log("coupling_heatmap: no DL states in state_dictionary.csv")
        return {"file": out_name, "rendered": False, "reason": "no DL dictionary rows"}

    cm = np.asarray(cm, dtype=np.float64)
    mm = np.asarray(mm, dtype=np.float64)
    cm_c = cm[:, perm]
    mm_c = mm[perm]

    ol_names = [CANONICAL_NAMES["OL"][i] for i in range(3)]
    dl_names = [CANONICAL_NAMES["DL"][i] for i in range(len(perm))]

    grid = np.vstack([cm_c, mm_c.reshape(1, -1)])  # OL rows + baseline row
    row_labels = [f"OL-{i} {ol_names[i]}" for i in range(3)] + ["baseline (marginal)"]

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=130)
    im = ax.imshow(grid, cmap="YlOrRd", vmin=0.0, vmax=0.55, aspect="auto")
    ax.set_xticks(range(len(dl_names)))
    ax.set_xticklabels([f"DL-{i} {n}" for i, n in enumerate(dl_names)],
                       fontsize=9, ha="center")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("rusher next posture (canonical DL order)", fontsize=9)
    ax.set_ylabel("blocker posture", fontsize=9)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            txt = f"{100.0 * v:.1f}%"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="white" if v > 0.32 else "black")

    # highlight the coiled row (OL-2)
    from matplotlib.patches import Rectangle
    rect = Rectangle((-0.5, 1.5), len(dl_names), 1.0, fill=False,
                     edgecolor="#c62828", linewidth=2.5)
    ax.add_patch(rect)

    patient_obs = cm_c[2, 1] if cm_c.shape[1] > 1 else None
    patient_marg = mm_c[1] if len(mm_c) > 1 else None
    counter_obs = cm_c[2, 2] if cm_c.shape[1] > 2 else None
    counter_marg = mm_c[2] if len(mm_c) > 2 else None
    ax.set_title(
        f"Coiled blocker set -> patient rusher {100*patient_obs:.1f}% "
        f"(vs {100*patient_marg:.1f}% baseline) | counter {100*counter_obs:.1f}% "
        f"(vs {100*counter_marg:.1f}% baseline)",
        fontsize=10.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(next DL posture)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    log(f"coupling_heatmap: DL perm={perm} coiled->patient={100*patient_obs:.2f}% "
        f"(marg {100*patient_marg:.2f}%) coiled->counter={100*counter_obs:.2f}% "
        f"(marg {100*counter_marg:.2f}%)")
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return {"file": out_name, "rendered": True,
            "coiled_patient": patient_obs, "coiled_counter": counter_obs}


# --------------------------------------------------------------------------------------
# 2. state dwell (run-length distribution)
# --------------------------------------------------------------------------------------

def _run_lengths(path):
    """Return {state: [run lengths]} for one decoded sequence."""
    out = {}
    if len(path) == 0:
        return out
    cur = int(path[0]); n = 1
    for s in path[1:]:
        s = int(s)
        if s == cur:
            n += 1
        else:
            out.setdefault(cur, []).append(n)
            cur = s; n = 1
    out.setdefault(cur, []).append(n)
    return out


def render_state_dwell(out_dir=None, art_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT
    art_dir = Path(art_dir) if art_dir is not None else ART
    out_name = "state_dwell.png"

    df = _load_state_paths(art_dir)
    if df is None:
        log(f"state_dwell: missing state_paths.parquet ({art_dir})")
        return {"file": out_name, "rendered": False, "reason": "state_paths.parquet missing"}
    if df.empty:
        return _render_no_data(out_dir, out_name,
                               title="State dwell: run length per decoded posture")

    runs_by_role = {"OL": {s: [] for s in range(3)}, "DL": {s: [] for s in range(4)}}
    for (clip_id, role), g in df.groupby(["clip_id", "role"]):
        path = g.sort_values("bin_index")["state"].to_numpy()
        rl = _run_lengths(path)
        for s, lens in rl.items():
            if s in runs_by_role[role]:
                runs_by_role[role][s].extend(lens)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130)
    for ax, role, K in ((axes[0], "OL", 3), (axes[1], "DL", 4)):
        data = [runs_by_role[role][s] for s in range(K)]
        bp = ax.boxplot(data, positions=list(range(K)), widths=0.6, patch_artist=True,
                        showmeans=True, whis=[5, 95])
        for s in range(K):
            patch = bp["boxes"][s]
            patch.set_facecolor(_state_color(role, s))
            patch.set_alpha(0.6)
        ax.set_xticks(range(K))
        ax.set_xticklabels([CANONICAL_NAMES[role][s] for s in range(K)],
                           fontsize=8, rotation=20, ha="right")
        ax.set_xlabel("state")
        ax.set_ylabel("run length (consecutive bins)")
        ax.set_title(f"{role} ({'blocker' if role=='OL' else 'rusher'})", fontsize=10)
        for s in range(K):
            n = len(runs_by_role[role][s])
            log(f"state_dwell {role}-{s}: {n} runs")

    fig.suptitle("State dwell: run length (consecutive bins) per decoded posture",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return {"file": out_name, "rendered": True}


# --------------------------------------------------------------------------------------
# 3. state raster (timelines)
# --------------------------------------------------------------------------------------

def _transitions(path):
    return len(set(int(s) for s in path))


def render_state_raster(out_dir=None, art_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT
    art_dir = Path(art_dir) if art_dir is not None else ART
    out_name = "state_raster.png"

    df = _load_state_paths(art_dir)
    reps = _load_reps(art_dir)
    if df is None:
        log(f"state_raster: missing state_paths.parquet ({art_dir})")
        return {"file": out_name, "rendered": False, "reason": "state_paths.parquet missing"}
    if df.empty:
        return _render_no_data(out_dir, out_name,
                               title="Decoded state timelines for real clips")

    cands = []
    for (clip_id, role), g in df.groupby(["clip_id", "role"]):
        path = g.sort_values("bin_index")["state"].to_numpy()
        cands.append((clip_id, role, _transitions(path)))
    with_trans = sorted([c for c in cands if c[2] >= 2],
                        key=lambda c: (0 if c[1] == "DL" else 1, c[0]))
    without = sorted([c for c in cands], key=lambda c: (0 if c[1] == "DL" else 1, c[0]))
    chosen = (with_trans + without)[:3]

    n = len(chosen)
    fig = plt.figure(figsize=(12, 2.6 * n), dpi=130)
    gs = fig.add_gridspec(n, 1, hspace=0.55)

    def _win_tag(role, rep_id):
        if reps is None:
            return "no label"
        row = reps[reps["rep_id"] == rep_id]
        if row.empty:
            return "no label"
        col = "win_defense" if role == "DL" else "win_offense"
        v = row.iloc[0][col]
        if pd.isna(v):
            return "no label"
        who = "rusher" if role == "DL" else "blocker"
        return f"{who} {'WIN' if int(v) == 1 else 'LOSS'}"

    for i, (clip_id, role, _) in enumerate(chosen):
        sub = df[(df["clip_id"] == clip_id) & (df["role"] == role)].sort_values("bin_index")
        bins = sub["bin_index"].to_numpy()
        states = sub["state"].to_numpy().astype(int)
        T = len(bins)

        gsi = gs[i].subgridspec(2, 1, height_ratios=[1, 2.2], hspace=0.12)
        ax_tl = fig.add_subplot(gsi[0])
        ax_feat = fig.add_subplot(gsi[1], sharex=ax_tl)

        colors = [_state_color(role, s) for s in states]
        ax_tl.bar(bins, [1] * T, width=0.9, color=colors, align="center", edgecolor="none")
        ax_tl.set_ylim(0, 1)
        ax_tl.set_yticks([])
        ax_tl.set_ylabel("state", fontsize=8)
        rep_id = sub["rep_id"].iloc[0]
        ax_tl.set_title(f"{clip_id}  [{role} {'rusher' if role=='DL' else 'blocker'}]  "
                        f"{_win_tag(role, rep_id)}", fontsize=9, loc="left")

        if role == "DL":
            feat = (sub["n3d_wrist_elev_left"].to_numpy() +
                    sub["n3d_wrist_elev_right"].to_numpy()) / 2.0
            ylab = "hand height (wrist elev)"
        else:
            feat = (sub["n3d_elbow_angle_left"].to_numpy() +
                    sub["n3d_elbow_angle_right"].to_numpy()) / 2.0
            ylab = "elbow angle (deg)"
        ax_feat.plot(bins, feat, color="#333333", lw=1.6, marker=".", ms=3)
        ax_feat.set_ylabel(ylab, fontsize=8)
        ax_feat.set_xlabel("bin index", fontsize=8)
        ax_feat.tick_params(labelsize=8)
        ax_tl.tick_params(labelbottom=False)
        log(f"state_raster: {clip_id} {role} T={T} transitions={_transitions(states)} "
            f"tag={_win_tag(role, rep_id)}")

    fig.suptitle("Decoded state timelines for real clips (colour = canonical posture)",
                 fontsize=11, y=1.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return {"file": out_name, "rendered": True, "n_clips": n}


# --------------------------------------------------------------------------------------
# 4. state win rate (dominant state per rep)
# --------------------------------------------------------------------------------------

def render_state_win_rate(out_dir=None, art_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT
    art_dir = Path(art_dir) if art_dir is not None else ART
    out_name = "state_win_rate.png"

    df = _load_state_paths(art_dir)
    reps = _load_reps(art_dir)
    if df is None or reps is None:
        log(f"state_win_rate: missing state_paths.parquet or reps.parquet ({art_dir})")
        return {"file": out_name, "rendered": False,
                "reason": "state_paths.parquet or reps.parquet missing"}
    if df.empty:
        return _render_no_data(out_dir, out_name,
                               title="Win rate by dominant decoded state")

    dom = {}
    for (rep_id, role), g in df.groupby(["rep_id", "role"]):
        counts = g["state"].value_counts()
        top = counts.max()
        cands = sorted(counts[counts == top].index.tolist())
        dom[(rep_id, role)] = int(cands[0])

    rows = [{"rep_id": r, "role": ro, "state": s} for (r, ro), s in dom.items()]
    ddf = pd.DataFrame(rows)
    ddf = ddf.merge(reps[["rep_id", "win_offense", "win_defense"]], on="rep_id", how="left")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130)
    for ax, role, K in ((axes[0], "OL", 3), (axes[1], "DL", 4)):
        col = "win_offense" if role == "OL" else "win_defense"
        sub = ddf[ddf["role"] == role]
        n_labeled = int(sub[col].notna().sum())
        means, counts, wins = [], [], []
        for s in range(K):
            ss = sub[sub["state"] == s]
            w = ss[col].dropna()
            wins.append(int(w.sum()))
            counts.append(int(len(w)))
            means.append(float(w.mean()) if len(w) else 0.0)
        ax.bar(range(K), means, color=[_state_color(role, s) for s in range(K)],
               edgecolor="#333333", linewidth=0.8)
        for s in range(K):
            ax.text(s, means[s] + 0.02, f"{wins[s]}/{counts[s]}", ha="center", fontsize=8)
            log(f"state_win_rate {role}-{s}: win {wins[s]}/{counts[s]} labeled reps "
                f"(denominator {counts[s]}), thin={counts[s] < 3}")
        ax.set_xticks(range(K))
        ax.set_xticklabels([CANONICAL_NAMES[role][s] for s in range(K)],
                           fontsize=8, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("win rate")
        ax.set_xlabel("dominant decoded state")
        ax.set_title(f"{role} {'blocker' if role=='OL' else 'rusher'} (n labeled reps = "
                     f"{n_labeled})", fontsize=10)

    fig.suptitle("Win rate by dominant decoded state (descriptive, analyst win label)",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return {"file": out_name, "rendered": True}


# --------------------------------------------------------------------------------------
# 5. state embedding (2D PCA per role)
# --------------------------------------------------------------------------------------

def render_state_embedding(out_dir=None, art_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT
    art_dir = Path(art_dir) if art_dir is not None else ART
    out_name = "state_embedding.png"

    df = _load_state_paths(art_dir)
    if df is None:
        log(f"state_embedding: missing state_paths.parquet ({art_dir})")
        return {"file": out_name, "rendered": False, "reason": "state_paths.parquet missing"}
    if df.empty:
        return _render_no_data(out_dir, out_name,
                               title="2D PCA of each role's n3d emission features")

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=130)
    for ax, role, K in ((axes[0], "OL", 3), (axes[1], "DL", 4)):
        feats = OL_FEATURES if role == "OL" else DL_FEATURES
        sub = df[df["role"] == role]
        X = sub[feats].to_numpy(dtype=np.float64)
        keep = np.isfinite(X).all(axis=1)
        X = X[keep]
        labels = sub["state"].to_numpy()[keep].astype(int)
        if len(X) == 0:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(role)
            continue
        Xs = StandardScaler().fit_transform(X)
        X2 = PCA(n_components=2, random_state=SEED).fit_transform(Xs)
        for s in range(K):
            m = labels == s
            if m.sum() == 0:
                continue
            ax.scatter(X2[m, 0], X2[m, 1], s=6, alpha=0.5,
                       color=_state_color(role, s),
                       label=f"{s}: {CANONICAL_NAMES[role][s]}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"{role} {'blocker' if role=='OL' else 'rusher'} (n={len(X)})",
                     fontsize=10)
        ax.legend(fontsize=6.5, loc="best", markerscale=2)

    fig.suptitle("2D PCA of each role's n3d emission features, coloured by decoded state",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return {"file": out_name, "rendered": True}


# --------------------------------------------------------------------------------------
# entry point (used by src/09_build_submission.py)
# --------------------------------------------------------------------------------------

def render_diagnostic_figures(out_dir=None, art_dir=None):
    """Ensure state_paths.parquet then render the 5 figures.  Returns a status dict."""
    out_dir = Path(out_dir) if out_dir is not None else OUT
    art_dir = Path(art_dir) if art_dir is not None else ART

    ds = _load_decode()
    try:
        st = ds.decode()
        log(f"state_paths.parquet status={st.get('status')} rows={st.get('rows')}")
    except FileNotFoundError as e:
        log(f"cannot decode states: {e}")
        return {"n_rendered": 0, "figures": []}

    renderers = [
        render_coupling_heatmap, render_state_dwell, render_state_raster,
        render_state_win_rate, render_state_embedding,
    ]
    statuses = []
    for fn in renderers:
        try:
            statuses.append(fn(out_dir=out_dir, art_dir=art_dir))
        except FileNotFoundError as e:
            log(f"{fn.__name__}: {e}")
            statuses.append({"file": fn.__name__, "rendered": False, "reason": str(e)})
    n = sum(1 for s in statuses if s.get("rendered"))
    log(f"diagnostic figures rendered {n}/5 peak_rss={rss_str()} MB")
    return {"n_rendered": n, "figures": statuses}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--art", default=str(ART))
    args = ap.parse_args()
    import time
    t0 = time.time()
    np.random.seed(SEED)
    status = render_diagnostic_figures(out_dir=args.out, art_dir=args.art)
    log(f"done elapsed={time.time() - t0:.1f}s n_rendered={status['n_rendered']}/5 "
        f"peak_rss={rss_str()} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
