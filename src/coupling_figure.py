#!/usr/bin/env python
"""Coupling figure: coiled blocker -> patient vs violent-counter rusher (Phase 7 helper).

Renders outputs/coupling_figure.png - a three-panel strip using the same 26-joint 3D stick
figures as body_model_figs.py - that visualises the one surviving posture-to-posture link:

    a tight, coiled blocker set (OL-2) is followed by the rusher going *patient* (DL-1,
    high-hand set) more often than baseline, and going *violent counter* (DL-2, low-hand)
    less often than baseline.

The three skeletons are 26-joint poses read from artifacts/clean_trajectories.parquet
(source=3d), reusing body_model_figs.py's loading / rendering helpers (load_3d_frames,
pose_at_frame, canonicalize, _draw_pose, _draw_placeholder) but keyed to the CANONICAL
(post-pin) state NAMES so the labels stay correct even if the DL order in state_cards.md is
re-ordered (the pin fix reorders DL states; see src/05_single_hmm.py canonicalize_single).

Unlike body_model_figs.py (which takes the median bin of each state's dominant run), the
representative frame here is chosen to MATCH the state's signature posture - the deepest
elbow bend for the coiled blocker, the highest hands for the patient rusher, the lowest
hands for the violent counter - so each stick figure actually reads as the named posture
(deep bend / hands up / hands low).  The chosen clip, frame and a descriptive diagnostic
(elbow angle or wrist elevation) are logged.

Observed-vs-baseline percentages are read from outputs/numbers.json
(evaluate.transition_rates.conditional_DL_entry_given_OL / marginal_DL_entry) using the
canonical DL ordering (0=active, 1=patient, 2=counter, 3=loaded), matching the narrative in
src/09_build_submission.py exactly - never hard-coded here.

Called by src/09_build_submission.py so notebook 09 embeds the figure; also runnable
standalone (python src/coupling_figure.py).  Deterministic (seed 42, fixed camera).  Never
fails arbitrarily: a missing clip, an all-NaN pose, or a missing numbers.json is reported as a
labelled placeholder panel / "n/a" percentage and logged, never a crash.
"""
import argparse
import json
import os
import sys
from pathlib import Path

try:
    import resource
except Exception:
    resource = None

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))

SEED = 42
OUT_NAME = "coupling_figure.png"

# Canonical (post-pin) states shown, keyed by the analyst-assigned name (robust to the stale
# DL index order in state_cards.md):
#   OL: mean elbow angle desc -> 0=extended punch, 1=neutral, 2=tight/coiled set.
#   DL: mean wrist elev desc  -> 0=high-hand active, 1=high-hand set/patient,
#                                2=low-hand violent counter, 3=low-hand loaded.
COUPLING_STATES = [
    {"key": "coiled",  "role": "OL", "name": "tight / coiled set"},
    {"key": "patient", "role": "DL", "name": "high-hand set / patient"},
    {"key": "counter", "role": "DL", "name": "low-hand violent counter"},
]

# Signature-posture frame selection: (mode over the metric, metric)
#   coiled  -> deepest elbow bend (min mean elbow angle)
#   patient -> highest hands      (max mean wrist elevation)
#   counter -> lowest hands       (min mean wrist elevation)
_STEREOTYPE = {
    "coiled":  ("min", "elbow"),
    "patient": ("max", "wrist"),
    "counter": ("min", "wrist"),
}

# Link-direction colours (patient invited = green; counter suppressed = red).
_INVITE = "#2e7d32"
_SUPPRESS = "#c62828"


def log(msg):
    print(f"[coupling_fig] {msg}", flush=True)


def _rss_str():
    try:
        return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0:.0f}"
    except Exception:
        return "n/a"


def _load_body_model_figs():
    import importlib.util
    path = Path(__file__).resolve().parent / "body_model_figs.py"
    spec = importlib.util.spec_from_file_location("body_model_figs", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_state(states, role, name):
    for s in states:
        if s["role"] == role and s["name"] == name:
            return s
    return None


def load_coupling_numbers(numbers_path=None):
    """Return {patient_obs, patient_marg, counter_obs, counter_marg} or None if unavailable."""
    p = Path(numbers_path) if numbers_path is not None else OUT / "numbers.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    ev = d.get("evaluate") or {}
    tr = ev.get("transition_rates") or {}
    cm = tr.get("conditional_DL_entry_given_OL") or []
    mm = tr.get("marginal_DL_entry") or []

    def _cell(mat, i, j):
        try:
            return float(mat[i][j])
        except Exception:
            return None

    def _item(row, j):
        try:
            return float(row[j])
        except Exception:
            return None

    return {
        # canonical DL order: 1 = patient, 2 = counter; OL row 2 = coiled blocker
        "patient_obs": _cell(cm, 2, 1),
        "patient_marg": _item(mm, 1),
        "counter_obs": _cell(cm, 2, 2),
        "counter_marg": _item(mm, 2),
    }


def _pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


# --------------------------------------------------------------------------------------
# posture metrics (used for both frame selection and the reported diagnostic)
# --------------------------------------------------------------------------------------

def _elbow_angle(joints, side):
    sh = joints.get(f"{side}_shoulder")
    el = joints.get(f"{side}_elbow")
    wr = joints.get(f"{side}_wrist")
    if sh is None or el is None or wr is None:
        return None
    u = np.asarray(el, dtype=np.float64) - np.asarray(sh, dtype=np.float64)
    v = np.asarray(wr, dtype=np.float64) - np.asarray(el, dtype=np.float64)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return None
    return float(np.degrees(np.arccos(float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)))))


def _wrist_elev(joints, side):
    """Wrist height above the shoulder line, in shoulder-widths (canonical 'up' component)."""
    lsh = joints.get("left_shoulder")
    rsh = joints.get("right_shoulder")
    wr = joints.get(f"{side}_wrist")
    if lsh is None or rsh is None or wr is None:
        return None
    width = abs(lsh[0] - rsh[0])  # lateral component in canonical frame
    if width == 0:
        return None
    mid_up = (lsh[1] + rsh[1]) / 2.0
    return float((wr[1] - mid_up) / width)


def _elbow_mean(joints):
    vals = [v for v in (_elbow_angle(joints, "left"), _elbow_angle(joints, "right")) if v is not None]
    return float(np.mean(vals)) if vals else None


def _wrist_mean(joints):
    vals = [v for v in (_wrist_elev(joints, "left"), _wrist_elev(joints, "right")) if v is not None]
    return float(np.mean(vals)) if vals else None


def _metric(joints, kind):
    return _elbow_mean(joints) if kind == "elbow" else _wrist_mean(joints)


def _better(mode, candidate, current):
    if current is None:
        return True
    return (candidate < current) if mode == "min" else (candidate > current)


def _stereotype_frame(bmf, df, clip, role, key):
    """Return (frame_idx, metric_value) best matching the state's signature posture."""
    mode, kind = _STEREOTYPE[key]
    sub = df[(df.clip_id == clip) & (df.role == role)]
    best, best_val = None, None
    for fid in sorted(sub.frame_idx.unique()):
        joints = bmf.pose_at_frame(df, clip, role, fid)
        if not joints:
            continue
        cjoints, _ = bmf.canonicalize(joints)
        if not cjoints:
            continue
        val = _metric(cjoints, kind)
        if val is None:
            continue
        if _better(mode, val, best_val):
            best, best_val = fid, val
    return best, best_val


def _diag(joints, role):
    """Return a one-line diagnostic string about the rendered pose (never raised)."""
    try:
        if role == "OL":
            l, r = _elbow_angle(joints, "left"), _elbow_angle(joints, "right")
            vals = [f"{v:.0f}" for v in (l, r) if v is not None]
            return f"elbow L/R {vals} deg" if vals else "elbow n/a"
        l, r = _wrist_elev(joints, "left"), _wrist_elev(joints, "right")
        vals = [f"{v:.2f}" for v in (l, r) if v is not None]
        return f"wrist-elev L/R {vals}" if vals else "wrist-elev n/a"
    except Exception as e:  # diagnostic only
        return f"diag-error {e}"


# --------------------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------------------

def render_coupling_figure(out_dir=None, art_dir=None, numbers_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    bmf = _load_body_model_figs()
    out_dir = Path(out_dir) if out_dir is not None else OUT
    art_dir = Path(art_dir) if art_dir is not None else ART

    nums = load_coupling_numbers(numbers_path)
    if nums is None:
        log("numbers.json unavailable; percentages rendered as n/a")

    states = bmf.parse_state_cards(out_dir / "state_cards.md")

    # resolve each canonical state to its example clips (matched by name)
    wanted = []
    for spec in COUPLING_STATES:
        s = _find_state(states, spec["role"], spec["name"])
        examples = s["examples"] if (s and s["examples"]) else []
        wanted.append((spec, examples))

    clips = sorted({ex["clip"] for _, exs in wanted for ex in exs})
    frames = {}   # key -> (clip, frame_idx, metric_val)
    load_error = None
    df = None
    if clips:
        try:
            df = bmf.load_3d_frames(clips, art_dir)
            for spec, exs in wanted:
                best = None
                for ex in exs:
                    fid, val = _stereotype_frame(bmf, df, ex["clip"], spec["role"], spec["key"])
                    if fid is None:
                        continue
                    if best is None or _better(_STEREOTYPE[spec["key"]][0], val, best[2]):
                        best = (ex["clip"], fid, val)
                if best is not None:
                    frames[spec["key"]] = best
        except FileNotFoundError as e:
            load_error = str(e)
            log(f"cannot load trajectories: {e}")
    else:
        load_error = "state_cards.md missing or no example clips"

    # ---- figure: blocker spans the left column, two rushers stacked on the right ----
    fig = plt.figure(figsize=(11.4, 6.4), dpi=130)
    gs = fig.add_gridspec(2, 2, left=0.04, right=0.97, top=0.80, bottom=0.05,
                          hspace=0.18, wspace=0.14, width_ratios=[1.0, 1.2])
    ax_blocker = fig.add_subplot(gs[:, 0], projection="3d")
    ax_patient = fig.add_subplot(gs[0, 1], projection="3d")
    ax_counter = fig.add_subplot(gs[1, 1], projection="3d")

    status = {"file": OUT_NAME, "n_rendered": 0, "missing": [], "numbers": nums}

    def render_one(ax, spec, title, pct_color, pct_label):
        if load_error:
            bmf._draw_placeholder(ax, title, "trajectories unavailable")
            status["missing"].append(spec["key"])
            return
        rec = frames.get(spec["key"])
        if rec is None:
            bmf._draw_placeholder(ax, title, "no example clip")
            status["missing"].append(spec["key"])
            return
        clip, fid, _val = rec
        joints = bmf.pose_at_frame(df, clip, spec["role"], fid)
        if not joints:
            bmf._draw_placeholder(ax, title, "pose all-NaN")
            status["missing"].append(spec["key"])
            return
        cjoints, _ = bmf.canonicalize(joints)
        bmf._draw_pose(ax, cjoints, title)
        if pct_label is not None:
            ax.text2D(0.5, 0.02, pct_label, transform=ax.transAxes, ha="center",
                      va="bottom", fontsize=11, fontweight="bold", color=pct_color)
        status["n_rendered"] += 1
        log(f"{spec['key']} ({spec['role']}) <- {clip} frame {fid}; {_diag(cjoints, spec['role'])}")

    render_one(ax_blocker, COUPLING_STATES[0],
               "BLOCKER \u2014 tight / coiled set\n(deep bend \u00b7 hands inside \u00b7 waiting)",
               None, None)
    render_one(ax_patient, COUPLING_STATES[1],
               "RUSHER \u2014 patient (high-hand set)\n(hands up \u00b7 still)",
               _INVITE, f"{_pct(nums['patient_obs'])} vs {_pct(nums['patient_marg'])} baseline")
    render_one(ax_counter, COUPLING_STATES[2],
               "RUSHER \u2014 violent counter (low-hand)\n(hands low \u00b7 explosive)",
               _SUPPRESS, f"{_pct(nums['counter_obs'])} vs {_pct(nums['counter_marg'])} baseline")

    # ---- link arrows (figure-fraction coordinates) ----
    fig.canvas.draw()
    b0 = ax_blocker.get_position()
    p0 = ax_patient.get_position()
    c0 = ax_counter.get_position()

    # invite: blocker (upper) -> patient
    x0 = b0.x1
    y_inv = b0.y0 + 0.72 * b0.height
    x1 = p0.x0
    y_inv_end = p0.y0 + 0.72 * p0.height
    a1 = FancyArrowPatch((x0, y_inv), (x1, y_inv_end), transform=fig.transFigure,
                         arrowstyle="-|>", mutation_scale=22, lw=2.6, color=_INVITE,
                         connectionstyle="arc3,rad=-0.06", zorder=20)
    fig.add_artist(a1)

    # suppress: blocker (lower) -> counter
    y_sup = b0.y0 + 0.28 * b0.height
    y_sup_end = c0.y0 + 0.28 * c0.height
    a2 = FancyArrowPatch((x0, y_sup), (x1, y_sup_end), transform=fig.transFigure,
                         arrowstyle="-|>", mutation_scale=22, lw=2.6, color=_SUPPRESS,
                         linestyle=(0, (5, 3)), connectionstyle="arc3,rad=0.06", zorder=20)
    fig.add_artist(a2)

    fig.text((x0 + x1) / 2, y_inv_end + 0.045, "invites", transform=fig.transFigure,
             ha="center", va="bottom", fontsize=11, fontweight="bold", color=_INVITE)
    fig.text((x0 + x1) / 2, y_sup_end - 0.05, "suppresses", transform=fig.transFigure,
             ha="center", va="top", fontsize=11, fontweight="bold", color=_SUPPRESS)

    fig.suptitle("A coiled blocker set is followed by the rusher going patient, not violent",
                 fontsize=12, x=0.5, y=0.96)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUT_NAME
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    log(f"wrote {out_path} ({out_path.stat().st_size} bytes); "
        f"{status['n_rendered']}/{len(COUPLING_STATES)} rendered; "
        f"missing={status['missing'] if status['missing'] else 'none'}; "
        f"numbers={ {k: _pct(v) for k, v in (nums or {}).items()} }; "
        f"peak_rss={_rss_str()} MB")
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--art", default=str(ART))
    ap.add_argument("--numbers", default=None)
    args = ap.parse_args()
    import time
    t0 = time.time()
    np.random.seed(SEED)
    status = render_coupling_figure(out_dir=args.out, art_dir=args.art,
                                    numbers_path=args.numbers)
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={_rss_str()} MB "
        f"n_rendered={status['n_rendered']}/{len(COUPLING_STATES)}")
    return 0  # missing states are reported, not fatal


if __name__ == "__main__":
    raise SystemExit(main())
