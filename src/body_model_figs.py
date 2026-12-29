#!/usr/bin/env python
"""Body-model figure: one 26-joint 3D stick figure per HMM posture (Phase 7 helper).

Renders a single combined strip PNG (outputs/body_model_states.png) with one representative
3D pose per HMM state - OL K=3 and DL K=4, seven panels in all - from the smoothed own-player
3D trajectories (artifacts/clean_trajectories.parquet, source=3d, x/y/z_smooth).

The representative example per state is read from outputs/state_cards.md ("Skeleton-strip
examples": clip -> dominant bins).  For each state we take the first example clip, the median
bin of its dominant range, and the frame closest to that bin's centre, then render the
26-joint pose in a canonical body frame (true vertical up, shoulder line as lateral) so all
seven panels are directly comparable.

Called by src/09_build_submission.py so notebook 09 embeds the figure; also runnable
standalone (python src/body_model_figs.py).  Deterministic (seed 42, fixed camera).  Never
fails arbitrarily: a state with no example, a missing clip, or an all-NaN pose is reported as
a labelled placeholder panel and logged, never a crash.  Memory-efficient: pyarrow predicate
pushdown loads only the needed clips' 3D rows.
"""
import argparse
import os
import re
import sys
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
OUT_NAME = "body_model_states.png"

# ---- skeleton connectivity (anatomical; the 26-joint pose3d keypoint set) ------------
_BONES = {
    "torso": [
        ("pelvis", "spine_1"), ("spine_1", "spine_2"), ("spine_2", "spine_3"),
        ("spine_3", "spine_4"), ("spine_4", "spine_5"), ("spine_5", "head"),
        ("head", "head_end"), ("left_clavicle", "right_clavicle"),
    ],
    "left_arm": [
        ("spine_5", "left_clavicle"), ("left_clavicle", "left_shoulder"),
        ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ],
    "right_arm": [
        ("spine_5", "right_clavicle"), ("right_clavicle", "right_shoulder"),
        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ],
    "left_leg": [
        ("pelvis", "left_hip"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
        ("left_ankle", "left_foot"), ("left_foot", "left_toe"),
    ],
    "right_leg": [
        ("pelvis", "right_hip"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
        ("right_ankle", "right_foot"), ("right_foot", "right_toe"),
    ],
}
_COLORS = {
    "torso": "#37474f",
    "left_arm": "#e53935",
    "right_arm": "#1565c0",
    "left_leg": "#43a047",
    "right_leg": "#8e24aa",
}
_LABELS = {
    "torso": "torso / head",
    "left_arm": "left arm",
    "right_arm": "right arm",
    "left_leg": "left leg",
    "right_leg": "right leg",
}

# Canonical camera (fixed for comparability across panels).
_VIEW_ELEV = 15.0
_VIEW_AZIM = -55.0
_BOX = 1.15  # symmetric view box in metres (body-frame, pelvis at origin)


def log(msg):
    print(f"[body_model] {msg}", flush=True)


def rss_mb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_str():
    rss = rss_mb()
    if rss is None:
        return "n/a"
    return f"{rss:.0f}"


# --------------------------------------------------------------------------------------
# state_cards.md -> per-state examples
# --------------------------------------------------------------------------------------

def parse_state_cards(path):
    """Return [{role, index, name, share, dwell, examples:[{clip, lo, hi}]}].

    Returns [] when the file is absent or unparseable (caller reports, never crashes).
    """
    if path is None or not Path(path).is_file():
        return []
    text = Path(path).read_text(encoding="utf-8")
    states = []
    cur = None
    for line in text.splitlines():
        m = re.match(r'^### (OL|DL)-(\d+) \u2014 "([^"]+)"', line)
        if m:
            cur = {"role": m.group(1), "index": int(m.group(2)), "name": m.group(3),
                   "share": None, "dwell": None, "examples": []}
            states.append(cur)
            continue
        m = re.match(r"share ([\d.]+) %.*mean dwell ([\d.]+) bins", line)
        if m and cur is not None:
            cur["share"] = float(m.group(1))
            cur["dwell"] = float(m.group(2))
            continue
        m = re.match(r"^- `([^`]+)`\s*\u2192\s*bins\s*(\S+)", line)
        if m and cur is not None:
            b = m.group(2).replace("\u2212", "-")
            mm = re.match(r"^(-?\d+)\.\.(-?\d+)$", b)
            if mm:
                cur["examples"].append({
                    "clip": m.group(1),
                    "lo": int(mm.group(1)),
                    "hi": int(mm.group(2)),
                })
    return states


# --------------------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------------------

def load_3d_frames(clip_ids, art_dir):
    """Return a DataFrame of source=3d smooth trajectories for the given clips (one scan)."""
    import pyarrow.dataset as ds

    f = Path(art_dir) / "clean_trajectories.parquet"
    if not f.is_file():
        raise FileNotFoundError(
            f"missing {f} (set SHRINE_ARTIFACTS); run notebook 02 first")
    clips = sorted(str(c) for c in clip_ids)
    expr = (ds.field("source") == "3d") & ds.field("clip_id").isin(clips)
    cols = ["clip_id", "role", "player", "frame_idx", "t_rel_contact_ms",
            "keypoint", "x_smooth", "y_smooth", "z_smooth"]
    tbl = ds.dataset(str(f), format="parquet").to_table(filter=expr, columns=cols)
    return tbl.to_pandas()


def representative_frame(df, clip, role, lo, hi):
    """Frame index closest to the centre of the median bin of the dominant range."""
    sub = df[(df.clip_id == clip) & (df.role == role)]
    if sub.empty:
        return None
    bmid = (lo + hi) // 2
    target = bmid * 100.0 + 50.0
    fr = (sub[["frame_idx", "t_rel_contact_ms"]]
          .drop_duplicates("frame_idx").copy())
    fr = fr[np.isfinite(fr.t_rel_contact_ms)]
    if fr.empty:
        return None
    fr = fr.assign(_d=(fr.t_rel_contact_ms - target).abs())
    fr = fr.sort_values(["_d", "frame_idx"], kind="mergesort")
    return int(fr.iloc[0].frame_idx)


def pose_at_frame(df, clip, role, frame_idx):
    """Return {keypoint: (x,y,z)} (smoothed, pelvis-relative) or None if all-NaN."""
    sub = df[(df.clip_id == clip) & (df.role == role) & (df.frame_idx == frame_idx)]
    if sub.empty:
        return None
    joints = {}
    for _, row in sub.iterrows():
        v = (row.x_smooth, row.y_smooth, row.z_smooth)
        joints[str(row.keypoint)] = np.asarray(v, dtype=np.float64)
    if not joints:
        return None
    pelvis = joints.get("pelvis")
    if pelvis is not None and np.isfinite(pelvis).all():
        joints = {k: (v - pelvis) for k, v in joints.items()}
    finite = {k: v for k, v in joints.items() if np.isfinite(v).all()}
    return finite if finite else None


# --------------------------------------------------------------------------------------
# canonical body frame + render
# --------------------------------------------------------------------------------------

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.full_like(v, np.nan)


def canonicalize(joints):
    """Return {keypoint: (lateral, up, forward)} in a canonical body frame, pelvis at origin.

    up = true vertical (raw y increases downward), lateral = shoulder line levelled to the
    horizontal plane (right -> left), forward = lateral x up.  Missing / non-finite joints
    are dropped.  Returns ({keypoint: (3,)}, basis) with basis = (lateral, up, forward).
    """
    up = np.array([0.0, -1.0, 0.0])
    lsh = joints.get("left_shoulder")
    rsh = joints.get("right_shoulder")
    if lsh is None or rsh is None:
        lateral = np.array([1.0, 0.0, 0.0])  # arbitrary fallback, still finite
    else:
        shoulder = np.asarray(lsh, dtype=np.float64) - np.asarray(rsh, dtype=np.float64)
        shoulder = shoulder - np.dot(shoulder, up) * up
        lateral = _unit(shoulder)
        if not np.isfinite(lateral).all():
            lateral = np.array([1.0, 0.0, 0.0])
    forward = np.cross(lateral, up)
    out = {}
    for k, v in joints.items():
        v = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v).all():
            continue
        out[k] = (float(np.dot(v, lateral)), float(np.dot(v, up)), float(np.dot(v, forward)))
    return out, (lateral, up, forward)


def _draw_pose(ax, joints, title):
    """Draw one stick figure into a 3d axis; joints = {keypoint: (lateral, up, forward)}."""
    ax.view_init(elev=_VIEW_ELEV, azim=_VIEW_AZIM)
    for group, bones in _BONES.items():
        color = _COLORS[group]
        for a, b in bones:
            pa = joints.get(a)
            pb = joints.get(b)
            if pa is None or pb is None:
                continue
            ax.plot([pa[0], pb[0]], [pa[2], pb[2]], [pa[1], pb[1]],
                    color=color, lw=2.4, solid_capstyle="round", solid_joinstyle="round")
    # joints as small dots (torso colour for neutral endpoints)
    for k, v in joints.items():
        ax.scatter([v[0]], [v[2]], [v[1]], s=6, c="#263238", linewidths=0)
    ax.set_xlim(-_BOX, _BOX)
    ax.set_ylim(-_BOX, _BOX)
    ax.set_zlim(-_BOX, _BOX)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, pad=6)


def _draw_placeholder(ax, title, reason):
    ax.view_init(elev=_VIEW_ELEV, azim=_VIEW_AZIM)
    ax.set_xlim(-_BOX, _BOX)
    ax.set_ylim(-_BOX, _BOX)
    ax.set_zlim(-_BOX, _BOX)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, pad=6)
    ax.text2D(0.5, 0.45, "no example", transform=ax.transAxes,
              ha="center", va="center", fontsize=9, color="#888888")
    ax.text2D(0.5, 0.30, reason, transform=ax.transAxes,
              ha="center", va="center", fontsize=7, color="#aaaaaa")


def render_body_models(out_dir=None, art_dir=None):
    """Render outputs/body_model_states.png; return a status dict (never raises on data)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir) if out_dir is not None else OUT
    art_dir = Path(art_dir) if art_dir is not None else ART

    states = parse_state_cards(out_dir / "state_cards.md")
    if not states:
        log("state_cards.md missing or unparseable; no body-model figure generated")
        return {"file": None, "n_states": 0, "n_rendered": 0, "missing": ["state_cards.md"]}

    # collect the example clips we actually need
    wanted = []
    for s in states:
        ex = s["examples"][0] if s["examples"] else None
        wanted.append((s, ex))

    clips = sorted({ex["clip"] for _, ex in wanted if ex is not None})
    frames = {}
    load_error = None
    try:
        df = load_3d_frames(clips, art_dir)
        for s, ex in wanted:
            if ex is None:
                continue
            fid = representative_frame(df, ex["clip"], s["role"], ex["lo"], ex["hi"])
            frames[(s["role"], s["index"])] = (ex["clip"], fid)
    except FileNotFoundError as e:
        load_error = str(e)
        log(f"cannot load trajectories: {e}")

    # figure layout: row 0 = OL (3 panels) + legend, row 1 = DL (4 panels)
    ol = [s for s in states if s["role"] == "OL"]
    dl = [s for s in states if s["role"] == "DL"]

    fig = plt.figure(figsize=(13.2, 6.8), dpi=130)
    gs = fig.add_gridspec(2, 4, left=0.02, right=0.98, top=0.90, bottom=0.03,
                          hspace=0.05, wspace=0.02)

    def add_panel(row, col):
        return fig.add_subplot(gs[row, col], projection="3d")

    status = {"file": OUT_NAME, "n_states": len(states), "n_rendered": 0, "missing": []}
    reports = []

    # OL row
    for i in range(3):
        ax = add_panel(0, i)
        if i < len(ol):
            s = ol[i]
            key = (s["role"], s["index"])
            title = f"{s['role']}-{s['index']}  {s['name']}"
            if load_error:
                _draw_placeholder(ax, title, "trajectories unavailable")
                status["missing"].append(title)
                continue
            rec = frames.get(key)
            if rec is None:
                _draw_placeholder(ax, title, "no example clip")
                status["missing"].append(title)
                continue
            clip, fid = rec
            joints = pose_at_frame(df, clip, s["role"], fid) if fid is not None else None
            if not joints:
                _draw_placeholder(ax, title, "pose all-NaN")
                status["missing"].append(title)
                continue
            cjoints, _ = canonicalize(joints)
            _draw_pose(ax, cjoints, title)
            status["n_rendered"] += 1
            reports.append(f"{s['role']}-{s['index']} <- {clip} frame {fid}")
        else:
            _draw_placeholder(ax, "OL", "no states")
        ax.view_init(elev=_VIEW_ELEV, azim=_VIEW_AZIM)

    # legend panel (row 0, col 3)
    leg = fig.add_subplot(gs[0, 3])
    leg.axis("off")
    import matplotlib.lines as mlines
    handles = [mlines.Line2D([], [], color=_COLORS[g], lw=3, label=_LABELS[g])
               for g in ("torso", "left_arm", "right_arm", "left_leg", "right_leg")]
    leg.legend(handles=handles, loc="center left", frameon=False, fontsize=9,
               title="26-joint pose")
    leg.text(0.0, -0.12, "canonical frame: vertical up,\nshoulder line as lateral,\n"
             "3/4 view (fixed camera)", fontsize=8, color="#555555", va="top")

    # DL row
    for i in range(4):
        ax = add_panel(1, i)
        if i < len(dl):
            s = dl[i]
            key = (s["role"], s["index"])
            title = f"{s['role']}-{s['index']}  {s['name']}"
            if load_error:
                _draw_placeholder(ax, title, "trajectories unavailable")
                status["missing"].append(title)
                continue
            rec = frames.get(key)
            if rec is None:
                _draw_placeholder(ax, title, "no example clip")
                status["missing"].append(title)
                continue
            clip, fid = rec
            joints = pose_at_frame(df, clip, s["role"], fid) if fid is not None else None
            if not joints:
                _draw_placeholder(ax, title, "pose all-NaN")
                status["missing"].append(title)
                continue
            cjoints, _ = canonicalize(joints)
            _draw_pose(ax, cjoints, title)
            status["n_rendered"] += 1
            reports.append(f"{s['role']}-{s['index']} <- {clip} frame {fid}")
        else:
            _draw_placeholder(ax, "DL", "no states")
        ax.view_init(elev=_VIEW_ELEV, azim=_VIEW_AZIM)

    fig.suptitle("Representative postures - one 26-joint 3D pose per HMM state "
                 "(median bin of each state's dominant run)",
                 fontsize=11, x=0.5, y=0.97)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUT_NAME
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    for r in reports:
        log(f"rendered {r}")
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes); "
        f"{status['n_rendered']}/{status['n_states']} rendered; "
        f"missing={status['missing'] if status['missing'] else 'none'}; peak_rss={rss_str()} MB")
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--art", default=str(ART))
    args = ap.parse_args()
    import time
    t0 = time.time()
    np.random.seed(SEED)
    status = render_body_models(out_dir=args.out, art_dir=args.art)
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB "
        f"n_rendered={status['n_rendered']}/{status['n_states']}")
    return 0 if status["n_rendered"] == status["n_states"] else 0  # missing is reported, not fatal


if __name__ == "__main__":
    raise SystemExit(main())
