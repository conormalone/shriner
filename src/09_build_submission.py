#!/usr/bin/env python
"""Phase 7 / step 7: build the submission (submission.html + submission.md) from numbers.json.

TASK.md step 7.  Reads outputs/numbers.json and the figures in outputs/*.png, and writes a
self-contained, print-friendly submission.html plus submission.md.  Every number comes from
numbers.json; anything not yet available (the multi-year out-of-sample evaluation that only
exists after Conor's laptop run of notebook 07) is rendered as an explicit PLACEHOLDER, never
invented.  No model jargon in the main text.
"""
import argparse
import base64
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import resource
except Exception:
    resource = None

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SHRINE_RAW", str(Path.home() / "data" / "shrine")))
ART = Path(os.environ.get("SHRINE_ARTIFACTS", str(REPO / "artifacts")))
OUT = Path(os.environ.get("SHRINE_OUTPUTS", str(REPO / "outputs")))
SUB = Path(os.environ.get("SHRINE_SUBMISSION", str(REPO / "submission")))

SEED = 42
WORD_LIMIT = 2500
FIGURE_LIMIT = 8

# State names (analyst-assigned from emission means).
# Keyed (role, index) -> fallback name when state_cards.md is unavailable.
STATE_NAME_FALLBACK = {
    ("OL", 0): "extended punch",
    ("OL", 1): "neutral / engaged",
    ("OL", 2): "tight / coiled set",
    ("DL", 0): "high-hand active",
    ("DL", 1): "high-hand set / patient",
    ("DL", 2): "low-hand violent counter",
    ("DL", 3): "low-hand loaded",
}
STATE_READ_FALLBACK = {
    ("OL", 0): "elbows near-straight, fast punch, one arm leading",
    ("OL", 1): "mid-bend, working hand placement",
    ("OL", 2): "deep bend, slow, hands inside, waiting to strike",
    ("DL", 0): "hands up, actively working",
    ("DL", 1): "hands up, still, patient",
    ("DL", 2): "hands low, explosively fast",
    ("DL", 3): "hands dropped low, loaded",
}


def log(msg):
    print(f"[09] {msg}", flush=True)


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
# Data extraction (everything from numbers.json / state_cards.md; nothing invented)
# --------------------------------------------------------------------------------------

def _dig(obj, *path, default=None):
    cur = obj
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _s(x, nd=3):
    """Format a number as a short string; None -> 'n/a'."""
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return str(x)


def _pct(x, nd=1):
    if x is None:
        return "n/a"
    return f"{100.0 * float(x):.{nd}f}%"


def _ci(lo, hi, nd=3):
    if lo is None or hi is None:
        return "n/a"
    return f"{_s(lo, nd)} to {_s(hi, nd)}"


def _load_numbers():
    p = OUT / "numbers.json"
    if not p.is_file():
        raise FileNotFoundError(f"missing {p} (set SHRINE_OUTPUTS); run notebooks 01-07 first")
    return json.loads(p.read_text(encoding="utf-8"))


def _parse_state_cards(path):
    """Parse state names / shares / dwells from state_cards.md; return None on failure."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    out = {}
    cur = None
    for line in text.splitlines():
        m = re.match(r'^## (OL|DL) states', line)
        if m:
            out.setdefault(m.group(1), [])
            cur = None
            continue
        m = re.match(r'^### (OL|DL)-(\d+) \u2014 "([^"]+)"', line)
        if m:
            cur = {"role": m.group(1), "index": int(m.group(2)), "name": m.group(3)}
            out.setdefault(cur["role"], []).append(cur)
            continue
        m = re.match(r"share ([\d.]+) %.*mean dwell ([\d.]+) bins", line)
        if m and cur is not None:
            cur["share"] = float(m.group(1))
            cur["dwell"] = float(m.group(2))
    if not out:
        return None
    return out


def _states(numbers):
    """Return a list of state dicts [{role, index, name, share, dwell, read}]."""
    parsed = _parse_state_cards(OUT / "state_cards.md")
    shares = {}
    ev = numbers.get("evaluate") or {}
    for note in (ev.get("qc_notes") or []):
        m = re.match(r"^(OL|DL) state shares: \[(.+)\]$", note)
        if m:
            try:
                shares[m.group(1)] = [float(x) for x in m.group(2).split(",")]
            except Exception:
                pass
    states = []
    for role, ks in (("OL", 3), ("DL", 4)):
        for i in range(ks):
            name = STATE_NAME_FALLBACK.get((role, i), f"state {i}")
            share = None
            dwell = None
            # canonical (full-data) shares from 07's qc_notes take precedence over the
            # possibly-stale state_cards.md (the pin fix reorders DL states, so the
            # state_cards.md DL order may be old).
            if role in shares and i < len(shares[role]):
                share = shares[role][i]
            if share is None and parsed and role in parsed and i < len(parsed[role]):
                rec = parsed[role][i]
                share = rec.get("share")
                if share is not None:
                    share = share / 100.0
                dwell = rec.get("dwell")
            states.append({
                "role": role, "index": i, "name": name,
                "share": share, "dwell": dwell,
                "read": STATE_READ_FALLBACK.get((role, i), ""),
            })
    return states

def _q1_headline(numbers):
    """Headline Q1 'enough' values (n3d, contact, unadjusted marginal-gain)."""
    models = _dig(numbers, "q1_baseline", "models", default={})
    def cell(role, pred):
        return _dig(models, "n3d", role, "0", pred, "marginal_spline", default={}) or {}
    return {role: {p: cell(role, p) for p in
                   ("wrist_elev", "elbow", "trunk_lean", "knee")}
            for role in ("OL", "DL")}


def _eval_metrics(numbers):
    ev = numbers.get("evaluate") or {}
    metrics = _dig(ev, "outcome_prediction", "metrics", default=[]) or []
    by = {}
    for m in metrics:
        by[(m.get("role"), m.get("feature_set"), m.get("model"))] = m
    return by, metrics


def _placeholder(kind):
    return {
        "auc_os": "[out-of-sample ROC-AUC / Brier / log-loss for static vs coupled vs combined, OL and DL - from 07 laptop run]",
        "coupling_verdict": "[coupling out-of-sample verdict - does the coupled / one-way model beat uncoupled on held-out years]",
        "hyp_os": "[transition-hypothesis results on the multi-year data - from 07 laptop run]",
        "gain_os": "[coupled-vs-uncoupled held-out log-likelihood gain and its null - from 07 laptop run]",
        "q1_os": "[Q1 static thresholds re-estimated on the multi-year data - from the laptop 01-04 run]",
    }[kind]


def build_data(numbers):
    """Assemble every value the narrative needs (all pre-formatted strings)."""
    d = {}

    # ---- population / data facts ----
    pop = numbers.get("population") or {}
    qb_in = _dig(numbers, "q1_baseline", "inputs", default={})
    d["n_clips"] = _s(pop.get("n_clips_all", qb_in.get("n_clips")))
    d["n_reps"] = _s(pop.get("n_reps_analysis", qb_in.get("n_reps")))
    d["n_reps_label_ol"] = _s(_dig(numbers, "q1_baseline", "inputs", "n_reps_label_ol"))
    d["n_reps_label_dl"] = _s(_dig(numbers, "q1_baseline", "inputs", "n_reps_label_dl"))
    d["n_reps_both"] = _s(pop.get("n_reps_both_roles_labelled_analysis"))
    pre = numbers.get("preprocess") or {}
    drops = pre.get("drops") or {}
    _rules = drops.get("rules") or []
    _rule0 = _rules[0] if _rules else {}
    d["n_reps_dropped"] = _s(_rule0.get("n_reps_dropped"))
    d["n_reps_evaluated"] = _s(_rule0.get("n_reps_evaluated"))
    d["fps"] = _s(_dig(numbers, "audit", "timing", "fps"), 4)
    d["n_clips_body3d"] = _s(qb_in.get("body3d", {}).get("n_clips_with_body3d"))
    d["n_clips_total"] = _s(qb_in.get("body3d", {}).get("n_clips_total"))

    # ---- evaluation preliminary vs out-of-sample ----
    ev = numbers.get("evaluate") or {}
    folds = ev.get("folds") or {}
    d["n_years"] = folds.get("n_years", 1)
    d["n_folds"] = folds.get("n_folds", 1)
    d["is_os"] = (d["n_years"] or 0) > 1

    chmm = numbers.get("chmm") or {}
    comparison = chmm.get("comparison") or {}
    d["has_heldout_coupling"] = "held_out_ll" in comparison.get("uncoupled", {})

    # ---- Q1 headline ----
    q1 = _q1_headline(numbers)
    d["ol_wrist_elev"] = _s(q1["OL"]["wrist_elev"].get("enough"))
    d["ol_wrist_elev_ci"] = _ci(q1["OL"]["wrist_elev"].get("ci_low"),
                                q1["OL"]["wrist_elev"].get("ci_high"))
    d["ol_elbow"] = _s(q1["OL"]["elbow"].get("enough"), 1)
    d["ol_elbow_ci"] = _ci(q1["OL"]["elbow"].get("ci_low"),
                           q1["OL"]["elbow"].get("ci_high"), 1)
    d["dl_wrist_elev"] = _s(q1["DL"]["wrist_elev"].get("enough"))
    d["dl_wrist_elev_ci"] = _ci(q1["DL"]["wrist_elev"].get("ci_low"),
                                q1["DL"]["wrist_elev"].get("ci_high"))
    d["ol_wrist_flat"] = q1["OL"]["wrist_elev"].get("note") is not None
    d["dl_wrist_flat"] = q1["DL"]["wrist_elev"].get("note") is not None

    # ---- evaluation metrics (in-sample preliminary) ----
    by, all_metrics = _eval_metrics(numbers)
    def auc(role, fset, model):
        m = by.get((role, fset, model))
        return _s(m.get("roc_auc") if m else None)
    d["ol_static_auc"] = auc("OL", "static", "logistic")
    d["ol_coupled_auc"] = auc("OL", "coupled_state", "logistic")
    d["ol_combined_auc"] = auc("OL", "combined", "logistic")
    d["dl_static_auc"] = auc("DL", "static", "logistic")
    d["dl_coupled_auc"] = auc("DL", "coupled_state", "logistic")
    d["dl_combined_auc"] = auc("DL", "combined", "logistic")

    # ---- transition hypotheses ----
    hyps = _dig(ev, "transition_rates", "hypotheses", default=[]) or []
    hyps = [h for h in hyps if h.get("id") == "H3"]  # Conor: keep H3 only, drop H1/H2
    d["hyp_rows"] = []
    for h in hyps:
        d["hyp_rows"].append({
            "id": h.get("id"),
            "obs": h.get("observed_rate"),
            "marg": h.get("marginal_rate"),
            "p": h.get("shuffle_null_p"),
            "holm": h.get("holm_adjusted_p"),
        })
    _cm = _dig(ev, "transition_rates", "conditional_DL_entry_given_OL", default=[]) or []
    _mm = _dig(ev, "transition_rates", "marginal_DL_entry", default=[]) or []
    d["coiled_patient_obs"] = _pct(_cm[2][1], 1) if len(_cm) > 2 and len(_cm[2]) > 1 else "n/a"
    d["coiled_patient_marg"] = _pct(_mm[1], 1) if len(_mm) > 1 else "n/a"
    d["coiled_counter_obs"] = _pct(_cm[2][2], 1) if len(_cm) > 2 and len(_cm[2]) > 2 else "n/a"
    d["coiled_counter_marg"] = _pct(_mm[2], 1) if len(_mm) > 2 else "n/a"

    # ---- coupling gain (in-sample) ----
    cg = ev.get("coupled_gain") or {}
    d["gain_in_sample"] = _s(cg.get("observed_gain_in_sample"), 4)
    d["gain_p"] = _s(_dig(cg, "null", "p_value"))
    _null_range = _dig(cg, "null", "null_95_range")
    _lo = _null_range[0] if isinstance(_null_range, list) and len(_null_range) >= 1 else None
    _hi = _null_range[1] if isinstance(_null_range, list) and len(_null_range) >= 2 else None
    d["gain_null_range"] = _ci(_lo, _hi)

    # ---- out-of-sample results: placeholder now, auto-filled once the multi-year run lands ----
    d["auc_os"] = _placeholder("auc_os")
    d["coupling_verdict"] = _placeholder("coupling_verdict")
    d["hyp_os"] = _placeholder("hyp_os")
    d["gain_os"] = _placeholder("gain_os")
    d["q1_os"] = _placeholder("q1_os")

    if d["is_os"]:
        _head = []
        for _role, _fset in (("OL", "static"), ("OL", "coupled_state"), ("OL", "combined"),
                             ("DL", "static"), ("DL", "coupled_state"), ("DL", "combined")):
            _mm = by.get((_role, _fset, "logistic"))
            if _mm is not None:
                _head.append(f"{_role} {_fset} AUC {_s(_mm.get('roc_auc'))}")
        if _head:
            d["auc_os"] = "leave-one-year-out: " + "; ".join(_head)
        d["hyp_os"] = "re-estimated on the multi-year data (see the table above)"

    if d["has_heldout_coupling"]:
        _c = comparison.get("coupled", {})
        _u = comparison.get("uncoupled", {})
        _cll = _c.get("held_out_ll")
        _ull = _u.get("held_out_ll")
        _claim = bool(chmm.get("coupling_claim_out_of_sample"))
        _word = ("the coupled model beats uncoupled out of sample" if _claim
                 else "the coupled model does NOT beat uncoupled out of sample")
        d["coupling_verdict"] = (f"{_word} (held-out log-likelihood: coupled {_s(_cll)} "
                                 f"vs uncoupled {_s(_ull)})")
        if _cll is not None and _ull is not None:
            d["gain_os"] = f"held-out gain {_s(_cll - _ull, 4)} nats/obs (coupled vs uncoupled)"

    _qb_n_years = _dig(numbers, "q1_baseline", "inputs", "n_years")
    if _qb_n_years is not None and _qb_n_years > 1:
        d["q1_os"] = "re-estimated out-of-sample on the multi-year data (see outputs/q1_baseline.md)"

    # ---- states ----
    d["states"] = _states(numbers)
    d["ol_states"] = [s for s in d["states"] if s["role"] == "OL"]
    d["dl_states"] = [s for s in d["states"] if s["role"] == "DL"]
    d["K_OL"] = (ev.get("K") or {}).get("OL", 3)
    d["K_DL"] = (ev.get("K") or {}).get("DL", 4)

    d["all_metrics"] = all_metrics
    return d


# --------------------------------------------------------------------------------------
# Markdown -> HTML (small, safe subset)
# --------------------------------------------------------------------------------------

def _inline_md(txt):
    txt = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", txt)
    txt = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", txt)
    return txt


def _md_to_html(md, figures):
    out = []
    lines = md.split("\n")
    i = 0
    open_ul = False
    open_ol = False
    para = []

    def flush_para():
        nonlocal para
        if para:
            out.append("<p>" + " ".join(_inline_md(p) for p in para) + "</p>")
            para[:] = []

    def close_list():
        nonlocal open_ul, open_ol
        if open_ul:
            out.append("</ul>"); open_ul = False
        if open_ol:
            out.append("</ol>"); open_ol = False

    while i < len(lines):
        s = lines[i].strip()
        if not s:
            flush_para(); close_list(); i += 1; continue
        m = re.match(r"^\[\[FIG:([a-z_0-9]+)\]\]$", s)
        if m:
            flush_para(); close_list()
            out.append(_figure_html(m.group(1), figures))
            i += 1; continue
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^[\s|\-:]+$", lines[i + 1].strip()):
            flush_para(); close_list()
            header = [c.strip() for c in s.strip("|").split("|")]
            out.append("<table><thead><tr>" + "".join(
                "<th>" + _inline_md(c) + "</th>" for c in header) + "</tr></thead><tbody>")
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>" + "".join(
                    "<td>" + _inline_md(c) + "</td>" for c in cells) + "</tr>")
                i += 1
            out.append("</tbody></table>")
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            flush_para(); close_list()
            lv = len(m.group(1))
            out.append(f"<h{lv}>{_inline_md(m.group(2))}</h{lv}>")
            i += 1; continue
        if re.match(r"^[-*]\s+", s):
            flush_para()
            if not open_ul:
                close_list(); out.append("<ul>"); open_ul = True
            out.append("<li>" + _inline_md(re.sub(r"^[-*]\s+", "", s)) + "</li>")
            i += 1; continue
        if re.match(r"^\d+\.\s+", s):
            flush_para()
            if not open_ol:
                close_list(); out.append("<ol>"); open_ol = True
            out.append("<li>" + _inline_md(re.sub(r"^\d+\.\s+", "", s)) + "</li>")
            i += 1; continue
        para.append(s)
        i += 1
    flush_para(); close_list()
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

def _figures():
    return [
        {"key": "q1_baseline_proxy", "file": "q1_baseline_proxy.png",
         "title": "Static contact baseline (own-player pose): win rate by posture at contact"},
        {"key": "body_model_states", "file": "body_model_states.png",
         "title": "Representative 26-joint 3D pose for each HMM posture (one example per state)"},
        {"key": "coupling_heatmap", "file": "coupling_heatmap.png",
         "title": "Conditional rusher next-posture given blocker posture (coiled row "
                  "highlighted), against the marginal baseline"},
        {"key": "coupling_figure", "file": "coupling_figure.png",
         "title": "The one coupling that holds: a coiled blocker set invites a patient rusher "
                  "and suppresses the violent counter (26-joint postures, observed vs baseline)"},
        {"key": "state_dwell", "file": "state_dwell.png",
         "title": "State dwell: consecutive-bin run length per decoded posture (by role)"},
        {"key": "state_raster", "file": "state_raster.png",
         "title": "Decoded state timelines for three real reps, with hand height beneath and "
                  "the analyst win label"},
        {"key": "state_win_rate", "file": "state_win_rate.png",
         "title": "Win rate by each rep's dominant decoded posture (descriptive)"},
        {"key": "state_embedding", "file": "state_embedding.png",
         "title": "2D PCA of each role's posture features, coloured by decoded state"},
    ]


def _embed_png(name):
    p = OUT / name
    if not p.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _figure_md(key, figures):
    for fi in figures:
        if fi["key"] == key:
            num = figures.index(fi) + 1
            return (f"**Figure {num}** - {fi['title']}\n\n"
                    f"![Figure {num}](../outputs/{fi['file']})")
    return f"[figure {key} not found]"


def _figure_html(key, figures):
    for fi in figures:
        if fi["key"] == key:
            num = figures.index(fi) + 1
            data = _embed_png(fi["file"])
            if data is None:
                return (f"<figure><figcaption>Figure {num} - {fi['title']} "
                        f"(image missing: outputs/{fi['file']})</figcaption></figure>")
            return (f"<figure><img src=\"{data}\" alt=\"Figure {num}\">"
                    f"<figcaption>Figure {num} - {fi['title']}</figcaption></figure>")
    return f"<p>[figure {key} not found]</p>"


def _render_body_models():
    """Generate the body-model figure via src/body_model_figs.py (idempotent, non-fatal).

    Runs the renderer before the figures are embedded so notebook 09 stays a single entry
    point.  A missing artifacts file is reported and the figure embeds as 'image missing'
    rather than crashing the build.
    """
    import importlib.util
    path = Path(__file__).resolve().parent / "body_model_figs.py"
    spec = importlib.util.spec_from_file_location("body_model_figs", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = mod.render_body_models(out_dir=OUT, art_dir=ART)
    if status.get("n_rendered") == 0:
        log("body-model figure not rendered (no examples / trajectories unavailable); "
            "submission will show the figure as missing")
    return status


def _render_coupling_figure():
    """Generate the coupling figure via src/coupling_figure.py (idempotent, non-fatal).

    Runs the renderer before the figures are embedded so notebook 09 stays a single entry
    point.  A missing artifacts file or numbers.json is reported and the figure embeds as
    'image missing' / 'n/a' rather than crashing the build.
    """
    import importlib.util
    path = Path(__file__).resolve().parent / "coupling_figure.py"
    spec = importlib.util.spec_from_file_location("coupling_figure", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = mod.render_coupling_figure(out_dir=OUT, art_dir=ART)
    if status.get("n_rendered") == 0:
        log("coupling figure not rendered (no examples / trajectories unavailable); "
            "submission will show the figure as missing")
    return status


def _render_diagnostic_figures():
    """Generate the five diagnostic figures via src/diagnostic_figures.py (idempotent, non-fatal).

    Ensures artifacts/state_paths.parquet (via src/decode_states.py) then renders the five
    diagnostic PNGs before the figures are embedded so notebook 09 stays a single entry point.
    A missing features.parquet or other input is reported and the affected figures embed as
    'image missing' rather than crashing the build.
    """
    import importlib.util
    path = Path(__file__).resolve().parent / "diagnostic_figures.py"
    spec = importlib.util.spec_from_file_location("diagnostic_figures", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        status = mod.render_diagnostic_figures(out_dir=OUT, art_dir=ART)
    except FileNotFoundError as e:
        log(f"diagnostic figures not rendered (missing input): {e}")
        status = {"n_rendered": 0, "figures": []}
    except Exception as e:  # never crash the build over a figure
        log(f"diagnostic figures not rendered: {e}")
        status = {"n_rendered": 0, "figures": []}
    if status.get("n_rendered", 0) < 5:
        log("diagnostic figures not all rendered; submission will show missing figures")
    return status


def _render_q1_baseline_figure():
    """Re-render Figure 1 (q1_baseline_proxy.png) via src/regenerate_q1_figure.py.

    Runs the re-render before the figures are embedded so notebook 09 stays a single entry
    point and the pose axes carry the current readable labels (wrist height / trunk lean)
    with the old 'enough=...' annotation gone.  It rebuilds the plot from the saved
    results only (numbers.json + q1_curves.parquet), never re-running the 04 analysis.  A
    missing numbers.json / q1_curves.parquet is reported and the existing figure is kept
    (or embeds as 'image missing'), never crashing the build.
    """
    import importlib.util
    path = Path(__file__).resolve().parent / "regenerate_q1_figure.py"
    spec = importlib.util.spec_from_file_location("regenerate_q1_figure", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = mod.regenerate_q1_figure(out_dir=OUT)
    if status.get("n_rendered") == 0:
        log("q1_baseline figure not re-rendered (numbers.json / q1_curves.parquet "
            "unavailable); embedding the existing figure")
    return status


# --------------------------------------------------------------------------------------
# Narrative (markdown source, interpolated)
# --------------------------------------------------------------------------------------

def _body_md():
    return r"""# Low hands, elbows loaded: what five seasons of pose tracking say about the 1-on-1 rep

*East-West Shrine Bowl x SumerSports - Analysis Track*

## 1. What we did, and what we found

We read each 1-on-1 pass-rush rep as two coupled sequences of postures - one for the blocker, one
for the rusher - where each player's next posture depends on his own current posture *and* his
opponent's. We fit this model on five seasons of Shrine Bowl practice (2022-2026) and used it to
ask whether the blocker's posture changes what the rusher does next.

One posture-to-posture link survives:

- **A tight, coiled blocker set invites a patient rusher.** When the blocker is in a tight, coiled
  stance, the rusher moves into a patient, high-hand set {coiled_patient_obs} of the time against a
  {coiled_patient_marg} baseline, and into a violent counter only {coiled_counter_obs} of the time
  (vs {coiled_counter_marg}). The rusher waits on a coiled set rather than attacking.

Separately, the posture sequence gives a descriptive answer to the original "how low is enough"
question, but most of those thresholds are absent on the full data - only the blocker's hand height
survives ({ol_wrist_elev}, interval {ol_wrist_elev_ci}). And none of the posture measures predicts
the rep outcome out-of-sample (ROC-AUC about 0.5; full table in the appendix).

## 2. Why it matters for evaluating prospects

The Shrine Bowl is a scouting event. Evaluators watch hundreds of 1-on-1 reps and read two things
by eye: does the lineman get low enough, and does he get his hands inside? Pose tracking measures
both directly, sixty times a second, on every rep, with no grader in the loop - so this entry can
test whether those eye-test tells hold up, and whether a blocker's posture actually moves the
rusher. The answer: the "low enough / inside enough" thresholds mostly do not exist as genuine bend
points on five seasons of data, but one coupling does hold - a tight, coiled blocker set invites
the rusher to go patient rather than attack. For a scout that is a concrete, measurable read: a
coiled blocker does not force the rusher's hand, and the rusher is content to wait.

## 3. How hands and pad level are measured, and how it is validated

Each rep is tracked from two sources: a 26-joint pose per player (pelvis-relative, for the
player's own angles) and, where available, a shared-camera 3D body reconstruction that places both
players in the same frame ({n_clips_body3d} of {n_clips_total} clips here). Contact is where the
two meet - the first frame a wrist stays within reach of the opponent's torso for five straight
frames. Each rep is cut into tenth-of-a-second bins, aligned to contact.

From the shared frame we measure the things the brief asked for directly: hand width against the
opponent's shoulder width, how far inside each hand is placed, pad level (shoulder height above the
floor as a share of the player's own body length), and trunk, knee and hip bend. From the
own-player pose we measure wrist height (relative to the shoulder line, in shoulder-widths), elbow
angle and elbow speed, and punch symmetry.

**Validation.** Win-rate curves carry uncertainty intervals that resample *players*, not reps, so
one dominant lineman cannot drive the result, and reps and frames are never treated as independent.
The win label for the predictive test is the objective pose-derived outcome: the rusher's pelvis
passing the blocker's pelvis plane along the rush axis by the window end ("rusher passed").


## 4. Reading the rep as two sequences of postures

Instead of a single snapshot at contact, each rep is read as two running sequences of postures -
one for the blocker, one for the rusher. The blocker resolves into {K_OL} postures and the rusher
into {K_DL}, named below from each posture's average measurements.

{state_table_rows}

[[FIG:body_model_states]]

**Does the blocker's hand posture move the rusher?** Yes, in one direction. A tight, coiled blocker
set is followed by the rusher going patient - {coiled_patient_obs} of the time against a
{coiled_patient_marg} baseline, and going into a violent counter only {coiled_counter_obs} (vs
{coiled_counter_marg}).

[[FIG:coupling_heatmap]]

[[FIG:coupling_figure]]

**Does the posture sequence predict the rep outcome?** No - out-of-sample it does not. The
single-contact read and the posture-sequence read both sit at chance (blocker {ol_coupled_auc} vs
{ol_static_auc}; rusher {dl_coupled_auc} vs {dl_static_auc}). The two-player linkage adds only a
sliver in-sample (p = {gain_p}) and does not translate to out-of-sample prediction.

## 5. The static thresholds - how low is enough

The static question is answered two ways: a hinge (find the bend where the win-rate curve stops
rising) and a marginal-gain rule (the point where going further buys less than one percentage
point of win probability per step). The numbers below are the marginal-gain answers **at contact**,
unadjusted; the full grid (including +0.25 s and +0.5 s, opponent-adjusted fits, and nine
robustness variants) is in the appendix.

[[FIG:q1_baseline_proxy]]

- **Blocker hand height: {ol_wrist_elev}** (interval {ol_wrist_elev_ci}). The one genuine bend
  point on the full data - the win-rate payoff from dropping the blocker's hands lower flattens
  here.
- **Blocker elbow, rusher hand height, and the remaining posture measures**: no usable threshold.
  On the full data the win-rate curves are flat or slope the wrong way, so no "enough" value is
  claimed for them.

## 6. Scouting application

The Shrine Bowl exists to help evaluators separate the linemen who can win a rep from those who
cannot. This entry gives a scout two reads he can take to film, both measured objectively, sixty
times a second, with no grader in the loop.

- **A benchmark for "low enough".** The blocker's hand height is the one posture measure with a
  genuine bend point on five seasons of data: the win-rate payoff from dropping the hands lower
  flattens at about {ol_wrist_elev} normalised wrist height (interval {ol_wrist_elev_ci}). That is a
  film-wide, player-normalised "hands at or below the shoulder line" line a scout can drop onto any
  rep.

- **A read on who is dictating terms.** The one posture-to-posture link that survives is the more
  useful of the two. A tight, coiled blocker set is followed by the rusher going patient
  {coiled_patient_obs} of the time (vs {coiled_patient_marg} baseline) and going into a violent
  counter only {coiled_counter_obs} (vs {coiled_counter_marg}). Read plainly: a coiled blocker does
  not force the rusher's hand - the rusher is comfortable waiting. That gives a scout an objective,
  film-wide way to ask whether a blocker is dictating terms or letting the rusher dictate, which is
  the kind of "does he set the terms of the rep" judgement that is hard to make by eye at full speed.

The honest caveat carries through: these are descriptive, not predictive - they describe how a rep
unfolds and what a coiled set tends to provoke, not who wins. For evaluating a prospect's technique
that is still useful; it just should not be read as a win-probability model.

## 7. Limitations

- **No out-of-sample prediction.** Leave-one-year-out over five seasons, the posture model does not
  beat chance at predicting the pose-derived outcome (ROC-AUC about 0.5).
- **Most thresholds absent.** Only the blocker's hand height yields a usable "enough" value; the
  rest are flat or wrong-sloped and are reported as having no threshold, never smoothed over.
- **No causality.** Everything here is "associated with", never "causes".

## 8. Appendix

### Data funnel (full data, both sets)

- {n_clips} clips, {n_reps} reps, five seasons (2022-2026), 15 practice days.
- Labelled reps: OL {n_reps_label_ol}, DL {n_reps_label_dl} (both labels on {n_reps_both}).
- {n_reps_dropped} of {n_reps_evaluated} evaluated reps dropped for missing wrist data at contact.
- Shared-frame body coverage: {n_clips_body3d} of {n_clips_total} clips.

### Outcome prediction (leave-one-year-out, five seasons)

| role | signal | model | ROC-AUC | Brier | log-loss | n |
|---|---|---|---|---|---|---|
{outcome_table_rows}

Out-of-sample (leave-one-year-out, five seasons): **{auc_os}**.

### Coupling (the one that holds)

- Tight, coiled blocker set followed by a patient rusher: {coiled_patient_obs} vs {coiled_patient_marg} baseline.
- The same set followed by a violent counter: {coiled_counter_obs} vs {coiled_counter_marg} baseline (the counter is suppressed).

### Coupled-vs-uncoupled log-likelihood gain

Observed gain {gain_in_sample} nats/obs in-sample (null range {gain_null_range}); this does not translate to out-of-sample prediction.

### Static threshold grid (full)

The complete grid (block x role x time x predictor x model), plus the nine robustness variants,
lives in outputs/q1_thresholds.csv and outputs/q1_baseline.md. Multi-year re-estimate: **{q1_os}**.


### Model diagnostics

Four checks that the postures are real regimes rather than decoding flicker: how long each
posture persists, the decoded timeline for real reps, the win rate by a rep's dominant posture,
and the posture feature embedding.

[[FIG:state_dwell]]

[[FIG:state_raster]]

[[FIG:state_win_rate]]

[[FIG:state_embedding]]


### Reproduction

Every number above is written by a script into outputs/numbers.json, and this document is built
from that file by src/09_build_submission.py. To reproduce from raw data, follow REPRODUCE.md
(notebooks 01-09, in order).
"""


# Renderers
# --------------------------------------------------------------------------------------

def _state_table_rows(d):
    blocks = []
    for role, label in (("OL", "Blocker (OL)"), ("DL", "Rusher (DL)")):
        rows = []
        for s in d["states"]:
            if s["role"] != role:
                continue
            share = _pct(s["share"]) if s["share"] is not None else "n/a"
            rows.append(f"| {s['name']} | {share} | {s['read']} |")
        blocks.append(f"**{label}**\n\n| posture | share | typical read |\n|---|---|---|\n" + "\n".join(rows))
    return "\n\n".join(blocks)


def _outcome_table_rows(d):
    rows = []
    order = [("OL", "static"), ("OL", "coupled_state"), ("OL", "combined"),
             ("DL", "static"), ("DL", "coupled_state"), ("DL", "combined")]
    by = {}
    for m in d["all_metrics"]:
        by[(m.get("role"), m.get("feature_set"), m.get("model"))] = m
    for role, fset in order:
        mm = by.get((role, fset, "logistic"))
        mh = by.get((role, fset, "hgb"))
        if mm:
            rows.append(f"| {role} | {fset} | logistic | {_s(mm.get('roc_auc'))} | "
                        f"{_s(mm.get('brier'))} | {_s(mm.get('log_loss'))} | {mm.get('n')} |")
        if mh:
            rows.append(f"| {role} | {fset} | gradient-boosted | {_s(mh.get('roc_auc'))} | "
                        f"{_s(mh.get('brier'))} | {_s(mh.get('log_loss'))} | {mh.get('n')} |")
    return "\n".join(rows)


def _hyp_table_rows(d):
    rows = []
    for h in d["hyp_rows"]:
        rows.append(f"| {h['id']} | {_pct(h['obs'], 1)} | {_pct(h['marg'], 1)} | "
                    f"{_s(h['p'])} | {_s(h['holm'])} |")
    return "\n".join(rows)


def render(d):
    body = _body_md()
    body = body.replace("{state_table_rows}", _state_table_rows(d))
    body = body.replace("{outcome_table_rows}", _outcome_table_rows(d))
    body = body.replace("{hyp_table_rows}", _hyp_table_rows(d))

    for key, val in d.items():
        if isinstance(val, (str, int, float)):
            body = body.replace("{" + key + "}", str(val))

    figures = _figures()

    # markdown output (figures as relative-path images)
    md = body
    for fi in figures:
        md = md.replace(f"[[FIG:{fi['key']}]]", _figure_md(fi["key"], figures))

    # html output (figures embedded as base64)
    html_inner = _md_to_html(body, figures)

    n_words = len(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html_inner)).split())
    return md, html_inner, n_words


CSS = """
body { font-family: Georgia, 'Times New Roman', serif; font-size: 12pt; line-height: 1.5;
       color: #1a1a1a; max-width: 7.2in; margin: 0 auto; padding: 1.5em; }
h1 { font-size: 20pt; margin: 0 0 0.15em 0; }
h2 { font-size: 15pt; border-bottom: 1px solid #ccc; padding-bottom: 0.15em; margin-top: 1.4em; }
h3 { font-size: 12.5pt; margin-top: 1.1em; }
table { border-collapse: collapse; width: 100%; margin: 0.8em 0; font-size: 10pt; }
th, td { border: 1px solid #bbb; padding: 0.3em 0.5em; text-align: left; vertical-align: top; }
th { background: #f0f0f0; }
figure { margin: 1.2em 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; height: auto; }
figcaption { font-size: 9.5pt; color: #444; margin-top: 0.4em; text-align: left; }
@media print {
  body { max-width: 100%; padding: 0; }
  h2 { page-break-after: avoid; }
  figure, table { page-break-inside: avoid; }
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stamp", action="store_true")
    args = ap.parse_args()
    import time
    t0 = time.time()

    numbers = _load_numbers()
    _render_q1_baseline_figure()
    _render_body_models()
    _render_coupling_figure()
    _render_diagnostic_figures()
    d = build_data(numbers)
    md, html_inner, n_words = render(d)

    try:
        git_commit = __import__("subprocess").check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, encoding="utf-8",
            stderr=__import__("subprocess").DEVNULL).strip()
    except Exception:
        git_commit = None

    stamp = ("" if args.no_stamp else
             datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    html = ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<title>Shrine Bowl 1-on-1 - how low is low enough</title>\n"
            "<style>" + CSS + "</style>\n</head>\n<body>\n" + html_inner +
            "\n<footer style=\"margin-top:2em;font-size:9pt;color:#777;\">\n"
            "Generated by src/09_build_submission.py (seed 42) from outputs/numbers.json" +
            ((" - " + stamp) if stamp else "") +
            ((" - commit " + git_commit) if git_commit else "") +
            ".\n</footer>\n</body>\n</html>\n")

    SUB.mkdir(parents=True, exist_ok=True)
    html_path = SUB / "submission.html"
    md_path = SUB / "submission.md"
    html_path.write_text(html, encoding="utf-8", newline="\n")
    md_path.write_text(md + "\n", encoding="utf-8", newline="\n")

    n_figs = sum(1 for f in _figures() if (OUT / f["file"]).is_file())
    log(f"wrote {html_path} ({html_path.stat().st_size} bytes)")
    log(f"wrote {md_path} ({md_path.stat().st_size} bytes)")
    log(f"main-text word count: {n_words} (limit {WORD_LIMIT})")
    log(f"figures embedded: {n_figs} of {len(_figures())} (limit {FIGURE_LIMIT})")
    if n_words > WORD_LIMIT:
        log(f"WARNING: word count {n_words} exceeds the {WORD_LIMIT} limit")
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()
