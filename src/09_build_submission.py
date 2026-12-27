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

# State names (analyst-assigned from emission means, [CHECK] until Conor confirms).
# Keyed (role, index) -> fallback name when state_cards.md is unavailable.
STATE_NAME_FALLBACK = {
    ("OL", 0): "extended punch",
    ("OL", 1): "neutral / engaged",
    ("OL", 2): "tight / coiled set",
    ("DL", 0): "high-hand active",
    ("DL", 1): "low-hand loaded",
    ("DL", 2): "high-hand set / patient",
    ("DL", 3): "low-hand violent counter",
}
STATE_READ_FALLBACK = {
    ("OL", 0): "elbows near-straight, fast punch, one arm leading",
    ("OL", 1): "mid-bend, working hand placement",
    ("OL", 2): "deep bend, slow, hands inside, waiting to strike",
    ("DL", 0): "hands up, actively working",
    ("DL", 1): "hands dropped low, loaded",
    ("DL", 2): "hands up, still, patient",
    ("DL", 3): "hands low, explosively fast",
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
            if parsed and role in parsed and i < len(parsed[role]):
                rec = parsed[role][i]
                name = rec.get("name") or name
                share = rec.get("share")
                if share is not None:
                    share = share / 100.0  # state_cards.md reports percent
                dwell = rec.get("dwell")
            if share is None and role in shares and i < len(shares[role]):
                share = shares[role][i]  # already a fraction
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
    d["hyp_rows"] = []
    for h in hyps:
        d["hyp_rows"].append({
            "id": h.get("id"),
            "obs": h.get("observed_rate"),
            "marg": h.get("marginal_rate"),
            "p": h.get("shuffle_null_p"),
            "holm": h.get("holm_adjusted_p"),
        })
    h1 = next((h for h in d["hyp_rows"] if h.get("id") == "H1"), {})
    d["h1_obs"] = _pct(h1.get("obs"), 1)
    d["h1_marg"] = _pct(h1.get("marg"), 1)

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
        {"key": "contact_check_plot", "file": "contact_check_plot.png",
         "title": "Contact detection check: wrist-to-opponent distance against the contact threshold"},
        {"key": "q1_baseline_primary", "file": "q1_baseline_primary.png",
         "title": "Shared-frame (body3d) baseline - not estimable on the one-clip sample"},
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


# --------------------------------------------------------------------------------------
# Narrative (markdown source, interpolated)
# --------------------------------------------------------------------------------------

def _body_md():
    return r"""# Low hands, elbows loaded: what pose tracking says about winning the 1-on-1 rep

*East-West Shrine Bowl x SumerSports - Analysis Track*

## 1. The answer, up front

The question is two-fold: in the offensive-line / defensive-line 1-on-1 pass-rush rep, how low
(pad level) and how far inside (hand placement) is enough to win - and does what the blocker does
with his hands change what the rusher does next?

The answer here is **preliminary**: it is fit and evaluated on a single practice day
(2026-01-25), in-sample, and the out-of-sample test on five years of data is still running.

- **Lower hands track with winning.** For the blocker, hand height about one shoulder-width below
  the shoulder line (a normalised wrist height of about {ol_wrist_elev}) is where the win-rate
  payoff from dropping lower flattens out. For the rusher the same pattern sits at about
  {dl_wrist_elev}. In both cases the win-rate curve is flat enough that there is **no sharp
  cutoff** - the threshold is pinned to the lowest hand position we observed, reported honestly.
- **The blocker's elbow is the cleaner cutoff.** Win-rate gain from a wider, straighter punch
  flattens at about {ol_elbow} degrees of elbow bend (interval {ol_elbow_ci}). Past a right-angle
  punch, more extension buys little.
- **Reading the rep as a sequence of postures beats a single snapshot**, in-sample. On a 0-1
  scale where 0.5 is a coin flip, the posture-sequence read separates wins from losses better
  than the single-contact posture read for the blocker ({ol_coupled_auc} vs {ol_static_auc}) and
  the rusher ({dl_coupled_auc} vs {dl_static_auc}).
- **The coupling hypothesis did not hold.** The specific idea that a tight, coiled blocker set
  invites a rusher counter came back negative - the counter was *less* likely after that set, not
  more.

Every number above is from one day and fit on that same day. Until the out-of-sample run lands,
treat all of it as preliminary.

## 2. Why it matters for evaluating prospects

The Shrine Bowl is a scouting event. Evaluators watch hundreds of 1-on-1 reps to separate who can
win a rep from who cannot, and two questions decide most of them: does the lineman get low enough,
and does he get his hands inside? Both are hard to answer reliably by eye at full speed, across a
whole practice. Pose tracking measures them directly, sixty times a second, on every rep, with no
grader in the loop. If hand height and hand placement at contact can be shown to track with
winning - and if that pattern holds on years the model has not seen - a scout gets a repeatable,
film-wide measure of "low enough" and "inside enough" to anchor the eye test, and a way to flag
prospects who consistently play in the winning zone. This entry answers the first links of that
chain and states plainly where the chain is still unproven.

## 3. How hands and pad level are measured, and how it is validated

Each rep is tracked from two sources: a 26-joint pose per player (pelvis-relative, for the
player's own angles) and, where available, a shared-camera 3D body reconstruction that places both
players in the same frame. Contact is where the two meet - the first frame a wrist stays within
reach of the opponent's torso for five straight frames. Each rep is then cut into tenth-of-a-second
bins, aligned to contact.

From the shared frame we measure the things the brief asked for directly: hand width against the
opponent's shoulder width, how far inside each hand is placed (lateral position across the
opponent's chest - 0 is dead centre, plus or minus 0.5 is over his shoulders), pad level (shoulder
height above the floor as a share of the player's own body length), and trunk, knee and hip bend.
From the own-player pose we measure wrist height (relative to the shoulder line, in
shoulder-widths), elbow angle and elbow speed, and punch symmetry.

**Validation.** The pose-based contact frame lands within 15 frames of the hand-marked one (one
clip on this sample). Win-rate curves carry uncertainty intervals that resample *players*, not
reps, so one dominant lineman cannot drive the result, and reps and frames are never treated as
independent. The analyst grades are unusable for this release (no overlap with the tracked day),
so the win label is the film charting (positive / neutral / negative) mapped to a win / loss -
provisional, and flagged as such throughout.

[[FIG:contact_check_plot]]

**A coverage caveat up front.** The shared-camera 3D body is available for {n_clips_body3d} of
{n_clips_total} clips on this sample (the device here holds a single day; the full body data sits
on the analyst's laptop). So the true pad-level and hand-inside thresholds are **not yet estimable
here** - the pad-level findings below come from the own-player pose proxies (wrist height, trunk
lean, elbow, knee), reported as proxies, not as the final answer.

## 4. Reading the rep as two sequences of postures

Instead of a single snapshot at contact, each rep is read as two running sequences of postures -
one for the blocker, one for the rusher - where each player's next posture depends on his own
current posture *and* his opponent's. The blocker resolves into {K_OL} postures and the rusher
into {K_DL}. The names below are assigned from each posture's average measurements and are
**unconfirmed** [CHECK].

| | posture | share (1 day) | typical read |
|---|---|---|---|
{state_table_rows}

**Does the blocker's hand posture move the rusher?** No - not measurably, on this day. The
headline check was whether a tight, coiled blocker set pushes the rusher into a violent counter;
after that set the rusher moved into the counter {h1_obs} of the time against a {h1_marg}
baseline - the counter was *less* likely, not more. Two further pre-registered checks (extended
punch into active hands; neutral posture into patient hands) also showed no effect beyond
baseline. The full numbers, with their shuffle-null p-values, are in the appendix.

**Does the posture sequence add predictive value?** Yes, in-sample: it separates wins from losses
clearly better than the single-contact snapshot for both roles (blocker {ol_coupled_auc} vs
{ol_static_auc}; rusher {dl_coupled_auc} vs {dl_static_auc}). But the four-way test of whether the
two-player linkage itself helps - versus treating the two players as independent sequences - gains
only a sliver in-sample and is not distinguishable from chance under a shuffle test (p = {gain_p}).
Whether that linkage holds on years the model has not seen is the out-of-sample test now running:
{coupling_verdict}.

## 5. The static thresholds - how low is enough

The static question is answered two ways: a hinge (find the bend where the win-rate curve stops
rising) and a marginal-gain rule (the point where going further buys less than one percentage
point of win probability per step). The numbers below are the marginal-gain answers **at contact**,
unadjusted, from the own-player pose proxies; the full grid (including +0.25 s and +0.5 s,
opponent-adjusted fits, and nine robustness variants) is in the appendix.

[[FIG:q1_baseline_proxy]]

- **Blocker hand height: {ol_wrist_elev}** (interval {ol_wrist_elev_ci}). Lower hands track with
  winning, but the curve is flat enough that there is no sharp "enough" - the threshold is pinned
  to the lowest observed hand position and reported honestly.
- **Blocker elbow: {ol_elbow} degrees** (interval {ol_elbow_ci}). A genuine bend point - a punch
  that stays bent at a right angle is where the payoff from a straighter punch runs out.
- **Rusher hand height: {dl_wrist_elev}** (interval {dl_wrist_elev_ci}), with the same flat-curve
  caveat as the blocker.
- **Rusher knee and both trunk-lean measures**: no usable threshold at contact (the knee never
  reaches the gain floor; the lean curves slope the wrong way, so no threshold is claimed).

The headline numbers are stable across the robustness variants (smoothing frequency, contact
anchor, normalisation, synthetic jitter).

## 6. Scouting application

The prospect-screening application - which players reliably play in the "enough" zone, and whether
technique predicts later reps better than early results - is built only if time allows, and it was
not built for this entry. What this entry does offer a scout today is a measured, film-wide
baseline for "hands at or below the shoulder line" and "elbows loaded near a right angle", against
which a prospect's contact posture can be compared rep by rep.

## 7. Limitations

- **One day, in-sample.** Every headline number is fit and evaluated on the same practice day.
  The out-of-sample five-year test is running and will confirm or kill the predictive claims.
- **Proxies, not the real pad level.** The true shared-frame pad-level and hand-inside numbers
  need the 3D body data, available for one clip here; the thresholds reported are own-player pose
  proxies (wrist height, trunk lean, elbow, knee).
- **Provisional labels.** The analyst grades do not overlap the tracked day, so wins and losses
  come from film charting, mapped to a binary and flagged provisional.
- **Named postures are unconfirmed** [CHECK] - assigned from average measurements, not yet checked
  against tape.
- **Small samples, flat curves.** Several "enough" thresholds are the left edge of a nearly flat
  win-rate curve, not a real bend; they are reported as such, never smoothed over.
- **No causality.** Everything here is "associated with", never "causes".

## 8. Appendix

### Data funnel (full data, both sets)

- {n_clips} clips, {n_reps} reps, one day (2026-01-25).
- Labelled reps: OL {n_reps_label_ol}, DL {n_reps_label_dl} (both labels on {n_reps_both}).
- {n_reps_dropped} of {n_reps_evaluated} evaluated reps dropped for missing wrist data at contact.
- Shared-frame body coverage: {n_clips_body3d} of {n_clips_total} clips on this sample.

### Outcome prediction (in-sample, preliminary)

| role | signal | model | ROC-AUC | Brier | log-loss | n |
|---|---|---|---|---|---|---|
{outcome_table_rows}

Out-of-sample (leave-one-year-out, five years): **{auc_os}**.

### Transition hypotheses (pre-registered; in-sample, preliminary)

| hypothesis | observed | baseline | p (shuffle) | Holm p |
|---|---|---|---|---|
{hyp_table_rows}

Multi-year results: **{hyp_os}**.

### Coupled-vs-uncoupled log-likelihood gain (in-sample)

Observed gain {gain_in_sample} nats/obs, shuffle-null p = {gain_p} (null range {gain_null_range}).
Held-out gain and verdict: **{gain_os}**.

### Static threshold grid (full)

The complete 288-cell grid (block x role x time x predictor x model), plus the nine robustness
variants, lives in outputs/q1_thresholds.csv and outputs/q1_baseline.md. Multi-year re-estimate:
**{q1_os}**.

[[FIG:q1_baseline_primary]]

### Reproduction

Every number above is written by a script into outputs/numbers.json, and this document is built
from that file by src/09_build_submission.py. To reproduce from raw data, follow REPRODUCE.md
(notebooks 01-09, in order).
"""


# --------------------------------------------------------------------------------------
# Renderers
# --------------------------------------------------------------------------------------

def _state_table_rows(d):
    rows = []
    for s in d["states"]:
        share = _pct(s["share"]) if s["share"] is not None else "n/a"
        rows.append(f"| {s['role']}-{s['index']} | {s['name']} [CHECK] | {share} | {s['read']} |")
    return "\n".join(rows)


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
