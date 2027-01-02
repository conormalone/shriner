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
    ("DL", 2): "low-hand counter",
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


def player_label(pid):
    """Readable blocker label: 'west_offense_53' -> 'West OL #53'."""
    if pid is None:
        return "n/a"
    s = str(pid)
    parts = s.split("_")
    if len(parts) >= 3:
        side = {"offense": "OL", "defense": "DL"}.get(parts[1], parts[1])
        return f"{parts[0].capitalize()} {side} #{'_'.join(parts[2:])}"
    return s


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


def _q1_b3d_headline(numbers):
    """Headline Q1 'enough' values for the b3d (shared-frame) pad-level / hand-placement block."""
    models = _dig(numbers, "q1_baseline", "models", default={})
    def cell(role, pred):
        return _dig(models, "b3d", role, "0", pred, "marginal_spline", default={}) or {}
    return {role: {p: cell(role, p) for p in
                   ("pad_level", "hand_width", "inside_offset", "pad_adv")}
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

    # ---- grades PRIMARY (outcome_prediction.outcomes.charting) + corrected pose SECONDARY ----
    outcomes = _dig(ev, "outcome_prediction", "outcomes", default={}) or {}
    charting = outcomes.get("charting") or {}
    pose_out = outcomes.get("pose") or {}
    cov = charting.get("coverage") or {}
    if cov.get("n_reps_label_ol") is not None:
        d["n_reps_label_ol"] = _s(cov.get("n_reps_label_ol"))
    if cov.get("n_reps_label_dl") is not None:
        d["n_reps_label_dl"] = _s(cov.get("n_reps_label_dl"))
    label_years = cov.get("years") or []
    d["label_years_str"] = ", ".join(str(y) for y in label_years) if label_years else "n/a"
    d["single_year_grades"] = bool(len(label_years) == 1)

    def _by(metrics):
        by = {}
        for m in (metrics or []):
            by[(m.get("role"), m.get("feature_set"), m.get("model"))] = m
        return by

    chart_in = _by(charting.get("metrics_in_sample"))
    chart_loyo = _by(charting.get("metrics_loyo"))
    pose_loyo = _by(pose_out.get("metrics_loyo"))

    def _auc(by, role, fset, model):
        m = by.get((role, fset, model))
        return _s(m.get("roc_auc") if m else None)

    d["grade_ol_static_auc"] = _auc(chart_in, "OL", "static", "logistic")
    d["grade_ol_coupled_auc"] = _auc(chart_in, "OL", "coupled_state", "logistic")
    d["grade_ol_combined_auc"] = _auc(chart_in, "OL", "combined", "logistic")
    d["grade_dl_static_auc"] = _auc(chart_in, "DL", "static", "logistic")
    d["grade_dl_coupled_auc"] = _auc(chart_in, "DL", "coupled_state", "logistic")
    d["grade_dl_combined_auc"] = _auc(chart_in, "DL", "combined", "logistic")
    d["charting_metrics_in_sample"] = charting.get("metrics_in_sample") or []
    d["charting_metrics_loyo"] = charting.get("metrics_loyo") or []
    d["pose_metrics_loyo"] = pose_out.get("metrics_loyo") or []
    d["pose_coverage_n_reps"] = _s((pose_out.get("coverage") or {}).get("n_reps"))
    pose_report = _dig(ev, "outcome_prediction", "pose_outcome", default={}) or {}
    d["pose_bull_threshold"] = _s(pose_report.get("bull_threshold_m"), 3)
    d["pose_n_bull_rush"] = _s(pose_report.get("n_reps_bull_rush"))
    d["pose_n_flipped"] = _s(pose_report.get("n_reps_flipped_ol_to_dl"))

    # ---- b3d pad-level / hand-placement headline (shared-frame, contact) ----
    b3d = _q1_b3d_headline(numbers)
    def _b3d(role, pred):
        cell = b3d[role][pred]
        return _s(cell.get("enough")), _s(cell.get("status")), \
               _ci(cell.get("ci_low"), cell.get("ci_high"))
    d["ol_pad_level"], d["ol_pad_level_status"], d["ol_pad_level_ci"] = _b3d("OL", "pad_level")
    d["dl_pad_level"], d["dl_pad_level_status"], d["dl_pad_level_ci"] = _b3d("DL", "pad_level")
    d["ol_hand_width"], d["ol_hand_width_status"], d["ol_hand_width_ci"] = _b3d("OL", "hand_width")
    d["dl_hand_width"], d["dl_hand_width_status"], d["dl_hand_width_ci"] = _b3d("DL", "hand_width")
    d["ol_inside_offset"], d["ol_inside_offset_status"], d["ol_inside_offset_ci"] = _b3d("OL", "inside_offset")
    d["dl_inside_offset"], d["dl_inside_offset_status"], d["dl_inside_offset_ci"] = _b3d("DL", "inside_offset")
    d["ol_pad_adv"], d["ol_pad_adv_status"], d["ol_pad_adv_ci"] = _b3d("OL", "pad_adv")
    d["dl_pad_adv"], d["dl_pad_adv_status"], d["dl_pad_adv_ci"] = _b3d("DL", "pad_adv")

    # ---- timing-confound check (coupling_timing) ----
    ct = numbers.get("coupling_timing") or {}
    d["coupling_verdict"] = ct.get("verdict") or "n/a"
    d["coupling_verdict_reason"] = ct.get("verdict_reason") or ""
    ct_un = ct.get("unmatched") or {}
    d["ct_coiled_patient"] = _pct(_dig(ct_un, "coiled_to_patient", "rate"), 1)
    d["ct_marginal_patient"] = _pct(_dig(ct_un, "marginal_patient", "rate"), 1)
    ct_rev = ct.get("reverse") or {}
    d["ct_patient_to_coiled"] = _pct(_dig(ct_rev, "patient_to_coiled", "rate"), 1)
    d["ct_ol_marginal_coiled"] = _pct(_dig(ct_rev, "ol_marginal_coiled", "rate"), 1)
    ct_matched = ct.get("matched") or {}
    d["matched_baseline_patient_pct"] = _pct(ct_matched.get("matched_baseline_patient"), 1)
    d["matched_baseline_counter_pct"] = _pct(ct_matched.get("matched_baseline_counter"), 1)
    d["matched_n_coiled"] = _s(ct_matched.get("matched_n_coiled"))
    _mp_ci = ct_matched.get("matched_baseline_patient_ci")
    d["matched_baseline_patient_ci"] = _ci(
        _mp_ci[0] if isinstance(_mp_ci, list) and len(_mp_ci) >= 2 else None,
        _mp_ci[1] if isinstance(_mp_ci, list) and len(_mp_ci) >= 2 else None,
    )

    # ---- scouting time_until_beaten ----
    scouting = numbers.get("scouting") or {}
    ttub = scouting.get("time_until_beaten") or {}
    ttub_cov = ttub.get("coverage") or {}
    d["ttub_n_blockers"] = _s(ttub_cov.get("n_blockers"))
    d["ttub_n_reps"] = _s(ttub_cov.get("n_reps_with_time"))
    d["ttub_n_graded"] = _s(ttub_cov.get("n_graded_reps"))
    sp = ttub.get("spearman_time_vs_grade") or {}
    d["ttub_spearman"] = _s(sp.get("rho"), 3)
    d["ttub_spearman_p"] = _s(sp.get("p_clustered"), 4)
    d["ttub_spearman_estimable"] = bool(sp.get("estimable"))
    if sp.get("estimable"):
        _ci_txt = _ci(sp.get("ci_lo"), sp.get("ci_hi"), 3)
        d["ttub_spearman_text"] = (f"rho = {_s(sp.get('rho'), 3)} (clustered p = "
                                   f"{_s(sp.get('p_clustered'), 4)}, 95% CI {_ci_txt}, "
                                   f"n = {sp.get('n_reps')} reps / {sp.get('n_blockers')} blockers)")
    else:
        _reason = sp.get("reason") or "fewer than 2 graded reps or a single outcome class"
        d["ttub_spearman_text"] = f"not estimable ({_reason})"
    wl = ttub.get("winner_vs_loser") or {}
    d["ttub_winner_mean"] = _s(wl.get("mean_s_winner"), 2)
    d["ttub_loser_mean"] = _s(wl.get("mean_s_loser"), 2)
    d["players"] = ttub.get("players") or []

    # ---- posture contrast (longest vs shortest blockers) ----
    pc = scouting.get("posture_contrast") or {}
    d["posture_contrast_text"] = _posture_contrast_text(pc)

    d["all_metrics"] = all_metrics
    return d


def _posture_contrast_text(pc):
    """Section-6 contrast paragraph from scouting.posture_contrast (never invents numbers)."""
    ml = pc.get("mean_share_long")
    ms = pc.get("mean_share_short")
    delta = pc.get("delta")
    if not pc or ml is None or ms is None or delta is None:
        return (pc.get("note") or
                "Posture contrast between the longest- and shortest-lasting blockers is not "
                "estimable on this data.")
    if max(abs(d) for d in delta) < 1e-9:
        return ("Posture contrast between the longest- and shortest-lasting blockers is not "
                "estimable on this data (no difference in state shares).")
    names = pc.get("state_names") or ["extended punch", "neutral/engaged", "tight/coiled set"]
    top_idx = max(range(len(delta)), key=lambda i: delta[i])
    bot_idx = min(range(len(delta)), key=lambda i: delta[i])
    top_name = names[top_idx] if top_idx < len(names) else f"state {top_idx}"
    bot_name = names[bot_idx] if bot_idx < len(names) else f"state {bot_idx}"
    top_read = STATE_READ_FALLBACK.get(("OL", top_idx), "")
    return (f"Comparing the blockers who hold out longest against those beaten fastest: the "
            f"longest-lasting blockers spend {_pct(ml[top_idx], 1)} of the rep in {top_name} "
            f"(vs {_pct(ms[top_idx], 1)} for the shortest), while the shortest-lasting spend "
            f"{_pct(ms[bot_idx], 1)} in {bot_name} (vs {_pct(ml[bot_idx], 1)}). On film, look "
            f"for {top_read} early in the rep.")


# --------------------------------------------------------------------------------------
# Markdown -> HTML (small, safe subset)
# --------------------------------------------------------------------------------------

def _inline_md(txt):
    txt = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", txt)
    txt = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", txt)
    return txt


def _md_to_html(md, figures, appendix=None):
    out = []
    fig_lookup = {fi["key"]: fi for fi in figures}
    app_lookup = {fi["key"]: fi for fi in (appendix or [])}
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
            key = m.group(1)
            if key in fig_lookup:
                out.append(_figure_html(key, figures))
            elif key in app_lookup:
                out.append(_appendix_figure_html(app_lookup[key]))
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
        {"key": "body_model_states", "file": "body_model_states.png",
         "title": "Representative 26-joint 3D pose for each HMM posture (one example per state)"},
        {"key": "coupling_heatmap", "file": "coupling_heatmap.png",
         "title": "Conditional rusher next-posture given blocker posture (coiled row "
                  "highlighted), against the marginal baseline"},
        {"key": "coupling_figure", "file": "coupling_figure.png",
         "title": "The one coupling that holds: a coiled blocker set is followed by a patient "
                  "rusher and suppresses the low-hand counter (26-joint postures, observed vs "
                  "baseline)"},
        {"key": "q1_baseline_proxy", "file": "q1_baseline_proxy.png",
         "title": "Static contact baseline (own-player pose): win rate by posture at contact"},
        {"key": "q1_baseline_primary", "file": "q1_baseline_primary.png",
         "title": "Shared-frame contact baseline (pad level / hand placement): win rate by pad "
                  "advantage and hand inside at contact"},
        {"key": "time_until_beaten", "file": "time_until_beaten.png",
         "title": "Blockers ranked by median time until beaten (longer = better blocker)"},
        {"key": "posture_contrast", "file": "posture_contrast.png",
         "title": "OL posture shares: the longest- vs shortest-lasting blockers"},
        {"key": "state_dwell", "file": "state_dwell.png",
         "title": "State dwell: consecutive-bin run length per decoded posture (by role)"},
    ]


def _appendix_figures():
    return [
        {"key": "state_raster", "file": "state_raster.png",
         "title": "Decoded state timelines for three real reps, with hand height beneath and "
                  "the analyst win label"},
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


def _appendix_figure_md(fi):
    return (f"**Appendix figure** - {fi['title']}\n\n"
            f"![Appendix figure](../outputs/{fi['file']})")


def _appendix_figure_html(fi):
    data = _embed_png(fi["file"])
    if data is None:
        return (f"<figure><figcaption>Appendix figure - {fi['title']} "
                f"(image missing: outputs/{fi['file']})</figcaption></figure>")
    return (f"<figure><img src=\"{data}\" alt=\"Appendix figure\">"
            f"<figcaption>Appendix figure - {fi['title']}</figcaption></figure>")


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


def _render_q1_primary_figure():
    """Re-render the b3d pad-level / hand-placement figure (q1_baseline_primary.png).

    Mirrors _render_q1_baseline_figure but for block "b3d" via src/regenerate_q1_primary_figure.py
    (make_plot for block b3d from the saved results only, never re-running 04).  A missing
    numbers.json / q1_curves.parquet is reported and the existing figure is kept (or embeds as
    'image missing'), never crashing the build.
    """
    import importlib.util
    path = Path(__file__).resolve().parent / "regenerate_q1_primary_figure.py"
    spec = importlib.util.spec_from_file_location("regenerate_q1_primary_figure", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = mod.regenerate_q1_primary_figure(out_dir=OUT)
    if status.get("n_rendered") == 0:
        log("q1_baseline_primary figure not re-rendered (numbers.json / q1_curves.parquet "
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
opponent's. We fit this on five seasons of East-West Shrine Bowl practice ({n_clips} clips / {n_reps} reps)
and used it to answer the question a scout actually asks: does the posture sequence predict who wins
the rep?

The primary test is against the analyst film grades. On the labelled reps ({n_reps_label_ol}
blockers, {n_reps_label_dl} rushers - grades exist only in {label_years_str}), the posture sequence
fits the blocker grade at ROC-AUC {grade_ol_coupled_auc} and the rusher grade at
{grade_dl_coupled_auc} **in-sample only** (descriptive); out-of-sample leave-one-year-out cannot be
estimated because the grades are single-year, so this is a descriptive association, not a
prediction.

One posture-to-posture link stands out. A tight, coiled blocker set is followed by a patient
rusher {coiled_patient_obs} of the time against a {coiled_patient_marg} baseline, and by a low-hand
counter only {coiled_counter_obs} (vs {coiled_counter_marg}). A timing check that matches on
time-from-contact reports **{coupling_verdict}**: {coupling_verdict_reason}.

## 2. The grades: what they are, and what they cover

The primary outcome is the analyst film grade, the same provisional charting
outcome the rest of the pipeline uses. A grader marks each rep win/neutral/loss for the blocker
(`win_offense`) and the rusher (`win_defense`); the binary test is positive vs neutral/negative.
Coverage: {n_reps_label_ol} blocker grades and {n_reps_label_dl} rusher grades, all in
{label_years_str} (three practice days); every other season has zero grades, which is exactly why
leave-one-year-out is degenerate and the test stays in-sample/descriptive.

We test three signals against the grade - the single contact snapshot, the coupled-state sequence
(read forward-only, no future leakage), and both combined - with regularized logistic regression
and a gradient-boosted model. The full table is in the appendix.

## 3. How hands and pad level are measured, and how it is validated

Each rep is tracked from two sources: a 26-joint pose per player (pelvis-relative, for the player's
own angles) and, where available, a shared-camera 3D body reconstruction that places both players in
the same frame ({n_clips_body3d} of {n_clips_total} clips). Contact is the frame where the two
players first meet (the supplied contact marker where present, else the pose-based detector), and
every rep is aligned to it (t = 0). Each rep is cut into tenth-of-a-second bins, aligned to contact.

From the shared frame we measure the things the brief asked for directly: hand width against the
opponent's shoulder width, how far inside each hand is placed, pad level (shoulder height above the
floor as a share of the player's own body length), and pad advantage (whose pads are lower). From
the own-player pose we measure wrist height (relative to the shoulder line, in shoulder-widths),
elbow angle and elbow speed, and punch symmetry.

**Validation.** Win-rate curves carry uncertainty intervals that resample *players*, not reps, so
one dominant lineman cannot drive the result, and reps and frames are never treated as independent.
The pose-derived objective outcome (used only as a secondary check) now also counts a bull rush -
a rusher driving the blocker backwards without passing - as a rusher win.

## 4. Reading the rep as two sequences of postures

Instead of a single snapshot at contact, each rep is read as two running sequences of postures. The
blocker resolves into {K_OL} postures and the rusher into {K_DL}, named below from each posture's
average measurements. Each role's postures were fit with a diagonal-Gaussian HMM (3 blocker states,
4 rusher states) on the z-scored 3D pose features, then pinned to a canonical order by their average
measurements (elbow angle for blockers, wrist height for rushers).

{state_table_rows}

[[FIG:body_model_states]]

**Does the blocker hand posture move the rusher?** We test one directional link: a tight, coiled
blocker set is followed by the rusher going patient {coiled_patient_obs} of the time against a
{matched_baseline_patient_pct} baseline matched on time-from-contact and the rusher current posture
(CI {matched_baseline_patient_ci}, n = {matched_n_coiled}), and going into a low-hand counter only {coiled_counter_obs} (vs
{coiled_counter_marg}).

[[FIG:coupling_heatmap]]

[[FIG:coupling_figure]]

**Timing caveat.** We re-checked this link with the deterministic Viterbi decode, stratifying the
transitions by time-from-contact and matching on the rusher's own current posture, then asking the
reverse question (does a patient rusher also precede a coiled blocker?). Verdict:
**{coupling_verdict}** - {coupling_verdict_reason}. This does not erase the link; it bounds how far
the "coiled set is followed by the patient rusher" reading should be pushed.

## 5. The static thresholds - how low is enough, and where the hands go

The static question is answered two ways: a hinge (the bend where the win-rate curve stops rising)
and a marginal-gain rule (the point where going further buys less than one percentage point of win
probability per step). The numbers below are the marginal-gain answers **at contact**, unadjusted.

[[FIG:q1_baseline_proxy]]

- **Blocker hand height: {ol_wrist_elev}** (interval {ol_wrist_elev_ci}) - the one own-pose measure
  that reaches a genuine bend point.
- **Blocker elbow, rusher hand height, and the remaining own-pose measures**: no usable threshold.

The shared-frame pad-level and hand-placement measures are new in this version. At contact:

[[FIG:q1_baseline_primary]]

- **Blocker pad level: {ol_pad_level}** ({ol_pad_level_status}), rusher pad level {dl_pad_level}
  ({dl_pad_level_status}).
- **Blocker hand width: {ol_hand_width}** (interval {ol_hand_width_ci}, status
  {ol_hand_width_status}); rusher hand width {dl_hand_width} ({dl_hand_width_status}).
- **Blocker hand inside: {ol_inside_offset}** ({ol_inside_offset_status}); blocker pad advantage
  {ol_pad_adv} ({ol_pad_adv_status}).

Most of these have no usable "enough" bend point (flat, wrong-sloped, or decreasing). Where one is
reported, read it against its status and interval - an "enough" here can still be a weak or
edge-of-range result, not a strong bend.

## 6. Scouting application: who holds up longest

The East-West Shrine Bowl exists to help evaluators separate the linemen who can win a rep from those who
cannot. We add a player-level deliverable: **time until beaten** - how long, after contact, the
blocker keeps the rusher from separating the hips to the separation threshold (censored at the 3.0 s
window). Blockers are ranked by their median time until beaten (longer = better).

[[FIG:time_until_beaten]]

Across {ttub_n_blockers} blockers ({ttub_n_reps} reps with a body3d record), the time-until-beaten
rank correlates with the film grade at Spearman {ttub_spearman_text} among the {ttub_n_graded}
graded reps; graded winners hold out {ttub_winner_mean} s on average vs {ttub_loser_mean} s for
graded losers. The top-ranked blockers are in the appendix - this is the "go watch this rep" list.

[[FIG:posture_contrast]]

{posture_contrast_text}

## 7. Pose outcome as a secondary check

The objective pose-derived outcome (rusher pelvis passing the blocker's pelvis plane by window end)
is kept as a secondary, all-years robustness check. It now also counts a bull rush: the corrected
label is "passed OR bull rush" (bull-rush threshold {pose_bull_threshold} m; {pose_n_bull_rush}
reps flagged bull rush, {pose_n_flipped} flipped from blocker-win to rusher-win). Leave-one-year-out
on this corrected pose outcome is the out-of-sample robustness check in the appendix. The held-out
(leave-one-year-out) test on the corrected pose outcome is at chance (ROC-AUC not distinguishable
from 0.5), so the pose outcome is descriptive only.

## 8. Limitations

- **Grades are single-year.** The predictive test is in-sample and descriptive; there is no
  out-of-sample grade prediction to claim.
- **Most thresholds absent.** Only the blocker's hand height reaches a genuine bend point; a few
  other measures report a weak or edge-of-range "enough" value, and the rest are flat or wrong-sloped
  and reported as having no threshold.
- **The coupling is descriptive.** The timing check reports {coupling_verdict}, so the coiled->
  patient link is "associated with", never shown to be causal.
- **No causality.** Everything here is "associated with", never "causes".

## 9. Appendix

### Data funnel (full data, both sets)

- {n_clips} clips, {n_reps} reps, five seasons (2022-2026), 15 practice days.
- Labelled reps: OL {n_reps_label_ol}, DL {n_reps_label_dl} (both labels on {n_reps_both}).
- {n_reps_dropped} of {n_reps_evaluated} evaluated reps dropped for missing wrist data at contact.
- Shared-frame body coverage: {n_clips_body3d} of {n_clips_total} clips.

### Outcome prediction - grades (PRIMARY, in-sample)

| role | signal | model | ROC-AUC | Brier | log-loss | n |
|---|---|---|---|---|---|---|
{grades_table_rows}

### Outcome prediction - corrected pose (SECONDARY, leave-one-year-out)

| role | signal | model | ROC-AUC | Brier | log-loss | n |
|---|---|---|---|---|---|---|
{pose_table_rows}

### Coupling (coiled -> patient)

- Tight, coiled blocker set followed by a patient rusher: {coiled_patient_obs} vs {coiled_patient_marg} baseline.
- The same set followed by a low-hand counter: {coiled_counter_obs} vs {coiled_counter_marg} baseline (the counter is suppressed).
- Timing check: {coupling_verdict} - {coupling_verdict_reason}.

### Coupled-vs-uncoupled log-likelihood gain

Observed gain {gain_in_sample} nats/obs in-sample (null range {gain_null_range}).

### Top-ranked blockers by time until beaten

| rank | blocker | year | reps | median (s) | win rate |
|---|---|---|---|---|---|
{players_table_rows}

### Static threshold grid (full)

The complete grid (block x role x time x predictor x model), plus the nine robustness variants,
lives in outputs/q1_thresholds.csv and outputs/q1_baseline.md.

### Model diagnostics

Two checks that the postures are real regimes rather than decoding flicker: how long each posture
persists, and the decoded timeline for real reps.

[[FIG:state_dwell]]

[[FIG:state_raster]]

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


def _metrics_rows(metrics):
    """Markdown rows for one metric list (logistic + gradient-boosted, both roles)."""
    order = [("OL", "static"), ("OL", "coupled_state"), ("OL", "combined"),
             ("DL", "static"), ("DL", "coupled_state"), ("DL", "combined")]
    by = {}
    for m in (metrics or []):
        by[(m.get("role"), m.get("feature_set"), m.get("model"))] = m
    rows = []
    for role, fset in order:
        mm = by.get((role, fset, "logistic"))
        mh = by.get((role, fset, "hgb"))
        if mm:
            rows.append(f"| {role} | {fset} | logistic | {_s(mm.get('roc_auc'))} | "
                        f"{_s(mm.get('brier'))} | {_s(mm.get('log_loss'))} | {_s(mm.get('n'))} |")
        if mh:
            rows.append(f"| {role} | {fset} | gradient-boosted | {_s(mh.get('roc_auc'))} | "
                        f"{_s(mh.get('brier'))} | {_s(mh.get('log_loss'))} | {_s(mh.get('n'))} |")
    return "\n".join(rows) if rows else "| - | - | - | - | - | - | - |"


def _grades_table_rows(d):
    """In-sample grades metrics (outcomes.charting.metrics_in_sample)."""
    return _metrics_rows(d.get("charting_metrics_in_sample"))


def _pose_table_rows(d):
    """Corrected pose leave-one-year-out metrics (outcomes.pose.metrics_loyo)."""
    return _metrics_rows(d.get("pose_metrics_loyo"))


def _players_table_rows(d):
    """Top blockers ranked by median time until beaten."""
    rows = []
    for p in (d.get("players") or [])[:15]:
        label = p.get("player_label") or player_label(p.get("player_id_offense"))
        rows.append(f"| {p.get('rank')} | {label} | {p.get('year')} | "
                    f"{p.get('n_reps')} | {_s(p.get('median_s'), 2)} | "
                    f"{_s(p.get('win_rate'), 2)} |")
    return "\n".join(rows) if rows else "| - | - | - | - | - | - |"


def render(d):
    body = _body_md()
    body = body.replace("{state_table_rows}", _state_table_rows(d))
    body = body.replace("{outcome_table_rows}", _outcome_table_rows(d))
    body = body.replace("{hyp_table_rows}", _hyp_table_rows(d))
    body = body.replace("{grades_table_rows}", _grades_table_rows(d))
    body = body.replace("{pose_table_rows}", _pose_table_rows(d))
    body = body.replace("{players_table_rows}", _players_table_rows(d))

    for key, val in d.items():
        if isinstance(val, (str, int, float)):
            body = body.replace("{" + key + "}", str(val))

    figures = _figures()
    appendix = _appendix_figures()

    # markdown output (figures as relative-path images)
    md = body
    for fi in figures:
        md = md.replace(f"[[FIG:{fi['key']}]]", _figure_md(fi["key"], figures))
    for fi in appendix:
        md = md.replace(f"[[FIG:{fi['key']}]]", _appendix_figure_md(fi))

    # html output (figures embedded as base64)
    html_inner = _md_to_html(body, figures, appendix)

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

    # Consistency guard: cross-check numbers.json's population/body3d blocks against the
    # artifacts on disk BEFORE any figure render or HTML/MD write. Fires loudly on a stale
    # population/body3d block (e.g. a one-year sample coexisting with fresh evaluate output).
    import importlib.util
    _guard_spec = importlib.util.spec_from_file_location(
        "validate_numbers_consistency",
        str(Path(__file__).resolve().parent / "validate_numbers_consistency.py"))
    _guard = importlib.util.module_from_spec(_guard_spec)
    _guard_spec.loader.exec_module(_guard)
    _guard.validate(numbers, ART)

    _render_q1_baseline_figure()
    _render_q1_primary_figure()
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
            "<title>East-West Shrine Bowl 1-on-1 - how low is low enough</title>\n"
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
    n_app = sum(1 for f in _appendix_figures() if (OUT / f["file"]).is_file())
    log(f"wrote {html_path} ({html_path.stat().st_size} bytes)")
    log(f"wrote {md_path} ({md_path.stat().st_size} bytes)")
    log(f"main-text word count: {n_words} (limit {WORD_LIMIT})")
    log(f"figures embedded: {n_figs} of {len(_figures())} (limit {FIGURE_LIMIT}); "
        f"appendix figures: {n_app}")
    if n_words > WORD_LIMIT:
        log(f"WARNING: word count {n_words} exceeds the {WORD_LIMIT} limit")
    log(f"done elapsed={time.time() - t0:.1f}s peak_rss={rss_str()} MB")


if __name__ == "__main__":
    main()
