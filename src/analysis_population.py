#!/usr/bin/env python3
"""analysis_population.py -- single source of truth for the analysis population.

Population modes (one-line switch, see POPULATION_MODE below):

- "full" (current, Conor 2026-12-21): the analysis population is the **full data** --
  every canonical clip and every rep, both sets A and B.  Nothing is excluded.
- "set_A" (D37, Conor 2026-12-18): the analysis population is **clip-level set A only**
  (`clips.set == "A"`).  A rep is in the population iff it has at least one A clip; a
  mixed rep (clips in A and B) keeps its A clip(s) and loses its B clip(s); a rep with
  only B clips drops out.  Set B stays in the canonical tables and in the Phase 0 audit's
  A-vs-B comparison; it enters no analytic artefact or number.  See POPULATION_A_SPEC.md.

The set-A rule code is kept intact and reachable by setting POPULATION_MODE = "set_A"
(no re-derivation needed).  Nothing in here hardcodes a count: every number is derived
from the canonical clips/reps tables passed in.  See DATA_NOTES.md D37/D38 and
POPULATION_A_SPEC.md.
"""
from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# One-line switch: "full" (both sets A and B) or "set_A" (clip-level set A only).
# To restore the D37 set-A population, change POPULATION_MODE to "set_A" and re-run
# 01 -> 04.  ANALYSIS_SET and the set_A branches below are unchanged from D37.
# ---------------------------------------------------------------------------
POPULATION_MODE = "full"

ANALYSIS_SET = "A"      # the single set used when POPULATION_MODE == "set_A"


def _analysis_sets():
    """Set of clip-set codes that define the analysis population for the current mode."""
    if POPULATION_MODE == "full":
        return {"A", "B"}
    return {ANALYSIS_SET}


def _population_id():
    return "full_clips" if POPULATION_MODE == "full" else "set_A_clips"


def _population_set():
    return "A+B" if POPULATION_MODE == "full" else ANALYSIS_SET


def _population_rule():
    if POPULATION_MODE == "full":
        return ("analysis population = all clips (both sets A and B); every rep with at least "
                "one clip is in the population and no clip of any set is excluded")
    return ("analysis population = clips whose canonical set column equals \"A\"; a rep is in "
            "the population iff it has at least one A clip; a mixed rep (clips in A and B) keeps "
            "its A clip(s) and its B clip(s) are excluded, and a rep with no A clip is excluded")


# Module-level names (kept for the D37 spec contract and for direct reads); they reflect the
# import-time default mode.  `population_record` derives id/set/rule from the *current*
# POPULATION_MODE at call time, so a runtime mode flip stays consistent.
POPULATION_ID = _population_id()
POPULATION_SET = _population_set()
POPULATION_RULE = _population_rule()
POPULATION_SOURCE = "src/analysis_population.py"

LABEL_COLUMNS = {"OL": "win_offense", "DL": "win_defense"}
ROLES = ["OL", "DL"]


def _require(df: pd.DataFrame, cols, what: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(
            f"{what} is missing required column(s) {miss}; found columns {list(df.columns)}")


def _share(num: int, den: int):
    """Label share as a float rounded to 6 dp, or None when the denominator is 0."""
    if not den:
        return None
    return round(float(num) / float(den), 6)


def filter_clips(clips: pd.DataFrame) -> pd.DataFrame:
    """Clips of the analysis population, ids as str, sorted by clip_id, index reset.

    In "full" mode this is every canonical clip (both sets); in "set_A" mode it is the
    clips whose canonical set equals ANALYSIS_SET.
    """
    _require(clips, ["clip_id", "rep_id", "set"], "clips table")
    out = clips.copy()
    out["set"] = out["set"].astype(str)
    analysis_sets = _analysis_sets()
    out = out[out["set"].isin(analysis_sets)].copy()
    out["clip_id"] = out["clip_id"].astype(str)
    out["rep_id"] = out["rep_id"].astype(str)
    return out.sort_values("clip_id").reset_index(drop=True)


def filter_population(clips: pd.DataFrame, reps: pd.DataFrame):
    """Return (clips_pop, reps_pop) for the analysis population.

    clips_pop = filter_clips(clips).  reps_pop = reps restricted to rep_ids present in
    clips_pop, sorted by rep_id, index reset, canonical columns untouched plus
    n_clips_analysis, n_clips_pose_analysis and sets_present.  The canonical
    n_clips / n_clips_pose columns are left as they are.
    """
    _require(clips, ["clip_id", "rep_id", "set", "pose_first_frame"], "clips table")
    _require(reps, ["rep_id"], "reps table")
    clips_pop = filter_clips(clips)

    all_clips = clips.copy()
    all_clips["clip_id"] = all_clips["clip_id"].astype(str)
    all_clips["rep_id"] = all_clips["rep_id"].astype(str)
    all_clips["set"] = all_clips["set"].astype(str)

    pop_n = clips_pop.groupby("rep_id")["clip_id"].nunique()
    pop_pose = clips_pop.assign(_pose=clips_pop["pose_first_frame"].notna())
    pop_pose_n = pop_pose.groupby("rep_id")["_pose"].sum()
    sets_present = all_clips.groupby("rep_id")["set"].apply(
        lambda s: "+".join(sorted(set(str(v) for v in s)))
    )

    keep = set(clips_pop["rep_id"].unique().tolist())
    out = reps.copy()
    out["rep_id"] = out["rep_id"].astype(str)
    out = out[out["rep_id"].isin(keep)].copy()
    out["n_clips_analysis"] = out["rep_id"].map(pop_n).fillna(0).astype("int64")
    out["n_clips_pose_analysis"] = out["rep_id"].map(pop_pose_n).fillna(0).astype("int64")
    out["sets_present"] = out["rep_id"].map(sets_present).fillna("")
    out = out.sort_values("rep_id").reset_index(drop=True)
    return clips_pop, out


def _rep_sets(clips: pd.DataFrame) -> pd.DataFrame:
    """One row per rep: the set codes of all its canonical clips."""
    all_clips = clips.copy()
    all_clips["rep_id"] = all_clips["rep_id"].astype(str)
    all_clips["set"] = all_clips["set"].astype(str)
    return all_clips.groupby("rep_id")["set"].apply(
        lambda s: sorted(set(str(v) for v in s))).to_dict()


def population_record(clips: pd.DataFrame, reps: pd.DataFrame) -> dict:
    """JSON-safe population declaration, derived from the canonical clips/reps tables."""
    _require(clips, ["clip_id", "rep_id", "set", "period", "pose_first_frame", "contact_frame"],
             "clips table")
    _require(reps, ["rep_id", "period", "win_offense", "win_defense"], "reps table")

    cl = clips.copy()
    cl["clip_id"] = cl["clip_id"].astype(str)
    cl["rep_id"] = cl["rep_id"].astype(str)
    cl["set"] = cl["set"].astype(str)
    cl["period"] = cl["period"].astype(str)
    rp = reps.copy()
    rp["rep_id"] = rp["rep_id"].astype(str)
    rp["period"] = rp["period"].astype(str)

    analysis_sets = _analysis_sets()
    full = (POPULATION_MODE == "full")

    rep_sets = _rep_sets(cl)

    # in-population reps: >= 1 clip whose set is in the analysis sets
    in_pop = sorted([r for r, s in rep_sets.items() if any(x in analysis_sets for x in s)])
    in_pop_set = set(in_pop)

    # composition buckets over every rep that has clips (descriptive of the canonical data;
    # the same in both modes -- the data has only sets A and B)
    a_only = sorted([r for r, s in rep_sets.items() if set(s) == {ANALYSIS_SET}])
    mixed = sorted([r for r, s in rep_sets.items() if len(set(s)) > 1])
    b_only = sorted([r for r, s in rep_sets.items() if set(s) == {"B"}])

    analysis_clips = cl[cl["set"].isin(analysis_sets)]
    excluded_clips = cl[~cl["set"].isin(analysis_sets)]
    mixed_set = set(mixed)
    n_clips_excluded_from_mixed = int(excluded_clips["rep_id"].isin(mixed_set).sum())

    n_clips_all = int(len(cl))
    n_clips_analysis = int(len(analysis_clips))
    n_reps_all = int(len(rp))
    n_reps_analysis = int(len(in_pop))

    def _role_block(role: str, mask_rp: pd.Series, mask_a: pd.Series) -> dict:
        col = LABEL_COLUMNS[role]
        labelled_all = int(rp[col].notna().sum())
        labelled_a = int(rp.loc[mask_a, col].notna().sum())
        n_all = int(mask_rp.sum())
        n_an = int(mask_a.sum())
        return {
            "n_reps_all": n_all,
            "n_reps_analysis": n_an,
            "n_reps_excluded": n_all - n_an,
            "labelled_all": labelled_all,
            "labelled_analysis": labelled_a,
            "labelled_excluded": labelled_all - labelled_a,
            "unlabelled_analysis": n_an - labelled_a,
            "share_labelled_analysis": _share(labelled_a, n_an),
            "share_labelled_all": _share(labelled_all, n_all),
        }

    by_role = {
        role: _role_block(role, pd.Series(True, index=rp.index), rp["rep_id"].isin(in_pop_set))
        for role in ROLES
    }

    periods = sorted(set(cl["period"].unique().tolist()) | set(rp["period"].unique().tolist()))
    by_period = {}
    for period in periods:
        cp = cl[cl["period"] == period]
        rpp = rp[rp["period"] == period]
        a_mask = rpp["rep_id"].isin(in_pop_set)
        n_clips_p_all = int(len(cp))
        n_clips_p_A = int((cp["set"] == ANALYSIS_SET).sum())
        n_clips_p_B = int((cp["set"] == "B").sum())
        n_clips_p_analysis = int(cp["set"].isin(analysis_sets).sum())
        n_reps_p_all = int(len(rpp))
        n_reps_p_a = int(a_mask.sum())
        role_period = {}
        for role in ROLES:
            col = LABEL_COLUMNS[role]
            lab_all = int(rpp[col].notna().sum())
            lab_a = int(rpp.loc[a_mask, col].notna().sum())
            role_period[role] = {
                "n_reps_excluded": n_reps_p_all - n_reps_p_a,
                "labelled_all": lab_all,
                "labelled_analysis": lab_a,
                "labelled_excluded": lab_all - lab_a,
            }
        by_period[period] = {
            "n_clips_all": n_clips_p_all,
            "n_clips_A": n_clips_p_A,
            "n_clips_B": n_clips_p_B,
            "n_clips_excluded": n_clips_p_all - n_clips_p_analysis,
            "n_reps_all": n_reps_p_all,
            "n_reps_analysis": n_reps_p_a,
            "n_reps_excluded": n_reps_p_all - n_reps_p_a,
            "by_role": role_period,
        }

    both_labelled = int(
        (rp.loc[rp["rep_id"].isin(in_pop_set), "win_offense"].notna()
         & rp.loc[rp["rep_id"].isin(in_pop_set), "win_defense"].notna()).sum())

    return {
        "id": _population_id(),
        "set": _population_set(),
        "level": "clip",
        "rule": _population_rule(),
        "source": POPULATION_SOURCE,
        "n_clips_all": n_clips_all,
        "n_clips_by_set": {k: int(v) for k, v in sorted(cl["set"].value_counts().items())},
        "n_clips_analysis": n_clips_analysis,
        "n_clips_excluded": n_clips_all - n_clips_analysis,
        "n_reps_all": n_reps_all,
        "n_reps_analysis": n_reps_analysis,
        "n_reps_excluded": n_reps_all - n_reps_analysis,
        "n_reps_by_clip_sets": {
            "A_only": int(len(a_only)),
            "mixed_A_and_B": int(len(mixed)),
            "B_only": int(len(b_only)),
        },
        "n_reps_kept_with_B_clip_dropped": int(len(mixed)) if not full else 0,
        "n_clips_excluded_from_mixed_reps": n_clips_excluded_from_mixed,
        "by_period": by_period,
        "by_role": by_role,
        "n_reps_both_roles_labelled_analysis": both_labelled,
        "label_columns": dict(LABEL_COLUMNS),
    }
