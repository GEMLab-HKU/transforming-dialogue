"""Construct observability under the paired design: outcome mapping,
denominators, transition matrices, coder-noise floor, contrasts and paired models."""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from . import config
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
)

OUT = config.stage_dir("observability")
(OUT / "models").mkdir(exist_ok=True)

CONSTRUCTS = ["KC", "FU", "MR", "HS"]
T_LEVELS = ["T1", "T2", "T3", "T4"]
SEED = 20260918

SPECIFIC = {
    "KC": {"KC0", "KC1", "KC2"},
    "FU": {"FU0", "FU1", "FU2", "FU3"},
    "MR": {"MR0", "MR1", "MR2", "MR3"},
    "HS": {"HS1", "HS2"},
}
NA_OK = {"FU", "HS"}
CODEBOOK_LABELS = {
    "KC": ["KC0", "KC1", "KC2", "IE"],
    "FU": ["NA", "FU0", "FU1", "FU2", "FU3", "IE"],
    "MR": ["MR0", "MR1", "MR2", "MR3", "IE"],
    "HS": ["NA", "HS1", "HS2", "IE"],
}

SOURCES = {
    "QATD": config.pairs_path("qatd"),
    "TalkMoves": config.pairs_path("talkmoves"),
    "Bridge": config.pairs_path("bridge"),
}


def wilson(k: int, n: int, alpha: float = 0.05):
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return k / n, float(lo), float(hi)


def clean(x) -> str:
    s = "" if pd.isna(x) else str(x).strip()
    return s


def classify_label(construct: str, lab: str) -> str:
    lab = clean(lab)
    if lab == "":
        return "MISSING"
    if lab == "IE":
        return "IE"
    if lab == "NA":
        return "NA"
    if lab in SPECIFIC[construct]:
        return "SPECIFIC"
    return "UNEXPECTED"


def map_outcome(construct: str, t0: str, tk: str) -> str:
    t0, tk = clean(t0), clean(tk)
    c0, ck = classify_label(construct, t0), classify_label(construct, tk)
    if c0 in {"MISSING", "IE", "UNEXPECTED"} or t0 == "":
        return "NOT_EVALUABLE_T0"
    if c0 == "NA":
        if ck == "NA" and tk == t0:
            return "NA_PRESERVED"
        if ck == "IE":
            return "NA_TO_IE"
        if ck == "SPECIFIC":
            return "NA_TO_SPECIFIC"
        if ck == "MISSING":
            return "NA_TO_MISSING"
        return "NA_OTHER"
    # T0 specific
    if ck == "SPECIFIC" and tk == t0:
        return "PRESERVED"
    if ck == "IE":
        return "EVIDENCE_LOSS"
    if ck == "SPECIFIC" and tk != t0:
        return "DISTORTION"
    if ck == "NA":
        return "SPECIFIC_TO_NA"
    if ck == "MISSING":
        return "SPECIFIC_TO_MISSING"
    return "SPECIFIC_OTHER"


def in_denominator(spec: str, construct: str, t0: str) -> bool:
    t0 = clean(t0)
    c0 = classify_label(construct, t0)
    if spec == "PRIMARY_RULE":
        return t0 != "IE" and t0 != ""
    if spec == "SPECIFIC_T0_ONLY":
        return c0 == "SPECIFIC"
    if spec == "ALL_CODABLE_T0":
        # codebook: substantive incl. 0/LOW, and NA as a completed opportunity judgment
        return c0 in {"SPECIFIC", "NA"}
    raise ValueError(spec)


def primary_outcome(t0: str, tk: str) -> str:
    t0, tk = clean(t0), clean(tk)
    if tk == t0:
        return "PRESERVATION"
    if tk == "IE":
        return "EVIDENCE_LOSS"
    if tk == "NA" and t0 != "NA":
        return "OPPORTUNITY_GONE"
    return "DISTORTION"


def ep_col(df: pd.DataFrame) -> str:
    return "intervention_id" if "intervention_id" in df.columns else "c_id"


def load_pairs() -> dict[str, pd.DataFrame]:
    out = {}
    for ds, path in SOURCES.items():
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        out[ds] = df
    return out


def long_pairs(pairs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for ds, df in pairs.items():
        ep = ep_col(df)
        for _, r in df.iterrows():
            for c in CONSTRUCTS:
                t0 = clean(r.get(f"{c}_CODE_T0", ""))
                tk = clean(r.get(f"{c}_CODE_Tk", ""))
                rows.append(
                    {
                        "dataset": ds,
                        "episode_id": clean(r[ep]),
                        "transformation": clean(r["transform"]),
                        "construct": c,
                        "T0_label": t0,
                        "Tk_label": tk,
                        "t0_class": classify_label(c, t0),
                        "tk_class": classify_label(c, tk),
                        "outcome_primary": map_outcome(c, t0, tk),
                        "outcome_primary": primary_outcome(t0, tk),
                        "coder_T0": clean(r.get("assigned_coder_T0", "")),
                        "coder_Tk": clean(r.get("assigned_coder_Tk", "")),
                        "item_id_T0": clean(r.get("item_id_T0", "")),
                        "item_id_Tk": clean(r.get("item_id_Tk", "")),
                        "n_turns": clean(r.get("n_turns_T0", r.get("n_turns", ""))),
                    }
                )
    return pd.DataFrame(rows)


def assignment_tables(pairs: dict[str, pd.DataFrame], long: pd.DataFrame) -> dict:
    facts = {}
    qkey = pd.read_csv(config.key_path("qatd"), dtype=str, keep_default_na=False)
    t0 = qkey[qkey.t_level == "T0"].copy()
    t0["n_turns"] = pd.to_numeric(t0["n_turns"], errors="coerce")
    t0["tk"] = t0["transform_of_episode"]
    bal_rows = []
    for t in T_LEVELS:
        sub = t0[t0.tk == t]
        bal_rows.append(
            {
                "dataset": "QATD",
                "transformation": t,
                "n": int(len(sub)),
                "n_turns_mean": float(sub.n_turns.mean()),
                "n_turns_median": float(sub.n_turns.median()),
                "flag_KC_GEN": int(pd.to_numeric(sub.flag_KC_GEN).sum()),
                "flag_FU_OPP": int(pd.to_numeric(sub.flag_FU_OPP).sum()),
                "flag_MR_OPP": int(pd.to_numeric(sub.flag_MR_OPP).sum()),
                "flag_HS_REQ": int(pd.to_numeric(sub.flag_HS_REQ).sum()),
                "coderA_as_T0": int((sub.assigned_coder == "coderA").sum()),
                "coderB_as_T0": int((sub.assigned_coder == "coderB").sum()),
            }
        )
    facts["qatd_balance"] = bal_rows

    tmkey = pd.read_csv(config.key_path("talkmoves"), dtype=str, keep_default_na=False)
    tmt0 = tmkey[tmkey.t_level == "T0"].copy()
    tmt0["n_turns"] = pd.to_numeric(tmt0["n_turns"], errors="coerce")
    tm_rows = []
    for t in T_LEVELS:
        sub = tmt0[tmt0.transform_of_episode == t]
        tm_rows.append(
            {
                "dataset": "TalkMoves",
                "transformation": t,
                "n": int(len(sub)),
                "n_turns_mean": float(sub.n_turns.mean()),
                "n_turns_median": float(sub.n_turns.median()),
                "coderA_as_T0": int((sub.assigned_coder == "coderA").sum()),
                "coderB_as_T0": int((sub.assigned_coder == "coderB").sum()),
            }
        )
    facts["talkmoves_balance"] = tm_rows

    # Bridge: n_hist_turns from key if available
    br_key_path = config.key_path("bridge")
    if br_key_path.exists():
        br = pd.read_csv(br_key_path, dtype=str, keep_default_na=False)
        brt0 = br[br.t_level == "T0"].copy()
        brt0["n_hist_turns"] = pd.to_numeric(brt0["n_hist_turns"], errors="coerce")
        br_rows = []
        for t in T_LEVELS:
            sub = brt0[brt0.transform_of_episode == t]
            br_rows.append(
                {
                    "dataset": "Bridge",
                    "transformation": t,
                    "n": int(len(sub)),
                    "n_hist_turns_mean": float(sub.n_hist_turns.mean()) if len(sub) else None,
                    "n_train": int((sub.split == "train").sum()) if "split" in sub.columns else None,
                    "coderA_as_T0": int((sub.assigned_coder == "coderA").sum()),
                    "coderB_as_T0": int((sub.assigned_coder == "coderB").sum()),
                }
            )
        facts["bridge_balance"] = br_rows

    coder_xt = []
    for ds, df in pairs.items():
        for role, col in [("T0", "assigned_coder_T0"), ("Tk", "assigned_coder_Tk")]:
            ct = pd.crosstab(df["transform"], df[col])
            for t in T_LEVELS:
                for coder in ["coderA", "coderB"]:
                    coder_xt.append(
                        {
                            "dataset": ds,
                            "role": role,
                            "transformation": t,
                            "coder": coder,
                            "n": int(ct.loc[t, coder]) if t in ct.index and coder in ct.columns else 0,
                        }
                    )
    facts["coder_by_t"] = coder_xt

    t0_prev = []
    for ds in pairs:
        sub = long[long.dataset == ds]
        for c in CONSTRUCTS:
            for t in T_LEVELS:
                ss = sub[(sub.construct == c) & (sub.transformation == t)]
                vc = ss.T0_label.value_counts().to_dict()
                t0_prev.append(
                    {
                        "dataset": ds,
                        "construct": c,
                        "transformation": t,
                        "n": int(len(ss)),
                        **{f"t0_{k}": int(v) for k, v in vc.items()},
                    }
                )
    facts["t0_prevalence_by_t"] = t0_prev
    return facts


def transition_matrix(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in SOURCES:
        for c in CONSTRUCTS:
            labs = CODEBOOK_LABELS[c] + ["MISSING", "OTHER"]
            for t in T_LEVELS:
                ss = long[(long.dataset == ds) & (long.construct == c) & (long.transformation == t)]
                n = len(ss)
                counts = Counter()
                for _, r in ss.iterrows():
                    a = r.T0_label if r.T0_label in CODEBOOK_LABELS[c] else ("MISSING" if r.T0_label == "" else "OTHER")
                    b = r.Tk_label if r.Tk_label in CODEBOOK_LABELS[c] else ("MISSING" if r.Tk_label == "" else "OTHER")
                    counts[(a, b)] += 1
                for a in labs:
                    for b in labs:
                        k = counts.get((a, b), 0)
                        if k == 0 and a in {"MISSING", "OTHER"} and b in {"MISSING", "OTHER"}:
                            continue
                        rows.append(
                            {
                                "dataset": ds,
                                "construct": c,
                                "transformation": t,
                                "T0_label": a,
                                "Tk_label": b,
                                "count": int(k),
                                "N_cell_total": n,
                                "rate": None if n == 0 else k / n,
                            }
                        )
    return pd.DataFrame(rows)


def denominator_sensitivity(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spec in ["PRIMARY_RULE", "SPECIFIC_T0_ONLY", "ALL_CODABLE_T0"]:
        for ds in SOURCES:
            for c in CONSTRUCTS:
                for t in T_LEVELS:
                    ss = long[(long.dataset == ds) & (long.construct == c) & (long.transformation == t)]
                    keep = ss[ss.apply(lambda r: in_denominator(spec, c, r.T0_label), axis=1)]
                    n = int(len(keep))
                    if spec == "PRIMARY_RULE":
                        pres = int((keep.outcome_primary == "PRESERVATION").sum())
                        loss = int((keep.outcome_primary == "EVIDENCE_LOSS").sum())
                        dist = int((keep.outcome_primary == "DISTORTION").sum())
                        other = n - pres - loss - dist
                        other_name = "opportunity_gone_or_other"
                    else:
                        pres = int((keep.outcome_primary == "PRESERVED").sum())
                        loss = int((keep.outcome_primary == "EVIDENCE_LOSS").sum())
                        dist = int((keep.outcome_primary == "DISTORTION").sum())
                        to_na = int((keep.outcome_primary == "SPECIFIC_TO_NA").sum())
                        na_pres = int((keep.outcome_primary == "NA_PRESERVED").sum())
                        na_ie = int((keep.outcome_primary == "NA_TO_IE").sum())
                        na_sp = int((keep.outcome_primary == "NA_TO_SPECIFIC").sum())
                        other = n - pres - loss - dist
                        other_name = "residual_including_NA_paths"
                    def pack(k, name):
                        p, lo, hi = wilson(k, n) if n else (float("nan"),)*3
                        return {
                            f"{name}_n": k,
                            f"{name}_rate": None if n == 0 else p,
                            f"{name}_wilson_lo": None if n == 0 else lo,
                            f"{name}_wilson_hi": None if n == 0 else hi,
                        }
                    row = {
                        "denominator": spec,
                        "dataset": ds,
                        "construct": c,
                        "transformation": t,
                        "N": n,
                    }
                    row.update(pack(pres, "preserved"))
                    row.update(pack(loss, "evidence_loss"))
                    row.update(pack(dist, "distortion"))
                    if spec != "PRIMARY_RULE":
                        row.update(pack(to_na, "specific_to_NA"))
                        row.update(pack(na_pres, "NA_preserved"))
                        row.update(pack(na_ie, "NA_to_IE"))
                        row.update(pack(na_sp, "NA_to_specific"))
                    else:
                        row.update(pack(other, other_name))
                    rows.append(row)
    return pd.DataFrame(rows)


def cohen_kappa(a: list[str], b: list[str]):
    a = [clean(x) for x in a]
    b = [clean(x) for x in b]
    n = len(a)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    labs = sorted(set(a) | set(b))
    pe = 0.0
    for lab in labs:
        pe += (sum(x == lab for x in a) / n) * (sum(y == lab for y in b) / n)
    kap = 1.0 if abs(1 - pe) < 1e-12 and po == 1 else (0.0 if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe))
    return kap, po, pe


def bootstrap_kappa(a: list[str], b: list[str], n_boot: int = 4000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    a = np.array([clean(x) for x in a])
    b = np.array([clean(x) for x in b])
    n = len(a)
    if n == 0:
        return float("nan"), float("nan")
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        k, _, _ = cohen_kappa(a[ix].tolist(), b[ix].tolist())
        boots.append(k)
    boots = np.sort(np.array(boots, dtype=float))
    return float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))


def decompose_pair(a: pd.Series, b: pd.Series, construct: str) -> dict:
    a = a.map(clean)
    b = b.map(clean)
    n = int(len(a))
    exact = int((a == b).sum())
    both_spec = (a.isin(SPECIFIC[construct])) & (b.isin(SPECIFIC[construct]))
    spec_diff = int((both_spec & (a != b)).sum())
    both_spec_n = int(both_spec.sum())
    a_spec = a.isin(SPECIFIC[construct])
    b_spec = b.isin(SPECIFIC[construct])
    a_ie, b_ie = a == "IE", b == "IE"
    a_na, b_na = a == "NA", b == "NA"
    spec_to_ie = int((a_spec & b_ie).sum())
    ie_to_spec = int((a_ie & b_spec).sum())
    either_ie_mismatch = int(((a_ie & ~b_ie) | (b_ie & ~a_ie)).sum())
    spec_to_na = int((a_spec & b_na).sum())
    na_to_spec = int((a_na & b_spec).sum())
    both_na = int((a_na & b_na).sum())
    kap, po, pe = cohen_kappa(a.tolist(), b.tolist())
    klo, khi = bootstrap_kappa(a.tolist(), b.tolist())
    p, lo, hi = wilson(exact, n)
    return {
        "n": n,
        "exact_agree_n": exact,
        "exact_agree_rate": p,
        "exact_agree_wilson_lo": lo,
        "exact_agree_wilson_hi": hi,
        "disagree_n": n - exact,
        "disagree_rate": 1 - p if n else None,
        "both_specific_n": both_spec_n,
        "specific_to_different_specific_n": spec_diff,
        "specific_to_different_specific_rate_among_both_specific": (
            spec_diff / both_spec_n if both_spec_n else None
        ),
        "A_specific_B_IE_n": spec_to_ie,
        "A_IE_B_specific_n": ie_to_spec,
        "either_direction_IE_mismatch_n": either_ie_mismatch,
        "A_specific_B_NA_n": spec_to_na,
        "A_NA_B_specific_n": na_to_spec,
        "both_NA_n": both_na,
        "kappa": kap,
        "kappa_boot_lo": klo,
        "kappa_boot_hi": khi,
        "po": po,
        "pe": pe,
    }


def coder_noise(pairs: dict[str, pd.DataFrame], long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # QATD C2
    a = pd.read_csv(config.annotation_path("qatd_reliability", "A"), dtype=str, keep_default_na=False)
    b = pd.read_csv(config.annotation_path("qatd_reliability", "B"), dtype=str, keep_default_na=False)
    m = a.merge(b, on="item_id", suffixes=("_A", "_B"))
    for c in CONSTRUCTS:
        d = decompose_pair(m[f"{c}_CODE_A"], m[f"{c}_CODE_B"], c)
        rows.append({"source": "QATD_C2_T0T0", "dataset": "QATD", "construct": c, "comparison": "T0_coderA_vs_T0_coderB", **d})

    # Bridge SET_P
    pa = pd.read_csv(config.annotation_path("bridge_reliability", "A"), dtype=str, keep_default_na=False)
    pb = pd.read_csv(config.annotation_path("bridge_reliability", "B"), dtype=str, keep_default_na=False)
    bm = pa.merge(pb, on="item_id", suffixes=("_A", "_B"))
    for c in CONSTRUCTS:
        d = decompose_pair(bm[f"{c}_CODE_A"], bm[f"{c}_CODE_B"], c)
        rows.append({"source": "Bridge_SET_P_T0T0", "dataset": "Bridge", "construct": c, "comparison": "T0_coderA_vs_T0_coderB", **d})

    # T1 T0-vs-Tk (between coder, transformation present)
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        sub = long[(long.dataset == ds) & (long.transformation == "T1")]
        for c in CONSTRUCTS:
            ss = sub[sub.construct == c]
            d = decompose_pair(ss["T0_label"], ss["Tk_label"], c)
            rows.append(
                {
                    "source": f"{ds}_T1_T0_vs_Tk",
                    "dataset": ds,
                    "construct": c,
                    "comparison": "T0_coder_vs_T1_other_coder",
                    **d,
                }
            )
    return pd.DataFrame(rows)


def primary_table(sens: pd.DataFrame) -> pd.DataFrame:
    return sens[sens.denominator == "SPECIFIC_T0_ONLY"].copy()


def rd_or(k1, n1, k2, n2):
    """Risk difference (p1-p2) with Agresti-Caffo CI; Fisher OR; flag sparse."""
    if min(n1, n2) == 0:
        return {
            "rd": None,
            "rd_lo": None,
            "rd_hi": None,
            "or": None,
            "or_lo": None,
            "or_hi": None,
            "fisher_p": None,
            "estimable": "NO_empty_arm",
        }
    p1, p2 = k1 / n1, k2 / n2
    rd = p1 - p2
    try:
        lo, hi = confint_proportions_2indep(
            k1, n1, k2, n2, compare="diff", method="agresti-caffo", alpha=0.05
        )
        rd_lo, rd_hi = float(lo), float(hi)
    except Exception:
        rd_lo, rd_hi = None, None
    table = np.array([[k1, n1 - k1], [k2, n2 - k2]], dtype=int)
    # if any negative (shouldn't), bail
    if (table < 0).any():
        return {"rd": rd, "rd_lo": rd_lo, "rd_hi": rd_hi, "or": None, "fisher_p": None, "estimable": "INVALID_TABLE"}
    oddsr, p = fisher_exact(table, alternative="two-sided")
    # Woolf OR CI with Haldane-Anscombe if a zero cell
    aa, bb, cc, dd = table[0, 0], table[0, 1], table[1, 0], table[1, 1]
    zero = 0 in (aa, bb, cc, dd)
    if zero:
        aa, bb, cc, dd = aa + 0.5, bb + 0.5, cc + 0.5, dd + 0.5
        or_adj = (aa / bb) / (cc / dd)
        se = math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
        or_lo, or_hi = math.exp(math.log(or_adj) - 1.96 * se), math.exp(math.log(or_adj) + 1.96 * se)
        estimable = "SPARSE_OR_HaldaneAnscombe"
    else:
        or_adj = float(oddsr)
        se = math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
        or_lo, or_hi = math.exp(math.log(or_adj) - 1.96 * se), math.exp(math.log(or_adj) + 1.96 * se)
        estimable = "YES"
    if min(n1, n2) < 15:
        estimable = estimable + "|SMALL_N"
    return {
        "rd": rd,
        "rd_lo": rd_lo,
        "rd_hi": rd_hi,
        "or": float(oddsr) if not zero else None,
        "or_haldane": or_adj if zero else None,
        "or_lo": or_lo,
        "or_hi": or_hi,
        "fisher_p": float(p),
        "estimable": estimable,
        "n1": n1,
        "k1": k1,
        "n2": n2,
        "k2": k2,
    }


def pairwise_effects(sens: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [("T2", "T1"), ("T3", "T1"), ("T4", "T1"), ("T3", "T2"), ("T4", "T2"), ("T4", "T3")]
    outcomes = ["preserved", "evidence_loss"]
    for spec in ["SPECIFIC_T0_ONLY", "PRIMARY_RULE", "ALL_CODABLE_T0"]:
        sub = sens[sens.denominator == spec]
        for ds in SOURCES:
            for c in CONSTRUCTS:
                for hi, lo in pairs:
                    for oc in outcomes:
                        r1 = sub[(sub.dataset == ds) & (sub.construct == c) & (sub.transformation == hi)]
                        r2 = sub[(sub.dataset == ds) & (sub.construct == c) & (sub.transformation == lo)]
                        if len(r1) != 1 or len(r2) != 1:
                            continue
                        k1, n1 = int(r1.iloc[0][f"{oc}_n"]), int(r1.iloc[0]["N"])
                        k2, n2 = int(r2.iloc[0][f"{oc}_n"]), int(r2.iloc[0]["N"])
                        est = rd_or(k1, n1, k2, n2)
                        rows.append(
                            {
                                "denominator": spec,
                                "dataset": ds,
                                "construct": c,
                                "outcome": oc,
                                "contrast": f"{hi}_minus_{lo}",
                                "hi": hi,
                                "lo": lo,
                                **est,
                            }
                        )
    return pd.DataFrame(rows)


def fu_kc_models(long: pd.DataFrame) -> dict:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    notes = {}
    for spec in ["SPECIFIC_T0_ONLY", "ALL_CODABLE_T0", "PRIMARY_RULE"]:
        rows = []
        for _, r in long.iterrows():
            if r.construct not in {"FU", "KC"}:
                continue
            if not in_denominator(spec, r.construct, r.T0_label):
                continue
            if spec == "PRIMARY_RULE":
                loss = int(r.outcome_primary == "EVIDENCE_LOSS")
            else:
                loss = int(r.outcome_primary == "EVIDENCE_LOSS")
            rows.append(
                {
                    "dataset": r.dataset,
                    "episode": f"{r.dataset}:{r.episode_id}",
                    "construct": r.construct,
                    "transformation": r.transformation,
                    "semantic": int(r.transformation in {"T3", "T4"}),
                    "loss": loss,
                }
            )
        df = pd.DataFrame(rows)
        notes[spec] = {"n_rows": int(len(df)), "n_episodes": int(df.episode.nunique()) if len(df) else 0}
        # per-dataset descriptive A/B/C
        desc = []
        for ds in SOURCES:
            for c in ["FU", "KC"]:
                for fam, ts in [("T1T2", ["T1", "T2"]), ("T3T4", ["T3", "T4"])]:
                    ss = df[(df.dataset == ds) & (df.construct == c) & (df.transformation.isin(ts))]
                    k, n = int(ss.loss.sum()), int(len(ss))
                    p, lo, hi = wilson(k, n) if n else (float("nan"),)*3
                    desc.append({"dataset": ds, "construct": c, "family": fam, "k": k, "n": n, "rate": p, "lo": lo, "hi": hi})
        notes[spec]["family_descriptive"] = desc
        # within-family FU vs KC on same episodes
        within = []
        for ds in SOURCES:
            for fam, ts in [("T1T2", ["T1", "T2"]), ("T3T4", ["T3", "T4"])]:
                fu = df[(df.dataset == ds) & (df.construct == "FU") & (df.transformation.isin(ts))]
                kc = df[(df.dataset == ds) & (df.construct == "KC") & (df.transformation.isin(ts))]
                m = fu.merge(kc, on="episode", suffixes=("_fu", "_kc"))
                if len(m) == 0:
                    continue
                # McNemar-like: paired loss
                both = int(((m.loss_fu == 1) & (m.loss_kc == 1)).sum())
                fu_only = int(((m.loss_fu == 1) & (m.loss_kc == 0)).sum())
                kc_only = int(((m.loss_fu == 0) & (m.loss_kc == 1)).sum())
                neither = int(((m.loss_fu == 0) & (m.loss_kc == 0)).sum())
                table = np.array([[both, fu_only], [kc_only, neither]])
                # McNemar on discordant
                try:
                    from statsmodels.stats.contingency_tables import mcnemar

                    mc = mcnemar(np.array([[neither, fu_only], [kc_only, both]]), exact=True)
                    mcp = float(mc.pvalue)
                except Exception:
                    # fallback fisher on discordant
                    mcp = float(fisher_exact([[fu_only, kc_only], [kc_only, fu_only]])[1]) if False else None
                    disc = fu_only + kc_only
                    if disc == 0:
                        mcp = 1.0
                    else:
                        # exact binomial McNemar
                        from scipy.stats import binomtest

                        mcp = float(binomtest(fu_only, disc, 0.5).pvalue)
                within.append(
                    {
                        "dataset": ds,
                        "family": fam,
                        "n_paired_episodes": int(len(m)),
                        "fu_loss": int(m.loss_fu.sum()),
                        "kc_loss": int(m.loss_kc.sum()),
                        "fu_only": fu_only,
                        "kc_only": kc_only,
                        "both": both,
                        "neither": neither,
                        "mcnemar_exact_p": mcp,
                    }
                )
        notes[spec]["within_episode_FU_vs_KC"] = within

        # pooled GLM — may be unstable
        try:
            fit = smf.glm(
                "loss ~ C(transformation) * C(construct) + C(dataset)",
                data=df,
                family=sm.families.Binomial(),
            ).fit(cov_type="cluster", cov_kwds={"groups": df["episode"]}, maxiter=100)
            notes[spec]["glm_status"] = "FIT"
            notes[spec]["glm_converged"] = bool(fit.converged)
            notes[spec]["glm_params"] = {k: float(v) for k, v in fit.params.items()}
            notes[spec]["glm_bse"] = {k: float(v) for k, v in fit.bse.items()}
            notes[spec]["glm_pvalues"] = {k: float(v) for k, v in fit.pvalues.items()}
            (OUT / "models" / f"glm_{spec}.txt").write_text(fit.summary().as_text())
        except Exception as e:
            notes[spec]["glm_status"] = "NOT_ESTIMABLE"
            notes[spec]["glm_error"] = str(e)
            (OUT / "models" / f"glm_{spec}.txt").write_text(f"NOT_ESTIMABLE\n{e}\n")

        # simpler semantic * construct + dataset
        try:
            fit2 = smf.glm(
                "loss ~ semantic * C(construct) + C(dataset)",
                data=df,
                family=sm.families.Binomial(),
            ).fit(cov_type="cluster", cov_kwds={"groups": df["episode"]}, maxiter=100)
            notes[spec]["glm_family_status"] = "FIT"
            notes[spec]["glm_family_params"] = {k: float(v) for k, v in fit2.params.items()}
            notes[spec]["glm_family_pvalues"] = {k: float(v) for k, v in fit2.pvalues.items()}
            notes[spec]["glm_family_bse"] = {k: float(v) for k, v in fit2.bse.items()}
            (OUT / "models" / f"glm_semantic_{spec}.txt").write_text(fit2.summary().as_text())
        except Exception as e:
            notes[spec]["glm_family_status"] = "NOT_ESTIMABLE"
            notes[spec]["glm_family_error"] = str(e)
            (OUT / "models" / f"glm_semantic_{spec}.txt").write_text(f"NOT_ESTIMABLE\n{e}\n")
    return notes


def main() -> None:
    pairs = load_pairs()
    long = long_pairs(pairs)
    long.to_csv(OUT / "construct_case_level.csv", index=False)

    facts = assignment_tables(pairs, long)
    (OUT / "assignment_facts.json").write_text(json.dumps(facts, indent=2, default=str))

    trans = transition_matrix(long)
    trans.to_csv(OUT / "label_transition_matrices.csv", index=False)

    sens = denominator_sensitivity(long)
    sens.to_csv(OUT / "denominator_sensitivity.csv", index=False)

    noise = coder_noise(pairs, long)
    noise.to_csv(OUT / "coder_noise_floor.csv", index=False)

    prim = primary_table(sens)
    prim.to_csv(OUT / "construct_outcomes_primary.csv", index=False)

    fx = pairwise_effects(sens)
    fx.to_csv(OUT / "construct_pairwise_effects.csv", index=False)

    model_notes = fu_kc_models(long)
    (OUT / "models" / "fu_kc_model_notes.json").write_text(json.dumps(model_notes, indent=2))

    # observed labels
    lab_obs = {}
    for ds in SOURCES:
        lab_obs[ds] = {}
        for c in CONSTRUCTS:
            ss = long[(long.dataset == ds) & (long.construct == c)]
            lab_obs[ds][c] = {
                "T0": sorted(ss.T0_label.unique().tolist()),
                "Tk": sorted(ss.Tk_label.unique().tolist()),
            }
    (OUT / "observed_labels.json").write_text(json.dumps(lab_obs, indent=2))

    print("observability results written to", OUT)
    print(prim[prim.construct.isin(["KC", "FU", "MR"])][
        ["dataset", "construct", "transformation", "N", "preserved_n", "evidence_loss_n", "distortion_n"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
