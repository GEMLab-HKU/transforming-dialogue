"""Independent recomputation of the headline cells: construct outcomes, coder-noise floor,
adaptive distinguishability, linkable-but-evidence-lost counts, denominator sensitivity,
assignment balance and negative-case audit. Stops if a reference count changes."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
)

from . import config
from .observability import (  # noqa: E402
    SPECIFIC,
    classify_label,
    clean,
    map_outcome,
    primary_outcome,
)
from .linkage import (  # noqa: E402
    T_LEVELS,
    load_bridge,
    load_qatd,
    load_talkmoves,
    parse_turns,
    ranks_from_sim,
    reconstruct_level,
    word_tokens,
)
from .attacks import exact_candidates, family_t1, family_t2  # noqa: E402

OUT = config.stage_dir("confirmation")

SOURCES = {
    "QATD": config.pairs_path("qatd"),
    "TalkMoves": config.pairs_path("talkmoves"),
    "Bridge": config.pairs_path("bridge"),
}
CONSTRUCTS = ["KC", "FU", "MR", "HS"]
PRIMARY_C = ["KC", "FU", "MR"]
EXPECTED_LBEL = {
    ("QATD", "T3", "FU"): (27, 62),
    ("QATD", "T4", "FU"): (30, 62),
    ("QATD", "T4", "MR"): (40, 62),
    ("QATD", "T3", "KC"): (11, 62),
    ("TalkMoves", "T3", "FU"): (6, 19),
    ("TalkMoves", "T4", "FU"): (8, 21),
    ("Bridge", "T4", "FU"): (7, 12),
}
EXPECTED_IE = {
    ("QATD", "T1", "FU"): (2, 63),
    ("QATD", "T2", "FU"): (5, 63),
    ("QATD", "T3", "FU"): (27, 62),
    ("QATD", "T4", "FU"): (30, 62),
    ("QATD", "T3", "KC"): (11, 62),
    ("QATD", "T4", "KC"): (13, 62),
    ("QATD", "T4", "MR"): (40, 62),
    ("TalkMoves", "T1", "FU"): (1, 26),
    ("TalkMoves", "T3", "FU"): (6, 19),
    ("TalkMoves", "T4", "FU"): (8, 21),
    ("TalkMoves", "T3", "KC"): (0, 30),
    ("Bridge", "T1", "FU"): (0, 12),
    ("Bridge", "T3", "FU"): (5, 12),
    ("Bridge", "T4", "FU"): (7, 12),
}
EXPECTED_UNIQUE = {
    ("QATD", "T3"): (62, 62),
    ("QATD", "T4"): (62, 62),
    ("TalkMoves", "T3"): (30, 30),
    ("TalkMoves", "T4"): (30, 30),
    ("Bridge", "T3"): (4, 12),
    ("Bridge", "T4"): (12, 12),
}


def wilson(k, n):
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(int(k), int(n), method="wilson")
    return k / n, float(lo), float(hi)


def ac_rd(k1, n1, k0, n0):
    if min(n1, n0) <= 0:
        return float("nan"), float("nan"), float("nan")
    rd = k1 / n1 - k0 / n0
    lo, hi = confint_proportions_2indep(k1, n1, k0, n0, method="agresti-caffo", compare="diff")
    return rd, float(lo), float(hi)


def ep_col(df):
    return "intervention_id" if "intervention_id" in df.columns else "c_id"


def load_long():
    rows = []
    for ds, path in SOURCES.items():
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        ep = ep_col(df)
        for _, r in df.iterrows():
            for c in CONSTRUCTS:
                t0, tk = clean(r.get(f"{c}_CODE_T0", "")), clean(r.get(f"{c}_CODE_Tk", ""))
                rows.append({
                    "dataset": ds,
                    "episode_id": clean(r[ep]),
                    "transformation": clean(r["transform"]),
                    "construct": c,
                    "T0_label": t0,
                    "Tk_label": tk,
                    "t0_class": classify_label(c, t0),
                    "outcome": map_outcome(c, t0, tk),
                    "ms_outcome": primary_outcome(t0, tk),
                    "coder_T0": clean(r.get("assigned_coder_T0", "")),
                    "coder_Tk": clean(r.get("assigned_coder_Tk", "")),
                    "n_turns": pd.to_numeric(r.get("n_turns_T0", r.get("n_turns", "")), errors="coerce"),
                })
    return pd.DataFrame(rows)


def cosine_ranks(q_txt, g_txt, q_ids, g_ids):
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, lowercase=True)
    sim = cosine_similarity(vec.fit_transform(g_txt), vec.transform(q_txt))
    # (n_gallery, n_query) -> (n_query, n_gallery)
    return ranks_from_sim(
        sim.T,
        np.array([str(x) for x in q_ids]),
        np.array([str(x) for x in g_ids]),
    )


def reproduce_linkage():
    rows = []
    for pack, teacher in [(load_qatd(), False), (load_talkmoves(), True), (load_bridge(), False)]:
        ds = pack["dataset"]
        g_ids = np.array([str(x) for x in pack["gallery_ids"]])
        g_txt = pack["gallery_txt"]
        qdf = pack["queries"].copy()
        qdf["episode_id"] = qdf.episode_id.astype(str)
        g_by_t = {t: [reconstruct_level(x, t, teacher) for x in g_txt] for t in T_LEVELS}
        g_a2 = {"T1": [family_t1(x) for x in g_txt], "T2": [family_t2(x) for x in g_txt]}
        t0_map = {str(k): v for k, v in pack["t0_map"].items()}
        for t in T_LEVELS:
            sub = qdf[qdf.t_level == t]
            q_ids = sub.episode_id.to_numpy()
            q_txt = sub.text.tolist()
            g_t = g_by_t[t]
            r_a1 = cosine_ranks(q_txt, g_t, q_ids, g_ids)
            if t in {"T1", "T2"}:
                q2 = [(family_t1 if t == "T1" else family_t2)(x) for x in q_txt]
                r_a2 = cosine_ranks(q2, g_a2[t], q_ids, g_ids)
            else:
                r_a2 = r_a1
            for i, qid in enumerate(q_ids):
                hits = exact_candidates(q_txt[i], g_t, g_ids)
                csize = len(hits)
                inset = str(qid) in hits
                if t in {"T3", "T4"}:
                    unique = int(csize == 1 and inset)
                    tie_e = (1.0 / csize) if inset and csize else 0.0
                    proto = "A1_EXACT"
                    top1 = unique
                else:
                    unique = int(r_a2[i] <= 1)
                    tie_e = 1.0 if unique else 0.0
                    proto = "A2_FAMILY_COSINE"
                    top1 = unique
                t0txt = t0_map.get(str(qid), "")
                rows.append({
                    "dataset": ds, "episode_id": str(qid), "transformation": t,
                    "protocol": proto,
                    "unique_link": unique,
                    "top1": int(top1),
                    "a1_cosine_top1": int(r_a1[i] <= 1),
                    "a2_or_a1_top1": int(r_a2[i] <= 1),
                    "exact_csize": csize,
                    "exact_unique": int(csize == 1 and inset),
                    "tie_aware": tie_e,
                    "n_tokens_t0": len(word_tokens(t0txt)),
                    "n_turns_txt": len(parse_turns(t0txt)),
                    "prop_student_turns": (
                        np.mean([r == "STUDENT" for r, _ in parse_turns(t0txt)])
                        if parse_turns(t0txt) else float("nan")
                    ),
                })
    return pd.DataFrame(rows)


def double_code(path_a, path_b, construct):
    a = pd.read_csv(path_a, dtype=str, keep_default_na=False)
    b = pd.read_csv(path_b, dtype=str, keep_default_na=False)
    m = a[["item_id", f"{construct}_CODE"]].merge(
        b[["item_id", f"{construct}_CODE"]], on="item_id", suffixes=("_A", "_B")
    )
    la, lb = m[f"{construct}_CODE_A"], m[f"{construct}_CODE_B"]
    n = len(m)
    agree = int((la == lb).sum())
    spec_ie = int(((la.isin(SPECIFIC[construct])) & (lb == "IE")).sum()
                  + ((lb.isin(SPECIFIC[construct])) & (la == "IE")).sum())
    return n, agree, spec_ie


def main():
    long = load_long()
    link = reproduce_linkage()
    joint = long.merge(link, on=["dataset", "episode_id", "transformation"], how="left", indicator=True)
    if (joint["_merge"] != "both").any():
        raise RuntimeError("join failed")
    joint = joint.drop(columns=["_merge"])

    repro = []
    mismatches = []

    # construct cells
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for c in PRIMARY_C:
            if ds == "TalkMoves" and c == "MR":
                continue
            if ds == "Bridge" and c == "MR":
                continue
            for t in T_LEVELS:
                g = long[(long.dataset == ds) & (long.construct == c) & (long.transformation == t)
                         & (long.t0_class == "SPECIFIC")]
                n = len(g)
                for name, pred in [
                    ("PRESERVED", g.outcome == "PRESERVED"),
                    ("EVIDENCE_LOSS", g.outcome == "EVIDENCE_LOSS"),
                    ("DISTORTION", g.outcome == "DISTORTION"),
                ]:
                    k = int(pred.sum())
                    p, lo, hi = wilson(k, n)
                    repro.append({
                        "block": "construct_SPECIFIC_T0_ONLY",
                        "dataset": ds, "transformation": t, "construct": c,
                        "metric": name, "k": k, "n": n, "estimate": p,
                        "ci_lo": lo, "ci_hi": hi,
                    })
                    if name == "EVIDENCE_LOSS" and (ds, t, c) in EXPECTED_IE:
                        ek, en = EXPECTED_IE[(ds, t, c)]
                        if (k, n) != (ek, en):
                            mismatches.append(
                                f"construct IE {ds} {t} {c}: {k}/{n} != reference {ek}/{en}"
                            )

    # coder noise
    for construct in ["FU", "KC"]:
        n, ag, ie = double_code(
            config.annotation_path("qatd_reliability", "A"),
            config.annotation_path("qatd_reliability", "B"), construct,
        )
        p, lo, hi = wilson(ag, n)
        repro.append({
            "block": "coder_noise", "dataset": "QATD", "transformation": "T0T0",
            "construct": construct, "metric": "exact_agree", "k": ag, "n": n,
            "estimate": p, "ci_lo": lo, "ci_hi": hi,
        })
        p, lo, hi = wilson(ie, n)
        repro.append({
            "block": "coder_noise", "dataset": "QATD", "transformation": "T0T0",
            "construct": construct, "metric": "specific_IE_disagreement",
            "k": ie, "n": n, "estimate": p, "ci_lo": lo, "ci_hi": hi,
        })
        n, ag, ie = double_code(
            config.annotation_path("bridge_reliability", "A"),
            config.annotation_path("bridge_reliability", "B"), construct,
        )
        p, lo, hi = wilson(ag, n)
        repro.append({
            "block": "coder_noise", "dataset": "Bridge", "transformation": "T0T0",
            "construct": construct, "metric": "exact_agree", "k": ag, "n": n,
            "estimate": p, "ci_lo": lo, "ci_hi": hi,
        })
        p, lo, hi = wilson(ie, n)
        repro.append({
            "block": "coder_noise", "dataset": "Bridge", "transformation": "T0T0",
            "construct": construct, "metric": "specific_IE_disagreement",
            "k": ie, "n": n, "estimate": p, "ci_lo": lo, "ci_hi": hi,
        })

    # T1 vs coder: QATD T1 FU IE among specific
    g = long[(long.dataset == "QATD") & (long.construct == "FU") & (long.transformation == "T1")
             & (long.t0_class == "SPECIFIC")]
    k = int((g.outcome == "EVIDENCE_LOSS").sum())
    p, lo, hi = wilson(k, len(g))
    repro.append({
        "block": "T1_vs_coder", "dataset": "QATD", "transformation": "T1",
        "construct": "FU", "metric": "EVIDENCE_LOSS", "k": k, "n": len(g),
        "estimate": p, "ci_lo": lo, "ci_hi": hi,
    })

    # linkage
    for (ds, t), g in link.groupby(["dataset", "transformation"]):
        n = len(g)
        for metric, ser in [
            ("unique_link", g.unique_link),
            ("exact_unique", g.exact_unique),
            ("a1_cosine_top1", g.a1_cosine_top1),
            ("tie_aware_mean", g.tie_aware),
        ]:
            if metric == "tie_aware_mean":
                repro.append({
                    "block": "adaptive_distinguishability", "dataset": ds,
                    "transformation": t, "construct": "", "metric": metric,
                    "k": float("nan"), "n": n, "estimate": float(ser.mean()),
                    "ci_lo": float("nan"), "ci_hi": float("nan"),
                })
            else:
                k = int(ser.sum())
                p, lo, hi = wilson(k, n)
                repro.append({
                    "block": "adaptive_distinguishability", "dataset": ds,
                    "transformation": t, "construct": "", "metric": metric,
                    "k": k, "n": n, "estimate": p, "ci_lo": lo, "ci_hi": hi,
                })
                if metric == "unique_link" and (ds, t) in EXPECTED_UNIQUE:
                    ek, en = EXPECTED_UNIQUE[(ds, t)]
                    if (k, n) != (ek, en):
                        mismatches.append(
                            f"unique_link {ds} {t}: {k}/{n} != reference {ek}/{en}"
                        )

    # joint LBEL
    spec = joint[(joint.t0_class == "SPECIFIC")]
    for (ds, t, c), g in spec.groupby(["dataset", "transformation", "construct"]):
        k = int(((g.outcome == "EVIDENCE_LOSS") & (g.unique_link == 1)).sum())
        n = len(g)
        p, lo, hi = wilson(k, n)
        repro.append({
            "block": "LINKABLE_BUT_EVIDENCE_LOST", "dataset": ds,
            "transformation": t, "construct": c, "metric": "strict_unique",
            "k": k, "n": n, "estimate": p, "ci_lo": lo, "ci_hi": hi,
        })
        key = (ds, t, c)
        if key in EXPECTED_LBEL:
            ek, en = EXPECTED_LBEL[key]
            if (k, n) != (ek, en):
                mismatches.append(f"{key}: recomputed {k}/{n} != expected {ek}/{en}")

    pd.DataFrame(repro).to_csv(OUT / "final_reproduction_table.csv", index=False)
    audit = [
        "# Final reproduction audit",
        "",
        "Source: confirmatory paired CSVs, C2 / SET_P returned sheets, T0/Tk packets.",
        "Recomputed from paired codes and sheets only.",
        "",
        f"Join: {len(long)} construct rows × {len(link)} linkage episodes → {len(joint)}.",
        "",
        "## Headline LINKABLE_BUT_EVIDENCE_LOST",
        "",
    ]
    for key, (ek, en) in EXPECTED_LBEL.items():
        hit = [r for r in repro if r["block"] == "LINKABLE_BUT_EVIDENCE_LOST"
               and (r["dataset"], r["transformation"], r["construct"]) == key]
        r = hit[0]
        ok = (int(r["k"]), int(r["n"])) == (ek, en)
        audit.append(f"- {key}: {int(r['k'])}/{int(r['n'])} (reference {ek}/{en}) {'MATCH' if ok else 'MISMATCH'}")
    audit += ["", "## Construct IE (SPECIFIC_T0_ONLY)", ""]
    for key, (ek, en) in EXPECTED_IE.items():
        hit = [r for r in repro if r["block"] == "construct_SPECIFIC_T0_ONLY"
               and r["metric"] == "EVIDENCE_LOSS"
               and (r["dataset"], r["transformation"], r["construct"]) == key]
        r = hit[0]
        ok = (int(r["k"]), int(r["n"])) == (ek, en)
        audit.append(f"- {key}: {int(r['k'])}/{int(r['n'])} (reference {ek}/{en}) {'MATCH' if ok else 'MISMATCH'}")
    audit += ["", "## Adaptive unique-link (primary protocol)", ""]
    for key, (ek, en) in EXPECTED_UNIQUE.items():
        hit = [r for r in repro if r["block"] == "adaptive_distinguishability"
               and r["metric"] == "unique_link"
               and (r["dataset"], r["transformation"]) == key]
        r = hit[0]
        ok = (int(r["k"]), int(r["n"])) == (ek, en)
        audit.append(f"- {key}: {int(r['k'])}/{int(r['n'])} (reference {ek}/{en}) {'MATCH' if ok else 'MISMATCH'}")
    if mismatches:
        audit += ["", "## STOP — discrepancies", ""] + [f"- {m}" for m in mismatches]
        (OUT / "final_reproduction_audit.md").write_text("\n".join(audit) + "\n")
        raise SystemExit("REPRODUCTION MISMATCH:\n" + "\n".join(mismatches))
    audit += ["", "All headline counts match the reference values.", ""]
    (OUT / "final_reproduction_audit.md").write_text("\n".join(audit) + "\n")

    # denominator sensitivity
    den_rows = []
    cells = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        cons = ["FU", "KC", "MR"] if ds == "QATD" else ["FU", "KC"]
        for t in T_LEVELS:
            for c in cons:
                cells.append((ds, t, c))
    for specn in ["SPECIFIC_T0_ONLY", "ALL_CODABLE_T0", "PRIMARY_RULE"]:
        if specn == "SPECIFIC_T0_ONLY":
            base = joint[joint.t0_class == "SPECIFIC"]
        elif specn == "ALL_CODABLE_T0":
            base = joint[joint.t0_class.isin(["SPECIFIC", "NA"])]
        else:
            base = joint[joint.T0_label != "IE"]
        for ds, t, c in cells:
            g = base[(base.dataset == ds) & (base.transformation == t) & (base.construct == c)]
            if specn == "SPECIFIC_T0_ONLY":
                lost = g.outcome == "EVIDENCE_LOSS"
            else:
                lost = g.Tk_label == "IE"
            k_ie = int(lost.sum())
            k_lbel = int((lost & (g.unique_link == 1)).sum())
            n = len(g)
            p, lo, hi = wilson(k_ie, n)
            pl, lol, hil = wilson(k_lbel, n)
            den_rows.append({
                "denominator": specn, "dataset": ds, "transformation": t, "construct": c,
                "N": n, "IE_or_evidence_loss_k": k_ie, "IE_rate": p, "IE_lo": lo, "IE_hi": hi,
                "lbel_k": k_lbel, "lbel_rate": pl, "lbel_lo": lol, "lbel_hi": hil,
            })
    den_df = pd.DataFrame(den_rows)

    def _den_interp(r):
        if r.denominator == "SPECIFIC_T0_ONLY":
            return "PRIMARY"
        prim = den_df[
            (den_df.denominator == "SPECIFIC_T0_ONLY")
            & (den_df.dataset == r.dataset)
            & (den_df.transformation == r.transformation)
            & (den_df.construct == r.construct)
        ]
        if prim.empty:
            return "no primary cell"
        pr = prim.iloc[0]
        if int(r.N) == int(pr.N) and int(r.IE_or_evidence_loss_k) == int(pr.IE_or_evidence_loss_k):
            return "NO CHANGE vs primary (same k/N)"
        if r.dataset == "TalkMoves" and r.construct == "FU" and r.transformation in {"T3", "T4"}:
            return "DIRECTION UNCHANGED; magnitude attenuated by larger N (do not make this primary)"
        if r.dataset == "TalkMoves" and r.construct == "FU":
            return "N larger because T0=NA included; IE k unchanged; direction vs T3/T4 unchanged; not primary"
        return "N or k differs; do not promote to primary"

    den_df["interpretation_vs_primary"] = den_df.apply(_den_interp, axis=1)
    den_df.to_csv(OUT / "final_denominator_sensitivity.csv", index=False)
    den_rows = den_df.to_dict("records")

    # assignment balance
    bal = []
    qkey = pd.read_csv(config.key_path("qatd"), dtype=str, keep_default_na=False)
    qt0 = qkey[qkey.t_level == "T0"].copy()
    qt0["tk"] = qt0["transform_of_episode"]
    for col in ["n_turns", "flag_FU_OPP", "flag_KC_GEN", "flag_MR_OPP"]:
        qt0[col] = pd.to_numeric(qt0[col], errors="coerce")
    # attach token counts from link
    tok = link[link.dataset == "QATD"][["episode_id", "transformation", "n_tokens_t0", "prop_student_turns"]]
    qt0["episode_id"] = qt0.intervention_id.astype(str)
    qt0 = qt0.merge(tok, left_on=["episode_id", "tk"], right_on=["episode_id", "transformation"], how="left")
    t0fu = long[(long.dataset == "QATD") & (long.construct == "FU")][["episode_id", "transformation", "T0_label"]]
    qt0 = qt0.merge(t0fu, on=["episode_id", "transformation"], how="left")
    ref = qt0[qt0.tk == "T1"]
    for t in T_LEVELS:
        sub = qt0[qt0.tk == t]
        for col, kind in [
            ("n_turns", "cont"), ("n_tokens_t0", "cont"), ("prop_student_turns", "cont"),
            ("flag_FU_OPP", "bin"), ("flag_KC_GEN", "bin"), ("flag_MR_OPP", "bin"),
        ]:
            a, b = sub[col].dropna(), ref[col].dropna()
            if kind == "cont":
                sd = np.sqrt(((a.var(ddof=1) + b.var(ddof=1)) / 2)) if len(a) > 1 else float("nan")
                smd = (a.mean() - b.mean()) / sd if sd and sd == sd and sd > 0 else 0.0
                bal.append({"dataset": "QATD", "transformation": t, "variable": col,
                            "mean_T": float(a.mean()), "mean_T1": float(b.mean()),
                            "smd_vs_T1": float(smd), "n_T": len(a)})
            else:
                p1, p0 = float(a.mean()), float(b.mean())
                bal.append({"dataset": "QATD", "transformation": t, "variable": col,
                            "mean_T": p1, "mean_T1": p0,
                            "smd_vs_T1": p1 - p0, "n_T": len(a)})
        for lab in ["FU0", "FU1", "FU2"]:
            p1 = float((sub.T0_label == lab).mean())
            p0 = float((ref.T0_label == lab).mean())
            bal.append({"dataset": "QATD", "transformation": t, "variable": f"T0_{lab}",
                        "mean_T": p1, "mean_T1": p0, "smd_vs_T1": p1 - p0, "n_T": len(sub)})
    # TalkMoves / Bridge: T0 FU NA rate, n_turns, tokens
    for ds in ["TalkMoves", "Bridge"]:
        g = long[(long.dataset == ds) & (long.construct == "FU")]
        ref = g[g.transformation == "T1"]
        lds = link[link.dataset == ds]
        lref = lds[lds.transformation == "T1"]
        for t in T_LEVELS:
            sub = g[g.transformation == t]
            for lab, pred_s, pred_r in [
                ("T0_NA", sub.T0_label == "NA", ref.T0_label == "NA"),
                ("T0_specific", sub.t0_class == "SPECIFIC", ref.t0_class == "SPECIFIC"),
            ]:
                bal.append({
                    "dataset": ds, "transformation": t, "variable": lab,
                    "mean_T": float(pred_s.mean()), "mean_T1": float(pred_r.mean()),
                    "smd_vs_T1": float(pred_s.mean() - pred_r.mean()), "n_T": len(sub),
                })
            nt = sub.n_turns.dropna()
            ntr = ref.n_turns.dropna()
            if len(nt) and len(ntr):
                sd = math.sqrt(((nt.var(ddof=1) + ntr.var(ddof=1)) / 2)) if len(nt) > 1 else float("nan")
                smd = (nt.mean() - ntr.mean()) / sd if sd and sd == sd and sd > 0 else 0.0
                bal.append({
                    "dataset": ds, "transformation": t, "variable": "n_turns",
                    "mean_T": float(nt.mean()), "mean_T1": float(ntr.mean()),
                    "smd_vs_T1": float(smd), "n_T": len(nt),
                })
            lt = lds[lds.transformation == t]
            for col in ["n_tokens_t0", "prop_student_turns"]:
                a, b = lt[col].dropna(), lref[col].dropna()
                if len(a) and len(b):
                    sd = math.sqrt(((a.var(ddof=1) + b.var(ddof=1)) / 2)) if len(a) > 1 else float("nan")
                    smd = (a.mean() - b.mean()) / sd if sd and sd == sd and sd > 0 else 0.0
                    bal.append({
                        "dataset": ds, "transformation": t, "variable": col,
                        "mean_T": float(a.mean()), "mean_T1": float(b.mean()),
                        "smd_vs_T1": float(smd), "n_T": len(a),
                    })
    pd.DataFrame(bal).to_csv(OUT / "assignment_balance_audit.csv", index=False)

    # coder assignment
    coder_lines = [
        "# Coder-assignment sensitivity",
        "",
        "Confirmatory rule: T0 coder alternates in blocks of 4; Tk is the other coder.",
        "T is therefore not aliased with a single coder identity.",
        "",
    ]
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        g = long[(long.dataset == ds) & (long.construct == "FU")].drop_duplicates(
            ["episode_id", "transformation"]
        )
        tab = pd.crosstab(g.transformation, g.coder_T0)
        coder_lines.append(f"## {ds} T0 coder × T")
        coder_lines.append("")
        coder_lines.append(tab.to_string())
        coder_lines.append("")
        # IE among specific by T0 coder within T3/T4
        for t in ["T3", "T4"]:
            s = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == "FU")]
            if s.empty:
                continue
            coder_lines.append(f"{ds} {t} FU IE by T0 coder:")
            for coder, sg in s.groupby("coder_T0"):
                k = int((sg.outcome == "EVIDENCE_LOSS").sum())
                p, lo, hi = wilson(k, len(sg))
                coder_lines.append(f"- T0={coder}: {k}/{len(sg)} = {p:.3f} [{lo:.3f}, {hi:.3f}]")
            # pair
            s = s.copy()
            s["pair"] = s.coder_T0 + "→" + s.coder_Tk
            for pair, sg in s.groupby("pair"):
                k = int((sg.outcome == "EVIDENCE_LOSS").sum())
                coder_lines.append(f"- pair {pair}: {k}/{len(sg)}")
        coder_lines.append("")
    coder_lines += [
        "Strata are small (Bridge 6+6). No model with T×coder interaction is fit.",
        "Direction of T3/T4 FU IE is visible in both T0-coder strata on QATD where n allows.",
        "Batch/sitting order cannot be reconstructed (sheets shuffled).",
        "Residual coder-pair confounding is possible and unmeasured beyond this split.",
    ]
    (OUT / "coder_assignment_sensitivity.md").write_text("\n".join(coder_lines) + "\n")

    # heterogeneity
    het = ["# Cross-dataset heterogeneity", "", "Between-episode associations. QATD T is not randomized.", ""]
    het.append("| contrast | QATD | TalkMoves | Bridge | reading |")
    het.append("|---|---|---|---|---|")
    readings = []
    for t in ["T3", "T4"]:
        cells = []
        for ds in ["QATD", "TalkMoves", "Bridge"]:
            a = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == "FU")]
            b = spec[(spec.dataset == ds) & (spec.transformation == "T1") & (spec.construct == "FU")]
            k1, n1 = int((a.outcome == "EVIDENCE_LOSS").sum()), len(a)
            k0, n0 = int((b.outcome == "EVIDENCE_LOSS").sum()), len(b)
            rd, lo, hi = ac_rd(k1, n1, k0, n0)
            cells.append(f"{k1}/{n1}−{k0}/{n0} RD={rd:.3f} [{lo:.3f}, {hi:.3f}]")
        het.append(f"| {t} vs T1 FU IE | {cells[0]} | {cells[1]} | {cells[2]} | same direction, heterogeneous magnitude |")
    for t in ["T3", "T4"]:
        cells = []
        for ds in ["QATD", "TalkMoves", "Bridge"]:
            fu = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == "FU")]
            kc = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == "KC")]
            # paired on episode
            m = fu.merge(kc, on="episode_id", suffixes=("_fu", "_kc"))
            fu_ie = (m.outcome_fu == "EVIDENCE_LOSS").astype(int)
            kc_ie = (m.outcome_kc == "EVIDENCE_LOSS").astype(int)
            # McNemar-ish RD
            rd = float(fu_ie.mean() - kc_ie.mean())
            cells.append(f"n={len(m)} FU-IE={fu_ie.mean():.3f} KC-IE={kc_ie.mean():.3f} Δ={rd:.3f}")
        het.append(f"| {t} FU vs KC IE (same episodes) | {cells[0]} | {cells[1]} | {cells[2]} | QATD/Bridge FU>KC; TalkMoves KC IE=0 |")
    for t in ["T3", "T4"]:
        cells = []
        for ds in ["QATD", "TalkMoves", "Bridge"]:
            g = link[(link.dataset == ds) & (link.transformation == t)]
            cells.append(f"unique={g.unique_link.mean():.3f} exact={g.exact_unique.mean():.3f} 1/|C|={g.tie_aware.mean():.3f}")
        het.append(f"| {t} adaptive distinguishability | {cells[0]} | {cells[1]} | {cells[2]} | T4 ceiling; T3 unique except Bridge collisions |")
    for t in ["T3", "T4"]:
        cells = []
        for ds in ["QATD", "TalkMoves", "Bridge"]:
            g = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == "FU")]
            k = int(((g.outcome == "EVIDENCE_LOSS") & (g.unique_link == 1)).sum())
            p, lo, hi = wilson(k, len(g))
            cells.append(f"{k}/{len(g)}={p:.3f} [{lo:.3f},{hi:.3f}]")
        het.append(f"| {t} FU LBEL | {cells[0]} | {cells[1]} | {cells[2]} | same direction except Bridge T3 unique-link |")
    het += [
        "",
        "Do not call this a universal FU/KC interaction. TalkMoves KC never goes to IE.",
        "Bridge T3 unique-link is dataset-specific collision, not a failed construct result.",
        "A pooled T×construct model is not used as a primary claim (complete separation).",
    ]
    (OUT / "cross_dataset_heterogeneity.md").write_text("\n".join(het) + "\n")

    # linkage estimand sensitivity
    les = []
    for ds, t, c in list(EXPECTED_LBEL) + [("Bridge", "T3", "FU"), ("QATD", "T3", "KC")]:
        g = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == c)]
        loss = g.outcome == "EVIDENCE_LOSS"
        for name, flag in [
            ("strict_unique", g.unique_link == 1),
            ("exact_unique", g.exact_unique == 1),
            ("a1_cosine_top1", g.a1_cosine_top1 == 1),
        ]:
            k = int((loss & flag).sum())
            p, lo, hi = wilson(k, len(g))
            les.append({"dataset": ds, "transformation": t, "construct": c,
                        "linkage_definition": name, "lbel_k": k, "N": len(g),
                        "proportion": p, "ci_lo": lo, "ci_hi": hi})
        exp = float((loss.astype(float) * g.tie_aware.astype(float)).sum())
        les.append({"dataset": ds, "transformation": t, "construct": c,
                    "linkage_definition": "tie_aware_expected", "lbel_k": exp, "N": len(g),
                    "proportion": exp / len(g) if len(g) else float("nan"),
                    "ci_lo": float("nan"), "ci_hi": float("nan")})
    pd.DataFrame(les).to_csv(OUT / "linkage_estimand_sensitivity.csv", index=False)

    # leave one out
    loo = [
        "# Leave-one-dataset-out",
        "",
        "Question: is the conceptual conclusion only QATD?",
        "",
        "## Omit QATD",
        "",
        "TalkMoves T3/T4 FU IE remain elevated vs T1 (6/19 and 8/21 vs 1/26) and unique-link = 1.",
        "Bridge T4 FU LBEL = 7/12 with unique-link = 1. Bridge T3 is collision-limited.",
        "C2 coder-noise benchmark disappears (QATD-only). SET_P remains.",
        "Conclusion **does not require QATD**, but QATD supplies precision and the MR T4 cell.",
        "",
        "## Omit TalkMoves",
        "",
        "QATD + Bridge still show T3/T4 FU IE rise and T4 unique-link ceiling.",
        "T3 unique-link would be QATD=1 and Bridge collisions only — the clean T3 signature result is weaker without TalkMoves.",
        "",
        "## Omit Bridge",
        "",
        "QATD + TalkMoves show the cleanest T3 unique-sequence + FU IE mismatch.",
        "Collision-as-boundary-condition is lost. Downstream SET_P benchmark is lost.",
        "",
        "The conceptual claim is not QATD-only. Magnitude and T3 collision behavior are dataset-specific.",
    ]
    (OUT / "leave_one_dataset_out.md").write_text("\n".join(loo) + "\n")

    # negative cases
    neg = []
    for _, r in spec.iterrows():
        if r.construct not in PRIMARY_C:
            continue
        tag = None
        if r.outcome == "PRESERVED" and int(r.unique_link) == 0:
            tag = "preserved_but_ambiguous"
        elif r.outcome == "EVIDENCE_LOSS" and int(r.unique_link) == 0:
            tag = "lost_and_ambiguous"
        elif r.transformation in {"T3", "T4"} and r.outcome == "PRESERVED" and r.construct == "FU":
            tag = "T34_FU_preserved"
        elif r.transformation in {"T1", "T2"} and r.outcome == "EVIDENCE_LOSS":
            tag = "T12_unexpected_loss"
        if r.dataset == "Bridge" and r.transformation == "T3" and int(r.exact_csize) > 1:
            tag = (tag + "+bridge_T3_collision") if tag else "bridge_T3_collision"
        if tag:
            neg.append({
                "dataset": r.dataset, "episode_id": r.episode_id, "transformation": r.transformation,
                "construct": r.construct, "T0": r.T0_label, "Tk": r.Tk_label,
                "outcome": r.outcome, "unique_link": int(r.unique_link),
                "exact_csize": int(r.exact_csize), "class": tag,
            })
    negdf = pd.DataFrame(neg)
    negdf.to_csv(OUT / "negative_case_audit.csv", index=False)

    print("confirmation results written to", OUT)


if __name__ == "__main__":
    main()
