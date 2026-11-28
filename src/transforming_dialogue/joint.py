"""Join construct observability with adaptive record distinguishability at the episode level:
joint outcome matrix, information retention, downstream distribution shift and noise benchmarks."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

from . import config
from .linkage import (  # noqa: E402
    T_LEVELS,
    load_bridge,
    load_qatd,
    load_talkmoves,
    parse_turns,
    ranks_from_sim,
    reconstruct_level,
    tokenize,
    word_tokens,
)
from .attacks import family_t1, family_t2, exact_candidates  # noqa: E402

OUT = config.stage_dir("joint")
(OUT / "models").mkdir(exist_ok=True)
G1 = config.stage_dir("observability")
G3 = config.stage_dir("attacks")
SEED = 20260918
CONSTRUCTS = ["KC", "FU", "MR", "HS"]
PRIMARY_C = ["KC", "FU", "MR"]
SPECIFIC = {
    "KC": {"KC0", "KC1", "KC2"},
    "FU": {"FU0", "FU1", "FU2", "FU3"},
    "MR": {"MR0", "MR1", "MR2", "MR3"},
    "HS": {"HS1", "HS2"},
}
WORD_RE = re.compile(r"[A-Za-z']+")
OMIT = "[specific problem content omitted]"
CONTENT_STOP = {
    "a", "an", "the", "and", "or", "but", "if", "to", "of", "in", "on", "for",
    "is", "it", "i", "you", "we", "they", "this", "that", "with", "as", "at",
    "be", "are", "was", "were", "do", "not", "no", "yes", "ok", "so", "then",
    "can", "what", "how", "why", "your", "my", "me",
}


def wilson(k, n):
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(int(k), int(n), method="wilson")
    return k / n, float(lo), float(hi)


def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def content(toks):
    return [t for t in toks if t.isalpha() and t not in CONTENT_STOP]


def tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def js_div(p, q):
    keys = sorted(set(p) | set(q))
    if not keys:
        return 0.0
    pv = np.array([p.get(k, 0.0) for k in keys], dtype=float)
    qv = np.array([q.get(k, 0.0) for k in keys], dtype=float)
    if pv.sum() <= 0 or qv.sum() <= 0:
        return float("nan")
    pv, qv = pv / pv.sum(), qv / qv.sum()
    m = 0.5 * (pv + qv)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(pv, m) + 0.5 * kl(qv, m)


def probs(labels):
    n = len(labels)
    c = Counter(labels)
    return {k: v / n for k, v in c.items()} if n else {}


def cosine_rank_block(q_txt, g_txt, q_ids, g_ids):
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, lowercase=True)
    Xg = vec.fit_transform(g_txt)
    Xq = vec.transform(q_txt)
    sim = cosine_similarity(Xq, Xg)
    return ranks_from_sim(sim, q_ids, g_ids)


def load_packet_texts():
    """item_id -> displayed_context, target_learner_turn, confidence cols."""
    paths = [config.sheet_path(ds, c) for ds in config.DATASETS for c in "AB"]
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        keep = ["item_id", "displayed_context", "target_learner_turn"]
        for c in CONSTRUCTS:
            col = f"{c}_CONFIDENCE"
            if col in df.columns:
                keep.append(col)
        frames.append(df[keep])
    allp = pd.concat(frames, ignore_index=True).drop_duplicates("item_id")
    return {str(r.item_id): r for _, r in allp.iterrows()}


def find_target_and_antecedent(context: str, target: str):
    """Codebook target_learner_turn; antecedent = last tutor turn before that student turn."""
    tgt = str(target).strip()
    turns = parse_turns(context)
    t_idx = None
    for i in range(len(turns) - 1, -1, -1):
        role, body = turns[i]
        if role == "STUDENT" and (body.strip() == tgt or tgt in body or body.strip() in tgt):
            t_idx = i
            break
    if t_idx is None:
        return None, None, "TARGET_NOT_LOCATED"
    ante = None
    for j in range(t_idx - 1, -1, -1):
        if turns[j][0] in {"TUTOR", "TEACHER"}:
            ante = turns[j][1]
            break
    status = "TARGET_AND_ANTECEDENT" if ante is not None else "TARGET_ONLY_NO_PRIOR_TUTOR"
    return turns[t_idx][1], ante, status


def turn_retention(t0_text, tk_text):
    if t0_text is None:
        return {}
    o, q = word_tokens(t0_text), word_tokens(tk_text or "")
    ot, qt = tokenize(t0_text), tokenize(tk_text or "")
    oc, qc = content(o), content(q)
    first8_o, first8_q = ot[:8], qt[:8]
    omitted = max(0, len(ot) - 8)
    return {
        "n_tokens_t0": len(ot),
        "n_tokens_tk": len(qt),
        "token_ratio": (len(qt) / len(ot)) if ot else float("nan"),
        "jaccard": jaccard(o, q),
        "content_retention": (len(set(qc) & set(oc)) / len(set(oc))) if oc else float("nan"),
        "first8_overlap": (
            len(set(w.lower() for w in first8_o) & set(w.lower() for w in first8_q)) / 8.0
        ),
        "n_tokens_after_first8_t0": omitted,
        "frac_tokens_after_first8_t0": (omitted / len(ot)) if ot else float("nan"),
    }


def main():
    cases = pd.read_csv(G1 / "construct_case_level.csv", dtype=str, keep_default_na=False)
    cases["episode_id"] = cases["episode_id"].astype(str)
    packets = load_packet_texts()

    packs = [load_qatd(), load_talkmoves(), load_bridge()]
    link_rows = []
    for pack in packs:
        ds = pack["dataset"]
        teacher = pack["teacher_role"]
        g_ids = np.array([str(x) for x in pack["gallery_ids"]])
        g_txt = pack["gallery_txt"]
        qdf = pack["queries"].copy()
        qdf["episode_id"] = qdf["episode_id"].astype(str)
        t0_map = {str(k): v for k, v in pack["t0_map"].items()}
        g_by_t = {t: [reconstruct_level(x, t, teacher) for x in g_txt] for t in T_LEVELS}
        g_a2 = {"T1": [family_t1(x) for x in g_txt], "T2": [family_t2(x) for x in g_txt]}

        for t in T_LEVELS:
            sub = qdf[qdf.t_level == t]
            q_ids = sub.episode_id.to_numpy()
            q_txt = sub.text.tolist()
            g_t = g_by_t[t]
            r_a1 = cosine_rank_block(q_txt, g_t, q_ids, g_ids)
            if t in {"T1", "T2"}:
                q_a2 = [family_t1(x) if t == "T1" else family_t2(x) for x in q_txt]
                r_a2 = cosine_rank_block(q_a2, g_a2[t], q_ids, g_ids)
            else:
                q_a2, r_a2 = q_txt, r_a1
            for i, qid in enumerate(q_ids):
                hits = exact_candidates(q_txt[i], g_t, g_ids)
                csize = len(hits)
                in_set = str(qid) in hits
                if t in {"T3", "T4"}:
                    proto = "A1_EXACT_MATCHED_SPACE"
                    unique = int(csize == 1 and in_set)
                    tie_e = (1.0 / csize) if in_set and csize else 0.0
                    rank = 1 if unique else (csize if in_set else int(r_a1[i]))
                    top1 = unique
                else:
                    proto = "A2_FAMILY_COSINE"
                    unique = int(r_a2[i] <= 1)
                    tie_e = 1.0 if unique else 0.0
                    rank = int(r_a2[i])
                    top1 = unique
                    hits_a2 = exact_candidates(q_a2[i], g_a2[t], g_ids)
                    csize = len(hits_a2)
                    in_set = str(qid) in hits_a2
                link_rows.append({
                    "dataset": ds,
                    "episode_id": str(qid),
                    "transformation": t,
                    "A1_or_A2_attack_protocol": proto,
                    "correct_match_rank": int(rank),
                    "top1_success": int(top1),
                    "exact_candidate_set_size": int(csize),
                    "tie_aware_expected_success": float(tie_e),
                    "unique_link_flag": int(unique),
                    "a1_cosine_rank": int(r_a1[i]),
                    "a1_cosine_top1": int(r_a1[i] <= 1),
                    "a1_exact_in_set": int(str(qid) in exact_candidates(q_txt[i], g_t, g_ids)),
                    "a1_exact_csize": int(len(exact_candidates(q_txt[i], g_t, g_ids))),
                })
    link = pd.DataFrame(link_rows)

    # ----- join -----
    joint = cases.merge(link, on=["dataset", "episode_id", "transformation"], how="left", indicator=True)
    n_both = int((joint["_merge"] == "both").sum())
    n_left = int((joint["_merge"] == "left_only").sum())
    n_right = 0
    link_only = link.merge(
        cases[["dataset", "episode_id", "transformation"]].drop_duplicates(),
        on=["dataset", "episode_id", "transformation"],
        how="left",
        indicator=True,
    )
    n_link_unmatched = int((link_only["_merge"] == "left_only").sum())
    dups = int(
        joint[joint["_merge"] == "both"]
        .groupby(["dataset", "episode_id", "transformation", "construct"])
        .size()
        .gt(1)
        .sum()
    )
    joint = joint[joint["_merge"] == "both"].drop(columns=["_merge"])
    n_ep_construct = cases.groupby(["dataset", "episode_id", "transformation"]).ngroups
    n_ep_link = link.groupby(["dataset", "episode_id", "transformation"]).ngroups

    audit_lines = [
        "# Joint case-level join audit",
        "",
        "Join key: `dataset` + `episode_id` + `transformation` (string-cast, not row order).",
        "Construct file: `construct_case_level.csv` (one row per episode × construct).",
        "Linkage file: recomputed adaptive scores, one row per episode.",
        "",
        f"- construct rows: {len(cases)}",
        f"- linkage episode rows: {len(link)}",
        f"- unique construct episodes (dataset×episode×T): {n_ep_construct}",
        f"- unique linkage episodes: {n_ep_link}",
        f"- construct rows matched to a linkage query: {n_both}",
        f"- construct rows unmatched: {n_left}",
        f"- linkage episodes unmatched to any construct episode: {n_link_unmatched}",
        f"- duplicate construct×linkage keys: {dups}",
        "",
        "Coding unit = confirmatory episode (one assigned T). Linkage unit = same episode query.",
        "Alignment: **exact**. Four construct rows share one linkage record per episode.",
        "",
        "Unmatched construct episode IDs:" if n_left else "Unmatched construct episode IDs: none.",
    ]
    if n_left:
        miss = cases.merge(link, on=["dataset", "episode_id", "transformation"], how="left", indicator=True)
        miss = miss[miss["_merge"] == "left_only"][["dataset", "episode_id", "transformation"]].drop_duplicates()
        audit_lines.append(miss.to_string(index=False))
    (OUT / "joint_caselevel_join_audit.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    if n_left or n_link_unmatched or dups:
        raise RuntimeError("Join failed: unmatched or duplicate keys")

    joint.to_csv(OUT / "joint_caselevel.csv", index=False)

    # ----- joint outcome matrix -----
    spec = joint[joint["t0_class"] == "SPECIFIC"].copy()
    spec["joint_state"] = spec.apply(
        lambda r: (
            {"PRESERVED": "A_preserved_unique", "EVIDENCE_LOSS": "B_loss_unique", "DISTORTION": "C_distortion_unique"}.get(r.outcome_primary, "other_unique")
            if int(r.unique_link_flag) == 1
            else {"PRESERVED": "D_preserved_ambiguous", "EVIDENCE_LOSS": "E_loss_ambiguous", "DISTORTION": "F_distortion_ambiguous"}.get(r.outcome_primary, "other_ambiguous")
        ),
        axis=1,
    )
    matrix_rows = []
    lbel_rows = []
    mis_rows = []
    for (ds, t, c), g in spec.groupby(["dataset", "transformation", "construct"]):
        n = len(g)
        counts = Counter(g.joint_state)
        loss = g[g.outcome_primary == "EVIDENCE_LOSS"]
        uniq = g[g.unique_link_flag.astype(int) == 1]
        k_loss_u = int(((g.outcome_primary == "EVIDENCE_LOSS") & (g.unique_link_flag.astype(int) == 1)).sum())
        p, lo, hi = wilson(k_loss_u, len(loss)) if len(loss) else (float("nan"),)*3
        k_u_loss = k_loss_u
        pu, lou, hiu = wilson(k_u_loss, len(uniq)) if len(uniq) else (float("nan"),)*3
        # tie-aware loss: expected unique-equivalent among loss cases
        loss_tie = float(loss.tie_aware_expected_success.astype(float).mean()) if len(loss) else float("nan")
        matrix_rows.append({
            "dataset": ds, "transformation": t, "construct": c,
            "denominator": "SPECIFIC_T0_ONLY", "N": n,
            "A_preserved_unique_n": counts.get("A_preserved_unique", 0),
            "A_preserved_unique_p": counts.get("A_preserved_unique", 0) / n,
            "B_loss_unique_n": counts.get("B_loss_unique", 0),
            "B_loss_unique_p": counts.get("B_loss_unique", 0) / n,
            "C_distortion_unique_n": counts.get("C_distortion_unique", 0),
            "C_distortion_unique_p": counts.get("C_distortion_unique", 0) / n,
            "D_preserved_ambiguous_n": counts.get("D_preserved_ambiguous", 0),
            "D_preserved_ambiguous_p": counts.get("D_preserved_ambiguous", 0) / n,
            "E_loss_ambiguous_n": counts.get("E_loss_ambiguous", 0),
            "E_loss_ambiguous_p": counts.get("E_loss_ambiguous", 0) / n,
            "F_distortion_ambiguous_n": counts.get("F_distortion_ambiguous", 0),
            "F_distortion_ambiguous_p": counts.get("F_distortion_ambiguous", 0) / n,
            "mean_tie_aware_expected": float(g.tie_aware_expected_success.astype(float).mean()),
            "median_candidate_set_size": float(pd.to_numeric(g.exact_candidate_set_size).median()),
            "among_loss_frac_uniquely_linkable": p,
            "among_loss_frac_uniquely_linkable_lo": lo,
            "among_loss_frac_uniquely_linkable_hi": hi,
            "among_loss_unique_n": k_loss_u,
            "among_loss_N": int(len(loss)),
            "among_unique_frac_evidence_lost": pu,
            "among_unique_frac_evidence_lost_lo": lou,
            "among_unique_frac_evidence_lost_hi": hiu,
            "among_unique_loss_n": k_u_loss,
            "among_unique_N": int(len(uniq)),
            "among_loss_mean_tie_aware": loss_tie,
        })
        # LINKABLE_BUT_EVIDENCE_LOST strict
        k, nn = k_loss_u, n
        pr, l, h = wilson(k, nn)
        lbel_rows.append({
            "dataset": ds, "transformation": t, "construct": c,
            "definition": "STRICT_UNIQUE_AND_T0_SPECIFIC_Tk_IE",
            "count": k, "denominator": nn, "proportion": pr,
            "ci95_lo": l, "ci95_hi": h,
        })
        # tie-aware version: expected count among SPECIFIC = mean(loss_flag * tie_e)
        expected_n = float(((g.outcome_primary == "EVIDENCE_LOSS").astype(float)
                            * g.tie_aware_expected_success.astype(float)).sum())
        lbel_rows.append({
            "dataset": ds, "transformation": t, "construct": c,
            "definition": "TIE_AWARE_EXPECTED_LINK_AND_T0_SPECIFIC_Tk_IE",
            "count": expected_n, "denominator": nn,
            "proportion": expected_n / nn if nn else float("nan"),
            "ci95_lo": float("nan"), "ci95_hi": float("nan"),
        })

    # misalignment by dataset × T (not collapsed across constructs)
    for (ds, t), g0 in spec.groupby(["dataset", "transformation"]):
        row = {"dataset": ds, "transformation": t, "protocol": g0.A1_or_A2_attack_protocol.iloc[0]}
        for c in PRIMARY_C:
            gc = g0[g0.construct == c]
            row[f"{c}_N"] = int(len(gc))
            row[f"{c}_evidence_loss_rate"] = float((gc.outcome_primary == "EVIDENCE_LOSS").mean()) if len(gc) else float("nan")
            row[f"{c}_preserved_rate"] = float((gc.outcome_primary == "PRESERVED").mean()) if len(gc) else float("nan")
        row["adaptive_top1"] = float(g0.drop_duplicates(["episode_id"]).top1_success.astype(float).mean())
        row["exact_unique_match_rate"] = float(
            ((g0.drop_duplicates(["episode_id"]).a1_exact_csize.astype(int) == 1)
             & (g0.drop_duplicates(["episode_id"]).a1_exact_in_set.astype(int) == 1)).mean()
        )
        row["mean_tie_aware_expected"] = float(g0.drop_duplicates(["episode_id"]).tie_aware_expected_success.astype(float).mean())
        row["mean_candidate_set"] = float(pd.to_numeric(g0.drop_duplicates(["episode_id"]).exact_candidate_set_size).mean())
        mis_rows.append(row)

    pd.DataFrame(matrix_rows).to_csv(OUT / "joint_outcome_matrix.csv", index=False)
    pd.DataFrame(lbel_rows).to_csv(OUT / "linkable_but_evidence_lost.csv", index=False)
    pd.DataFrame(mis_rows).to_csv(OUT / "misalignment_summary.csv", index=False)

    # ----- association: only cells with |C| variation -----
    assoc_lines = [
        "# Construct–linkability association",
        "",
        "Tests only where adaptive linkage varies within a dataset×T cell.",
        "If every episode has Top-1 = 1 and |C| = 1, the association is not estimable.",
        "",
    ]
    ep = spec.drop_duplicates(["dataset", "episode_id", "transformation", "construct"])
    any_var = False
    for (ds, t), ge in link.groupby(["dataset", "transformation"]):
        cvar = pd.to_numeric(ge.exact_candidate_set_size)
        topvar = ge.top1_success.astype(int)
        if cvar.nunique() <= 1 and topvar.nunique() <= 1:
            assoc_lines.append(f"## {ds} {t}")
            assoc_lines.append("")
            assoc_lines.append("NOT ESTIMABLE DUE TO LINKABILITY CEILING")
            assoc_lines.append("")
            continue
        any_var = True
        assoc_lines.append(f"## {ds} {t}")
        assoc_lines.append("")
        assoc_lines.append(f"|C| unique values={sorted(cvar.unique().tolist())}; top1 values={sorted(topvar.unique().tolist())}.")
        for c in PRIMARY_C:
            gc = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == c)]
            if len(gc) < 8:
                assoc_lines.append(f"- {c}: n={len(gc)} too small.")
                continue
            loss = (gc.outcome_primary == "EVIDENCE_LOSS").astype(int)
            uniq = gc.unique_link_flag.astype(int)
            # Fisher unique vs loss
            tab = pd.crosstab(loss, uniq)
            if tab.shape == (2, 2):
                odds, p = fisher_exact(tab.values)
                assoc_lines.append(f"- {c} Fisher loss×unique: OR={odds:.3f} p={p:.3f}; table={tab.values.tolist()}.")
            cs = pd.to_numeric(gc.exact_candidate_set_size)
            if cs.nunique() > 1 and loss.nunique() > 1:
                a = cs[loss == 1]; b = cs[loss == 0]
                if len(a) and len(b):
                    u, p = mannwhitneyu(a, b, alternative="two-sided")
                    assoc_lines.append(
                        f"- {c} Mann–Whitney |C| loss vs not: U={u:.1f} p={p:.3f}; "
                        f"median |C| loss={float(a.median()):.2f} n={len(a)}; other={float(b.median()):.2f} n={len(b)}."
                    )
        assoc_lines.append("")
    if not any_var:
        assoc_lines.append("No dataset×T cell except possibly Bridge T3 has linkage variation.")
    (OUT / "construct_linkability_association.md").write_text("\n".join(assoc_lines) + "\n", encoding="utf-8")

    # ----- information retention -----
    ret_rows = []
    for _, r in joint.drop_duplicates(["dataset", "episode_id", "transformation"]).iterrows():
        p0 = packets.get(str(r.item_id_T0))
        pk = packets.get(str(r.item_id_Tk))
        if p0 is None or pk is None:
            continue
        ctx0, ctxk = str(p0.displayed_context), str(pk.displayed_context)
        tgt0, tgtk = str(p0.target_learner_turn), str(pk.target_learner_turn)
        t0_tgt, t0_ante, st0 = find_target_and_antecedent(ctx0, tgt0)
        tk_tgt, tk_ante, stk = find_target_and_antecedent(ctxk, tgtk)
        ep_ret = turn_retention(ctx0, ctxk)
        tgt_ret = turn_retention(t0_tgt, tk_tgt)
        ante_ret = turn_retention(t0_ante, tk_ante) if t0_ante is not None else {}
        o_t, o_a = word_tokens(t0_tgt or ""), word_tokens(t0_ante or "")
        k_t, k_a = word_tokens(tk_tgt or ""), word_tokens(tk_ante or "")
        shared0 = set(o_t) & set(o_a)
        shared_kept = shared0 & set(k_t) & set(k_a) if shared0 else set()
        ret_rows.append({
            "dataset": r.dataset, "episode_id": r.episode_id, "transformation": r.transformation,
            "target_status_T0": st0, "target_status_Tk": stk,
            "antecedent_recoverable": int(t0_ante is not None),
            **{f"episode_{k}": v for k, v in ep_ret.items()},
            **{f"target_{k}": v for k, v in tgt_ret.items()},
            **{f"antecedent_{k}": v for k, v in ante_ret.items()},
            "t0_antecedent_target_jaccard": jaccard(o_a, o_t) if t0_ante else float("nan"),
            "tk_antecedent_target_jaccard": jaccard(k_a, k_t) if (t0_ante and tk_ante) else float("nan"),
            "shared_t0_tokens": len(shared0),
            "shared_t0_tokens_retained_both_sides": len(shared_kept),
            "prop_shared_t0_tokens_retained": (len(shared_kept) / len(shared0)) if shared0 else float("nan"),
            "jaccard_change_ante_target": (
                (jaccard(k_a, k_t) - jaccard(o_a, o_t)) if (t0_ante and tk_ante) else float("nan")
            ),
        })
    reten = pd.DataFrame(ret_rows)
    reten.to_csv(OUT / "information_retention_caselevel.csv", index=False)
    mech = spec.merge(reten, on=["dataset", "episode_id", "transformation"], how="left")

    mech_lines = [
        "# Construct-loss mechanism analysis",
        "",
        "Target turn = packet `target_learner_turn` (codebook field).",
        "Antecedent = last TUTOR/TEACHER turn before that target in `displayed_context`.",
        "This antecedent rule is a **deterministic packet-structure proxy**, not a coder-flagged evidence span.",
        "Lexical overlap is a mechanistic proxy, not FU evidence.",
        "Associational only. Between-episode T assignment (QATD not randomized).",
        "",
    ]
    for t in T_LEVELS:
        fu = mech[(mech.construct == "FU") & (mech.transformation == t) & (mech.t0_class == "SPECIFIC")]
        if fu.empty:
            continue
        mech_lines.append(f"## FU under {t}")
        mech_lines.append("")
        for col in [
            "target_jaccard", "antecedent_jaccard", "prop_shared_t0_tokens_retained",
            "target_frac_tokens_after_first8_t0", "episode_jaccard",
        ]:
            if col not in fu.columns:
                continue
            a = pd.to_numeric(fu.loc[fu.outcome_primary == "EVIDENCE_LOSS", col], errors="coerce").dropna()
            b = pd.to_numeric(fu.loc[fu.outcome_primary == "PRESERVED", col], errors="coerce").dropna()
            if len(a) < 3 or len(b) < 3:
                mech_lines.append(f"- {col}: insufficient n (loss {len(a)}, preserved {len(b)}).")
                continue
            diff = float(a.mean() - b.mean())
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            mech_lines.append(
                f"- {col}: loss mean={a.mean():.3f} n={len(a)}; preserved mean={b.mean():.3f} n={len(b)}; "
                f"diff={diff:.3f}; MWU p={p:.3f}."
            )
        if t == "T3":
            mech_lines.append("- T3 lexical content is collapsed by design; residual linkage uses speech-act/role sequence, not these proxies.")
        if t == "T4":
            mech_lines.append("- T4 test: whether more T0 tokens after the first-eight window associate with FU IE.")
        mech_lines.append("")
    # simple T4 FU logistic if variation
    fu4 = mech[(mech.construct == "FU") & (mech.transformation == "T4") & (mech.t0_class == "SPECIFIC")].copy()
    fu4["y"] = (fu4.outcome_primary == "EVIDENCE_LOSS").astype(int)
    fu4["omit"] = pd.to_numeric(fu4.get("target_frac_tokens_after_first8_t0"), errors="coerce")
    if fu4["y"].nunique() == 2 and fu4["omit"].notna().sum() >= 20:
        import statsmodels.formula.api as smf
        try:
            m = smf.logit("y ~ omit + C(dataset)", data=fu4.dropna(subset=["omit"])).fit(disp=False)
            (OUT / "models" / "fu_t4_omit_logit.txt").write_text(m.summary().as_text(), encoding="utf-8")
            mech_lines.append("T4 FU IE ~ target omitted-fraction + dataset: see `models/fu_t4_omit_logit.txt`. Associational.")
        except Exception as e:
            mech_lines.append(f"T4 FU logit not fit: {e}")
    (OUT / "construct_loss_mechanism_analysis.md").write_text("\n".join(mech_lines) + "\n", encoding="utf-8")

    # ----- signature vs construct -----
    sig = []
    g3t3 = pd.read_csv(G3 / "t3_sequence_signature_analysis.csv")
    g3t4 = pd.read_csv(G3 / "t4_matched_space_analysis.csv")
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for t in T_LEVELS:
            epd = reten[(reten.dataset == ds) & (reten.transformation == t)]
            for c in PRIMARY_C:
                gc = spec[(spec.dataset == ds) & (spec.transformation == t) & (spec.construct == c)]
                if t == "T3":
                    srow = g3t3[(g3t3.dataset == ds) & (g3t3.signature == "ROLE_ACT_SEQ")]
                    uniq_sig = float(srow.exact_unique_match_rate.iloc[0]) if len(srow) else float("nan")
                    sig_name = "ROLE_ACT_SEQ"
                elif t == "T4":
                    srow = g3t4[g3t4.dataset == ds]
                    uniq_sig = float(srow.prefix_exact_unique.iloc[0]) if len(srow) else float("nan")
                    sig_name = "PER_TURN_PREFIX8"
                else:
                    uniq_sig = float(link[(link.dataset == ds) & (link.transformation == t)].top1_success.mean())
                    sig_name = "A2_FAMILY_COSINE_TOP1"
                sig.append({
                    "dataset": ds, "transformation": t, "construct": c,
                    "record_signature": sig_name,
                    "signature_unique_rate": uniq_sig,
                    "mean_episode_jaccard_T0_Tk": float(pd.to_numeric(epd.episode_jaccard, errors="coerce").mean()) if len(epd) else float("nan"),
                    "mean_target_jaccard": float(pd.to_numeric(epd.target_jaccard, errors="coerce").mean()) if len(epd) else float("nan"),
                    "mean_antecedent_jaccard": float(pd.to_numeric(epd.antecedent_jaccard, errors="coerce").mean()) if len(epd) else float("nan"),
                    "mean_target_frac_after_first8": float(pd.to_numeric(epd.target_frac_tokens_after_first8_t0, errors="coerce").mean()) if len(epd) else float("nan"),
                    "N_specific_T0": int(len(gc)),
                    "IE_n": int((gc.outcome_primary == "EVIDENCE_LOSS").sum()),
                    "IE_rate": float((gc.outcome_primary == "EVIDENCE_LOSS").mean()) if len(gc) else float("nan"),
                    "preserved_rate": float((gc.outcome_primary == "PRESERVED").mean()) if len(gc) else float("nan"),
                })
    pd.DataFrame(sig).to_csv(OUT / "signature_vs_construct_evidence.csv", index=False)

    # ----- downstream distributions -----
    shift_rows = []
    rng = np.random.default_rng(SEED)
    for (ds, t, c), g in spec.groupby(["dataset", "transformation", "construct"]):
        t0s = g.T0_label.tolist()
        tks = g.Tk_label.tolist()
        p0, pk = probs(t0s), probs(tks)
        cats = sorted(set(t0s) | set(tks))
        d_tvd = tvd(p0, pk)
        # bootstrap TVD
        boots = []
        idx = np.arange(len(g))
        for _ in range(500):
            b = rng.choice(idx, size=len(idx), replace=True)
            boots.append(tvd(probs([t0s[i] for i in b]), probs([tks[i] for i in b])))
        # IE rate change: T0 IE is 0 in SPECIFIC; Tk IE rate
        ie_n = int(sum(x == "IE" for x in tks))
        ie_p, ie_lo, ie_hi = wilson(ie_n, len(tks))
        # McNemar IE vs not (T0 never IE here) is just Tk IE count
        # paired most-prevalent T0 category still that category on Tk
        top_t0 = Counter(t0s).most_common(1)[0][0]
        both_top = int(sum((a == top_t0 and b == top_t0) for a, b in zip(t0s, tks)))
        t0_top_n = sum(x == top_t0 for x in t0s)
        # McNemar on "is top_t0 category"
        tab = np.array([
            [sum((a == top_t0 and b == top_t0) for a, b in zip(t0s, tks)),
             sum((a == top_t0 and b != top_t0) for a, b in zip(t0s, tks))],
            [sum((a != top_t0 and b == top_t0) for a, b in zip(t0s, tks)),
             sum((a != top_t0 and b != top_t0) for a, b in zip(t0s, tks))],
        ])
        try:
            mc = mcnemar(tab, exact=True)
            mcp = float(mc.pvalue)
        except Exception:
            mcp = float("nan")
        for cat in cats:
            shift_rows.append({
                "dataset": ds, "transformation": t, "construct": c, "category": cat,
                "N": len(g),
                "t0_n": int(sum(x == cat for x in t0s)),
                "t0_p": p0.get(cat, 0.0),
                "tk_n": int(sum(x == cat for x in tks)),
                "tk_p": pk.get(cat, 0.0),
                "abs_change": pk.get(cat, 0.0) - p0.get(cat, 0.0),
                "tvd": d_tvd,
                "tvd_boot_lo": float(np.quantile(boots, 0.025)),
                "tvd_boot_hi": float(np.quantile(boots, 0.975)),
                "js_divergence": js_div(p0, pk),
                "tk_IE_rate": ie_p, "tk_IE_lo": ie_lo, "tk_IE_hi": ie_hi,
                "top_T0_category": top_t0,
                "mcnemar_topcat_p": mcp,
            })
    shift = pd.DataFrame(shift_rows)
    shift.to_csv(OUT / "downstream_distribution_shift.csv", index=False)

    # ----- coder-noise benchmark TVD -----
    def load_double(path_a, path_b, construct):
        a = pd.read_csv(path_a, dtype=str, keep_default_na=False)
        b = pd.read_csv(path_b, dtype=str, keep_default_na=False)
        m = a[["item_id", f"{construct}_CODE"]].merge(
            b[["item_id", f"{construct}_CODE"]], on="item_id", suffixes=("_A", "_B")
        )
        return m[f"{construct}_CODE_A"].tolist(), m[f"{construct}_CODE_B"].tolist()

    bench = []
    for c in PRIMARY_C:
        a, b = load_double(config.annotation_path("qatd_reliability", "A"), config.annotation_path("qatd_reliability", "B"), c)
        bench.append({
            "source": "QATD_C2_T0T0", "dataset": "QATD", "construct": c, "transformation": "CODER_DRIFT",
            "N": len(a), "tvd": tvd(probs(a), probs(b)), "js_divergence": js_div(probs(a), probs(b)),
            "IE_rate_A": float(np.mean([x == "IE" for x in a])),
            "IE_rate_B": float(np.mean([x == "IE" for x in b])),
        })
        a, b = load_double(
            config.annotation_path("bridge_reliability", "A"),
            config.annotation_path("bridge_reliability", "B"),
            c,
        )
        bench.append({
            "source": "Bridge_SET_P_T0T0", "dataset": "Bridge", "construct": c, "transformation": "CODER_DRIFT",
            "N": len(a), "tvd": tvd(probs(a), probs(b)), "js_divergence": js_div(probs(a), probs(b)),
            "IE_rate_A": float(np.mean([x == "IE" for x in a])),
            "IE_rate_B": float(np.mean([x == "IE" for x in b])),
        })
    # add T1–T4 TVD from shift (one row per ds×T×c)
    for (ds, t, c), g in shift.groupby(["dataset", "transformation", "construct"]):
        bench.append({
            "source": f"{ds}_{t}", "dataset": ds, "construct": c, "transformation": t,
            "N": int(g.N.iloc[0]), "tvd": float(g.tvd.iloc[0]),
            "js_divergence": float(g.js_divergence.iloc[0]),
            "IE_rate_A": 0.0, "IE_rate_B": float(g.tk_IE_rate.iloc[0]),
        })
    pd.DataFrame(bench).to_csv(OUT / "downstream_noise_benchmark.csv", index=False)

    # ----- analytic conclusion stability -----
    conc = []
    for (ds, t, c), g in spec.groupby(["dataset", "transformation", "construct"]):
        t0s, tks = g.T0_label.tolist(), g.Tk_label.tolist()
        n = len(g)
        if c == "FU":
            top0 = Counter(t0s).most_common(1)[0][0]
            topk = Counter([x for x in tks if x != "IE"] or ["IE"]).most_common(1)[0][0]
            status = "unchanged" if top0 == topk else ("becomes non-estimable" if topk == "IE" else "reversed")
            if Counter(tks).most_common(1)[0][0] == "IE" and top0 != "IE":
                status = "becomes non-estimable" if Counter(tks)["IE"] > n / 2 else "attenuated"
            conc.append({
                "dataset": ds, "transformation": t, "construct": c,
                "conclusion": "most_prevalent_specific_or_visible_FU_category",
                "T0": top0, "Tk": Counter(tks).most_common(1)[0][0], "status": status,
            })
            p0 = 1.0  # all SPECIFIC
            pk = 1.0 - np.mean([x == "IE" for x in tks])
            conc.append({
                "dataset": ds, "transformation": t, "construct": c,
                "conclusion": "proportion_still_codable_specific_FU",
                "T0": f"{n}/{n}=1.000", "Tk": f"{n-sum(x=='IE' for x in tks)}/{n}={pk:.3f}",
                "status": "unchanged" if pk >= 0.85 else ("attenuated" if pk >= 0.5 else "becomes non-estimable"),
            })
        if c == "KC":
            p0 = np.mean([x == "KC1" for x in t0s])
            pk = np.mean([x == "KC1" for x in tks])
            conc.append({
                "dataset": ds, "transformation": t, "construct": c,
                "conclusion": "prevalence_of_KC1_among_specific_T0_episodes",
                "T0": f"{p0:.3f}", "Tk": f"{pk:.3f}",
                "status": "unchanged" if abs(pk - p0) < 0.10 else ("attenuated" if pk < p0 else "reversed"),
            })
        if c == "MR":
            p0 = np.mean([x != "MR0" for x in t0s])
            pk = np.mean([x not in {"MR0", "IE"} for x in tks])
            ie = np.mean([x == "IE" for x in tks])
            conc.append({
                "dataset": ds, "transformation": t, "construct": c,
                "conclusion": "prevalence_of_overt_monitoring_MR1plus_excluding_IE",
                "T0": f"{p0:.3f}", "Tk": f"{pk:.3f} (IE={ie:.3f})",
                "status": "unchanged" if abs(pk - p0) < 0.10 and ie < 0.20 else (
                    "becomes non-estimable" if ie >= 0.40 else "attenuated"
                ),
            })
    pd.DataFrame(conc).to_csv(OUT / "analytic_conclusion_stability.csv", index=False)

    print("joint results written to", OUT)


if __name__ == "__main__":
    main()
