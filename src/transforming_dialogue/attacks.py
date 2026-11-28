"""Adversary-knowledge levels for closed-world known-gallery record linkage:
matched-space attacks, exact-output linkage, T3 signature and T4 prefix analyses."""

from __future__ import annotations

import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .transforms import t2_generalize, t4_rewrite, _act  # noqa: E402

from .linkage import (  # noqa: E402
    K_TOP,
    SVD_K,
    SVD_SEED,
    T_LEVELS,
    load_bridge,
    load_qatd,
    load_talkmoves,
    parse_turns,
    prefix_only_from_t4,
    ranks_from_sim,
    reconstruct_level,
    summarize_ranks,
)

OUT = config.stage_dir("attacks")

NAME_CAPS_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
STUDENT_K_RE = re.compile(r"\bSTUDENT_\d+\b")
OMIT_MARK = "[specific problem content omitted]"
ROLE_WORDS = {"tutor", "student", "teacher", "unknown"}


def vector_attack(q_txt, g_txt, q_ids, g_ids, kind: str):
    if kind == "LEXICAL_TFIDF":
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, lowercase=True)
        Xg = vec.fit_transform(g_txt)
        Xq = vec.transform(q_txt)
        sim = cosine_similarity(Xq, Xg)
    elif kind == "LSA_SVD":
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, lowercase=True)
        Xg = vec.fit_transform(g_txt)
        Xq = vec.transform(q_txt)
        k = min(SVD_K, max(1, Xg.shape[1] - 1), max(1, Xg.shape[0] - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            svd = TruncatedSVD(n_components=k, random_state=SVD_SEED)
            Zg = svd.fit_transform(Xg)
            Zq = svd.transform(Xq)
        sim = cosine_similarity(Zq, Zg)
    elif kind == "CHAR_NGRAM":
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, lowercase=True)
        Xg = vec.fit_transform(g_txt)
        Xq = vec.transform(q_txt)
        sim = cosine_similarity(Xq, Xg)
    else:
        raise ValueError(kind)
    r = ranks_from_sim(sim, q_ids, g_ids)
    return r, sim


def family_mask_names(text: str) -> str:
    """A2: replace record-specific pseudonyms and person-like caps with [NAME]."""
    out = STUDENT_K_RE.sub("[NAME]", str(text))
    lines = []
    for role, body in parse_turns(out):
        body = NAME_CAPS_RE.sub("[NAME]", body)
        lines.append(f"{role}: {body}")
    return "\n".join(lines) if lines else out


def family_t1(text: str) -> str:
    out = re.sub(r"\b[\w.-]+@[\w.-]+\.\w+\b", "[EMAIL]", str(text), flags=re.I)
    out = re.sub(r"\b(?:\+?\d[\d\s-]{7,}\d)\b", "[PHONE]", out)
    return family_mask_names(out)


def family_t2(text: str) -> str:
    return t2_generalize(family_t1(text))


def family_t4(text: str) -> str:
    t2 = family_t2(text)
    lines = []
    for role, body in parse_turns(t2):
        lines.append(f"{role}: {t4_rewrite(body)}")
    return "\n".join(lines)


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip())


def exact_candidates(query: str, g_txt, g_ids):
    hits = [str(g_ids[j]) for j, gt in enumerate(g_txt) if gt == query]
    return hits


def speech_acts_from_t3_or_t0(text: str, from_t0: bool, teacher_role: bool):
    roles, acts = [], []
    for role, body in parse_turns(text):
        r = "TEACHER" if (teacher_role and role == "TUTOR") or role == "TEACHER" else role
        roles.append(r)
        m = re.search(r"performs a ([a-z-]+) move", body)
        if m:
            acts.append(m.group(1))
        elif from_t0:
            a = _act(body)
            acts.append(a)
        else:
            acts.append("unknown")
    return roles, acts


def signature(roles, acts, kind: str) -> str:
    if kind == "SPEECH_ACT_SEQ":
        return " ".join(acts)
    if kind == "ROLE_SEQ":
        return " ".join(roles)
    if kind == "ROLE_ACT_SEQ":
        return " ".join(f"{r}:{a}" for r, a in zip(roles, acts))
    if kind == "SEQ_LEN":
        return str(len(acts))
    if kind == "ACT_MULTISET":
        return " ".join(f"{k}={v}" for k, v in sorted(Counter(acts).items()))
    raise ValueError(kind)


def collision_stats(strings: list[str]) -> dict:
    c = Counter(strings)
    sizes = list(c.values())
    n = len(strings)
    n_unique_strings = len(c)
    n_collision_classes = int(sum(1 for v in sizes if v > 1))
    size_hist = Counter(sizes)
    return {
        "n_records": n,
        "n_unique_transformed_strings": n_unique_strings,
        "n_collision_classes": n_collision_classes,
        "max_collision_size": int(max(sizes) if sizes else 0),
        "mean_records_per_string": float(n / max(1, n_unique_strings)),
        "frac_records_unique_string": float(sum(1 for v in sizes if v == 1) / max(1, n)),
        "n_size_1": int(size_hist.get(1, 0)),
        "n_size_2": int(size_hist.get(2, 0)),
        "n_size_3": int(size_hist.get(3, 0)),
        "n_size_4": int(size_hist.get(4, 0)),
        "n_size_5plus": int(sum(v for k, v in size_hist.items() if k >= 5)),
    }


def query_collision_breakdown(q_txt, g_txt) -> dict:
    gcount = Counter(g_txt)
    sizes = [int(gcount.get(q, 0)) for q in q_txt]
    n = len(sizes)
    def frac(pred):
        return float(np.mean([pred(s) for s in sizes])) if n else float("nan")
    return {
        "frac_query_string_absent_in_gallery": frac(lambda s: s == 0),
        "frac_query_unique_in_gallery": frac(lambda s: s == 1),
        "frac_query_size_2": frac(lambda s: s == 2),
        "frac_query_size_3": frac(lambda s: s == 3),
        "frac_query_size_4": frac(lambda s: s == 4),
        "frac_query_size_5plus": frac(lambda s: s >= 5),
        "mean_gallery_class_size_of_query": float(np.mean(sizes)) if n else float("nan"),
        "median_gallery_class_size_of_query": float(np.median(sizes)) if n else float("nan"),
    }


def exact_linkage_row(ds, t, protocol, q_ids, q_txt, g_ids, g_txt) -> dict:
    unique, amb, none, csets, recall = [], [], [], [], []
    tie_top1 = []
    expected = []
    for qid, q in zip(q_ids, q_txt):
        hits = exact_candidates(q, g_txt, g_ids)
        k = len(hits)
        csets.append(k)
        in_set = str(qid) in hits
        recall.append(int(in_set))
        if k == 0:
            none.append(1); unique.append(0); amb.append(0)
            tie_top1.append(0)
            expected.append(0.0)
        elif k == 1:
            none.append(0); unique.append(int(hits[0] == str(qid))); amb.append(0)
            tie_top1.append(int(hits[0] == str(qid)))
            expected.append(1.0 if hits[0] == str(qid) else 0.0)
        else:
            none.append(0); unique.append(0); amb.append(1)
            # implementation tie-break: first gallery occurrence
            first = hits[0]
            tie_top1.append(int(first == str(qid)))
            expected.append((1.0 / k) if in_set else 0.0)
    return {
        "dataset": ds,
        "t_level": t,
        "protocol": protocol,
        "n_queries": int(len(q_ids)),
        "gallery_size": int(len(g_ids)),
        "exact_unique_match_rate": float(np.mean(unique)),
        "ambiguous_exact_match_rate": float(np.mean(amb)),
        "no_exact_match_rate": float(np.mean(none)),
        "candidate_set_recall": float(np.mean(recall)),
        "mean_candidate_set_size": float(np.mean(csets)),
        "median_candidate_set_size": float(np.median(csets)),
        "tiebreak_top1": float(np.mean(tie_top1)),
        "tie_aware_expected_success": float(np.mean(expected)),
    }


def main() -> None:
    packs = [load_qatd(), load_talkmoves(), load_bridge()]
    matched_rows = []
    collision_rows = []
    exact_rows = []
    t3_rows = []
    t4_rows = []
    t12_rows = []
    compare_rows = []
    fidelity_rows = []

    for pack in packs:
        ds = pack["dataset"]
        teacher = pack["teacher_role"]
        g_ids = np.array([str(x) for x in pack["gallery_ids"]])
        g_txt = pack["gallery_txt"]
        G = len(g_ids)
        t0_map = {str(k): v for k, v in pack["t0_map"].items()}
        qdf = pack["queries"].copy()
        qdf["episode_id"] = qdf["episode_id"].astype(str)
        qdf["text"] = qdf["text"].astype(str)

        g_by_t = {t: [reconstruct_level(txt, t, teacher) for txt in g_txt] for t in T_LEVELS}
        g_prefix = {t: [prefix_only_from_t4(x) for x in g_by_t[t]] if t == "T4" else None for t in T_LEVELS}
        g_fam = {
            "T1": [family_t1(txt) for txt in g_txt],
            "T2": [family_t2(txt) for txt in g_txt],
            "T4": [family_t4(txt) for txt in g_txt],
        }

        for t in T_LEVELS:
            sub = qdf[qdf.t_level == t]
            q_ids = sub.episode_id.to_numpy()
            q_txt = sub.text.tolist()
            n = len(q_ids)
            t0_own = [t0_map[i] for i in q_ids]
            rec_own = [reconstruct_level(o, t, teacher) for o in t0_own]
            n_exact_fid = int(sum(normalize_ws(a) == normalize_ws(b) for a, b in zip(q_txt, rec_own)))
            n_exact_raw = int(sum(a == b for a, b in zip(q_txt, rec_own)))
            fidelity_rows.append({
                "dataset": ds, "t_level": t, "n_queries": n,
                "n_packet_equals_reconstructed": n_exact_raw,
                "n_packet_equals_reconstructed_ws_norm": n_exact_fid,
                "prop_exact_reconstructable": n_exact_raw / n,
                "prop_ws_norm_reconstructable": n_exact_fid / n,
            })

            # --- A0 raw gallery ---
            for att in ["LEXICAL_TFIDF", "CHAR_NGRAM", "LSA_SVD"]:
                r, _ = vector_attack(q_txt, g_txt, q_ids, g_ids, att)
                met = summarize_ranks(r)
                matched_rows.append({
                    "dataset": ds, "t_level": t, "protocol": "A0_RAW_GALLERY",
                    "attacker_knowledge": "transformation_unaware",
                    "representation": att, "gallery_size": G, **met,
                })
                compare_rows.append({
                    "dataset": ds, "transformation": t, "attack_protocol": "RAW-GALLERY",
                    "attacker_knowledge": "A0", "representation": att,
                    "top1": met["top1"], "top5": met["top5"], "mrr": met["mrr"],
                    "exact_unique_match_rate": float("nan"),
                    "mean_candidate_set_size": float("nan"),
                    "n_queries": n, "gallery_size": G,
                })

            # --- A1 matched space ---
            g_t = g_by_t[t]
            coll = collision_stats(g_t)
            qcoll = query_collision_breakdown(q_txt, g_t)
            collision_rows.append({
                "dataset": ds, "t_level": t, "space": "A1_exact_Tk(T0)",
                **coll, **qcoll,
            })
            exact = exact_linkage_row(ds, t, "A1_MATCHED_SPACE", q_ids, q_txt, g_ids, g_t)
            exact_rows.append(exact)
            for att in ["LEXICAL_TFIDF", "CHAR_NGRAM", "LSA_SVD"]:
                r, _ = vector_attack(q_txt, g_t, q_ids, g_ids, att)
                met = summarize_ranks(r)
                matched_rows.append({
                    "dataset": ds, "t_level": t, "protocol": "A1_MATCHED_SPACE",
                    "attacker_knowledge": "transformation_aware",
                    "representation": att, "gallery_size": G, **met,
                    "n_exact_collisions_gallery": coll["n_collision_classes"],
                    "max_collision_size": coll["max_collision_size"],
                    "exact_unique_match_rate": exact["exact_unique_match_rate"],
                    "tie_aware_expected_success": exact["tie_aware_expected_success"],
                })
                compare_rows.append({
                    "dataset": ds, "transformation": t, "attack_protocol": "MATCHED-SPACE",
                    "attacker_knowledge": "A1", "representation": att,
                    "top1": met["top1"], "top5": met["top5"], "mrr": met["mrr"],
                    "exact_unique_match_rate": exact["exact_unique_match_rate"],
                    "mean_candidate_set_size": exact["mean_candidate_set_size"],
                    "n_queries": n, "gallery_size": G,
                })

            # --- A2 family-aware (T1/T2/T4) ---
            if t in {"T1", "T2", "T4"}:
                fam_fn = {"T1": family_t1, "T2": family_t2, "T4": family_t4}[t]
                q_fam = [fam_fn(x) for x in q_txt]
                g_f = g_fam[t]
                exact_f = exact_linkage_row(ds, t, "A2_FAMILY_AWARE", q_ids, q_fam, g_ids, g_f)
                exact_rows.append(exact_f)
                coll_f = collision_stats(g_f)
                collision_rows.append({
                    "dataset": ds, "t_level": t, "space": "A2_family_normalized",
                    **coll_f, **query_collision_breakdown(q_fam, g_f),
                })
                for att in ["LEXICAL_TFIDF", "CHAR_NGRAM"]:
                    r, _ = vector_attack(q_fam, g_f, q_ids, g_ids, att)
                    met = summarize_ranks(r)
                    matched_rows.append({
                        "dataset": ds, "t_level": t, "protocol": "A2_FAMILY_AWARE",
                        "attacker_knowledge": "transformation_family_aware",
                        "representation": att, "gallery_size": G, **met,
                        "exact_unique_match_rate": exact_f["exact_unique_match_rate"],
                        "tie_aware_expected_success": exact_f["tie_aware_expected_success"],
                    })
                    compare_rows.append({
                        "dataset": ds, "transformation": t, "attack_protocol": "FAMILY-AWARE",
                        "attacker_knowledge": "A2", "representation": att,
                        "top1": met["top1"], "top5": met["top5"], "mrr": met["mrr"],
                        "exact_unique_match_rate": exact_f["exact_unique_match_rate"],
                        "mean_candidate_set_size": exact_f["mean_candidate_set_size"],
                        "n_queries": n, "gallery_size": G,
                    })
                t12_rows.append({
                    "dataset": ds, "t_level": t,
                    "pseudonym_style": "record_specific_STUDENT_k_from_episode_caps",
                    "globally_fixed_replacements": "EMAIL/PHONE markers; T2 category strings",
                    "a1_reconstructable": True,
                    "a1_lexical_top1": float(
                        next(r["top1"] for r in matched_rows
                             if r["dataset"] == ds and r["t_level"] == t
                             and r["protocol"] == "A1_MATCHED_SPACE"
                             and r["representation"] == "LEXICAL_TFIDF")
                    ),
                    "a2_lexical_top1": float(
                        next(r["top1"] for r in matched_rows
                             if r["dataset"] == ds and r["t_level"] == t
                             and r["protocol"] == "A2_FAMILY_AWARE"
                             and r["representation"] == "LEXICAL_TFIDF")
                    ),
                    "a1_exact_unique": exact["exact_unique_match_rate"],
                    "a2_exact_unique": exact_f["exact_unique_match_rate"],
                    "a2_definition": "mask STUDENT_k and remaining capitalized person-like tokens to [NAME]; apply T2 category rules when T>=T2; T4 then keeps first 8 tokens",
                })

            # --- T3 signatures ---
            if t == "T3":
                g_roles_acts = [speech_acts_from_t3_or_t0(x, True, teacher) for x in g_txt]
                q_roles_acts = [speech_acts_from_t3_or_t0(x, False, teacher) for x in q_txt]
                for kind in ["SPEECH_ACT_SEQ", "ROLE_SEQ", "ROLE_ACT_SEQ", "SEQ_LEN", "ACT_MULTISET"]:
                    g_sig = [signature(r, a, kind) for r, a in g_roles_acts]
                    q_sig = [signature(r, a, kind) for r, a in q_roles_acts]
                    exact_s = exact_linkage_row(ds, t, f"T3_{kind}", q_ids, q_sig, g_ids, g_sig)
                    coll_s = collision_stats(g_sig)
                    t3_rows.append({
                        "dataset": ds,
                        "signature": kind,
                        "n_queries": n,
                        "gallery_size": G,
                        "n_unique_gallery_signatures": coll_s["n_unique_transformed_strings"],
                        "n_collision_classes": coll_s["n_collision_classes"],
                        "max_collision_size": coll_s["max_collision_size"],
                        "frac_gallery_unique": coll_s["frac_records_unique_string"],
                        "exact_unique_match_rate": exact_s["exact_unique_match_rate"],
                        "ambiguous_exact_match_rate": exact_s["ambiguous_exact_match_rate"],
                        "no_exact_match_rate": exact_s["no_exact_match_rate"],
                        "candidate_set_recall": exact_s["candidate_set_recall"],
                        "mean_candidate_set_size": exact_s["mean_candidate_set_size"],
                        "median_candidate_set_size": exact_s["median_candidate_set_size"],
                        "tiebreak_top1": exact_s["tiebreak_top1"],
                        "tie_aware_expected_success": exact_s["tie_aware_expected_success"],
                    })

            # --- T4 matched-space extras ---
            if t == "T4":
                q_pref = [prefix_only_from_t4(x) for x in q_txt]
                g_pref_t = [prefix_only_from_t4(x) for x in g_t]
                exact_p = exact_linkage_row(ds, t, "T4_PREFIX_ONLY_MATCHED", q_ids, q_pref, g_ids, g_pref_t)
                r_full, _ = vector_attack(q_txt, g_t, q_ids, g_ids, "LEXICAL_TFIDF")
                r_pref, _ = vector_attack(q_pref, g_pref_t, q_ids, g_ids, "LEXICAL_TFIDF")
                r_raw, _ = vector_attack(q_txt, g_txt, q_ids, g_ids, "LEXICAL_TFIDF")
                t4_rows.append({
                    "dataset": ds,
                    "n_queries": n,
                    "gallery_size": G,
                    "a0_raw_lexical_top1": float(np.mean(r_raw <= 1)),
                    "a1_matched_lexical_top1": float(np.mean(r_full <= 1)),
                    "a1_matched_lexical_top5": float(np.mean(r_full <= K_TOP)),
                    "a1_matched_mrr": float(np.mean(1.0 / r_full)),
                    "prefix_matched_lexical_top1": float(np.mean(r_pref <= 1)),
                    "prefix_exact_unique": exact_p["exact_unique_match_rate"],
                    "prefix_mean_candidate_set": exact_p["mean_candidate_set_size"],
                    "full_t4_exact_unique": exact["exact_unique_match_rate"],
                    "full_t4_mean_candidate_set": exact["mean_candidate_set_size"],
                    "n_unique_t4_gallery": collision_stats(g_t)["n_unique_transformed_strings"],
                    "n_unique_prefix_gallery": collision_stats(g_pref_t)["n_unique_transformed_strings"],
                })

    pd.DataFrame(matched_rows).to_csv(OUT / "matched_space_attack_results.csv", index=False)
    pd.DataFrame(collision_rows).to_csv(OUT / "matched_space_collision_audit.csv", index=False)
    pd.DataFrame(exact_rows).to_csv(OUT / "exact_output_linkage.csv", index=False)
    pd.DataFrame(t3_rows).to_csv(OUT / "t3_sequence_signature_analysis.csv", index=False)
    pd.DataFrame(t4_rows).to_csv(OUT / "t4_matched_space_analysis.csv", index=False)
    pd.DataFrame(t12_rows).to_csv(OUT / "t1_t2_adaptive_attack.csv", index=False)
    pd.DataFrame(compare_rows).to_csv(OUT / "attack_protocol_comparison.csv", index=False)
    pd.DataFrame(fidelity_rows).to_csv(OUT / "reconstruction_fidelity.csv", index=False)

    print("attack results written to", OUT)


if __name__ == "__main__":
    main()
