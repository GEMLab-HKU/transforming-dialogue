"""Closed-world record-level known-gallery linkage: attacker protocols, baselines,
robustness matrix, negative controls and transformation profiles."""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from . import config
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

OUT = config.stage_dir("linkage")
MODELS = OUT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

from .transforms import t1_pseudonymize, t2_generalize, t3_abstract, t4_rewrite  # noqa: E402

T_LEVELS = ["T1", "T2", "T3", "T4"]
K_TOP = 5
SVD_K = 100
SVD_SEED = 20260918
NEG_N = 50
NEG_SEED = 20260918
RARE_DF_MAX = 2

BR_KEY = config.key_path("bridge")

ROLE_RE = re.compile(r"^(TUTOR|STUDENT|TEACHER)\s*:\s*(.*)$")
TOKEN_RE = re.compile(r"[A-Za-z']+|[\d.]+|[?!.]")
WORD_RE = re.compile(r"[A-Za-z']+")
EMAIL_RE = re.compile(r"\b[\w.-]+@[\w.-]+\.\w+\b", re.I)
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s-]{7,}\d)\b")
NAME_CAPS_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
PSEUDO_RE = re.compile(r"\bSTUDENT_\d+\b|\[NAME\]")
EMAIL_MARK_RE = re.compile(r"\[EMAIL\]")
PHONE_MARK_RE = re.compile(r"\[PHONE\]")
NUM_MARK_RE = re.compile(r"\[NUM\]")
INST_RE = re.compile(r"\b(school|academy|college|high school|secondary school)\b", re.I)
INST_GEN_RE = re.compile(r"\beducational institution\b", re.I)
GRADE_RE = re.compile(r"\b(?:year|grade)\s+\d+\b", re.I)
GRADE_GEN_RE = re.compile(r"\b(?:secondary grade|school grade)\b", re.I)
WEEKDAY_RE = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I
)
WEEKDAY_GEN_RE = re.compile(r"\bweekday\b", re.I)
RELDAY_RE = re.compile(r"\b(today|yesterday|tomorrow)\b", re.I)
RELDAY_GEN_RE = re.compile(r"\ba recent day\b", re.I)
OMIT_MARK = "[specific problem content omitted]"
ROLE_WORDS = {"tutor", "student", "teacher"}

ID_TYPES = [
    ("email_like", EMAIL_RE, EMAIL_MARK_RE),
    ("phone_like", PHONE_RE, PHONE_MARK_RE),
    ("person_name_capitalized", NAME_CAPS_RE, PSEUDO_RE),
    ("institution_school_token", INST_RE, INST_GEN_RE),
    ("grade_or_year_number", GRADE_RE, GRADE_GEN_RE),
    ("weekday", WEEKDAY_RE, WEEKDAY_GEN_RE),
    ("relative_day", RELDAY_RE, RELDAY_GEN_RE),
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (max(0.0, center - half), min(1.0, center + half))


def harmonic_number(n: int) -> float:
    return float(sum(1.0 / k for k in range(1, n + 1)))


def parse_turns(text: str) -> list[tuple[str, str]]:
    turns = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        m = ROLE_RE.match(line)
        if m:
            turns.append((m.group(1), m.group(2)))
        elif turns:
            role, prev = turns[-1]
            turns[-1] = (role, prev + " " + line)
        else:
            turns.append(("UNKNOWN", line))
    return turns


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text))


def word_tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(str(text))]


def content_words(tokens: list[str]) -> list[str]:
    stop = {
        "a", "an", "the", "and", "or", "but", "if", "to", "of", "in", "on", "for",
        "is", "it", "i", "you", "we", "they", "he", "she", "this", "that", "with",
        "as", "at", "be", "are", "was", "were", "do", "does", "did", "have", "has",
        "not", "no", "yes", "ok", "so", "then", "just", "can", "what", "how",
        "why", "your", "my", "me", "im", "i'm",
    }
    return [t for t in tokens if t.isalpha() and t not in stop and t not in ROLE_WORDS]


def extract_names(text: str) -> list[str]:
    names = []
    for role, body in parse_turns(text):
        names += NAME_CAPS_RE.findall(body)
    return names


def reconstruct_level(t0_text: str, t_level: str, teacher_role: bool) -> str:
    turns = parse_turns(t0_text)
    names = extract_names(t0_text)
    lines = []
    for role, body in turns:
        is_tutor = role in {"TUTOR", "TEACHER"}
        if t_level == "T0":
            tx = body
        elif t_level == "T1":
            tx = t1_pseudonymize(body, names)
        elif t_level == "T2":
            tx = t2_generalize(t1_pseudonymize(body, names))
        elif t_level == "T3":
            tx = t3_abstract(body, is_tutor)
            if teacher_role or role == "TEACHER":
                tx = tx.replace("TUTOR", "TEACHER")
        elif t_level == "T4":
            tx = t4_rewrite(t2_generalize(t1_pseudonymize(body, names)))
        else:
            tx = body
        out_role = "TEACHER" if (teacher_role and role == "TUTOR") or role == "TEACHER" else role
        if t_level == "T3":
            lines.append(f"{out_role}: {tx}")
        else:
            lines.append(f"{out_role}: {tx}")
    return "\n".join(lines)


def prefix_only_from_t4(text: str) -> str:
    lines = []
    for role, body in parse_turns(text):
        body = body.replace(OMIT_MARK, "").strip()
        lines.append(f"{role}: {body}".rstrip())
    return "\n".join(lines)


def prefix_removed_from_t4(text: str) -> str:
    lines = []
    for role, body in parse_turns(text):
        if OMIT_MARK in body:
            lines.append(f"{role}: {OMIT_MARK}")
        else:
            lines.append(f"{role}:")
    return "\n".join(lines)


def first_k_prefix(text: str, k: int = 8) -> str:
    toks = tokenize(text)
    return " ".join(toks[:k])


def per_turn_prefix(text: str, k: int = 8) -> str:
    lines = []
    for role, body in parse_turns(text):
        toks = tokenize(body)
        lines.append(f"{role}: {' '.join(toks[:k])}")
    return "\n".join(lines)


def tail_only_from_t2(t0_text: str, teacher_role: bool, k: int = 8) -> str:
    t2 = reconstruct_level(t0_text, "T2", teacher_role)
    lines = []
    for role, body in parse_turns(t2):
        toks = tokenize(body)
        tail = " ".join(toks[k:])
        lines.append(f"{role}: {tail}".rstrip())
    return "\n".join(lines)


def remove_role_tokens(text: str) -> str:
    out = re.sub(r"\b(TUTOR|STUDENT|TEACHER|UNKNOWN)\b", "ROLE", str(text))
    return out


def speech_act_only(text: str) -> str:
    acts = []
    for _role, body in parse_turns(text):
        m = re.search(r"performs a ([a-z-]+) move", body)
        acts.append(m.group(1) if m else "unknown")
    return " ".join(acts)


def sequence_length_token(text: str) -> str:
    n = max(1, len(parse_turns(text)))
    return ("turn " * n).strip()


def rare_tokens_removed(text: str, rare: set[str]) -> str:
    kept = []
    for tok in tokenize(text):
        if tok.lower() in rare or tok in rare:
            continue
        kept.append(tok)
    return " ".join(kept)


def content_normalized(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"\[(name|num|email|phone)\]", " ", t)
    t = re.sub(r"student_\d+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def ranks_from_sim(sim: np.ndarray, q_ids: np.ndarray, g_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(-sim, axis=1)
    out = np.empty(len(q_ids), dtype=int)
    for i, qid in enumerate(q_ids):
        ranked = g_ids[order[i]]
        hits = np.where(ranked == qid)[0]
        out[i] = int(hits[0] + 1) if len(hits) else int(len(g_ids) + 1)
    return out


def margins_from_sim(sim: np.ndarray, q_ids: np.ndarray, g_ids: np.ndarray):
    g_index = {gid: j for j, gid in enumerate(g_ids)}
    correct = np.zeros(len(q_ids), dtype=float)
    nearest_inc = np.zeros(len(q_ids), dtype=float)
    for i, qid in enumerate(q_ids):
        row = sim[i]
        j = g_index[qid]
        correct[i] = float(row[j])
        mask = np.ones(len(g_ids), dtype=bool)
        mask[j] = False
        nearest_inc[i] = float(np.max(row[mask])) if mask.any() else float("nan")
    return correct, nearest_inc, correct - nearest_inc


def summarize_ranks(r: np.ndarray, correct: np.ndarray | None = None,
                    inc: np.ndarray | None = None, margin: np.ndarray | None = None) -> dict:
    rr = 1.0 / r.astype(float)
    d = {
        "n_queries": int(len(r)),
        "top1": float(np.mean(r <= 1)),
        "top5": float(np.mean(r <= K_TOP)),
        "mrr": float(np.mean(rr)),
        "median_rank": float(np.median(r)),
        "mean_rank": float(np.mean(r)),
        "rr_min": float(np.min(rr)),
        "rr_p25": float(np.quantile(rr, 0.25)),
        "rr_median": float(np.median(rr)),
        "rr_p75": float(np.quantile(rr, 0.75)),
        "rr_max": float(np.max(rr)),
    }
    if correct is not None:
        d.update({
            "nearest_correct_sim_mean": float(np.mean(correct)),
            "nearest_correct_sim_median": float(np.median(correct)),
            "nearest_incorrect_sim_mean": float(np.mean(inc)),
            "nearest_incorrect_sim_median": float(np.median(inc)),
            "margin_mean": float(np.mean(margin)),
            "margin_median": float(np.median(margin)),
            "n_positive_margin": int(np.sum(margin > 0)),
        })
    return d


def length_rank(q_txt, g_txt, q_ids, g_ids, kind="chars"):
    if kind == "chars":
        qv = np.array([len(t) for t in q_txt], dtype=float)
        gv = np.array([len(t) for t in g_txt], dtype=float)
    else:
        qv = np.array([len(tokenize(t)) for t in q_txt], dtype=float)
        gv = np.array([len(tokenize(t)) for t in g_txt], dtype=float)
    # larger score = better; negative absolute difference
    sim = -np.abs(qv[:, None] - gv[None, :])
    r = ranks_from_sim(sim, q_ids, g_ids)
    c, inc, m = margins_from_sim(sim, q_ids, g_ids)
    return r, c, inc, m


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
    c, inc, m = margins_from_sim(sim, q_ids, g_ids)
    return r, c, inc, m, sim


def load_qatd():
    key = pd.read_csv(config.key_path("qatd"), dtype=str, keep_default_na=False)
    sheets = []
    for coder in "AB":
        p = config.sheet_path("qatd", coder)
        sheets.append(pd.read_csv(p, dtype=str, keep_default_na=False)[["item_id", "displayed_context"]])
    text = pd.concat(sheets, ignore_index=True).drop_duplicates("item_id")
    m = key.merge(text, on="item_id", how="left")
    assert m.displayed_context.notna().all()
    t0 = m[m.t_level == "T0"]
    return {
        "dataset": "QATD",
        "teacher_role": False,
        "gallery_ids": t0.intervention_id.to_numpy(),
        "gallery_txt": t0.displayed_context.astype(str).tolist(),
        "queries": m[m.t_level != "T0"][["intervention_id", "t_level", "displayed_context"]].rename(
            columns={"intervention_id": "episode_id", "displayed_context": "text"}
        ).reset_index(drop=True),
        "t0_map": dict(zip(t0.intervention_id.astype(str), t0.displayed_context.astype(str))),
    }


def load_talkmoves():
    key = pd.read_csv(config.key_path("talkmoves"), dtype=str, keep_default_na=False)
    a = pd.read_csv(config.sheet_path("talkmoves", "A"), dtype=str, keep_default_na=False)[
        ["item_id", "displayed_context"]
    ]
    b = pd.read_csv(config.sheet_path("talkmoves", "B"), dtype=str, keep_default_na=False)[
        ["item_id", "displayed_context"]
    ]
    text = pd.concat([a, b], ignore_index=True).drop_duplicates("item_id")
    m = key.merge(text, on="item_id", how="left")
    assert m.displayed_context.notna().all()
    t0 = m[m.t_level == "T0"]
    return {
        "dataset": "TalkMoves",
        "teacher_role": True,
        "gallery_ids": t0.intervention_id.to_numpy(),
        "gallery_txt": t0.displayed_context.astype(str).tolist(),
        "queries": m[m.t_level != "T0"][["intervention_id", "t_level", "displayed_context"]].rename(
            columns={"intervention_id": "episode_id", "displayed_context": "text"}
        ).reset_index(drop=True),
        "t0_map": dict(zip(t0.intervention_id.astype(str), t0.displayed_context.astype(str))),
    }


def load_bridge():
    key = pd.read_csv(BR_KEY, dtype=str, keep_default_na=False)
    frames = []
    for coder in "AB":
        frames.append(
            pd.read_csv(config.sheet_path("bridge", coder), dtype=str, keep_default_na=False)[
                ["item_id", "displayed_context"]
            ]
        )
    text = pd.concat(frames, ignore_index=True).drop_duplicates("item_id")
    m = key.merge(text, on="item_id", how="left")
    missing = int(m.displayed_context.isna().sum())
    if missing:
        raise RuntimeError(f"Bridge texts missing displayed_context for {missing} items")
    t0 = m[m.t_level == "T0"]
    return {
        "dataset": "Bridge",
        "teacher_role": False,
        "gallery_ids": t0.c_id.to_numpy(),
        "gallery_txt": t0.displayed_context.astype(str).tolist(),
        "queries": m[m.t_level != "T0"][["c_id", "t_level", "displayed_context"]].rename(
            columns={"c_id": "episode_id", "displayed_context": "text"}
        ).reset_index(drop=True),
        "t0_map": dict(zip(t0.c_id.astype(str), t0.displayed_context.astype(str))),
    }


def gallery_doc_freq(gallery_txt: list[str]) -> Counter:
    dfreq = Counter()
    for t in gallery_txt:
        dfreq.update(set(word_tokens(t)))
    return dfreq


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def seq_ratio(a: str, b: str) -> float:
    # cheap normalized overlap: 1 - normalized token-multiset distance proxy via SequenceMatcher
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio()


def exact_prefix_len(orig: str, trans: str) -> int:
    o, t = tokenize(orig), tokenize(trans)
    n = 0
    for x, y in zip(o, t):
        if x.lower() != y.lower():
            break
        n += 1
    return n


def fit_report(name: str, X, y, feature_names, notes: list[str]) -> dict:
    n = len(y)
    pos = int(np.sum(y))
    out = {"name": name, "n": n, "n_success": pos, "rate": float(np.mean(y)) if n else float("nan")}
    if n < 8 or len(np.unique(y)) < 2:
        out["status"] = "NOT_FIT_separation_or_n"
        notes.append(f"{name}: not fit (n={n}, successes={pos}).")
        (MODELS / f"{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000, solver="lbfgs")
    clf.fit(Xs, y)
    coefs = {f: float(c) for f, c in zip(feature_names, clf.coef_[0])}
    out.update({
        "status": "L2_LOGISTIC_ASSOCIATIONAL",
        "intercept": float(clf.intercept_[0]),
        "coefficients_standardized": coefs,
        "accuracy_in_sample": float(clf.score(Xs, y)),
    })
    notes.append(f"{name}: L2 logistic in-sample acc={out['accuracy_in_sample']:.3f}.")
    (MODELS / f"{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = [
        f"# {name}",
        "",
        "Associational L2-penalized logistic regression. Not causal.",
        f"n={n} successes={pos} in-sample accuracy={out['accuracy_in_sample']:.4f}",
        f"intercept={out['intercept']:.4f}",
        "",
        "| feature | standardized coefficient |",
        "|---|---:|",
    ]
    for f, c in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        lines.append(f"| {f} | {c:.4f} |")
    (MODELS / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    packs = [load_qatd(), load_talkmoves(), load_bridge()]
    existing_rows = []
    baseline_rows = []
    profile_rows = []
    distinct_rows = []
    t4_prefix_rows = []
    ablation_rows = []
    id_count_rows = []
    robust_rows = []
    case_score_rows = []
    neg_rows = []
    t3_template_notes = []

    rng = np.random.default_rng(NEG_SEED)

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
        dfreq = gallery_doc_freq(g_txt)
        rare = {w for w, c in dfreq.items() if c <= RARE_DF_MAX}
        idf = {w: math.log((1 + G) / (1 + c)) + 1.0 for w, c in dfreq.items()}

        # known-transform gallery texts
        g_by_t = {t: [reconstruct_level(txt, t, teacher) for txt in g_txt] for t in T_LEVELS}

        t3_g = g_by_t["T3"]
        t3_counts = Counter(t3_g)
        t3_template_notes.append({
            "dataset": ds,
            "n_gallery": G,
            "n_distinct_t3_gallery_strings": int(len(t3_counts)),
            "n_colliding_t3_strings": int(sum(1 for v in t3_counts.values() if v > 1)),
            "max_t3_collision": int(max(t3_counts.values()) if t3_counts else 0),
            "mean_records_per_t3_string": float(G / max(1, len(t3_counts))),
        })

        attackers = ["LEXICAL_TFIDF", "LSA_SVD"]
        extra_reps = ["CHAR_NGRAM"]

        for t in T_LEVELS:
            sub = qdf[qdf.t_level == t].copy()
            q_ids = sub.episode_id.to_numpy()
            q_txt = sub.text.tolist()
            n = len(q_ids)
            t0_txt = [t0_map[i] for i in q_ids]

            # existing attackers against raw T0 gallery
            for att in attackers:
                r, c, inc, m, _ = vector_attack(q_txt, g_txt, q_ids, g_ids, att)
                met = summarize_ranks(r, c, inc, m)
                existing_rows.append({
                    "dataset": ds, "t_level": t, "attacker": att,
                    "gallery_size": G, **met,
                    "protocol": "query_Tk_vs_raw_T0_gallery",
                })
                for i in range(n):
                    case_score_rows.append({
                        "dataset": ds, "episode_id": q_ids[i], "t_level": t,
                        "attacker": att, "rank": int(r[i]),
                        "top1": int(r[i] <= 1), "rr": float(1.0 / r[i]),
                        "correct_sim": float(c[i]), "best_incorrect_sim": float(inc[i]),
                        "margin": float(m[i]),
                    })

            # CHAR n-gram as additional representation / baseline
            r, c, inc, m, _ = vector_attack(q_txt, g_txt, q_ids, g_ids, "CHAR_NGRAM")
            met = summarize_ranks(r, c, inc, m)
            baseline_rows.append({
                "dataset": ds, "t_level": t, "baseline": "CHAR_NGRAM",
                "gallery_size": G, **met,
                "protocol": "query_Tk_vs_raw_T0_gallery",
            })
            existing_rows.append({
                "dataset": ds, "t_level": t, "attacker": "CHAR_NGRAM",
                "gallery_size": G, **met,
                "protocol": "query_Tk_vs_raw_T0_gallery",
            })

            # LENGTH_ONLY
            r, c, inc, mgn = length_rank(q_txt, g_txt, q_ids, g_ids, "chars")
            met = summarize_ranks(r, c, inc, mgn)
            baseline_rows.append({
                "dataset": ds, "t_level": t, "baseline": "LENGTH_ONLY",
                "gallery_size": G, **met,
                "protocol": "abs_char_length_difference",
            })

            # RANDOM_GUESS analytical
            e_top1 = 1.0 / G
            e_top5 = min(K_TOP, G) / G
            e_mrr = harmonic_number(G) / G
            baseline_rows.append({
                "dataset": ds, "t_level": t, "baseline": "RANDOM_GUESS",
                "gallery_size": G, "n_queries": n,
                "top1": e_top1, "top5": e_top5, "mrr": e_mrr,
                "median_rank": (G + 1) / 2.0, "mean_rank": (G + 1) / 2.0,
                "rr_min": 1.0 / G, "rr_p25": float("nan"), "rr_median": 2.0 / (G + 1),
                "rr_p75": float("nan"), "rr_max": 1.0,
                "nearest_correct_sim_mean": float("nan"),
                "nearest_correct_sim_median": float("nan"),
                "nearest_incorrect_sim_mean": float("nan"),
                "nearest_incorrect_sim_median": float("nan"),
                "margin_mean": float("nan"), "margin_median": float("nan"),
                "n_positive_margin": np.nan,
                "protocol": "analytical_uniform_rank",
            })

            # known-transform space (visible T applied to gallery)
            r, c, inc, m, _ = vector_attack(q_txt, g_by_t[t], q_ids, g_ids, "LEXICAL_TFIDF")
            met = summarize_ranks(r, c, inc, m)
            existing_rows.append({
                "dataset": ds, "t_level": t, "attacker": "KNOWN_TRANSFORM_LEXICAL",
                "gallery_size": G, **met,
                "protocol": "query_Tk_vs_reconstructed_Tk_gallery",
            })

            # profiles + distinctiveness
            q_counts = Counter(q_txt)
            pref_strings = [per_turn_prefix(tx, 8) for tx in q_txt]
            pref_counts_local = Counter(pref_strings)
            # uniqueness vs full reconstructed T4 prefixes of gallery
            g_pref = [per_turn_prefix(reconstruct_level(txt, "T4", teacher), 8) for txt in g_txt]
            g_pref_counts = Counter(g_pref)
            g_first8 = [first_k_prefix(txt, 8) for txt in g_txt]
            g_first8_counts = Counter(g_first8)

            # own lexical similarity in T0 space (fit once per T)
            vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, lowercase=True)
            Xg = vec.fit_transform(g_txt)
            Xq = vec.transform(q_txt)
            sim = cosine_similarity(Xq, Xg)
            own_lex = []
            g_index = {gid: j for j, gid in enumerate(g_ids)}
            for i, qid in enumerate(q_ids):
                own_lex.append(float(sim[i, g_index[qid]]))

            t3_seq = [speech_act_only(tx) for tx in q_txt] if t == "T3" else [""] * n
            t3_seq_c = Counter(t3_seq) if t == "T3" else {}

            for i, qid in enumerate(q_ids):
                o = t0_txt[i]
                q = q_txt[i]
                ot, qt = word_tokens(o), word_tokens(q)
                o_tok, q_tok = tokenize(o), tokenize(q)
                retained = [tok for tok in qt if tok in set(ot)]
                rare_ret = [tok for tok in retained if tok in rare]
                uniq_ret = list(dict.fromkeys(retained))
                first8_o = tokenize(o)[:8]
                first8_q = tokenize(q)[:8]
                first_k_overlap = len(set(w.lower() for w in first8_o) & set(w.lower() for w in first8_q)) / 8.0
                pref = pref_strings[i]
                n_share_pref_q = int(pref_counts_local[pref])
                n_share_pref_g = int(g_pref_counts.get(pref, 0))
                f8 = first_k_prefix(q, 8)
                n_share_f8_g = int(g_first8_counts.get(first_k_prefix(o, 8), 0))
                profile_rows.append({
                    "dataset": ds, "episode_id": qid, "t_level": t,
                    "n_tokens_t0": len(o_tok), "n_tokens_tk": len(q_tok),
                    "token_count_ratio": (len(q_tok) / len(o_tok)) if o_tok else float("nan"),
                    "retained_token_proportion": (len(retained) / len(ot)) if ot else float("nan"),
                    "first8_token_overlap": first_k_overlap,
                    "jaccard_word": jaccard(ot, qt),
                    "char_seq_ratio": seq_ratio(o, q),
                    "tfidf_cosine_to_own_t0": own_lex[i],
                    "n_unique_tokens_retained": len(uniq_ret),
                    "prop_unique_tokens_retained": (len(uniq_ret) / len(set(ot))) if ot else float("nan"),
                    "n_rare_tokens_retained": len(rare_ret),
                    "prop_rare_tokens_retained": (len(rare_ret) / max(1, len([w for w in ot if w in rare]))),
                    "n_content_words_t0": len(content_words(ot)),
                    "n_content_words_retained": len([w for w in retained if w in set(content_words(ot))]),
                    "exact_prefix_token_len": exact_prefix_len(o, q),
                    "transformed_string_count_in_T": int(q_counts[q]),
                    "transformed_output_unique_in_T": int(q_counts[q] == 1),
                })
                mean_idf = float(np.mean([idf.get(w, 0.0) for w in retained])) if retained else 0.0
                distinct_rows.append({
                    "dataset": ds, "episode_id": qid, "t_level": t,
                    "transformed_string_unique_in_T": int(q_counts[q] == 1),
                    "n_others_sharing_transformed_string": int(q_counts[q] - 1),
                    "mean_idf_retained_tokens": mean_idf,
                    "n_rare_tokens_retained": len(rare_ret),
                    "per_turn_prefix8_unique_in_T": int(n_share_pref_q == 1),
                    "n_T_queries_sharing_per_turn_prefix8": n_share_pref_q,
                    "n_gallery_sharing_reconstructed_t4_prefix": n_share_pref_g,
                    "n_gallery_sharing_t0_first8": n_share_f8_g,
                    "own_tfidf_cosine": own_lex[i],
                    "t3_speech_act_sequence": t3_seq[i],
                    "t3_sequence_count_in_T": int(t3_seq_c.get(t3_seq[i], 0)),
                    "n_turns_tk": len(parse_turns(q)),
                    "n_turns_t0": len(parse_turns(o)),
                })

            # identifier counts
            for itype, raw_re, mark_re in ID_TYPES:
                n_t0 = 0
                n_ret = 0
                n_removed_only = 0
                n_mark = 0
                for o, q in zip(t0_txt, q_txt):
                    # ignore role labels in name scan by stripping roles
                    o_scan = "\n".join(b for _, b in parse_turns(o))
                    q_scan = "\n".join(b for _, b in parse_turns(q))
                    if itype == "person_name_capitalized":
                        o_hit = [x for x in raw_re.findall(o_scan) if x.lower() not in ROLE_WORDS]
                        q_raw = [x for x in raw_re.findall(q_scan) if x.lower() not in ROLE_WORDS]
                        q_mark = mark_re.findall(q)
                        t0_has = len(o_hit) > 0
                        # retained raw name tokens that still match T0 names
                        retained_names = set(x.lower() for x in q_raw) & set(x.lower() for x in o_hit)
                        tk_has_raw = len(retained_names) > 0
                        tk_has_mark = len(q_mark) > 0
                    else:
                        t0_has = bool(raw_re.search(o_scan))
                        tk_has_raw = bool(raw_re.search(q_scan))
                        tk_has_mark = bool(mark_re.search(q))
                    if t0_has:
                        n_t0 += 1
                        if tk_has_raw:
                            n_ret += 1
                        else:
                            n_removed_only += 1
                    if tk_has_mark:
                        n_mark += 1
                id_count_rows.append({
                    "dataset": ds, "t_level": t, "identifier_type": itype,
                    "n_queries": n, "n_T0_present": n_t0,
                    "n_raw_pattern_retained": n_ret,
                    "n_T0_present_but_raw_absent": n_removed_only,
                    "n_replacement_marker_present": n_mark,
                })

            # T4 prefix attack (mandatory)
            if t == "T4":
                variants = {
                    "FULL_T4": q_txt,
                    "PREFIX_ONLY": [prefix_only_from_t4(x) for x in q_txt],
                    "PREFIX_REMOVED": [prefix_removed_from_t4(x) for x in q_txt],
                    "FIRST8_EPISODE_ONLY": [first_k_prefix(x, 8) for x in q_txt],
                    "PER_TURN_PREFIX8_FROM_T0": [per_turn_prefix(o, 8) for o in t0_txt],
                    "TAIL_ONLY_FROM_T2": [tail_only_from_t2(o, teacher, 8) for o in t0_txt],
                    "RARE_TOKENS_REMOVED": [rare_tokens_removed(x, rare) for x in q_txt],
                    "CONTENT_NORMALIZED": [content_normalized(x) for x in q_txt],
                }
                full_met = None
                for vname, vtxt in variants.items():
                    r, c, inc, mgn, _ = vector_attack(vtxt, g_txt, q_ids, g_ids, "LEXICAL_TFIDF")
                    met = summarize_ranks(r, c, inc, mgn)
                    ablation_rows.append({
                        "dataset": ds, "t_level": "T4", "ablation": vname,
                        "attacker": "LEXICAL_TFIDF", "gallery_size": G, **met,
                    })
                    r2, c2, inc2, m2, _ = vector_attack(vtxt, g_txt, q_ids, g_ids, "CHAR_NGRAM")
                    met2 = summarize_ranks(r2, c2, inc2, m2)
                    ablation_rows.append({
                        "dataset": ds, "t_level": "T4", "ablation": vname,
                        "attacker": "CHAR_NGRAM", "gallery_size": G, **met2,
                    })
                    if vname == "FULL_T4":
                        full_met = met
                    if vname == "PREFIX_ONLY":
                        t4_prefix_rows.append({
                            "dataset": ds,
                            "query_count": n,
                            "gallery_size": G,
                            "top1_prefix_only": met["top1"],
                            "top5_prefix_only": met["top5"],
                            "mrr_prefix_only": met["mrr"],
                            "top1_full_t4": full_met["top1"] if full_met else float("nan"),
                            "top5_full_t4": full_met["top5"] if full_met else float("nan"),
                            "mrr_full_t4": full_met["mrr"] if full_met else float("nan"),
                            "top1_delta_prefix_minus_full": met["top1"] - (full_met["top1"] if full_met else float("nan")),
                            "attacker": "LEXICAL_TFIDF",
                            "prefix_definition": "T4 turn text with [specific problem content omitted] stripped",
                        })

            # T3 ablations
            if t == "T3":
                variants = {
                    "FULL_T3": q_txt,
                    "REMOVE_ROLE_TOKEN": [remove_role_tokens(x) for x in q_txt],
                    "SPEECH_ACT_ONLY": [speech_act_only(x) for x in q_txt],
                    "SEQUENCE_LENGTH_ONLY": [sequence_length_token(x) for x in q_txt],
                }
                for vname, vtxt in variants.items():
                    if vname == "SEQUENCE_LENGTH_ONLY":
                        # rank gallery by |n_turns_q - n_turns_g|
                        qv = np.array([len(parse_turns(x)) for x in q_txt], dtype=float)
                        gv = np.array([len(parse_turns(x)) for x in g_txt], dtype=float)
                        simn = -np.abs(qv[:, None] - gv[None, :])
                        r = ranks_from_sim(simn, q_ids, g_ids)
                        c, inc, mgn = margins_from_sim(simn, q_ids, g_ids)
                        met = summarize_ranks(r, c, inc, mgn)
                        ablation_rows.append({
                            "dataset": ds, "t_level": "T3", "ablation": vname,
                            "attacker": "TURN_COUNT_DISTANCE", "gallery_size": G, **met,
                        })
                    else:
                        r, c, inc, mgn, _ = vector_attack(vtxt, g_txt, q_ids, g_ids, "LEXICAL_TFIDF")
                        met = summarize_ranks(r, c, inc, mgn)
                        ablation_rows.append({
                            "dataset": ds, "t_level": "T3", "ablation": vname,
                            "attacker": "LEXICAL_TFIDF", "gallery_size": G, **met,
                        })
                # known-transform exact string match
                exact = []
                for qid, q in zip(q_ids, q_txt):
                    hits = [g_ids[j] for j, gt in enumerate(t3_g) if gt == q]
                    if str(qid) in hits:
                        # rank among exact matches: if collision, conservative mid-rank
                        exact.append(1 if hits == [str(qid)] else (len(hits) + 1) / 2.0)
                    else:
                        exact.append(G + 1)
                r = np.array([int(round(x)) if x != (int(x)) else int(x) for x in exact], dtype=int)
                # store precise top1 as unique exact match
                unique_hit = []
                for qid, q in zip(q_ids, q_txt):
                    hits = [g_ids[j] for j, gt in enumerate(t3_g) if gt == q]
                    unique_hit.append(1 if hits == [str(qid)] else 0)
                ablation_rows.append({
                    "dataset": ds, "t_level": "T3", "ablation": "KNOWN_TRANSFORM_EXACT_UNIQUE",
                    "attacker": "EXACT_STRING", "gallery_size": G,
                    "n_queries": n,
                    "top1": float(np.mean(unique_hit)),
                    "top5": float(np.mean(unique_hit)),
                    "mrr": float(np.mean(unique_hit)),
                    "median_rank": float("nan"), "mean_rank": float("nan"),
                    "rr_min": float("nan"), "rr_p25": float("nan"), "rr_median": float("nan"),
                    "rr_p75": float("nan"), "rr_max": float("nan"),
                    "nearest_correct_sim_mean": float("nan"),
                    "nearest_correct_sim_median": float("nan"),
                    "nearest_incorrect_sim_mean": float("nan"),
                    "nearest_incorrect_sim_median": float("nan"),
                    "margin_mean": float("nan"), "margin_median": float("nan"),
                    "n_positive_margin": int(np.sum(unique_hit)),
                })

            # negative control: permute query IDs, reuse one similarity matrix
            for att in ["LEXICAL_TFIDF", "LSA_SVD"]:
                r_obs, _c, _inc, _m, sim = vector_attack(q_txt, g_txt, q_ids, g_ids, att)
                obs_top1 = float(np.mean(r_obs <= 1))
                perm_top1 = []
                perm_mrr = []
                for _ in range(NEG_N):
                    perm_ids = rng.permutation(q_ids)
                    rp = ranks_from_sim(sim, perm_ids, g_ids)
                    perm_top1.append(float(np.mean(rp <= 1)))
                    perm_mrr.append(float(np.mean(1.0 / rp)))
                neg_rows.append({
                    "dataset": ds, "t_level": t, "attacker": att,
                    "n_perm": NEG_N, "seed": NEG_SEED,
                    "observed_top1": obs_top1,
                    "perm_top1_mean": float(np.mean(perm_top1)),
                    "perm_top1_min": float(np.min(perm_top1)),
                    "perm_top1_max": float(np.max(perm_top1)),
                    "perm_top1_p95": float(np.quantile(perm_top1, 0.95)),
                    "chance_top1": 1.0 / G,
                    "observed_mrr": float(np.mean(1.0 / r_obs)),
                    "perm_mrr_mean": float(np.mean(perm_mrr)),
                    "observed_exceeds_perm_max": int(obs_top1 > np.max(perm_top1) + 1e-12),
                })

        # robustness matrix built later from existing + baselines

    existing = pd.DataFrame(existing_rows)
    baselines = pd.DataFrame(baseline_rows)
    profiles = pd.DataFrame(profile_rows)
    distinct = pd.DataFrame(distinct_rows)
    t4p = pd.DataFrame(t4_prefix_rows)
    ablations = pd.DataFrame(ablation_rows)
    idcounts = pd.DataFrame(id_count_rows)
    negs = pd.DataFrame(neg_rows)
    cases = pd.DataFrame(case_score_rows)

    # profile by T
    num_cols = [c for c in profiles.columns if c not in {"dataset", "episode_id", "t_level"}]
    by_t = profiles.groupby(["dataset", "t_level"], as_index=False)[num_cols].agg(
        ["mean", "median"]
    )
    by_t.columns = ["dataset", "t_level"] + [f"{a}_{b}" for a, b in by_t.columns[2:]]
    extra = profiles.groupby(["dataset", "t_level"], as_index=False).agg(
        n=("episode_id", "size"),
        n_unique_transformed=("transformed_output_unique_in_T", "sum"),
        n_colliding_transformed=("transformed_output_unique_in_T", lambda s: int((~s.astype(bool)).sum())),
    )
    by_t = by_t.merge(extra, on=["dataset", "t_level"])

    # robustness: every attacker/baseline x dataset x T
    rob_src = []
    for _, row in existing.iterrows():
        if row.attacker in {"LEXICAL_TFIDF", "LSA_SVD", "CHAR_NGRAM", "KNOWN_TRANSFORM_LEXICAL"}:
            rob_src.append(row)
    for _, row in baselines.iterrows():
        if row.baseline in {"LENGTH_ONLY", "RANDOM_GUESS"}:
            rec = row.to_dict()
            rec["attacker"] = rec.pop("baseline")
            rob_src.append(pd.Series(rec))
    for rec in rob_src:
        n = int(rec["n_queries"])
        top1 = float(rec["top1"])
        k = int(round(top1 * n)) if rec.get("attacker") != "RANDOM_GUESS" else None
        if rec.get("attacker") == "RANDOM_GUESS":
            lo = hi = top1
            k_out = float("nan")
        else:
            k_out = k
            lo, hi = wilson_ci(k, n)
        robust_rows.append({
            "dataset": rec["dataset"],
            "t_level": rec["t_level"],
            "attacker": rec["attacker"],
            "protocol": rec.get("protocol", ""),
            "n": n,
            "gallery_size": int(rec["gallery_size"]),
            "top1": top1,
            "top1_ci95_low": lo,
            "top1_ci95_high": hi,
            "top1_successes": k_out,
            "top5": float(rec["top5"]),
            "mrr": float(rec["mrr"]),
        })
    robust = pd.DataFrame(robust_rows).sort_values(["dataset", "attacker", "t_level"])

    # linkage model on lexical case scores + profiles
    lex_cases = cases[cases.attacker == "LEXICAL_TFIDF"].copy()
    model_df = lex_cases.merge(
        profiles,
        on=["dataset", "episode_id", "t_level"],
        how="left",
    ).merge(
        distinct[["dataset", "episode_id", "t_level", "transformed_string_unique_in_T",
                  "mean_idf_retained_tokens", "per_turn_prefix8_unique_in_T",
                  "n_gallery_sharing_reconstructed_t4_prefix"]],
        on=["dataset", "episode_id", "t_level"],
        how="left",
    )
    model_notes = []
    model_reports = []

    # all-data model with T dummies + retained-info features (expect separation)
    dum = pd.get_dummies(model_df["t_level"], prefix="T", drop_first=False)
    feats = [
        "tfidf_cosine_to_own_t0", "jaccard_word", "first8_token_overlap",
        "n_rare_tokens_retained", "transformed_output_unique_in_T",
        "token_count_ratio", "n_tokens_tk",
    ]
    X_all = np.column_stack([
        dum[["T_T2", "T_T3", "T_T4"]].to_numpy(dtype=float),
        model_df[feats].fillna(0).to_numpy(dtype=float),
    ])
    y_all = model_df["top1"].to_numpy(dtype=int)
    model_reports.append(fit_report(
        "logistic_all_T_plus_retention",
        X_all, y_all,
        ["T2", "T3", "T4"] + feats,
        model_notes,
    ))

    # features only, no T — asks which retained information tracks success
    X_feat = model_df[feats].fillna(0).to_numpy(dtype=float)
    model_reports.append(fit_report(
        "logistic_retention_features_only",
        X_feat, y_all, feats, model_notes,
    ))

    for t in T_LEVELS:
        sub = model_df[model_df.t_level == t]
        y = sub["top1"].to_numpy(dtype=int)
        X = sub[feats].fillna(0).to_numpy(dtype=float)
        model_reports.append(fit_report(f"logistic_within_{t}", X, y, feats, model_notes))

    # save tables
    existing.to_csv(OUT / "existing_attack_results_full.csv", index=False)
    baselines.to_csv(OUT / "attack_baselines.csv", index=False)
    profiles.to_csv(OUT / "transformation_profile_caselevel.csv", index=False)
    by_t.to_csv(OUT / "transformation_profile_by_T.csv", index=False)
    distinct.to_csv(OUT / "record_distinctiveness.csv", index=False)
    t4p.to_csv(OUT / "t4_prefix_attack.csv", index=False)
    ablations.to_csv(OUT / "attack_ablation_results.csv", index=False)
    idcounts.to_csv(OUT / "direct_identifier_counts.csv", index=False)
    robust.to_csv(OUT / "linkability_robustness_matrix.csv", index=False)
    negs.to_csv(OUT / "linkage_negative_control.csv", index=False)
    cases.to_csv(OUT / "caselevel_attack_scores.csv", index=False)
    pd.DataFrame(t3_template_notes).to_csv(OUT / "t3_template_gallery_collision.csv", index=False)
    model_df.to_csv(OUT / "linkage_mechanism_model_data.csv", index=False)
    (MODELS / "model_reports.json").write_text(json.dumps(model_reports, indent=2), encoding="utf-8")

    print("linkage results written to", OUT)

if __name__ == "__main__":
    main()
