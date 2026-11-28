"""Pure statistical helpers (unit-tested on synthetic inputs)."""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z']+|[\d.]+|[?!.]")
OMISSION = "[specific problem content omitted]"
PLACEHOLDERS = {"[NUM]", "[NAME]", "[EMAIL]", "[PHONE]"}


def tvd(p: dict, q: dict, cats: list[str]) -> float:
    return 0.5 * sum(abs(p.get(c, 0.0) - q.get(c, 0.0)) for c in cats)


def probs(labels: list[str], cats: list[str]) -> dict[str, float]:
    n = len(labels)
    if n == 0:
        return {c: float("nan") for c in cats}
    cnt = Counter(labels)
    return {c: cnt.get(c, 0) / n for c in cats}


def decompose(t0_all: list[str], t0_retained: list[str], tk_retained: list[str], cats: list[str]) -> dict:
    """P_A, P_B, P_C and component TVDs on a fixed specific-category support."""
    pa = probs(t0_all, cats)
    pb = probs(t0_retained, cats)
    pc = probs(tk_retained, cats)
    if not t0_retained:
        return {
            "defined": False,
            "P_A": pa,
            "P_B": pb,
            "P_C": pc,
            "selection_tvd": float("nan"),
            "reassignment_tvd": float("nan"),
            "overall_tvd": float("nan"),
            "signed": [],
        }
    sel = tvd(pa, pb, cats)
    rea = tvd(pb, pc, cats)
    ov = tvd(pa, pc, cats)
    signed = []
    for c in cats:
        d_sel = pb[c] - pa[c]
        d_rea = pc[c] - pb[c]
        d_ov = pc[c] - pa[c]
        signed.append({
            "category": c,
            "p_a": pa[c],
            "p_b": pb[c],
            "p_c": pc[c],
            "selection": d_sel,
            "reassignment": d_rea,
            "overall": d_ov,
            "reconstruction_error": d_ov - (d_sel + d_rea),
        })
    return {
        "defined": True,
        "P_A": pa,
        "P_B": pb,
        "P_C": pc,
        "selection_tvd": sel,
        "reassignment_tvd": rea,
        "overall_tvd": ov,
        "triangle_holds": ov <= sel + rea + 1e-9,
        "signed": signed,
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return p, max(0.0, center - half), min(1.0, center + half)


def mask_tokens(tokens: list[str]) -> list[str]:
    """Same number/name map as transforms.t4_rewrite, without truncation."""
    kept = []
    for w in tokens:
        if re.fullmatch(r"[\d.]+", w):
            kept.append("[NUM]")
        elif w[:1].isupper() and w.lower() not in {"i", "i'm"} and len(w) > 2 and w.isalpha():
            kept.append("[NAME]")
        else:
            kept.append(w)
    return kept


def truncate_stats(source_tokens: list[str], k: int) -> dict:
    """Token deletion audit. The omission marker is never a retained source token."""
    masked = mask_tokens(source_tokens)
    n_before = len(masked)
    if n_before == 0:
        return {
            "n_source": len(source_tokens),
            "n_before_truncation": 0,
            "n_retained": 0,
            "n_removed": 0,
            "truncated": False,
            "retained_proportion": None,
            "proportion_defined": False,
            "n_placeholders_in_retained": 0,
            "n_lexical_retained": 0,
        }
    retained = masked[:k]
    removed = n_before - len(retained)
    n_place = sum(1 for t in retained if t in PLACEHOLDERS)
    return {
        "n_source": len(source_tokens),
        "n_before_truncation": n_before,
        "n_retained": len(retained),
        "n_removed": removed,
        "truncated": removed > 0,
        "retained_proportion": len(retained) / n_before,
        "proportion_defined": True,
        "n_placeholders_in_retained": n_place,
        "n_lexical_retained": len(retained) - n_place,
        "omission_in_retained_count": OMISSION in retained,
    }


def outcome_partition(t0: str, tk: str, specific: set[str]) -> str:
    if t0 not in specific:
        return "NOT_IN_PRIMARY"
    if tk == t0:
        return "PRESERVED"
    if tk == "IE":
        return "EVIDENCE_LOSS"
    if tk in specific:
        return "DISTORTION"
    if tk == "NA":
        return "SPECIFIC_TO_NA"
    return "OTHER"


def collision_summary(ids: list[str], signatures: list[str]) -> dict:
    groups: dict[str, list[str]] = {}
    for i, s in zip(ids, signatures):
        groups.setdefault(s, []).append(str(i))
    sizes = [len(v) for v in groups.values()]
    n = len(ids)
    n_unique_records = sum(1 for v in groups.values() if len(v) == 1)
    return {
        "n": n,
        "n_distinct_signatures": len(groups),
        "n_unique_records": n_unique_records,
        "unique_record_proportion": n_unique_records / n if n else float("nan"),
        "n_collision_groups": sum(1 for s in sizes if s > 1),
        "max_group_size": max(sizes) if sizes else 0,
        "mean_group_size": (sum(sizes) / len(sizes)) if sizes else float("nan"),
    }
