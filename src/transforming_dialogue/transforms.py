"""Deterministic privacy transformations T1-T4 for tutoring dialogue.

T1 person pseudonymization, T2 contextual generalization (applied on T1),
T3 rule-based role and speech-act abstraction (computed from the raw text),
T4 first-eight-token prefix rewrite (applied on T2). These are operational
text transformations; they carry no formal privacy guarantee.
"""

from __future__ import annotations

import re

import pandas as pd


def render(turns: pd.DataFrame, text_col: str = "MessageString") -> str:
    lines = []
    for _, r in turns.iterrows():
        who = "TUTOR" if int(r["IsTutor"]) == 1 else "STUDENT"
        lines.append(f"{who}: {r[text_col]}")
    return "\n".join(lines)


def t1_pseudonymize(text: str, names: list[str]) -> str:
    """T1: direct-identifier pseudonymization.

    Replace person-like tokens already visible in the episode and emails.
    QATD2k is already HIPS-surrogate de-identified; T1 is still applied
    uniformly so the confirmatory ladder is identical for every episode.
    """
    out = text
    for i, name in enumerate(sorted(set(names), key=lambda n: (-len(n), n))):
        if len(name) < 3:
            continue
        out = re.sub(rf"\b{re.escape(name)}\b", f"STUDENT_{i+1}", out, flags=re.I)
    out = re.sub(r"\b[\w.-]+@[\w.-]+\.\w+\b", "[EMAIL]", out)
    out = re.sub(r"\b(?:\+?\d[\d\s-]{7,}\d)\b", "[PHONE]", out)
    return out


def t2_generalize(text: str) -> str:
    """T2: contextual / generalized de-identification.

    Replace school, grade, weekday, and other setting cues that can
    re-identify in combination. Problem mathematics is retained.
    """
    out = re.sub(r"\byear\s+\d+\b", "secondary grade", text, flags=re.I)
    out = re.sub(r"\bgrade\s+\d+\b", "school grade", out, flags=re.I)
    out = re.sub(
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        "weekday",
        out,
        flags=re.I,
    )
    out = re.sub(
        r"\b(school|academy|college|high school|secondary school)\b",
        "educational institution",
        out,
        flags=re.I,
    )
    out = re.sub(r"\b(today|yesterday|tomorrow)\b", "a recent day", out, flags=re.I)
    return out


def _act(text: str) -> str:
    t = text.lower().strip()
    if not t:
        return "empty"
    if re.search(r"\b(hi|hello|hey|good morning|you ok)\b", t):
        return "greeting"
    if "?" in t or t.startswith(("what", "why", "how", "can ", "could ", "do you", "is it")):
        return "question"
    if re.search(r"\b(because|so that|the reason)\b", t):
        return "explanation"
    if re.search(r"\b(yes|yeah|yep|ok|okay|thanks|thank you|no)\b", t) and len(t.split()) <= 8:
        return "acknowledgement"
    if re.search(r"\b(wrong|correct|almost|try again|not quite)\b", t):
        return "evaluation"
    if re.search(r"\b(hint|let's|try|think about)\b", t):
        return "scaffold"
    return "content-statement"


def t3_abstract(text: str, is_tutor: bool) -> str:
    """T3: semantic abstraction.

    Keep speech-act class and role. Drop lexical content, numbers, and
    the substance of the mathematical work.
    """
    role = "TUTOR" if is_tutor else "STUDENT"
    return f"{role} performs a {_act(text)} move."


def t4_rewrite(text: str) -> str:
    """T4: privacy-oriented paraphrase / content strip.

    Scientifically defensible as an upper-rung *operational* rewrite:
    keep function words and a short prefix, replace numbers and
    capitalized names, omit remaining problem content.
    This is NOT a certified paraphraser and is not a formal PET.
    """
    words = re.findall(r"[A-Za-z']+|[\d.]+|[?!.]", text)
    kept = []
    for w in words:
        if re.fullmatch(r"[\d.]+", w):
            kept.append("[NUM]")
        elif w[:1].isupper() and w.lower() not in {"i", "i'm"} and len(w) > 2 and w.isalpha():
            kept.append("[NAME]")
        else:
            kept.append(w)
        if len(kept) >= 8:
            break
    out = " ".join(kept)
    if len(words) > 8:
        out += " [specific problem content omitted]"
    return out


def transform_episode(turns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    names: list[str] = []
    for s in turns["MessageString"].astype(str):
        names += re.findall(r"\b[A-Z][a-z]{2,}\b", s)
    t0 = turns.copy()
    t0["tx"] = t0["MessageString"]
    t1 = turns.copy()
    t1["tx"] = t1["MessageString"].map(lambda s: t1_pseudonymize(str(s), names))
    t2 = t1.copy()
    t2["tx"] = t2["tx"].map(t2_generalize)
    t3 = turns.copy()
    t3["tx"] = [t3_abstract(str(s), bool(int(it))) for s, it in zip(turns["MessageString"], turns["IsTutor"])]
    t4 = t2.copy()
    t4["tx"] = t4["tx"].map(t4_rewrite)
    return {"T0": t0, "T1": t1, "T2": t2, "T3": t3, "T4": t4}
