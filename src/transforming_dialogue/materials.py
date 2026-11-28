"""Regenerate the coder-facing materials for the three corpora.

Everything here is a deterministic function of (i) the public raw corpora,
(ii) the frozen episode manifests in ``design/`` and (iii) fixed seeds.
No human annotation enters this module.

Outputs per corpus (under ``<work>/materials/<dataset>/``):

* ``sheet_coderA.csv`` / ``sheet_coderB.csv``  blank coding sheets
* ``key.csv``                                  item id -> episode / condition key
"""

from __future__ import annotations

import hashlib
import json
import random
import re

import pandas as pd

from . import config
from .transforms import render, t1_pseudonymize, t2_generalize, t3_abstract, t4_rewrite, transform_episode

T_LEVELS = list(config.T_LEVELS)
SHEET_COLS = [
    "item_id",
    "displayed_context",
    "target_learner_turn",
    "KC_CODE",
    "FU_CODE",
    "MR_CODE",
    "HS_CODE",
    "KC_CONFIDENCE",
    "FU_CONFIDENCE",
    "MR_CONFIDENCE",
    "HS_CONFIDENCE",
    "CODER_NOTE",
]

ACK_RE = re.compile(
    r"^(yes|yeah|yep|yup|no|nah|nope|ok|okay|done|what|hi|ok\.|"
    r"yes ma'?am|yes mam|i dont no|idk|umm idk|no mam)([.!]*)\s*$",
    re.I,
)


def _blank(item_id: str, ctx: str, tgt: str) -> dict:
    rec = {c: "" for c in SHEET_COLS}
    rec["item_id"] = item_id
    rec["displayed_context"] = ctx
    rec["target_learner_turn"] = tgt
    return rec


def _design(name: str) -> list[str]:
    df = pd.read_csv(config.DESIGN_DIR / name, dtype=str)
    return df["episode_id"].tolist()


def _assignment(i: int) -> tuple[str, str, str]:
    """Condition and coder for the i-th manifest episode (Latin-square blocks of four)."""
    tk = T_LEVELS[i % 4]
    t0_coder = "A" if (i // 4) % 2 == 0 else "B"
    tx_coder = "B" if t0_coder == "A" else "A"
    return tk, t0_coder, tx_coder


def _write(dataset: str, rows_a: list[dict], rows_b: list[dict], keys: list[dict]) -> pd.DataFrame:
    pd.DataFrame(rows_a)[SHEET_COLS].to_csv(config.sheet_path(dataset, "A"), index=False)
    pd.DataFrame(rows_b)[SHEET_COLS].to_csv(config.sheet_path(dataset, "B"), index=False)
    key = pd.DataFrame(keys)
    key.to_csv(config.key_path(dataset), index=False)
    return key


# --------------------------------------------------------------------------- QATD
QATD_SEED = config.SEED_ASSIGNMENT


def qatd_opaque(iid: int, t: str) -> str:
    h = hashlib.sha256(f"I1D|{iid}|{t}|{QATD_SEED}".encode()).hexdigest()[:10].upper()
    return f"I1D-{h}"


def load_qatd_dialogues() -> dict[int, pd.DataFrame]:
    raw = config.resolve_raw("qatd")
    df = pd.read_csv(raw).sort_values(["InterventionId", "MessageSequence"])
    return {int(i): g.reset_index(drop=True) for i, g in df.groupby("InterventionId")}


def _last_student(turns: pd.DataFrame, col: str) -> str:
    stud = turns[turns["IsTutor"] == 0][col].astype(str)
    nonempty = [s.strip() for s in stud if s.strip()]
    return nonempty[-1] if nonempty else ""


def qatd_screen(turns: pd.DataFrame) -> dict[str, int]:
    """Lexical opportunity screens (descriptive only; never treated as labels)."""
    stud = " ".join(turns.loc[turns["IsTutor"] == 0, "MessageString"].astype(str)).lower()
    tut = " ".join(turns.loc[turns["IsTutor"] == 1, "MessageString"].astype(str)).lower()
    last = _last_student(turns, "MessageString").lower()
    return {
        "KC_GEN": int(bool(re.search(r"\b(because|so that|the reason|which means|therefore)\b", stud))),
        "FU_OPP": int(bool(re.search(r"\b(not quite|almost|try|hint|think about)\b", tut)) and len(last.split()) >= 4),
        "MR_OPP": int(bool(re.search(r"don't (understand|get)|confused|not sure|stuck|let me try", stud))),
        "HS_REQ": int(bool(re.search(r"\b(hint|how do i|can you explain|is this right|just tell me)\b", stud))),
    }


def build_qatd() -> pd.DataFrame:
    ids = sorted(int(x) for x in _design("qatd_episodes.csv"))
    dialogues = load_qatd_dialogues()
    rng = random.Random(QATD_SEED)
    rows_a, rows_b, keys = [], [], []
    for i, iid in enumerate(ids):
        tk, t0_coder, tx_coder = _assignment(i)
        txs = transform_episode(dialogues[iid])
        flags = qatd_screen(dialogues[iid])
        pair = {"T0": (t0_coder, txs["T0"], "MessageString"), tk: (tx_coder, txs[tk], "tx")}
        for tlev, (who, tdf, col) in pair.items():
            item = qatd_opaque(iid, tlev)
            rec = _blank(item, render(tdf, col), _last_student(tdf, col))
            (rows_a if who == "A" else rows_b).append(rec)
            keys.append(
                {
                    "item_id": item,
                    "intervention_id": iid,
                    "t_level": tlev,
                    "assigned_coder": f"coder{who}",
                    "pair_role": "T0" if tlev == "T0" else "TRANSFORM",
                    "transform_of_episode": tk,
                    "n_turns": int(len(dialogues[iid])),
                    "screen_note": "POTENTIAL_OPPORTUNITY_ONLY; not a gold label",
                    **{f"flag_{k}": v for k, v in flags.items()},
                }
            )
    rng.shuffle(rows_a)
    rng.shuffle(rows_b)
    return _write("qatd", rows_a, rows_b, keys)


# ----------------------------------------------------------------------- TalkMoves
TM_SEED = config.SEED_ASSIGNMENT


def tm_opaque(stem: str, t: str) -> str:
    h = hashlib.sha256(f"I1D2|{stem}|{t}|{TM_SEED}".encode()).hexdigest()[:10].upper()
    return f"I1D2-{h}"


def _is_teacher(spk: str) -> bool:
    return str(spk).strip() in {"T", "Teacher", "teacher"}


def tm_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Last (up to) 20 turns of a lesson, ending at the final student turn."""
    df = df.copy()
    stud = [not _is_teacher(s) for s in df["Speaker"].astype(str)]
    pos = [i for i, s in enumerate(stud) if s]
    if not pos:
        return df.iloc[0:0]
    end = pos[-1]
    start = max(0, end - 19)
    return df.iloc[start : end + 1]


def tm_render(seg: pd.DataFrame, t: str) -> str:
    names: list[str] = []
    for s in seg["Sentence"].astype(str):
        names += re.findall(r"\b[A-Z][a-z]{2,}\b", s)
    lines = []
    for _, r in seg.iterrows():
        is_t = _is_teacher(r["Speaker"])
        who = "TEACHER" if is_t else "STUDENT"
        text = str(r["Sentence"])
        if t == "T1":
            text = t1_pseudonymize(text, names)
        elif t == "T2":
            text = t2_generalize(t1_pseudonymize(text, names))
        elif t == "T3":
            text = t3_abstract(text, is_t).replace("TUTOR", "TEACHER")
        elif t == "T4":
            text = t4_rewrite(t2_generalize(t1_pseudonymize(text, names)))
        lines.append(f"{who}: {text}")
    return "\n".join(lines)


def _tm_last_student(seg: pd.DataFrame) -> str:
    for _, r in seg.iloc[::-1].iterrows():
        if not _is_teacher(r["Speaker"]) and str(r["Sentence"]).strip():
            return str(r["Sentence"]).strip()
    return ""


def _target_after(ctx: str) -> str:
    stud = [ln.split(": ", 1)[-1] for ln in ctx.splitlines() if ln.startswith("STUDENT: ")]
    return stud[-1] if stud else ""


def load_talkmoves_segment(stem: str) -> pd.DataFrame:
    path = config.resolve_raw("talkmoves") / f"{stem}.xlsx"
    return tm_segment(pd.read_excel(path))


def build_talkmoves() -> pd.DataFrame:
    stems = _design("talkmoves_episodes.csv")
    rows_a, rows_b, keys = [], [], []
    for i, stem in enumerate(stems):
        seg = load_talkmoves_segment(stem)
        tk, t0_coder, tx_coder = _assignment(i)
        ctx0, ctxt = tm_render(seg, "T0"), tm_render(seg, tk)
        id0, idt = tm_opaque(stem, "T0"), tm_opaque(stem, tk)
        (rows_a if t0_coder == "A" else rows_b).append(_blank(id0, ctx0, _tm_last_student(seg)))
        (rows_a if tx_coder == "A" else rows_b).append(_blank(idt, ctxt, _target_after(ctxt)))
        for item, tlev, coder, role in ((id0, "T0", t0_coder, "T0"), (idt, tk, tx_coder, "TRANSFORM")):
            keys.append(
                {
                    "item_id": item,
                    "source_file": f"{stem}.xlsx",
                    "t_level": tlev,
                    "assigned_coder": f"coder{coder}",
                    "pair_role": role,
                    "transform_of_episode": tk,
                    "n_turns": int(len(seg)),
                    "intervention_id": stem,
                }
            )
    rng2 = random.Random(TM_SEED + 1)
    rng2.shuffle(rows_a)
    rng2.shuffle(rows_b)
    return _write("talkmoves", rows_a, rows_b, keys)


# -------------------------------------------------------------------------- Bridge
BR_SEED = config.SEED_BRIDGE
N_BRIDGE_REL_PER_STRATUM = 16
N_BRIDGE_TX = 48


def br_opaque(kind: str, cid: str, t: str) -> str:
    h = hashlib.sha256(f"I1BR|{kind}|{cid}|{t}|{BR_SEED}".encode()).hexdigest()[:10].upper()
    return f"I1BR-{h}"


def load_bridge_official() -> list[dict]:
    root = config.resolve_raw("bridge")
    rows = []
    for split in ("train", "validation", "test"):
        for r in json.loads((root / f"{split}.json").read_text(encoding="utf-8")):
            rec = dict(r)
            rec["_split"] = split
            rows.append(rec)
    return rows


def _unique_authentic(rows: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for r in rows:
        if r["c_id"] in seen:
            continue
        seen.add(r["c_id"])
        out.append(r)
    return out


def _br_last_student(r: dict) -> str:
    return str(r["c_h"][-1]["text"]).strip()


def _br_usable(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["c_h"][-1]["user"] != "student":
            continue
        if not _br_last_student(r):
            continue
        if not any(t["user"] == "tutor" for t in r["c_h"][:-1]):
            continue
        out.append(r)
    return out


def br_stratum(r: dict) -> str:
    txt = _br_last_student(r)
    if len(txt.split()) >= 4:
        return "longer_natural"
    if ACK_RE.match(txt):
        return "brief_ack"
    return "short_answer"


def br_render(ch: list[dict], t: str) -> str:
    names: list[str] = []
    for turn in ch:
        names += re.findall(r"\b[A-Z][a-z]{2,}\b", str(turn["text"]))
    lines = []
    for turn in ch:
        is_t = turn["user"] == "tutor"
        who = "TUTOR" if is_t else "STUDENT"
        text = str(turn["text"])
        if t == "T1":
            text = t1_pseudonymize(text, names)
        elif t == "T2":
            text = t2_generalize(t1_pseudonymize(text, names))
        elif t == "T3":
            text = t3_abstract(text, is_t)
        elif t == "T4":
            text = t4_rewrite(t2_generalize(t1_pseudonymize(text, names)))
        lines.append(f"{who}: {text}")
    return "\n".join(lines)


def select_bridge(rows: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Seeded stratified selection: reliability set (3 x 16) and transformation set (48)."""
    rows = rows if rows is not None else load_bridge_official()
    use = _br_usable(_unique_authentic(rows))
    rng = random.Random(BR_SEED)
    by: dict[str, list[dict]] = {"longer_natural": [], "brief_ack": [], "short_answer": []}
    for r in use:
        by[br_stratum(r)].append(r)
    for k in by:
        rng.shuffle(by[k])
    rel: list[dict] = []
    for k in ("longer_natural", "brief_ack", "short_answer"):
        rel.extend(by[k][:N_BRIDGE_REL_PER_STRATUM])
    rel_ids = {r["c_id"] for r in rel}
    remain = [r for r in use if r["c_id"] not in rel_ids]
    rng.shuffle(remain)
    return rel, remain[:N_BRIDGE_TX]


def build_bridge() -> pd.DataFrame:
    cids = _design("bridge_episodes.csv")
    by_id = {r["c_id"]: r for r in _unique_authentic(load_bridge_official())}
    tx_a, tx_b, keys = [], [], []
    for i, cid in enumerate(cids):
        r = by_id[cid]
        tk, t0_coder, tx_coder = _assignment(i)
        ctx0, ctxt = br_render(r["c_h"], "T0"), br_render(r["c_h"], tk)
        id0, idt = br_opaque("TX", cid, "T0"), br_opaque("TX", cid, tk)
        (tx_a if t0_coder == "A" else tx_b).append(_blank(id0, ctx0, _br_last_student(r)))
        (tx_a if tx_coder == "A" else tx_b).append(_blank(idt, ctxt, _target_after(ctxt)))
        for item, tlev, coder, role in ((id0, "T0", t0_coder, "T0"), (idt, tk, tx_coder, "TRANSFORM")):
            keys.append(
                {
                    "item_id": item,
                    "c_id": cid,
                    "split": r["_split"],
                    "t_level": tlev,
                    "pair_role": role,
                    "transform_of_episode": tk,
                    "assigned_coder": f"coder{coder}",
                    "n_hist_turns": len(r["c_h"]),
                    "lesson_topic": r["lesson_topic"],
                }
            )
    random.Random(BR_SEED + 21).shuffle(tx_a)
    random.Random(BR_SEED + 22).shuffle(tx_b)
    return _write("bridge", tx_a, tx_b, keys)


BUILDERS = {"qatd": build_qatd, "talkmoves": build_talkmoves, "bridge": build_bridge}


def build_all() -> dict[str, pd.DataFrame]:
    return {ds: BUILDERS[ds]() for ds in config.DATASETS}
