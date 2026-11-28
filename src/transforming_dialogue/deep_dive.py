"""Extended analyses: construct-selective loss, downstream distribution drift,
QATD composition adjustment, information-sufficiency thresholds, case-level joint analysis,
evidence dependency, distortion transitions and the coder-noise benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
)

from . import config

OUT = config.stage_dir("deep_dive")
(OUT / "figures").mkdir(exist_ok=True)

from .observability import (  # noqa: E402
    SPECIFIC,
    classify_label,
    clean,
    in_denominator,
    map_outcome,
)
from .linkage import (  # noqa: E402
    load_bridge,
    load_qatd,
    load_talkmoves,
    parse_turns,
    reconstruct_level,
    tokenize,
    word_tokens,
)
from .attacks import exact_candidates  # noqa: E402
from .transforms import t3_abstract, t4_rewrite  # noqa: E402

SEED = 20260919
T_LEVELS = ["T1", "T2", "T3", "T4"]
CONSTRUCTS = ["KC", "FU", "MR", "HS"]
PRIMARY_C = ["KC", "FU", "MR"]
SOURCES = {
    "QATD": config.pairs_path("qatd"),
    "TalkMoves": config.pairs_path("talkmoves"),
    "Bridge": config.pairs_path("bridge"),
}
EXPECTED_IE = {
    ("QATD", "T1", "FU"): (2, 63),
    ("QATD", "T2", "FU"): (5, 63),
    ("QATD", "T3", "FU"): (27, 62),
    ("QATD", "T4", "FU"): (30, 62),
    ("TalkMoves", "T1", "FU"): (1, 26),
    ("TalkMoves", "T2", "FU"): (1, 26),
    ("TalkMoves", "T3", "FU"): (6, 19),
    ("TalkMoves", "T4", "FU"): (8, 21),
    ("Bridge", "T1", "FU"): (0, 12),
    ("Bridge", "T2", "FU"): (1, 12),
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
C2_PATHS = {c: config.annotation_path("qatd_reliability", c) for c in "AB"}
SETP_PATHS = {c: config.annotation_path("bridge_reliability", c) for c in "AB"}
QKEY = config.key_path("qatd")
TMKEY = config.key_path("talkmoves")
BRKEY = config.key_path("bridge")

OUTCOMES4 = ["PRESERVED", "EVIDENCE_LOSS", "DISTORTION", "SPECIFIC_TO_NA"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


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


def tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def js_div(p, q, eps=1e-12):
    keys = set(p) | set(q)
    def kl(a, b):
        s = 0.0
        for k in keys:
            pa, pb = a.get(k, 0.0), b.get(k, 0.0)
            if pa <= 0:
                continue
            s += pa * math.log((pa + eps) / (pb + eps))
        return s
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def dist_from_counts(cnt):
    n = sum(cnt.values())
    if n <= 0:
        return {}
    return {k: v / n for k, v in cnt.items()}


def load_pairs():
    out = {}
    for ds, path in SOURCES.items():
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        out[ds] = df
    return out


def load_long(pairs):
    rows = []
    for ds, df in pairs.items():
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
                    "tk_class": classify_label(c, tk),
                    "outcome": map_outcome(c, t0, tk),
                    "coder_T0": clean(r.get("assigned_coder_T0", "")),
                    "coder_Tk": clean(r.get("assigned_coder_Tk", "")),
                    "item_id_T0": clean(r.get("item_id_T0", "")),
                    "item_id_Tk": clean(r.get("item_id_Tk", "")),
                    "n_turns_sheet": pd.to_numeric(r.get("n_turns_T0", r.get("n_turns", "")), errors="coerce"),
                })
    return pd.DataFrame(rows)


def primary(long, construct=None):
    ss = long[long.apply(lambda r: in_denominator("SPECIFIC_T0_ONLY", r.construct, r.T0_label), axis=1)]
    if construct:
        ss = ss[ss.construct == construct]
    return ss.copy()


def t4_k_body(text: str, k: int) -> str:
    words = re.findall(r"[A-Za-z']+|[\d.]+|[?!.]", str(text))
    kept = []
    for w in words:
        if re.fullmatch(r"[\d.]+", w):
            kept.append("[NUM]")
        elif w[:1].isupper() and w.lower() not in {"i", "i'm"} and len(w) > 2 and w.isalpha():
            kept.append("[NAME]")
        else:
            kept.append(w)
        if len(kept) >= k:
            break
    out = " ".join(kept)
    if len(words) > k:
        out += " [specific problem content omitted]"
    return out


def reconstruct_t4_k(t0_text: str, teacher_role: bool, k: int) -> str:
    t2 = reconstruct_level(t0_text, "T2", teacher_role)
    lines = []
    for role, body in parse_turns(t2):
        lines.append(f"{role}: {t4_k_body(body, k)}")
    return "\n".join(lines)


def reconstruct_t3_prefix_turns(t0_text: str, teacher_role: bool, m: int, mode="role_act") -> str:
    t3 = reconstruct_level(t0_text, "T3", teacher_role)
    turns = parse_turns(t3)[:m]
    if mode == "act":
        acts = []
        for _role, body in turns:
            mm = re.search(r"performs a ([a-z-]+) move", body)
            acts.append(mm.group(1) if mm else "unknown")
        return " ".join(acts)
    if mode == "role_act":
        toks = []
        for role, body in turns:
            mm = re.search(r"performs a ([a-z-]+) move", body)
            toks.append(f"{role}:{mm.group(1) if mm else 'unknown'}")
        return " ".join(toks)
    return "\n".join(f"{role}: {body}" for role, body in turns)


def collision_metrics(ids, strings):
    by = defaultdict(list)
    for i, s in zip(ids, strings):
        by[s].append(str(i))
    csizes = []
    unique = 0
    inset = 0
    tie = 0.0
    for i, s in zip(ids, strings):
        C = by[s]
        csz = len(C)
        csizes.append(csz)
        if str(i) in C:
            inset += 1
            tie += 1.0 / csz
            if csz == 1:
                unique += 1
    n = len(ids)
    arr = np.array(csizes, dtype=float)
    return {
        "n": n,
        "exact_unique_n": unique,
        "exact_unique_rate": unique / n if n else float("nan"),
        "n_collision_records": int((arr > 1).sum()),
        "prop_collision": float((arr > 1).mean()) if n else float("nan"),
        "mean_csize": float(arr.mean()) if n else float("nan"),
        "median_csize": float(np.median(arr)) if n else float("nan"),
        "max_csize": float(arr.max()) if n else float("nan"),
        "tie_aware_expected": tie / n if n else float("nan"),
        "frac_true_in_C": inset / n if n else float("nan"),
        "mean_log2_csize": float(np.mean(np.log2(arr))) if n else float("nan"),
        "n_distinct_strings": len(by),
        "n_collision_classes": sum(1 for v in by.values() if len(v) > 1),
        "csizes": csizes,
        "by_string": by,
    }


def write_md(path: Path, text: str):
    path.write_text(text.rstrip() + "\n")


def verify_inputs(pairs, long):
    rows = []
    for ds, path in SOURCES.items():
        df = pairs[ds]
        ep = ep_col(df)
        rows.append({
            "path": path.name,
            "purpose": "frozen paired T0/Tk codes",
            "row_count": int(len(df)),
            "id_fields": ep,
            "transformation_fields": "transform",
            "construct_fields": "KC/FU/MR/HS _CODE_T0/_CODE_Tk",
            "sha256": sha256(path),
            "status": "frozen/source",
            "unique_episode_ids": int(df[ep].nunique()),
            "dup_ids": int(df[ep].duplicated().sum()),
        })
    extra = [
        (QKEY, "QATD researcher key / assignment"),
        (TMKEY, "TalkMoves researcher key"),
        (BRKEY, "Bridge researcher key"),
        (C2_PATHS["A"], "QATD C2 coder A"),
        (C2_PATHS["B"], "QATD C2 coder B"),
        (SETP_PATHS["A"], "Bridge SET_P coder A"),
        (SETP_PATHS["B"], "Bridge SET_P coder B"),
    ]
    inventory = list(rows)
    for path, purpose in extra:
        inventory.append({
            "path": str(path),
            "purpose": purpose,
            "row_count": int(len(pd.read_csv(path))) if path.exists() else 0,
            "id_fields": "",
            "transformation_fields": "",
            "construct_fields": "",
            "sha256": sha256(path) if path.exists() else "MISSING",
            "status": "frozen/source" if path.exists() else "MISSING",
            "unique_episode_ids": "",
            "dup_ids": "",
        })
    inv = pd.DataFrame(inventory)
    inv.to_csv(OUT / "00_input_inventory.csv", index=False)

    checks = []
    fail = False
    for ds, df in pairs.items():
        ep = ep_col(df)
        dups = int(df[ep].duplicated().sum())
        n = len(df)
        expected_n = {"QATD": 250, "TalkMoves": 120, "Bridge": 48}[ds]
        ok = dups == 0 and n == expected_n
        fail |= not ok
        checks.append(f"- {ds}: n={n} (expected {expected_n}); duplicate IDs={dups}; unique T={sorted(df['transform'].unique().tolist())}")

    prim = primary(long)
    part_ok = True
    for (ds, t, c), g in prim.groupby(["dataset", "transformation", "construct"]):
        n = len(g)
        covered = int(g.outcome.isin(OUTCOMES4).sum())
        if covered != n:
            part_ok = False
            checks.append(f"- PARTITION FAIL {ds} {t} {c}: {covered}/{n} in 4-way taxonomy")
    fail |= not part_ok
    if part_ok:
        checks.append("- Four-way outcomes partition SPECIFIC_T0_ONLY in every dataset×T×construct cell.")

    ie_rows = []
    ie_fail = False
    for (ds, t, c), (ek, en) in EXPECTED_IE.items():
        g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == c)]
        k = int((g.outcome == "EVIDENCE_LOSS").sum())
        n = int(len(g))
        match = (k, n) == (ek, en)
        ie_fail |= not match
        ie_rows.append({"dataset": ds, "T": t, "construct": c, "k": k, "n": n, "expected": f"{ek}/{en}", "match": match})
    fail |= ie_fail
    ie_df = pd.DataFrame(ie_rows)
    ie_df.to_csv(OUT / "00_primary_ie_reproduction.csv", index=False)

    packs = {"QATD": load_qatd(), "TalkMoves": load_talkmoves(), "Bridge": load_bridge()}
    link_rows = []
    link_fail = False
    for ds, pack in packs.items():
        teacher = pack["teacher_role"]
        g_ids = [str(x) for x in pack["gallery_ids"]]
        g_txt = pack["gallery_txt"]
        qdf = pack["queries"].copy()
        qdf["episode_id"] = qdf.episode_id.astype(str)
        for t in ["T3", "T4"]:
            g_t = [reconstruct_level(x, t, teacher) for x in g_txt]
            sub = qdf[qdf.t_level == t]
            uniq = 0
            for qid, qtxt in zip(sub.episode_id, sub.text):
                hits = exact_candidates(qtxt, g_t, g_ids)
                if len(hits) == 1 and str(qid) in hits:
                    uniq += 1
            n = int(len(sub))
            exp = EXPECTED_UNIQUE.get((ds, t))
            match = exp == (uniq, n) if exp else True
            if exp and not match:
                link_fail = True
            link_rows.append({"dataset": ds, "T": t, "exact_unique": uniq, "n": n, "expected": str(exp), "match": match})
    fail |= link_fail
    pd.DataFrame(link_rows).to_csv(OUT / "00_linkage_reproduction.csv", index=False)

    tvd_rows = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for t in T_LEVELS:
            g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == "FU")]
            if g.empty:
                continue
            p0 = dist_from_counts(Counter(g.T0_label))
            pk = dist_from_counts(Counter(g.Tk_label))
            tvd_rows.append({"dataset": ds, "T": t, "construct": "FU", "n": int(len(g)), "tvd_explicit": tvd(p0, pk)})
    tvd_df = pd.DataFrame(tvd_rows)
    tvd_df.to_csv(OUT / "00_tvd_reproduction.csv", index=False)
    q3 = float(tvd_df[(tvd_df.dataset == "QATD") & (tvd_df["T"] == "T3")].tvd_explicit.iloc[0])
    q4 = float(tvd_df[(tvd_df.dataset == "QATD") & (tvd_df["T"] == "T4")].tvd_explicit.iloc[0])
    tvd_ok = abs(q3 - 0.50) < 1e-9 and abs(q4 - 0.564516129032258) < 1e-6
    if not tvd_ok:
        # allow reference rounding: .50 and .565
        tvd_ok = abs(q3 - 0.50) < 1e-6 and abs(q4 - 0.56452) < 5e-4
    fail |= not tvd_ok
    checks.append(f"- QATD FU TVD T3={q3:.6f} T4={q4:.6f} (targets .50 / .56452)")

    a = pd.read_csv(C2_PATHS["A"], dtype=str, keep_default_na=False)
    b = pd.read_csv(C2_PATHS["B"], dtype=str, keep_default_na=False)
    m = a.merge(b, on="item_id", suffixes=("_A", "_B"))
    c2_fu_exact = int((m.FU_CODE_A == m.FU_CODE_B).sum())
    c2_fu_spec_ie = int(((m.FU_CODE_A.isin(SPECIFIC["FU"])) & (m.FU_CODE_B == "IE")).sum())
    noise_ok = c2_fu_exact == 111 and c2_fu_spec_ie == 5 and len(m) == 120
    fail |= not noise_ok
    checks.append(f"- C2 FU exact {c2_fu_exact}/120; A-specific→B-IE {c2_fu_spec_ie} (targets 111, 5)")

    pa = pd.read_csv(SETP_PATHS["A"], dtype=str, keep_default_na=False)
    pb = pd.read_csv(SETP_PATHS["B"], dtype=str, keep_default_na=False)
    bm = pa.merge(pb, on="item_id", suffixes=("_A", "_B"))
    setp_fu = int((bm.FU_CODE_A == bm.FU_CODE_B).sum())
    setp_ok = setp_fu == 45 and len(bm) == 48
    fail |= not setp_ok
    checks.append(f"- SET_P FU exact {setp_fu}/48 (target 45)")

    verdict = "FAIL" if fail else "PASS"
    write_md(OUT / "00_integrity_report.md", f"""# Reproducibility and data-integrity audit

Generated: {datetime.now(timezone.utc).isoformat()}
Workspace: `analysis/deep_dive_final/`
Reference counts are used only as validation targets.

## Input map

See `00_input_inventory.csv`. Primary paired-code files:

- QATD `{SOURCES['QATD'].name}` n=250
- TalkMoves `{SOURCES['TalkMoves'].name}` n=120
- Bridge `{SOURCES['Bridge'].name}` n=48

Keys, C2, and SET_P sheets exist and were hashed.

## Checks

{chr(10).join(checks)}

IE reproduction: `00_primary_ie_reproduction.csv`
Linkage reproduction: `00_linkage_reproduction.csv`
FU TVD reproduction: `00_tvd_reproduction.csv`

## Verdict

`REPRODUCTION = {verdict}`
""")
    return {
        "verdict": verdict,
        "long": long,
        "prim": prim,
        "packs": packs,
        "ie_df": ie_df,
        "tvd_df": tvd_df,
        "fail": fail,
    }


def permute_het_p(labels, ie, n_perm=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    labs = np.asarray(labels)
    y = np.asarray(ie, dtype=int)
    cats = np.unique(labs)
    if len(cats) < 2 or y.size < 4:
        return float("nan"), float("nan")
    def stat(yy):
        rates = []
        for c in cats:
            m = labs == c
            rates.append(yy[m].mean() if m.any() else 0.0)
        return max(rates) - min(rates)
    obs = stat(y)
    ge = 0
    for _ in range(n_perm):
        yy = rng.permutation(y)
        if stat(yy) >= obs - 1e-15:
            ge += 1
    return obs, (ge + 1) / (n_perm + 1)


def selective_loss(prim):
    rows = []
    het = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for t in T_LEVELS:
            for c in PRIMARY_C:
                g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == c)]
                if g.empty:
                    continue
                cats = sorted(SPECIFIC[c])
                ie_by = []
                n_by = []
                for cat in cats:
                    ss = g[g.T0_label == cat]
                    n = int(len(ss))
                    n_by.append(n)
                    counts = {o: int((ss.outcome == o).sum()) for o in OUTCOMES4}
                    ie_by.append(counts["EVIDENCE_LOSS"])
                    p, lo, hi = wilson(counts["EVIDENCE_LOSS"], n) if n else (float("nan"),)*3
                    rows.append({
                        "dataset": ds, "transformation": t, "construct": c,
                        "T0_category": cat, "N": n,
                        "preserved_n": counts["PRESERVED"],
                        "preserved_rate": counts["PRESERVED"] / n if n else float("nan"),
                        "ie_n": counts["EVIDENCE_LOSS"],
                        "ie_rate": p, "ie_wilson_lo": lo, "ie_wilson_hi": hi,
                        "distortion_n": counts["DISTORTION"],
                        "distortion_rate": counts["DISTORTION"] / n if n else float("nan"),
                        "specific_to_na_n": counts["SPECIFIC_TO_NA"],
                        "specific_to_na_rate": counts["SPECIFIC_TO_NA"] / n if n else float("nan"),
                    })
                if sum(n_by) >= 8 and sum(x > 0 for x in n_by) >= 2:
                    spread, pval = permute_het_p(g.T0_label.to_numpy(), (g.outcome == "EVIDENCE_LOSS").to_numpy())
                    # Fisher on max vs min category if both n>=1
                    het.append({
                        "dataset": ds, "transformation": t, "construct": c,
                        "n": int(len(g)), "rate_spread": spread,
                        "permutation_p_spread": pval,
                        "inference": "exploratory permutation of IE labels within cell",
                    })
    df = pd.DataFrame(rows)
    hdf = pd.DataFrame(het)
    df.to_csv(OUT / "01_construct_selective_loss.csv", index=False)
    hdf.to_csv(OUT / "01_construct_selective_loss_heterogeneity.csv", index=False)

    # heatmap-like csv for FU T3/T4
    heat = df[(df.construct == "FU") & (df.transformation.isin(["T3", "T4"]))]
    heat.to_csv(OUT / "01_fu_t3t4_heatmap_source.csv", index=False)

    lines = ["# Construct-selective evidence loss", "",
             "Primary denominator: `SPECIFIC_T0_ONLY`. Taxonomy unchanged.",
             "Heterogeneity tests are exploratory permutations of the IE indicator within dataset×T×construct.",
             "", "## Headline FU T3/T4 by T0 category", ""]
    focus = df[(df.construct == "FU") & (df.transformation.isin(["T3", "T4"]))]
    for _, r in focus.iterrows():
        if r.N == 0:
            continue
        lines.append(
            f"- {r.dataset} {r.transformation} {r.T0_category}: IE {int(r.ie_n)}/{int(r.N)} = {r.ie_rate:.3f} "
            f"[{r.ie_wilson_lo:.3f},{r.ie_wilson_hi:.3f}]; Dist {int(r.distortion_n)}; Pres {int(r.preserved_n)}"
        )
    lines += ["", "## Heterogeneity (exploratory)", ""]
    for _, r in hdf.iterrows():
        if r.construct != "FU":
            continue
        lines.append(f"- {r.dataset} {r.transformation} {r.construct}: rate spread={r.rate_spread:.3f}, perm p={r.permutation_p_spread:.4f}")
    # interpretation later in synthesis; here describe pattern
    write_md(OUT / "01_construct_selective_loss.md", "\n".join(lines))
    return df, hdf


def distribution_drift(prim):
    rng = np.random.default_rng(SEED)
    rows = []
    summaries = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for c in PRIMARY_C:
            cats = sorted(SPECIFIC[c])
            for t in T_LEVELS:
                g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == c)]
                if g.empty:
                    continue
                n = len(g)
                t0_cnt = Counter(g.T0_label)
                # complete-case: Tk specific only
                cc = g[g.Tk_label.isin(SPECIFIC[c])]
                tk_cc = Counter(cc.Tk_label)
                # explicit: Tk as observed including IE/NA
                tk_all = Counter(g.Tk_label)
                p0 = dist_from_counts(t0_cnt)
                pcc = dist_from_counts(tk_cc)
                pex = dist_from_counts(tk_all)
                tvd_cc = tvd(p0, {k: pcc.get(k, 0.0) for k in cats})
                tvd_ex = tvd(p0, pex)
                js_cc = js_div(p0, {k: pcc.get(k, 0.0) for k in cats}) if cc.shape[0] else float("nan")
                modal_t0 = t0_cnt.most_common(1)[0][0] if t0_cnt else ""
                modal_cc = tk_cc.most_common(1)[0][0] if tk_cc else ""
                # bootstrap prevalence shifts for each original category
                shifts = {}
                if n >= 8:
                    boot_cc = {cat: [] for cat in cats}
                    for _ in range(400):
                        idx = rng.integers(0, n, n)
                        gb = g.iloc[idx]
                        ccb = gb[gb.Tk_label.isin(SPECIFIC[c])]
                        p0b = dist_from_counts(Counter(gb.T0_label))
                        pccb = dist_from_counts(Counter(ccb.Tk_label))
                        for cat in cats:
                            boot_cc[cat].append(pccb.get(cat, 0.0) - p0b.get(cat, 0.0))
                    for cat in cats:
                        arr = np.array(boot_cc[cat])
                        shifts[cat] = (float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975)))
                for cat in cats + ["IE", "NA"]:
                    t0n = int(t0_cnt.get(cat, 0))
                    ccn = int(tk_cc.get(cat, 0))
                    exn = int(tk_all.get(cat, 0))
                    t0p = t0n / n
                    ccp = ccn / len(cc) if len(cc) else float("nan")
                    exp = exn / n
                    lo, hi = shifts.get(cat, (float("nan"), float("nan")))
                    rows.append({
                        "dataset": ds, "transformation": t, "construct": c, "category": cat,
                        "N_primary": n, "N_complete_case": int(len(cc)),
                        "t0_n": t0n, "t0_prev": t0p,
                        "cc_n": ccn, "cc_prev": ccp,
                        "abs_cc_shift": (ccp - t0p) if not math.isnan(ccp) else float("nan"),
                        "cc_shift_lo": lo, "cc_shift_hi": hi,
                        "explicit_n": exn, "explicit_prev": exp,
                        "tvd_complete_case": tvd_cc, "tvd_explicit": tvd_ex,
                        "js_complete_case": js_cc,
                        "modal_T0": modal_t0, "modal_complete_case": modal_cc,
                        "modal_changed": modal_t0 != modal_cc and bool(modal_cc),
                    })
                summaries.append({
                    "dataset": ds, "transformation": t, "construct": c,
                    "N": n, "N_cc": int(len(cc)),
                    "tvd_cc": tvd_cc, "tvd_ex": tvd_ex, "js_cc": js_cc,
                    "modal_T0": modal_t0, "modal_cc": modal_cc,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "02_downstream_distribution_drift.csv", index=False)
    sdf = pd.DataFrame(summaries)
    sdf.to_csv(OUT / "02_downstream_distribution_summary.csv", index=False)
    lines = ["# Downstream distributional drift", "",
             "Complete-case = Tk specific labels only (IE excluded, as a downstream analyst dropping uncodable rows would).",
             "Explicit-loss = Tk including IE/NA. TVD/JS vs T0 specific-state distribution on the primary denominator.",
             "", "## FU complete-case TVD and modal change", ""]
    for _, r in sdf[(sdf.construct == "FU")].iterrows():
        lines.append(
            f"- {r.dataset} {r.transformation}: N={int(r.N)} N_cc={int(r.N_cc)}; "
            f"TVD_cc={r.tvd_cc:.3f}; TVD_ex={r.tvd_ex:.3f}; modal {r.modal_T0}→{r.modal_cc}"
        )
    write_md(OUT / "02_downstream_distribution_drift.md", "\n".join(lines))
    return df, sdf


def composition_adjustment(prim, packs):
    qkey = pd.read_csv(QKEY, dtype=str, keep_default_na=False)
    t0k = qkey[qkey.t_level == "T0"].copy()
    t0k["episode_id"] = t0k.intervention_id.astype(str)
    t0_map = packs["QATD"]["t0_map"]
    g = prim[(prim.dataset == "QATD") & (prim.construct == "FU")].copy()
    g["episode_id"] = g.episode_id.astype(str)
    g = g.merge(t0k[["episode_id", "flag_FU_OPP", "flag_KC_GEN", "n_turns"]], on="episode_id", how="left")
    g["n_tokens"] = g.episode_id.map(lambda i: len(word_tokens(t0_map.get(str(i), ""))))
    g["n_turns"] = pd.to_numeric(g.n_turns, errors="coerce")
    g["ie"] = (g.outcome == "EVIDENCE_LOSS").astype(int)
    g["flag_FU_OPP"] = pd.to_numeric(g.flag_FU_OPP, errors="coerce").fillna(0)
    g["log_tokens"] = np.log1p(g.n_tokens.astype(float))
    # available pre-T variables documented
    avail = {
        "T0_label": True,
        "n_tokens_from_T0_text": True,
        "n_turns_from_key": True,
        "flag_FU_OPP": True,
        "coder_T0": True,
        "flag_KC_GEN": True,
        "antecedent_length": "computed later in the evidence-dependency step, not used here as primary adjuster to keep set small",
    }

    crude = []
    for t in T_LEVELS:
        ss = g[g.transformation == t]
        k, n = int(ss.ie.sum()), int(len(ss))
        p, lo, hi = wilson(k, n)
        crude.append({"T": t, "k": k, "n": n, "rate": p, "lo": lo, "hi": hi})
    crude_df = pd.DataFrame(crude)
    t1 = crude_df[crude_df["T"] == "T1"].iloc[0]
    rd_rows = []
    for t in ["T3", "T4"]:
        ss = crude_df[crude_df["T"] == t].iloc[0]
        rd, lo, hi = ac_rd(ss.k, ss.n, t1.k, t1.n)
        rd_rows.append({"contrast": f"{t}-T1", "crude_rd": rd, "crude_lo": lo, "crude_hi": hi})

    def design_matrix(df, t_col="transformation"):
        X = pd.DataFrame({
            "T2": (df[t_col] == "T2").astype(int).to_numpy(),
            "T3": (df[t_col] == "T3").astype(int).to_numpy(),
            "T4": (df[t_col] == "T4").astype(int).to_numpy(),
            "log_tokens": df.log_tokens.to_numpy(),
            "n_turns": df.n_turns.fillna(df.n_turns.median()).to_numpy(),
        })
        for cat in ["FU1", "FU2", "FU3"]:
            X[f"t0_{cat}"] = (df.T0_label == cat).astype(int).to_numpy()
        return X

    def design_ext(df, t_col="transformation"):
        X = design_matrix(df, t_col)
        X["fu_opp"] = df.flag_FU_OPP.to_numpy()
        X["coderB"] = (df.coder_T0 == "coderB").astype(int).to_numpy()
        return X

    def fit_std(df, Xfun, n_boot=400):
        y = df.ie.to_numpy()
        X = Xfun(df)
        clf = LogisticRegression(penalty="l2", C=8.0, solver="lbfgs", max_iter=4000)
        clf.fit(X.to_numpy(), y)
        std = {}
        for t in T_LEVELS:
            dft = df.copy()
            dft["transformation"] = t
            Xt = Xfun(dft)
            std[t] = float(clf.predict_proba(Xt.to_numpy())[:, 1].mean())
        rng = np.random.default_rng(SEED)
        boots = {t: [] for t in T_LEVELS}
        n = len(df)
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            db = df.iloc[idx]
            if db.ie.nunique() < 2:
                continue
            try:
                cb = LogisticRegression(penalty="l2", C=8.0, solver="lbfgs", max_iter=4000)
                cb.fit(Xfun(db).to_numpy(), db.ie.to_numpy())
                for t in T_LEVELS:
                    dft = db.copy()
                    dft["transformation"] = t
                    boots[t].append(float(cb.predict_proba(Xfun(dft).to_numpy())[:, 1].mean()))
            except Exception:
                continue
        ci = {t: (float(np.quantile(boots[t], 0.025)), float(np.quantile(boots[t], 0.975))) if boots[t] else (float("nan"), float("nan")) for t in T_LEVELS}
        return std, ci

    std_min, ci_min = fit_std(g, design_matrix)
    std_ext, ci_ext = fit_std(g, design_ext)

    out_rows = []
    for t in T_LEVELS:
        cr = crude_df[crude_df["T"] == t].iloc[0]
        out_rows.append({
            "T": t, "crude_k": cr.k, "crude_n": cr.n, "crude_rate": cr.rate,
            "crude_lo": cr.lo, "crude_hi": cr.hi,
            "std_min_rate": std_min[t], "std_min_lo": ci_min[t][0], "std_min_hi": ci_min[t][1],
            "std_ext_rate": std_ext[t], "std_ext_lo": ci_ext[t][0], "std_ext_hi": ci_ext[t][1],
        })
    out = pd.DataFrame(out_rows)
    for t in ["T3", "T4"]:
        cr = ac_rd(int(out.loc[out["T"] == t, "crude_k"].iloc[0]), int(out.loc[out["T"] == t, "crude_n"].iloc[0]),
                   int(out.loc[out["T"] == "T1", "crude_k"].iloc[0]), int(out.loc[out["T"] == "T1", "crude_n"].iloc[0]))
        out.loc[out["T"] == t, "crude_rd_vs_T1"] = cr[0]
        out.loc[out["T"] == t, "crude_rd_lo"] = cr[1]
        out.loc[out["T"] == t, "crude_rd_hi"] = cr[2]
        out.loc[out["T"] == t, "std_min_rd_vs_T1"] = std_min[t] - std_min["T1"]
        out.loc[out["T"] == t, "std_ext_rd_vs_T1"] = std_ext[t] - std_ext["T1"]
    out.to_csv(OUT / "03_qatd_composition_adjustment.csv", index=False)
    write_md(OUT / "03_qatd_composition_adjustment.md", f"""# QATD composition-standardized association

This is **not** a causal treatment-effect estimate. QATD T assignment is a sorted-ID cycle.

## Pre-transformation variables actually available

{json.dumps(avail, indent=2)}

Minimal adjustment: T0 FU category + log original token count + turn count.
Extended: adds `flag_FU_OPP` and T0 coder stratum.

Estimator: L2-penalized logistic (C=8) with episode bootstrap (400) of standardized mean predicted IE risk under a common observed covariate distribution.

## Crude vs standardized FU IE risk

{out.to_string(index=False)}

Interpretation language required: composition-standardized association.
""")
    return out


def sufficiency_curves(packs):
    rows_t4 = []
    rows_t3 = []
    rec_rows = []
    collision_desc = []
    for ds, pack in packs.items():
        teacher = pack["teacher_role"]
        g_ids = [str(x) for x in pack["gallery_ids"]]
        g_txt = pack["gallery_txt"]
        qdf = pack["queries"].copy()
        qdf["episode_id"] = qdf.episode_id.astype(str)
        # T4 k-curves on full gallery
        min_k = {}
        k8_chk = [reconstruct_t4_k(x, teacher, 8) for x in g_txt]
        frozen_t4 = [reconstruct_level(x, "T4", teacher) for x in g_txt]
        n_mismatch = sum(a != b for a, b in zip(k8_chk, frozen_t4))
        if n_mismatch:
            raise RuntimeError(f"{ds}: reconstruct_t4_k(k=8) mismatches frozen T4 on {n_mismatch}/{len(g_txt)} records")
        for k in range(1, 9):
            strings = k8_chk if k == 8 else [reconstruct_t4_k(x, teacher, k) for x in g_txt]
            met = collision_metrics(g_ids, strings)
            rows_t4.append({"dataset": ds, "scope": "full_gallery", "k": k, **{kk: vv for kk, vv in met.items() if kk not in {"csizes", "by_string"}}})
            by = met["by_string"]
            for i, s in zip(g_ids, strings):
                if len(by[s]) == 1 and i not in min_k:
                    min_k[i] = k
        for i in g_ids:
            rec_rows.append({
                "dataset": ds, "episode_id": i, "kind": "T4_prefix",
                "min_k_unique": min_k.get(i, ">8"),
                "censored": i not in min_k,
            })
        # confirmatory T4 queries at each k
        sub4 = qdf[qdf.t_level == "T4"]
        for k in range(1, 9):
            g_s = [reconstruct_t4_k(x, teacher, k) for x in g_txt]
            q_s = [reconstruct_t4_k(pack["t0_map"][qid], teacher, k) for qid in sub4.episode_id]
            met = collision_metrics(sub4.episode_id.tolist(), q_s)
            # candidate size vs full gallery
            by = defaultdict(list)
            for gid, gs in zip(g_ids, g_s):
                by[gs].append(gid)
            cs = [len(by[s]) for s in q_s]
            inset = sum(int(qid in by[s]) for qid, s in zip(sub4.episode_id, q_s))
            uniq = sum(int(len(by[s]) == 1 and qid in by[s]) for qid, s in zip(sub4.episode_id, q_s))
            arr = np.array(cs, dtype=float)
            rows_t4.append({
                "dataset": ds, "scope": "confirmatory_T4", "k": k,
                "n": int(len(sub4)), "exact_unique_n": uniq,
                "exact_unique_rate": uniq / len(sub4),
                "n_collision_records": int((arr > 1).sum()),
                "prop_collision": float((arr > 1).mean()),
                "mean_csize": float(arr.mean()),
                "median_csize": float(np.median(arr)),
                "max_csize": float(arr.max()),
                "tie_aware_expected": float(np.mean(1.0 / arr)),
                "frac_true_in_C": inset / len(sub4),
                "mean_log2_csize": float(np.mean(np.log2(arr))),
                "n_distinct_strings": "",
                "n_collision_classes": "",
            })

        # T3 m-turn curves
        turn_ns = [len(parse_turns(x)) for x in g_txt]
        max_m = max(turn_ns)
        curve_ms = list(range(1, min(12, max_m) + 1))
        if max_m not in curve_ms:
            curve_ms.append(max_m)
        for mode in ["full_text", "act", "role_act"]:
            min_m = {}
            for m in curve_ms:
                strings = [reconstruct_t3_prefix_turns(x, teacher, m, mode if mode != "full_text" else "full_text") for x in g_txt]
                if mode == "full_text":
                    strings = []
                    for x in g_txt:
                        t3 = reconstruct_level(x, "T3", teacher)
                        turns = parse_turns(t3)[:m]
                        strings.append("\n".join(f"{r}: {b}" for r, b in turns))
                met = collision_metrics(g_ids, strings)
                rows_t3.append({
                    "dataset": ds, "scope": "full_gallery", "mode": mode, "m_turns": m,
                    **{kk: vv for kk, vv in met.items() if kk not in {"csizes", "by_string"}},
                })
                by = met["by_string"]
                for i, s in zip(g_ids, strings):
                    if len(by[s]) == 1 and (ds, mode, i) not in min_m:
                        min_m[(ds, mode, i)] = m
            for i in g_ids:
                key = (ds, mode, i)
                rec_rows.append({
                    "dataset": ds, "episode_id": i, "kind": f"T3_{mode}",
                    "min_k_unique": min_m.get(key, f">{max_m}"),
                    "censored": key not in min_m,
                })
        # confirmatory T3 full-sequence collision classes (role×act)
        sub3 = qdf[qdf.t_level == "T3"]
        g_s = [reconstruct_t3_prefix_turns(x, teacher, 99, "role_act") for x in g_txt]
        by = defaultdict(list)
        for gid, gs in zip(g_ids, g_s):
            by[gs].append(gid)
        classes = sorted(by.items(), key=lambda kv: -len(kv[1]))
        for seq, members in classes[:8]:
            collision_desc.append({
                "dataset": ds, "n_in_class": len(members),
                "role_act_sequence": seq,
                "example_ids_redacted": "n=" + str(len(members)),
            })

    t4 = pd.DataFrame(rows_t4)
    t3 = pd.DataFrame(rows_t3)
    rec = pd.DataFrame(rec_rows)
    t4.to_csv(OUT / "04_t4_prefix_sufficiency.csv", index=False)
    t3.to_csv(OUT / "04_t3_sequence_sufficiency.csv", index=False)
    rec.to_csv(OUT / "04_record_min_thresholds.csv", index=False)
    pd.DataFrame(collision_desc).to_csv(OUT / "04_t3_collision_classes_descriptive.csv", index=False)

    # diagnostic curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for ds in ["QATD", "TalkMoves", "Bridge"]:
            s = t4[(t4.dataset == ds) & (t4.scope == "full_gallery")]
            ax[0].plot(s.k, s.exact_unique_rate, marker="o", label=ds)
            s3 = t3[(t3.dataset == ds) & (t3.scope == "full_gallery") & (t3["mode"] == "role_act")]
            ax[1].plot(s3.m_turns, s3.exact_unique_rate, marker="o", label=ds)
        ax[0].set_xlabel("T4 prefix k"); ax[0].set_ylabel("exact unique rate"); ax[0].legend(); ax[0].set_ylim(-0.05, 1.05)
        ax[1].set_xlabel("T3 first m turns"); ax[1].set_ylabel("exact unique rate"); ax[1].legend(); ax[1].set_ylim(-0.05, 1.05)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / "04_sufficiency_curves.png", dpi=140)
        plt.close(fig)
    except Exception as e:
        (OUT / "figures" / "04_curve_error.txt").write_text(str(e))

    lines = ["# Information-sufficiency curves", "",
             "T4 uses the frozen T2→token-map→first-k rule (`transforms.t4_rewrite` with variable k).",
             "T3 prefixes use the frozen `reconstruct_level(..., 'T3')` then first m turns.",
             "", "## T4 confirmatory unique-link by k", ""]
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        s = t4[(t4.dataset == ds) & (t4.scope == "confirmatory_T4")]
        pts = ", ".join(f"k={int(r.k)}:{r.exact_unique_rate:.2f}" for _, r in s.iterrows())
        lines.append(f"- {ds}: {pts}")
    lines += ["", "## T3 full-gallery role×act unique-link at m=1..4 (or max)", ""]
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        s = t3[(t3.dataset == ds) & (t3.scope == "full_gallery") & (t3["mode"] == "role_act") & (t3.m_turns <= 4)]
        pts = ", ".join(f"m={int(r.m_turns)}:{r.exact_unique_rate:.2f} (max|C|={r.max_csize:.0f})" for _, r in s.iterrows())
        lines.append(f"- {ds}: {pts}")
    write_md(OUT / "04_information_sufficiency.md", "\n".join(lines))
    return t4, t3, rec


def joint_thresholds(prim, rec, packs):
    rec_t4 = rec[rec.kind == "T4_prefix"].copy()
    rec_t4["min_num"] = rec_t4.min_k_unique.map(lambda x: 9 if str(x) == ">8" else int(x))
    rec_t3 = rec[rec.kind == "T3_role_act"].copy()

    def min_num_t3(x):
        if isinstance(x, str) and x.startswith(">"):
            return int(x[1:]) + 1
        return int(x)

    rec_t3["min_num"] = rec_t3.min_k_unique.map(min_num_t3)
    rows = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for c in ["FU", "KC", "MR"]:
            for t, recx, lab in [("T4", rec_t4, "min_prefix_k"), ("T3", rec_t3, "min_t3_turns")]:
                g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == c)]
                if g.empty:
                    continue
                m = g.merge(recx[["episode_id", "min_k_unique", "min_num", "censored"]], on="episode_id", how="left")
                for outc in ["PRESERVED", "EVIDENCE_LOSS", "DISTORTION"]:
                    ss = m[m.outcome == outc]
                    if ss.empty:
                        continue
                    rows.append({
                        "dataset": ds, "transformation": t, "construct": c, "outcome": outc,
                        "threshold": lab, "n": int(len(ss)),
                        "median_min": float(ss.min_num.median()),
                        "mean_min": float(ss.min_num.mean()),
                        "p25": float(ss.min_num.quantile(0.25)),
                        "p75": float(ss.min_num.quantile(0.75)),
                        "prop_unique_by_3": float((ss.min_num <= 3).mean()) if t == "T4" else float((ss.min_num <= 3).mean()),
                        "prop_censored": float(ss.censored.mean()),
                    })
                ie = m[m.outcome == "EVIDENCE_LOSS"].min_num.dropna()
                pr = m[m.outcome == "PRESERVED"].min_num.dropna()
                if len(ie) >= 4 and len(pr) >= 4:
                    try:
                        u, p = mannwhitneyu(ie, pr, alternative="two-sided")
                    except Exception:
                        u, p = float("nan"), float("nan")
                    cles = float(ie.mean() - pr.mean())
                    rows.append({
                        "dataset": ds, "transformation": t, "construct": c, "outcome": "IE_vs_PRESERVED",
                        "threshold": lab, "n": int(len(ie) + len(pr)),
                        "median_min": float("nan"), "mean_min": cles,
                        "p25": float(ie.median()), "p75": float(pr.median()),
                        "prop_unique_by_3": float("nan"), "prop_censored": float("nan"),
                        "mwu_U": float(u), "mwu_p": float(p),
                        "mean_diff_IE_minus_PRES": cles,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "05_joint_threshold_analysis.csv", index=False)
    lines = ["# Case-level join of observability and sufficiency", "",
             "Compares MIN_PREFIX_K / MIN_T3_TURNS across PRESERVED vs EVIDENCE_LOSS.",
             "Mann–Whitney is exploratory. Ceiling unique-link makes T4 k=8 uninformative; the threshold distribution is the test.",
             ""]
    for _, r in df[df.outcome == "IE_vs_PRESERVED"].iterrows():
        lines.append(
            f"- {r.dataset} {r.transformation} {r.construct}: mean(IE−PRES)={r.mean_diff_IE_minus_PRES:.3f}; "
            f"MWU p={r.get('mwu_p', float('nan')):.3f}; n={int(r.n)}"
        )
    write_md(OUT / "05_joint_threshold_analysis.md", "\n".join(lines))
    return df


def structural_fu_features(t0_text: str, teacher_role: bool):
    turns = parse_turns(t0_text)
    if not turns:
        return None
    inst = {"TUTOR", "TEACHER"}
    # last learner turn as proxy target
    last_learn = None
    for i, (role, body) in enumerate(turns):
        if role == "STUDENT":
            last_learn = i
    if last_learn is None:
        last_learn = len(turns) - 1
    last_inst = None
    for i in range(last_learn - 1, -1, -1):
        if turns[i][0] in inst:
            last_inst = i
            break
    target = turns[last_learn][1]
    ante = turns[last_inst][1] if last_inst is not None else ""
    gap = (last_learn - last_inst - 1) if last_inst is not None else float("nan")
    t4_target = t4_rewrite(target)
    omitted = "[specific problem content omitted]" in t4_target
    t3_target = t3_abstract(target, False)
    return {
        "n_turns": len(turns),
        "n_inst_before_target": sum(1 for i, (r, _) in enumerate(turns) if i < last_learn and r in inst),
        "scaffold_distance_turns": gap,
        "target_token_n": len(tokenize(target)),
        "antecedent_token_n": len(tokenize(ante)) if ante else 0,
        "target_exceeds_t4_prefix": int(omitted),
        "target_t3_act": re.search(r"performs a ([a-z-]+) move", t3_target).group(1) if re.search(r"performs a ([a-z-]+) move", t3_target) else "",
    }


def evidence_dependency(prim, packs):
    rows = []
    avail = True
    for ds, pack in packs.items():
        t0_map = pack["t0_map"]
        teacher = pack["teacher_role"]
        for t in ["T3", "T4"]:
            g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == "FU")]
            for _, r in g.iterrows():
                feat = structural_fu_features(t0_map.get(str(r.episode_id), ""), teacher)
                if feat is None:
                    avail = False
                    continue
                rows.append({
                    "dataset": ds, "transformation": t, "episode_id": r.episode_id,
                    "outcome": r.outcome, "ie": int(r.outcome == "EVIDENCE_LOSS"),
                    "T0_label": r.T0_label, **feat,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "06_evidence_dependency_caselevel.csv", index=False)
    summ = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for t in ["T3", "T4"]:
            ss = df[(df.dataset == ds) & (df.transformation == t)]
            if ss.empty:
                continue
            for col in ["scaffold_distance_turns", "target_token_n", "antecedent_token_n", "n_inst_before_target", "target_exceeds_t4_prefix"]:
                ie = ss.loc[ss.ie == 1, col].dropna()
                pr = ss.loc[ss.ie == 0, col].dropna()
                if ie.empty or pr.empty:
                    continue
                md = float(ie.mean() - pr.mean())
                try:
                    _, p = mannwhitneyu(ie, pr, alternative="two-sided")
                except Exception:
                    p = float("nan")
                summ.append({
                    "dataset": ds, "transformation": t, "descriptor": col,
                    "ie_mean": float(ie.mean()), "other_mean": float(pr.mean()),
                    "mean_diff": md, "mwu_p": float(p),
                    "n_ie": int(len(ie)), "n_other": int(len(pr)),
                })
    sdf = pd.DataFrame(summ)
    sdf.to_csv(OUT / "06_evidence_dependency.csv", index=False)
    note = "DIRECT structural descriptors computed from frozen T0 displayed text (no new human labels)."
    if not avail:
        note = "DIRECT EVIDENCE-DEPENDENCY TEST NOT SUPPORTED BY CURRENT ARTIFACTS"
    write_md(OUT / "06_evidence_dependency.md", f"""# Evidence-dependency analysis

{note}

Descriptors (deterministic from T0 text):
- turns between most recent tutor/teacher turn and last student turn
- target-turn token count
- antecedent token count
- count of instructional turns before the target
- whether the target turn exceeds the T4 eight-token prefix (omit-marker)

These are structural proxies for codebook evidence requirements, not a new annotation scheme.

## FU T3/T4 IE vs other, mean differences

{sdf.to_string(index=False) if not sdf.empty else 'no rows'}
""")
    return df, sdf


def distortion_transitions(prim):
    rows = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for c in PRIMARY_C:
            cats = sorted(SPECIFIC[c])
            for t in T_LEVELS:
                g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == c)]
                n = len(g)
                if n == 0:
                    continue
                for o in OUTCOMES4:
                    k = int((g.outcome == o).sum())
                    p, lo, hi = wilson(k, n)
                    rows.append({
                        "kind": "outcome_share", "dataset": ds, "transformation": t, "construct": c,
                        "T0": "", "Tk": o, "n": n, "k": k, "rate": p, "lo": lo, "hi": hi,
                    })
                d = g[g.outcome == "DISTORTION"]
                for a in cats:
                    for b in cats:
                        if a == b:
                            continue
                        k = int(((d.T0_label == a) & (d.Tk_label == b)).sum())
                        rows.append({
                            "kind": "distortion_transition", "dataset": ds, "transformation": t, "construct": c,
                            "T0": a, "Tk": b, "n": int(len(d)), "k": k,
                            "rate": k / len(d) if len(d) else float("nan"),
                            "lo": "", "hi": "",
                        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "07_distortion_transitions.csv", index=False)
    lines = ["# Distortion is not the same as evidence loss", "",
             "Outcome shares and T0→Tk transitions among DISTORTION cases only.",
             "Codebook categories treated as nominal unless a directional count is merely descriptive.",
             "", "## Distortion / IE / preserved shares (FU)", ""]
    for _, r in df[(df.kind == "outcome_share") & (df.construct == "FU")].iterrows():
        lines.append(f"- {r.dataset} {r.transformation} {r.Tk}: {int(r.k)}/{int(r.n)} = {r.rate:.3f}")
    write_md(OUT / "07_distortion_transitions.md", "\n".join(lines))
    return df


def coder_noise_benchmark(prim):
    rows = []
    # C2 / SET_P already used in the input checks; rebuild same taxonomy
    a = pd.read_csv(C2_PATHS["A"], dtype=str, keep_default_na=False)
    b = pd.read_csv(C2_PATHS["B"], dtype=str, keep_default_na=False)
    m = a.merge(b, on="item_id", suffixes=("_A", "_B"))
    pa = pd.read_csv(SETP_PATHS["A"], dtype=str, keep_default_na=False)
    pb = pd.read_csv(SETP_PATHS["B"], dtype=str, keep_default_na=False)
    bm = pa.merge(pb, on="item_id", suffixes=("_A", "_B"))

    def pair_tax(df, c, src, ds):
        x, y = df[f"{c}_CODE_A"], df[f"{c}_CODE_B"]
        n = len(df)
        exact = int((x == y).sum())
        spec_ie = int((x.isin(SPECIFIC[c]) & (y == "IE")).sum())
        ie_spec = int(((x == "IE") & y.isin(SPECIFIC[c])).sum())
        spec_diff = int((x.isin(SPECIFIC[c]) & y.isin(SPECIFIC[c]) & (x != y)).sum())
        spec_na = int((x.isin(SPECIFIC[c]) & (y == "NA")).sum())
        p, lo, hi = wilson(spec_ie, n)
        rows.append({
            "source": src, "dataset": ds, "construct": c, "n": n,
            "exact_agree_n": exact, "exact_agree_rate": exact / n,
            "A_specific_B_IE_n": spec_ie, "A_specific_B_IE_rate": p,
            "A_specific_B_IE_lo": lo, "A_specific_B_IE_hi": hi,
            "B_specific_A_IE_n": ie_spec,
            "specific_disagreement_n": spec_diff,
            "specific_to_NA_n": spec_na,
        })

    for c in PRIMARY_C:
        pair_tax(m, c, "QATD_C2", "QATD")
        pair_tax(bm, c, "Bridge_SET_P", "Bridge")

    # transformation rates on primary denom for comparison
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for t in T_LEVELS:
            for c in PRIMARY_C:
                g = prim[(prim.dataset == ds) & (prim.transformation == t) & (prim.construct == c)]
                n = len(g)
                if n == 0:
                    continue
                k = int((g.outcome == "EVIDENCE_LOSS").sum())
                p, lo, hi = wilson(k, n)
                bench = None
                if ds == "QATD":
                    br = [r for r in rows if r["source"] == "QATD_C2" and r["construct"] == c][0]
                    bench = br["A_specific_B_IE_rate"]
                elif ds == "Bridge":
                    br = [r for r in rows if r["source"] == "Bridge_SET_P" and r["construct"] == c][0]
                    bench = br["A_specific_B_IE_rate"]
                ratio = p / bench if bench not in (None, 0) else float("nan")
                if bench is None:
                    band = "NO_BENCHMARK"
                elif p <= bench * 1.5 + 0.02:
                    band = "WITHIN_OR_NEAR_FLOOR"
                elif p <= bench * 4 + 0.05:
                    band = "MODERATELY_ABOVE"
                else:
                    band = "FAR_OUTSIDE"
                rows.append({
                    "source": f"{ds}_{t}", "dataset": ds, "construct": c, "n": n,
                    "exact_agree_n": int((g.outcome == "PRESERVED").sum()),
                    "exact_agree_rate": float((g.outcome == "PRESERVED").mean()),
                    "A_specific_B_IE_n": k, "A_specific_B_IE_rate": p,
                    "A_specific_B_IE_lo": lo, "A_specific_B_IE_hi": hi,
                    "benchmark_spec_ie": bench, "ratio_to_benchmark": ratio, "band": band,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "08_coder_noise_benchmark.csv", index=False)
    write_md(OUT / "08_coder_noise_benchmark.md", f"""# Coder-noise measurement floor

T0–T0 sheets only: QATD C2 (n=120) and Bridge SET_P (n=48). TalkMoves has no benchmark.

Rates are **not** subtracted. Bands compare T-associated IE magnitude to the T0–T0 specific→IE rate.

{df[df.source.str.contains('C2|SET_P|T3|T4')].to_string(index=False)}
""")
    return df


def main():
    (OUT / "run_versions.json").write_text(
        json.dumps(
            {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "seed": SEED}, indent=2
        )
    )
    pairs = load_pairs()
    long = load_long(pairs)
    print("integrity and reproduction checks ...", flush=True)
    g0 = verify_inputs(pairs, long)
    if g0["fail"]:
        raise SystemExit("Reproduction check failed; see 00_integrity_report.md")
    prim, packs = g0["prim"], g0["packs"]
    for label, fn in (
        ("construct-selective evidence loss", lambda: selective_loss(prim)),
        ("downstream distribution drift", lambda: distribution_drift(prim)),
        ("QATD composition adjustment", lambda: composition_adjustment(prim, packs)),
    ):
        print(label, "...", flush=True)
        fn()
    print("information sufficiency ...", flush=True)
    _, _, rec = sufficiency_curves(packs)
    print("case-level joint thresholds ...", flush=True)
    joint_thresholds(prim, rec, packs)
    print("evidence dependency ...", flush=True)
    evidence_dependency(prim, packs)
    print("distortion transitions ...", flush=True)
    distortion_transitions(prim)
    print("coder-noise benchmark ...", flush=True)
    coder_noise_benchmark(prim)
    print("deep-dive results written to", OUT)


if __name__ == "__main__":
    main()
