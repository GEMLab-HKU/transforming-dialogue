#!/usr/bin/env python3
"""Primary construct-observability tables, contrasts, reliability, decomposition and token audit."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

from . import config

OUT = config.stage_dir("evidence")

from .observability import (  # noqa: E402
    SPECIFIC,
    clean,
    cohen_kappa,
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
)
from .stats import (  # noqa: E402
    collision_summary,
    decompose,
    mask_tokens,
    probs,
    truncate_stats,
)
from .transforms import t1_pseudonymize, t2_generalize  # noqa: E402

SEED_SELECT = 20261128
SEED_BOOT = 20261128
N_BOOT = 10000
SEED_ADJ = 20260919
T_LEVELS = ["T1", "T2", "T3", "T4"]
T_NAME = {
    "T1": "person_replacement",
    "T2": "context_generalization",
    "T3": "role_and_function",
    "T4": "short_prefix_8",
}
SOURCES = {
    "QATD": config.pairs_path("qatd"),
    "TalkMoves": config.pairs_path("talkmoves"),
    "Bridge": config.pairs_path("bridge"),
}
REFERENCE_COUNTS = {
    ("QATD", "FU", "T1"): (63, 60, 2, 1, 0),
    ("QATD", "FU", "T2"): (63, 57, 5, 1, 0),
    ("QATD", "FU", "T3"): (62, 31, 27, 4, 0),
    ("QATD", "FU", "T4"): (62, 26, 30, 6, 0),
    ("QATD", "KC", "T1"): (63, 60, 0, 3, 0),
    ("QATD", "KC", "T2"): (63, 58, 3, 2, 0),
    ("QATD", "KC", "T3"): (62, 50, 11, 1, 0),
    ("QATD", "KC", "T4"): (62, 46, 13, 3, 0),
    ("QATD", "MR", "T1"): (63, 61, 2, 0, 0),
    ("QATD", "MR", "T2"): (63, 55, 8, 0, 0),
    ("QATD", "MR", "T3"): (62, 30, 24, 8, 0),
    ("QATD", "MR", "T4"): (62, 21, 40, 1, 0),
    ("TalkMoves", "FU", "T1"): (26, 23, 1, 2, 0),
    ("TalkMoves", "FU", "T2"): (26, 23, 1, 2, 0),
    ("TalkMoves", "FU", "T3"): (19, 10, 6, 2, 1),
    ("TalkMoves", "FU", "T4"): (21, 7, 8, 5, 1),
    ("TalkMoves", "KC", "T1"): (30, 29, 0, 1, 0),
    ("TalkMoves", "KC", "T2"): (30, 28, 0, 2, 0),
    ("TalkMoves", "KC", "T3"): (30, 23, 0, 7, 0),
    ("TalkMoves", "KC", "T4"): (30, 25, 0, 5, 0),
    ("Bridge", "FU", "T1"): (12, 12, 0, 0, 0),
    ("Bridge", "FU", "T2"): (12, 11, 1, 0, 0),
    ("Bridge", "FU", "T3"): (12, 7, 5, 0, 0),
    ("Bridge", "FU", "T4"): (12, 5, 7, 0, 0),
    ("Bridge", "KC", "T1"): (12, 12, 0, 0, 0),
    ("Bridge", "KC", "T2"): (12, 12, 0, 0, 0),
    ("Bridge", "KC", "T3"): (12, 9, 3, 0, 0),
    ("Bridge", "KC", "T4"): (12, 9, 1, 2, 0),
}
DECOMP_CELLS = [
    ("QATD", "FU", "T3"),
    ("QATD", "FU", "T4"),
    ("TalkMoves", "FU", "T3"),
    ("TalkMoves", "FU", "T4"),
    ("Bridge", "FU", "T3"),
    ("Bridge", "FU", "T4"),
    ("TalkMoves", "KC", "T3"),
    ("TalkMoves", "KC", "T4"),
]


def opaque(dataset: str, episode_id: str) -> str:
    digest = hashlib.sha256(f"{dataset}|{episode_id}".encode()).hexdigest()[:10]
    return f"{dataset[:2].upper()}-{digest}"


def ep_col(df: pd.DataFrame) -> str:
    return "intervention_id" if "intervention_id" in df.columns else "c_id"


def load_pairs() -> dict[str, pd.DataFrame]:
    return {ds: pd.read_csv(path, dtype=str, keep_default_na=False) for ds, path in SOURCES.items()}


def long_pairs(pairs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for ds, df in pairs.items():
        ep = ep_col(df)
        for _, r in df.iterrows():
            for c in ["KC", "FU", "MR", "HS"]:
                t0 = clean(r.get(f"{c}_CODE_T0", ""))
                tk = clean(r.get(f"{c}_CODE_Tk", ""))
                rows.append({
                    "dataset": ds,
                    "episode_id": clean(r[ep]),
                    "opaque_id": opaque(ds, clean(r[ep])),
                    "transformation": clean(r["transform"]),
                    "construct": c,
                    "T0_label": t0,
                    "Tk_label": tk,
                    "outcome": map_outcome(c, t0, tk),
                    "coder_T0": clean(r.get("assigned_coder_T0", "")),
                    "coder_Tk": clean(r.get("assigned_coder_Tk", "")),
                    "item_id_T0": clean(r.get("item_id_T0", "")),
                    "item_id_Tk": clean(r.get("item_id_Tk", "")),
                })
    return pd.DataFrame(rows)


def wilson(k, n):
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(int(k), int(n), method="wilson")
    return k / n, float(lo), float(hi)


def ac_rd(k1, n1, k0, n0):
    rd = k1 / n1 - k0 / n0
    lo, hi = confint_proportions_2indep(int(k1), int(n1), int(k0), int(n0), method="agresti-caffo", compare="diff")
    return float(rd), float(lo), float(hi)


def primary_outcomes(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for c in ["FU", "KC", "MR", "HS"]:
            for t in T_LEVELS:
                g = long[(long.dataset == ds) & (long.construct == c) & (long.transformation == t)]
                spec = g[g.T0_label.isin(SPECIFIC[c])]
                counts = Counter(spec.outcome)
                n = int(len(spec))
                pres, ie, dist, oth = (int(counts.get(x, 0)) for x in ["PRESERVED", "EVIDENCE_LOSS", "DISTORTION", "SPECIFIC_TO_NA"])
                other = n - (pres + ie + dist + oth)
                p, lo, hi = wilson(ie, n)
                target = REFERENCE_COUNTS.get((ds, c, t))
                match = None if target is None else (n, pres, ie, dist, oth) == target
                rows.append({
                    "dataset": ds, "construct": c, "transformation": t, "N": n,
                    "preserved": pres, "evidence_loss": ie, "distortion": dist,
                    "specific_to_na": oth, "other": other,
                    "partition_ok": pres + ie + dist + oth + other == n,
                    "ie_rate": p, "wilson_lo": lo, "wilson_hi": hi,
                    "reference_target": "" if target is None else str(target),
                    "matches_reference": match,
                    "retained_specific_n": pres + dist,
                })
    return pd.DataFrame(rows)


def contrasts(out: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sub = out[out.construct.isin(["FU", "KC", "MR"])]
    for (ds, c), g in sub.groupby(["dataset", "construct"]):
        base = g[g.transformation == "T1"]
        if base.empty:
            continue
        k0, n0 = int(base.evidence_loss.iloc[0]), int(base.N.iloc[0])
        for t in ["T2", "T3", "T4"]:
            ss = g[g.transformation == t]
            if ss.empty or n0 == 0 or int(ss.N.iloc[0]) == 0:
                continue
            k1, n1 = int(ss.evidence_loss.iloc[0]), int(ss.N.iloc[0])
            rd, lo, hi = ac_rd(k1, n1, k0, n0)
            table = np.array([[k1, n1 - k1], [k0, n0 - k0]])
            fisher_p = float(fisher_exact(table)[1]) if (table >= 0).all() else float("nan")
            rows.append({
                "dataset": ds, "construct": c, "contrast": f"{t}_minus_T1",
                "k1": k1, "n1": n1, "k0": k0, "n0": n0,
                "rd": rd, "ac_lo": lo, "ac_hi": hi, "fisher_p": fisher_p,
            })
    return pd.DataFrame(rows)


def mcnemar_table(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fu = long[(long.construct == "FU") & (long.T0_label.isin(SPECIFIC["FU"]))]
    kc = long[(long.construct == "KC") & (long.T0_label.isin(SPECIFIC["KC"]))]
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for fam, ts in [("T1T2", ["T1", "T2"]), ("T3T4", ["T3", "T4"])]:
            a = fu[(fu.dataset == ds) & (fu.transformation.isin(ts))][["episode_id", "outcome"]]
            b = kc[(kc.dataset == ds) & (kc.transformation.isin(ts))][["episode_id", "outcome"]]
            m = a.merge(b, on="episode_id", suffixes=("_fu", "_kc"))
            fu_ie = m.outcome_fu == "EVIDENCE_LOSS"
            kc_ie = m.outcome_kc == "EVIDENCE_LOSS"
            both = int((fu_ie & kc_ie).sum())
            fu_only = int((fu_ie & ~kc_ie).sum())
            kc_only = int((~fu_ie & kc_ie).sum())
            neither = int((~fu_ie & ~kc_ie).sum())
            table = np.array([[neither, fu_only], [kc_only, both]])
            p = float(mcnemar(table, exact=True).pvalue) if (fu_only + kc_only) > 0 else 1.0
            rows.append({
                "dataset": ds, "family": fam, "n_paired": int(len(m)),
                "neither": neither, "fu_only": fu_only, "kc_only": kc_only, "both": both,
                "mcnemar_exact_p": p,
            })
    return pd.DataFrame(rows)


def reliability() -> pd.DataFrame:
    rows = []
    specs = [
        ("QATD_C2", "QATD", config.annotation_path("qatd_reliability", "A"), config.annotation_path("qatd_reliability", "B")),
        ("Bridge_SET_P", "Bridge", config.annotation_path("bridge_reliability", "A"), config.annotation_path("bridge_reliability", "B")),
    ]
    for name, ds, pa, pb in specs:
        a = pd.read_csv(pa, dtype=str, keep_default_na=False)
        b = pd.read_csv(pb, dtype=str, keep_default_na=False)
        m = a.merge(b, on="item_id", suffixes=("_A", "_B"))
        for c in ["FU", "KC", "MR", "HS"]:
            xa, xb = m[f"{c}_CODE_A"].map(clean), m[f"{c}_CODE_B"].map(clean)
            kap, po, pe = cohen_kappa(xa.tolist(), xb.tolist())
            agree = int((xa.to_numpy() == xb.to_numpy()).sum())
            rows.append({
                "source": name, "dataset": ds, "construct": c, "n": int(len(m)),
                "agree_n": agree, "kappa": kap, "po": po, "pe": pe,
            })
    return pd.DataFrame(rows)


def glm_interaction(long: pd.DataFrame) -> dict:
    rows = []
    for _, r in long.iterrows():
        if r.construct not in {"FU", "KC"}:
            continue
        if not in_denominator("SPECIFIC_T0_ONLY", r.construct, r.T0_label):
            continue
        rows.append({
            "dataset": r.dataset,
            "construct": r.construct,
            "semantic": int(r.transformation in {"T3", "T4"}),
            "loss": int(r.outcome == "EVIDENCE_LOSS"),
        })
    df = pd.DataFrame(rows)
    fit = smf.glm("loss ~ semantic * C(construct) + C(dataset)", data=df, family=sm.families.Binomial()).fit(disp=0)
    key = "semantic:C(construct)[T.KC]"
    return {"n_rows": int(len(df)), "term": key, "coef": float(fit.params[key]), "pvalue": float(fit.pvalues[key])}


def distortion_cases(long: pd.DataFrame) -> pd.DataFrame:
    g = long[(long.dataset == "TalkMoves") & (long.construct == "KC") & (long.transformation.isin(["T3", "T4"]))]
    g = g[g.T0_label.isin(SPECIFIC["KC"])].copy()
    return g.sort_values(["transformation", "opaque_id"])


def coder_strata(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    focus = long[(long.dataset == "QATD") & (long.construct == "FU") & (long.transformation.isin(["T3", "T4"]))]
    focus = focus[focus.T0_label.isin(SPECIFIC["FU"])]
    for (t, coder), g in focus.groupby(["transformation", "coder_T0"]):
        rows.append({
            "dataset": "QATD", "construct": "FU", "transformation": t, "coder_T0": coder,
            "N": int(len(g)), "evidence_loss": int((g.outcome == "EVIDENCE_LOSS").sum()),
        })
    tm = long[(long.dataset == "TalkMoves") & (long.construct == "KC") & (long.outcome == "DISTORTION")]
    for (t, c0, ck), g in tm.groupby(["transformation", "coder_T0", "coder_Tk"]):
        rows.append({
            "dataset": "TalkMoves", "construct": "KC", "transformation": t,
            "coder_T0": c0, "coder_Tk": ck, "N": int(len(g)),
            "transition": ";".join(sorted(f"{a}->{b}" for a, b in zip(g.T0_label, g.Tk_label))),
            "evidence_loss": 0,
        })
    return pd.DataFrame(rows)


def qatd_adjustment(long: pd.DataFrame, pack) -> pd.DataFrame:
    qkey = pd.read_csv(config.key_path("qatd"), dtype=str, keep_default_na=False)
    t0k = qkey[qkey.t_level == "T0"].copy()
    t0k["episode_id"] = t0k.intervention_id.astype(str)
    g = long[(long.dataset == "QATD") & (long.construct == "FU") & (long.T0_label.isin(SPECIFIC["FU"]))].copy()
    g = g.merge(t0k[["episode_id", "flag_FU_OPP", "n_turns"]], on="episode_id", how="left")
    t0_map = pack["t0_map"]
    g["n_tokens"] = g.episode_id.map(lambda i: len(tokenize(t0_map.get(str(i), ""))))
    g["n_turns"] = pd.to_numeric(g.n_turns, errors="coerce")
    g["ie"] = (g.outcome == "EVIDENCE_LOSS").astype(int)
    g["flag_FU_OPP"] = pd.to_numeric(g.flag_FU_OPP, errors="coerce").fillna(0)
    g["log_tokens"] = np.log1p(g.n_tokens.astype(float))

    def design_matrix(df):
        X = pd.DataFrame({
            "T2": (df.transformation == "T2").astype(int).to_numpy(),
            "T3": (df.transformation == "T3").astype(int).to_numpy(),
            "T4": (df.transformation == "T4").astype(int).to_numpy(),
            "log_tokens": df.log_tokens.to_numpy(),
            "n_turns": df.n_turns.fillna(df.n_turns.median()).to_numpy(),
        })
        for cat in ["FU1", "FU2", "FU3"]:
            X[f"t0_{cat}"] = (df.T0_label == cat).astype(int).to_numpy()
        return X

    def design_ext(df):
        X = design_matrix(df)
        X["fu_opp"] = df.flag_FU_OPP.to_numpy()
        X["coderB"] = (df.coder_T0 == "coderB").astype(int).to_numpy()
        return X

    def fit_std(df, Xfun, n_boot=400):
        y = df.ie.to_numpy()
        clf = LogisticRegression(C=8.0, solver="lbfgs", max_iter=4000)
        clf.fit(Xfun(df).to_numpy(), y)
        std = {}
        for t in T_LEVELS:
            dft = df.copy()
            dft["transformation"] = t
            std[t] = float(clf.predict_proba(Xfun(dft).to_numpy())[:, 1].mean())
        rng = np.random.default_rng(SEED_ADJ)
        boots = {t: [] for t in T_LEVELS}
        n = len(df)
        skipped = 0
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            db = df.iloc[idx]
            if db.ie.nunique() < 2:
                skipped += 1
                continue
            try:
                cb = LogisticRegression(C=8.0, solver="lbfgs", max_iter=4000)
                cb.fit(Xfun(db).to_numpy(), db.ie.to_numpy())
                for t in T_LEVELS:
                    dft = db.copy()
                    dft["transformation"] = t
                    boots[t].append(float(cb.predict_proba(Xfun(dft).to_numpy())[:, 1].mean()))
            except Exception:
                skipped += 1
        return std, boots, skipped

    rows = []
    std_min, boots_min, skip_min = fit_std(g, design_matrix)
    std_ext, boots_ext, skip_ext = fit_std(g, design_ext)
    for t in T_LEVELS:
        ss = g[g.transformation == t]
        k, n = int(ss.ie.sum()), int(len(ss))
        p, lo, hi = wilson(k, n)
        rows.append({
            "T": t, "crude_k": k, "crude_n": n, "crude_rate": p, "crude_lo": lo, "crude_hi": hi,
            "std_min_rate": std_min[t],
            "std_min_lo": float(np.quantile(boots_min[t], 0.025)),
            "std_min_hi": float(np.quantile(boots_min[t], 0.975)),
            "std_ext_rate": std_ext[t],
            "std_ext_lo": float(np.quantile(boots_ext[t], 0.025)),
            "std_ext_hi": float(np.quantile(boots_ext[t], 0.975)),
            "boot_min_valid": len(boots_min[t]), "boot_ext_valid": len(boots_ext[t]),
            "boot_attempted": 400, "covariates_min": "T0_FU,log_tokens,n_turns",
            "covariates_ext": "T0_FU,log_tokens,n_turns,flag_FU_OPP,coder_T0",
        })
    out = pd.DataFrame(rows)
    t1 = out[out["T"] == "T1"].iloc[0]
    out["crude_rd_vs_T1"] = out.crude_rate - t1.crude_rate
    out["std_ext_rd_vs_T1"] = out.std_ext_rate - t1.std_ext_rate
    out["std_min_rd_vs_T1"] = out.std_min_rate - t1.std_min_rate
    return out


def explicit_tvd(g: pd.DataFrame, cats: list[str]) -> float:
    n = len(g)
    p0 = probs(g.T0_label.tolist(), cats)
    # explicit distribution puts IE/NA mass on extra keys and renormalizes over observed Tk labels
    tk_counts = Counter(g.Tk_label)
    pex = {k: v / n for k, v in tk_counts.items()}
    keys = set(p0) | set(pex)
    return 0.5 * sum(abs(p0.get(k, 0.0) - pex.get(k, 0.0)) for k in keys)


def decomposition_tables(long: pd.DataFrame):
    point_rows = []
    signed_rows = []
    boot_rows = []
    rng = np.random.default_rng(SEED_BOOT)
    for ds, c, t in DECOMP_CELLS:
        g = long[(long.dataset == ds) & (long.construct == c) & (long.transformation == t)]
        g = g[g.T0_label.isin(SPECIFIC[c])].reset_index(drop=True)
        cats = sorted(SPECIFIC[c])
        retained = g[g.Tk_label.isin(SPECIFIC[c])]
        d = decompose(g.T0_label.tolist(), retained.T0_label.tolist(), retained.Tk_label.tolist(), cats)
        point_rows.append({
            "dataset": ds, "construct": c, "transformation": t,
            "N_original_specific": int(len(g)),
            "N_retained_specific": int(len(retained)),
            "N_evidence_loss": int((g.outcome == "EVIDENCE_LOSS").sum()),
            "N_specific_to_na": int((g.outcome == "SPECIFIC_TO_NA").sum()),
            "N_preserved": int((g.outcome == "PRESERVED").sum()),
            "N_distortion": int((g.outcome == "DISTORTION").sum()),
            "selection_tvd": d["selection_tvd"],
            "reassignment_tvd": d["reassignment_tvd"],
            "overall_tvd_specific": d["overall_tvd"],
            "explicit_tvd_including_ie_na": explicit_tvd(g, cats),
            "triangle_holds": d.get("triangle_holds"),
            "identity_max_abs_error": max(abs(r["reconstruction_error"]) for r in d["signed"]) if d["signed"] else None,
        })
        for row in d["signed"]:
            signed_rows.append({"dataset": ds, "construct": c, "transformation": t, **row})
        # bootstrap
        n = len(g)
        stats = {"selection": [], "reassignment": [], "overall": []}
        undefined = 0
        idx_all = np.arange(n)
        for _ in range(N_BOOT):
            take = rng.choice(idx_all, size=n, replace=True)
            gb = g.iloc[take]
            rb = gb[gb.Tk_label.isin(SPECIFIC[c])]
            db = decompose(gb.T0_label.tolist(), rb.T0_label.tolist(), rb.Tk_label.tolist(), cats)
            if not db["defined"]:
                undefined += 1
                continue
            stats["selection"].append(db["selection_tvd"])
            stats["reassignment"].append(db["reassignment_tvd"])
            stats["overall"].append(db["overall_tvd"])
        boot_rows.append({
            "dataset": ds, "construct": c, "transformation": t,
            "seed": SEED_BOOT, "n_requested": N_BOOT, "n_undefined": undefined,
            "n_valid": N_BOOT - undefined,
            "unit": "episode",
            "interval": "percentile_2.5_97.5",
            "selection_lo": float(np.quantile(stats["selection"], 0.025)) if stats["selection"] else None,
            "selection_hi": float(np.quantile(stats["selection"], 0.975)) if stats["selection"] else None,
            "reassignment_lo": float(np.quantile(stats["reassignment"], 0.025)) if stats["reassignment"] else None,
            "reassignment_hi": float(np.quantile(stats["reassignment"], 0.975)) if stats["reassignment"] else None,
            "overall_lo": float(np.quantile(stats["overall"], 0.025)) if stats["overall"] else None,
            "overall_hi": float(np.quantile(stats["overall"], 0.975)) if stats["overall"] else None,
        })
    return pd.DataFrame(point_rows), pd.DataFrame(signed_rows), pd.DataFrame(boot_rows)


def load_target_map() -> dict[tuple[str, str], str]:
    """Map (dataset, episode_id) -> T0 target learner turn text."""
    out = {}
    specs = [
        ("QATD", config.key_path("qatd"), "intervention_id",
         [config.sheet_path("qatd", "A"), config.sheet_path("qatd", "B")]),
        ("TalkMoves", config.key_path("talkmoves"), "intervention_id",
         [config.sheet_path("talkmoves", "A"), config.sheet_path("talkmoves", "B")]),
        ("Bridge", config.key_path("bridge"),
         "c_id",
         [config.sheet_path("bridge", "A"), config.sheet_path("bridge", "B")]),
    ]
    for ds, key_path, idcol, sheets in specs:
        key = pd.read_csv(key_path, dtype=str, keep_default_na=False)
        frames = [pd.read_csv(p, dtype=str, keep_default_na=False)[["item_id", "target_learner_turn"]] for p in sheets]
        text = pd.concat(frames, ignore_index=True).drop_duplicates("item_id")
        m = key.merge(text, on="item_id", how="left")
        t0 = m[m.t_level == "T0"]
        for _, r in t0.iterrows():
            out[(ds, str(r[idcol]))] = str(r.target_learner_turn)
    return out


def turn_body_tokens(body: str) -> list[str]:
    return tokenize(body)


def apply_stage_tokens(body: str, names: list[str]) -> dict[str, list[str]]:
    t0 = turn_body_tokens(body)
    t1_text = t1_pseudonymize(body, names)
    t2_text = t2_generalize(t1_text)
    t1 = tokenize(t1_text)
    t2 = tokenize(t2_text)
    masked = mask_tokens(t2)
    return {"T0": t0, "T1": t1, "T2": t2, "masked": masked}


def iqr(x: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    return float(np.quantile(x, 0.75) - np.quantile(x, 0.25))


def token_audit(packs, targets):
    turn_rows = []
    ep_rows = []
    tgt_rows = []
    identity = []
    for ds, pack in packs.items():
        teacher = pack["teacher_role"]
        ids = [str(x) for x in pack["gallery_ids"]]
        for eid, text in zip(ids, pack["gallery_txt"]):
            names = []
            for _role, body in parse_turns(text):
                names += __import__("re").findall(r"\b[A-Z][a-z]{2,}\b", body)
            turn_stats = []
            for ti, (role, body) in enumerate(parse_turns(text)):
                stages = apply_stage_tokens(body, names)
                st8 = truncate_stats(stages["T2"], 8)
                st16 = truncate_stats(stages["T2"], 16)
                rec = {
                    "dataset": ds, "opaque_id": opaque(ds, eid), "turn_index": ti, "role": role,
                    "n_original": len(stages["T0"]),
                    "n_after_person": len(stages["T1"]),
                    "n_after_context": len(stages["T2"]),
                    "n_before_truncation": st8["n_before_truncation"],
                    "n_retained_8": st8["n_retained"],
                    "n_removed_8": st8["n_removed"],
                    "truncated_8": st8["truncated"],
                    "prop_8": st8["retained_proportion"],
                    "prop_8_defined": st8["proportion_defined"],
                    "n_retained_16": st16["n_retained"],
                    "n_removed_16": st16["n_removed"],
                    "truncated_16": st16["truncated"],
                    "prop_16": st16["retained_proportion"],
                    "exceeds_8": st8["n_before_truncation"] > 8,
                    "exceeds_16": st8["n_before_truncation"] > 16,
                    "unaffected_8": st8["proportion_defined"] and not st8["truncated"],
                }
                turn_rows.append(rec)
                turn_stats.append(rec)
            td = pd.DataFrame(turn_stats)
            defined = td[td.prop_8_defined]
            ep_rows.append({
                "dataset": ds, "opaque_id": opaque(ds, eid), "n_turns": int(len(td)),
                "median_original": float(td.n_original.median()),
                "iqr_original": iqr(td.n_original.to_numpy()),
                "median_removed_8": float(td.n_removed_8.median()),
                "iqr_removed_8": iqr(td.n_removed_8.to_numpy()),
                "median_prop_8": float(defined.prop_8.median()) if len(defined) else None,
                "iqr_prop_8": iqr(defined.prop_8.to_numpy()) if len(defined) else None,
                "n_undefined_prop": int((~td.prop_8_defined).sum()),
                "prop_turns_exceed_8": float(td.exceeds_8.mean()),
                "prop_turns_exceed_16": float(td.exceeds_16.mean()),
                "prop_turns_truncated_8": float(td.truncated_8.mean()),
                "prop_turns_unaffected_8": float(td.unaffected_8.mean()) if len(td) else None,
                "sum_original": int(td.n_original.sum()),
                "sum_removed_8": int(td.n_removed_8.sum()),
                "sum_before": int(td.n_before_truncation.sum()),
                "sum_retained_8": int(td.n_retained_8.sum()),
            })
            tgt = targets.get((ds, eid), "")
            # strip a leading role label if the stored target includes one
            tgt_body = tgt
            parsed = parse_turns(tgt) if tgt else []
            if len(parsed) == 1:
                tgt_body = parsed[0][1]
            elif "\n" not in tgt and ":" in tgt[:20]:
                tgt_body = tgt.split(":", 1)[-1]
            st = truncate_stats(tokenize(t2_generalize(t1_pseudonymize(tgt_body, names))), 8) if tgt_body else None
            # The truncate_stats expects source tokens then masks them. Passing already-tokenized T2
            # tokens into truncate_stats would mask again. Compute directly on the target body.
            if tgt_body:
                st = truncate_stats(tokenize(tgt_body), 8)
                # recompute from the actual T2 body of the target, not the raw target, so the
                # truncation stage matches the pipeline. Person replacement can change token
                # boundaries only by substitution, so tokenize after T2.
                t2_body = t2_generalize(t1_pseudonymize(tgt_body, names))
                st = truncate_stats(tokenize(t2_body), 8)
                tgt_rows.append({
                    "dataset": ds, "opaque_id": opaque(ds, eid),
                    "target_present": True,
                    "n_before": st["n_before_truncation"],
                    "truncated_8": st["truncated"],
                    "n_removed_8": st["n_removed"],
                    "prop_8": st["retained_proportion"],
                    "prop_defined": st["proportion_defined"],
                })
            else:
                tgt_rows.append({"dataset": ds, "opaque_id": opaque(ds, eid), "target_present": False})
        # identity: reconstructed T4 vs coder-visible T4 packet, confirmatory queries only
        q = pack["queries"]
        q = q[q.t_level == "T4"]
        n_mis = 0
        for _, r in q.iterrows():
            eid = str(r.episode_id)
            recon = reconstruct_level(pack["t0_map"][eid], "T4", teacher)
            if recon != str(r.text):
                n_mis += 1
        identity.append({"dataset": ds, "n_T4_queries": int(len(q)), "n_reconstruct_mismatch_vs_packet": n_mis})
    turns = pd.DataFrame(turn_rows)
    eps = pd.DataFrame(ep_rows)
    summary = []
    for ds, g in turns.groupby("dataset"):
        defined = g[g.prop_8_defined]
        eg = eps[eps.dataset == ds]
        summary.append({
            "dataset": ds,
            "n_episodes": int(eg.opaque_id.nunique()),
            "n_turns": int(len(g)),
            "n_undefined_proportion": int((~g.prop_8_defined).sum()),
            "median_original_tokens": float(g.n_original.median()),
            "iqr_original_tokens": iqr(g.n_original.to_numpy()),
            "median_removed_8": float(g.n_removed_8.median()),
            "iqr_removed_8": iqr(g.n_removed_8.to_numpy()),
            "median_retained_prop_8": float(defined.prop_8.median()) if len(defined) else None,
            "iqr_retained_prop_8": iqr(defined.prop_8.to_numpy()) if len(defined) else None,
            "prop_turns_exceed_8": float(g.exceeds_8.mean()),
            "prop_turns_exceed_16": float(g.exceeds_16.mean()),
            "prop_turns_truncated_8": float(g.truncated_8.mean()),
            "prop_turns_unaffected_8": float((~g.truncated_8 & g.prop_8_defined).mean()),
            "prop_turns_truncated_16": float(g.truncated_16.mean()),
            "episode_median_of_median_original": float(eg.median_original.median()),
            "episode_median_of_median_removed_8": float(eg.median_removed_8.median()),
            "pooled_removed_share_8": float(eg.sum_removed_8.sum() / eg.sum_before.sum()) if eg.sum_before.sum() else None,
        })
    return turns, eps, pd.DataFrame(summary), pd.DataFrame(tgt_rows), pd.DataFrame(identity)


def signature_block(role: str, body: str, kind: str) -> str:
    toks = tokenize(body)
    if kind == "role":
        return role
    if kind == "role_act":
        # filled by caller
        return body
    if kind == "role_first":
        first = toks[0] if toks else ""
        return f"{role}:{first}"
    if kind == "role_first_lexical":
        masked = mask_tokens(toks)
        lex = next((t for t in masked if t not in {"[NUM]", "[NAME]", "[EMAIL]", "[PHONE]"}), "")
        return f"{role}:{lex}"
    if kind == "role_omission":
        omitted = "OMIT" if len(mask_tokens(toks)) > 8 else "FULL"
        return f"{role}:{omitted}"
    raise KeyError(kind)


def uniqueness(packs) -> pd.DataFrame:
    rows = []
    for ds, pack in packs.items():
        teacher = pack["teacher_role"]
        ids = [str(x) for x in pack["gallery_ids"]]
        texts = pack["gallery_txt"]
        parsed = [parse_turns(reconstruct_level(tx, "T2", teacher)) for tx in texts]
        t3 = [parse_turns(reconstruct_level(tx, "T3", teacher)) for tx in texts]
        t4 = [parse_turns(reconstruct_level(tx, "T4", teacher)) for tx in texts]
        n_lt4 = sum(1 for p in parsed if len(p) < 4)

        def seq(turns, kind, m=None):
            use = turns if m is None else turns[:m]
            if kind == "role":
                return " ".join(role for role, _ in use)
            if kind == "role_act":
                return " ".join(f"{role}:{body}" for role, body in use)
            if kind == "role_first":
                bits = []
                for role, body in use:
                    # body is T4 text; drop omission marker before taking the first token
                    body = body.replace("[specific problem content omitted]", "").strip()
                    toks = tokenize(body)
                    bits.append(f"{role}:{toks[0] if toks else ''}")
                return " ".join(bits)
            if kind == "role_first_lexical_t2":
                bits = []
                for role, body in use:
                    masked = mask_tokens(tokenize(body))
                    lex = next((t for t in masked if t not in {"[NUM]", "[NAME]", "[EMAIL]", "[PHONE]"}), "")
                    bits.append(f"{role}:{lex}")
                return " ".join(bits)
            if kind == "t4_with_omission":
                return "\n".join(f"{role}: {body}" for role, body in use)
            if kind == "t4_without_omission":
                return "\n".join(
                    f"{role}: {body.replace('[specific problem content omitted]', '').strip()}"
                    for role, body in use
                )
            raise KeyError(kind)

        specs = [
            ("role_full", parsed, "role", None),
            ("role_first4", parsed, "role", 4),
            ("role_act_full", t3, "role_act", None),
            ("role_act_first4", t3, "role_act", 4),
            ("role_first_token_t4_full", t4, "role_first", None),
            ("role_first_token_t4_first4", t4, "role_first", 4),
            ("role_first_lexical_t2_full", parsed, "role_first_lexical_t2", None),
            ("t4_with_omission", t4, "t4_with_omission", None),
            ("t4_without_omission", t4, "t4_without_omission", None),
        ]
        for name, source, kind, m in specs:
            if m == 4:
                keep = [(i, p) for i, p in zip(ids, source) if len(p) >= 4]
                excluded = n_lt4
            else:
                keep = list(zip(ids, source))
                excluded = 0
            sigs = [seq(p, kind, m) for _, p in keep]
            kids = [i for i, _ in keep]
            met = collision_summary(kids, sigs)
            rows.append({"dataset": ds, "signature": name, "n_excluded_lt4": excluded, **met})
        # prefix curves k=1..16 on full gallery, exact string of reconstructed prefix
        for k in [1, 2, 3, 4, 8, 16]:
            strings = []
            for tx in texts:
                t2 = reconstruct_level(tx, "T2", teacher)
                lines = []
                for role, body in parse_turns(t2):
                    masked = mask_tokens(tokenize(body))
                    kept = " ".join(masked[:k])
                    if len(masked) > k:
                        kept = (kept + " [specific problem content omitted]").strip()
                    lines.append(f"{role}: {kept}")
                strings.append("\n".join(lines))
            met = collision_summary(ids, strings)
            rows.append({"dataset": ds, "signature": f"masked_prefix_k{k}", "n_excluded_lt4": 0, **met})
        # T3 first m turns
        for m in [1, 4]:
            strings = []
            for turns in t3:
                use = turns[:m]
                strings.append(" ".join(f"{role}:{body}" for role, body in use))
            met = collision_summary(ids, strings)
            rows.append({"dataset": ds, "signature": f"t3_first_{m}_turns", "n_excluded_lt4": 0, **met})
    return pd.DataFrame(rows)


def main():
    pairs = load_pairs()
    long = long_pairs(pairs)
    long.drop(columns=["episode_id"]).to_csv(OUT / "long_pairs_opaque.csv", index=False)
    outcomes = primary_outcomes(long)
    outcomes.to_csv(OUT / "primary_outcomes.csv", index=False)
    contr = contrasts(outcomes)
    contr.to_csv(OUT / "contrasts_agresti_caffo.csv", index=False)
    mc = mcnemar_table(long)
    mc.to_csv(OUT / "mcnemar_fu_kc.csv", index=False)
    rel = reliability()
    rel.to_csv(OUT / "reliability.csv", index=False)
    glm = glm_interaction(long)
    (OUT / "glm_interaction.json").write_text(json.dumps(glm, indent=2))
    dist = distortion_cases(long)
    dist.drop(columns=["episode_id", "item_id_T0", "item_id_Tk"]).to_csv(OUT / "talkmoves_kc_case_outcomes.csv", index=False)
    strata = coder_strata(long)
    strata.to_csv(OUT / "coder_strata.csv", index=False)
    packs = {"QATD": load_qatd(), "TalkMoves": load_talkmoves(), "Bridge": load_bridge()}
    adj = qatd_adjustment(long, packs["QATD"])
    adj.to_csv(OUT / "qatd_fu_adjustment.csv", index=False)
    dec, signed, boot = decomposition_tables(long)
    dec.to_csv(OUT / "decomposition.csv", index=False)
    signed.to_csv(OUT / "decomposition_signed.csv", index=False)
    boot.to_csv(OUT / "decomposition_bootstrap.csv", index=False)
    targets = load_target_map()
    _turns, eps, tok_sum, tgt, ident = token_audit(packs, targets)
    eps.to_csv(OUT / "token_audit_episode.csv", index=False)
    tok_sum.to_csv(OUT / "token_audit_summary.csv", index=False)
    tgt.to_csv(OUT / "target_turn_truncation.csv", index=False)
    ident.to_csv(OUT / "t4_packet_identity.csv", index=False)
    uniq = uniqueness(packs)
    uniq.to_csv(OUT / "uniqueness_baselines.csv", index=False)
    # assignment counts
    assign = (
        long[long.construct == "FU"]
        .groupby(["dataset", "transformation"])
        .episode_id.nunique()
        .rename("n_episodes")
        .reset_index()
    )
    assign.to_csv(OUT / "assignment_counts.csv", index=False)
    # reference-cell ledger
    ledger = outcomes[outcomes.matches_reference.notna()][
        ["dataset", "construct", "transformation", "N", "preserved", "evidence_loss", "distortion",
         "specific_to_na", "matches_reference", "ie_rate", "wilson_lo", "wilson_hi"]
    ]
    ledger.to_csv(OUT / "reference_cells.csv", index=False)
    summary = {
        "n_episodes": {ds: int(pairs[ds].shape[0]) for ds in pairs},
        "reference_cells_checked": int(ledger.shape[0]),
        "reference_cells_match": int(ledger.matches_reference.sum()),
        "reference_cells_mismatch": int((~ledger.matches_reference).sum()),
        "glm": glm,
        "t4_identity": ident.to_dict(orient="records"),
        "token_summary": tok_sum.to_dict(orient="records"),
        "decomposition": dec.to_dict(orient="records"),
        "bootstrap": boot.to_dict(orient="records"),
        "reliability": rel.to_dict(orient="records"),
        "mcnemar": mc.to_dict(orient="records"),
        "qatd_adjustment": adj.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({
        "reference_cells_match": summary["reference_cells_match"],
        "reference_cells_checked": summary["reference_cells_checked"],
        "t4_identity": summary["t4_identity"],
        "glm_p": glm["pvalue"],
    }, indent=2))


if __name__ == "__main__":
    main()
