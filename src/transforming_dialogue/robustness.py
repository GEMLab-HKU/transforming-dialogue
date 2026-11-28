#!/usr/bin/env python3
"""Robustness analyses: paired FU/KC tests, adjustment sensitivity, collection-size simulation,
structural uniqueness, prefix retention, modal TVD bootstrap, reliability matrices."""

from __future__ import annotations

import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

from . import config

OUT = config.stage_dir("robustness")

from .evidence import (  # noqa: E402
    SPECIFIC,
    clean,
    cohen_kappa,
    load_pairs,
    long_pairs,
)
from .linkage import (  # noqa: E402
    load_bridge,
    load_qatd,
    load_talkmoves,
    parse_turns,
    reconstruct_level,
    tokenize,
)
from .stats import collision_summary, mask_tokens, probs, tvd  # noqa: E402

SEED = 20261128
N = 10000
warnings.filterwarnings("ignore")


def paired_tests(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(SEED)
    for ds in ["QATD", "TalkMoves", "Bridge"]:
        for t in ["T1", "T2", "T3", "T4"]:
            fu = long[(long.dataset == ds) & (long.construct == "FU") & (long.transformation == t)]
            kc = long[(long.dataset == ds) & (long.construct == "KC") & (long.transformation == t)]
            m = fu.merge(kc, on="episode_id", suffixes=("_fu", "_kc"))
            both = m[m.T0_label_fu.isin(SPECIFIC["FU"]) & m.T0_label_kc.isin(SPECIFIC["KC"])].reset_index(drop=True)
            fu_ie = (both.outcome_fu == "EVIDENCE_LOSS").to_numpy()
            kc_ie = (both.outcome_kc == "EVIDENCE_LOSS").to_numpy()
            n = len(both)
            d = fu_ie.astype(int) - kc_ie.astype(int)
            obs = float(d.mean()) if n else float("nan")
            fu_only = int(((fu_ie == 1) & (kc_ie == 0)).sum())
            kc_only = int(((fu_ie == 0) & (kc_ie == 1)).sum())
            both_ie = int(((fu_ie == 1) & (kc_ie == 1)).sum())
            neither = int(((fu_ie == 0) & (kc_ie == 0)).sum())
            disc = fu_only + kc_only
            if disc:
                p_exact = float(binomtest(fu_only, disc, 0.5, alternative="two-sided").pvalue)
            else:
                p_exact = 1.0
            # sign-flip permutation of paired differences
            extreme = 0
            boots = np.empty(N)
            for i in range(N):
                signs = rng.choice(np.array([-1, 1]), size=n)
                perm = float((signs * d).mean()) if n else 0.0
                if abs(perm) >= abs(obs) - 1e-15:
                    extreme += 1
                take = rng.integers(0, n, n) if n else np.array([], dtype=int)
                boots[i] = float(d[take].mean()) if n else float("nan")
            lo, hi = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if n else (None, None)
            rows.append({
                "dataset": ds, "transformation": t, "n_joint_specific": n,
                "fu_ie": int(fu_ie.sum()), "kc_ie": int(kc_ie.sum()),
                "fu_only": fu_only, "kc_only": kc_only, "both_ie": both_ie, "neither": neither,
                "paired_pp": None if n == 0 else round(100 * obs, 4),
                "boot_lo_pp": None if lo is None else round(100 * lo, 4),
                "boot_hi_pp": None if hi is None else round(100 * hi, 4),
                "perm_p_two_sided": extreme / N,
                "mcnemar_exact_p": p_exact,
                "seed": SEED, "n_perm": N, "n_boot": N,
            })
    return pd.DataFrame(rows)


def adjustment_c1(long: pd.DataFrame, pack) -> dict:
    qkey = pd.read_csv(config.key_path("qatd"), dtype=str, keep_default_na=False)
    t0k = qkey[qkey.t_level == "T0"].copy()
    t0k["episode_id"] = t0k.intervention_id.astype(str)
    g = long[(long.dataset == "QATD") & (long.construct == "FU") & (long.T0_label.isin(SPECIFIC["FU"]))].copy()
    g = g.merge(t0k[["episode_id", "flag_FU_OPP", "n_turns"]], on="episode_id", how="left")
    g["n_tokens"] = g.episode_id.map(lambda i: len(tokenize(pack["t0_map"].get(str(i), ""))))
    g["n_turns"] = pd.to_numeric(g.n_turns, errors="coerce")
    g["ie"] = (g.outcome == "EVIDENCE_LOSS").astype(int)
    g["flag_FU_OPP"] = pd.to_numeric(g.flag_FU_OPP, errors="coerce").fillna(0)
    g["log_tokens"] = np.log1p(g.n_tokens.astype(float))

    def design(df):
        X = pd.DataFrame({
            "T2": (df.transformation == "T2").astype(int).to_numpy(),
            "T3": (df.transformation == "T3").astype(int).to_numpy(),
            "T4": (df.transformation == "T4").astype(int).to_numpy(),
            "log_tokens": df.log_tokens.to_numpy(),
            "n_turns": df.n_turns.fillna(df.n_turns.median()).to_numpy(),
            "fu_opp": df.flag_FU_OPP.to_numpy(),
            "coderB": (df.coder_T0 == "coderB").astype(int).to_numpy(),
        })
        for cat in ["FU1", "FU2", "FU3"]:
            X[f"t0_{cat}"] = (df.T0_label == cat).astype(int).to_numpy()
        return X

    def standardized(df, clf):
        out = {}
        for t in ["T1", "T2", "T3", "T4"]:
            dft = df.copy()
            dft["transformation"] = t
            out[t] = float(clf.predict_proba(design(dft).to_numpy())[:, 1].mean())
        return out

    y = g.ie.to_numpy()
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=4000)
    clf.fit(design(g).to_numpy(), y)
    point = standardized(g, clf)
    rng = np.random.default_rng(SEED)
    boots = {t: [] for t in ["T1", "T2", "T3", "T4"]}
    rds = {"T3": [], "T4": []}
    n = len(g)
    skipped = 0
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        db = g.iloc[idx]
        if db.ie.nunique() < 2:
            skipped += 1
            continue
        try:
            cb = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
            cb.fit(design(db).to_numpy(), db.ie.to_numpy())
            st = standardized(db, cb)
            for t in boots:
                boots[t].append(st[t])
            rds["T3"].append(st["T3"] - st["T1"])
            rds["T4"].append(st["T4"] - st["T1"])
        except Exception:
            skipped += 1
    crude = {}
    for t in ["T1", "T3", "T4"]:
        ss = g[g.transformation == t]
        crude[t] = float(ss.ie.mean())
    return {
        "C": 1.0,
        "seed": SEED,
        "n_boot_requested": 1000,
        "n_boot_valid": len(rds["T3"]),
        "skipped": skipped,
        "covariates": "T2,T3,T4,T0_FU dummies,log1p(tokens),n_turns,flag_FU_OPP,coder_T0",
        "reference": "T1",
        "crude_rd_T3": crude["T3"] - crude["T1"],
        "crude_rd_T4": crude["T4"] - crude["T1"],
        "std_rate": point,
        "std_rd_T3": point["T3"] - point["T1"],
        "std_rd_T4": point["T4"] - point["T1"],
        "std_rd_T3_ci": [float(np.quantile(rds["T3"], 0.025)), float(np.quantile(rds["T3"], 0.975))],
        "std_rd_T4_ci": [float(np.quantile(rds["T4"], 0.025)), float(np.quantile(rds["T4"], 0.975))],
        "reference_rd_T3": 0.381,
        "reference_ci_T3": [0.243, 0.504],
        "reference_rd_T4": 0.440,
        "reference_ci_T4": [0.295, 0.559],
    }


def signatures(pack) -> dict[str, list[str]]:
    teacher = pack["teacher_role"]
    t3 = [parse_turns(reconstruct_level(tx, "T3", teacher)) for tx in pack["gallery_txt"]]
    out = {}
    for m in [4, 6, 7, 9]:
        sigs = []
        for turns in t3:
            use = turns[:m]
            sigs.append(" ".join(f"{role}:{body}" for role, body in use))
        out[f"role_function_first_{m}"] = sigs
    k1 = []
    for tx in pack["gallery_txt"]:
        t2 = reconstruct_level(tx, "T2", teacher)
        bits = []
        for role, body in parse_turns(t2):
            masked = mask_tokens(tokenize(body))
            kept = " ".join(masked[:1])
            if len(masked) > 1:
                kept = (kept + " [specific problem content omitted]").strip()
            bits.append(f"{role}: {kept}")
        k1.append("\n".join(bits))
    out["one_token_per_turn"] = k1
    return out


def collection_size(packs) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for ds in ["QATD", "TalkMoves"]:
        sigs = signatures(packs[ds])
        n_all = len(next(iter(sigs.values())))
        for name, values in sigs.items():
            if name not in {"role_function_first_4", "role_function_first_6", "one_token_per_turn"}:
                continue
            rates = np.empty(N)
            for i in range(N):
                idx = rng.choice(n_all, size=48, replace=False)
                picked = [values[j] for j in idx]
                counts = Counter(picked)
                rates[i] = sum(counts[s] == 1 for s in picked) / 48
            rows.append({
                "dataset": ds, "signature": name, "design": "sample_48_without_replacement",
                "n_collection": n_all, "n_resamples": N, "seed": SEED,
                "median_unique_rate": float(np.median(rates)),
                "p2_5": float(np.quantile(rates, 0.025)),
                "p97_5": float(np.quantile(rates, 0.975)),
                "min_rate": float(rates.min()),
                "always_100": bool(np.all(rates == 1.0)),
            })
    return pd.DataFrame(rows)


def full_structural(packs) -> pd.DataFrame:
    rows = []
    for ds, pack in packs.items():
        sigs = signatures(pack)
        for name, values in sigs.items():
            met = collision_summary([str(i) for i in pack["gallery_ids"]], values)
            rows.append({"dataset": ds, "signature": name, **met})
    return pd.DataFrame(rows)


def token_episode_props(packs) -> pd.DataFrame:
    rows = []
    for ds, pack in packs.items():
        teacher = pack["teacher_role"]
        for k in [1, 2, 3, 8]:
            props = []
            for tx in pack["gallery_txt"]:
                t2 = reconstruct_level(tx, "T2", teacher)
                before = 0
                kept = 0
                for _, body in parse_turns(t2):
                    masked = mask_tokens(tokenize(body))
                    before += len(masked)
                    kept += min(k, len(masked))
                if before:
                    props.append(kept / before)
            arr = np.array(props)
            rows.append({
                "dataset": ds, "k": k, "n_records_with_tokens": int(len(arr)),
                "median_retained_prop": float(np.median(arr)),
                "q25": float(np.quantile(arr, 0.25)),
                "q75": float(np.quantile(arr, 0.75)),
            })
    return pd.DataFrame(rows)


def modal(labels: list[str]) -> tuple[str, bool]:
    counts = Counter(labels)
    best = max(counts.values())
    modes = sorted(k for k, v in counts.items() if v == best)
    return modes[0], len(modes) > 1


def tvd_modal(long: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cells = [
        ("QATD", "FU", "T3"), ("QATD", "FU", "T4"),
        ("TalkMoves", "FU", "T3"), ("TalkMoves", "FU", "T4"),
        ("Bridge", "FU", "T3"), ("Bridge", "FU", "T4"),
        ("TalkMoves", "KC", "T3"), ("TalkMoves", "KC", "T4"),
    ]
    rows = []
    for ds, c, t in cells:
        g = long[(long.dataset == ds) & (long.construct == c) & (long.transformation == t)]
        g = g[g.T0_label.isin(SPECIFIC[c])].reset_index(drop=True)
        cats = sorted(SPECIFIC[c])
        retained = g[g.Tk_label.isin(SPECIFIC[c])]
        point = tvd(probs(g.T0_label.tolist(), cats), probs(retained.Tk_label.tolist(), cats), cats)
        mode0, tie0 = modal(g.T0_label.tolist())
        mode1, tie1 = modal(retained.Tk_label.tolist()) if len(retained) else ("", True)
        n = len(g)
        vals = []
        changed = 0
        undefined = 0
        tied = 0
        for _ in range(N):
            take = rng.integers(0, n, n)
            gb = g.iloc[take]
            rb = gb[gb.Tk_label.isin(SPECIFIC[c])]
            if len(rb) == 0:
                undefined += 1
                continue
            vals.append(tvd(probs(gb.T0_label.tolist(), cats), probs(rb.Tk_label.tolist(), cats), cats))
            m0, t0 = modal(gb.T0_label.tolist())
            m1, t1 = modal(rb.Tk_label.tolist())
            if t0 or t1:
                tied += 1
            if m0 != m1:
                changed += 1
        valid = len(vals)
        rows.append({
            "dataset": ds, "construct": c, "transformation": t,
            "N": n, "retained": int(len(retained)),
            "tvd": point,
            "ci_lo": float(np.quantile(vals, 0.025)) if vals else None,
            "ci_hi": float(np.quantile(vals, 0.975)) if vals else None,
            "n_valid": valid, "n_undefined": undefined,
            "mode_original": mode0, "mode_original_tie": tie0,
            "mode_transformed": mode1, "mode_transformed_tie": tie1,
            "mode_changed_point": mode0 != mode1,
            "mode_change_resamples": changed,
            "mode_change_rate": changed / valid if valid else None,
            "resamples_with_a_tie": tied,
            "seed": SEED,
        })
    return pd.DataFrame(rows)


def reliability_matrices() -> dict:
    specs = [
        ("QATD_C2", config.annotation_path("qatd_reliability", "A"), config.annotation_path("qatd_reliability", "B")),
        ("Bridge_SET_P", config.annotation_path("bridge_reliability", "A"), config.annotation_path("bridge_reliability", "B")),
    ]
    out = {}
    for name, pa, pb in specs:
        a = pd.read_csv(pa, dtype=str, keep_default_na=False)
        b = pd.read_csv(pb, dtype=str, keep_default_na=False)
        m = a.merge(b, on="item_id", suffixes=("_A", "_B"))
        block = {"n": int(len(m)), "columns": list(a.columns)}
        for c in ["FU", "KC"]:
            xa = m[f"{c}_CODE_A"].map(clean)
            xb = m[f"{c}_CODE_B"].map(clean)
            kap, po, pe = cohen_kappa(xa.tolist(), xb.tolist())
            ct = pd.crosstab(xa, xb)
            disagree = m.loc[xa.to_numpy() != xb.to_numpy(), [f"{c}_CODE_A", f"{c}_CODE_B"]]
            pairs = Counter(zip(disagree[f"{c}_CODE_A"].map(clean), disagree[f"{c}_CODE_B"].map(clean)))
            block[c] = {
                "n": int(len(m)), "agree": int((xa.to_numpy() == xb.to_numpy()).sum()),
                "kappa": kap, "po": po, "pe": pe,
                "matrix": {str(k): {str(kk): int(vv) for kk, vv in ct.loc[k].items()} for k in ct.index},
                "disagreement_pairs": {f"{x}|{y}": n for (x, y), n in pairs.items()},
            }
        out[name] = block
    return out


def kc_coders(long: pd.DataFrame) -> list[dict]:
    rows = []
    g = long[(long.dataset == "TalkMoves") & (long.construct == "KC") & (long.outcome == "DISTORTION")]
    for _, r in g.iterrows():
        rows.append({
            "transformation": r.transformation,
            "T0": r.T0_label, "Tk": r.Tk_label,
            "coder_T0": r.coder_T0, "coder_Tk": r.coder_Tk,
        })
    return rows


def t3_packet_identity(packs) -> dict:
    """Compare coder-visible T3 text with the rule reconstruction."""
    results = {}
    specs = {
        "QATD": (config.key_path("qatd"), "intervention_id", False),
        "TalkMoves": (config.key_path("talkmoves"), "intervention_id", True),
        "Bridge": (
            config.key_path("bridge"),
            "c_id", True,
        ),
    }
    for ds, (key_path, idcol, teacher) in specs.items():
        key = pd.read_csv(key_path, dtype=str, keep_default_na=False)
        t3 = key[key.t_level == "T3"]
        t0_map = packs[ds]["t0_map"]
        if ds == "QATD":
            sheets = [config.sheet_path("qatd", "A"), config.sheet_path("qatd", "B")]
        elif ds == "TalkMoves":
            sheets = [
                config.sheet_path("talkmoves", "A"),
                config.sheet_path("talkmoves", "B"),
            ]
        else:
            sheets = [
                config.sheet_path("bridge", "A"),
                config.sheet_path("bridge", "B"),
            ]
        text = pd.concat(
            [pd.read_csv(p, dtype=str, keep_default_na=False)[["item_id", "displayed_context"]] for p in sheets],
            ignore_index=True,
        ).drop_duplicates("item_id")
        m = t3.merge(text, on="item_id", how="left")
        mismatch = 0
        checked = 0
        for _, r in m.iterrows():
            src = t0_map.get(str(r[idcol]))
            if src is None:
                continue
            expected = reconstruct_level(src, "T3", packs[ds]["teacher_role"])
            shown = str(r.displayed_context).strip()
            checked += 1
            if shown != expected.strip():
                mismatch += 1
        results[ds] = {"t3_rows": int(len(m)), "compared": checked, "mismatches": mismatch}
    return results


def main() -> None:
    pairs = load_pairs()
    long = long_pairs(pairs)
    print("paired tests...", flush=True)
    paired = paired_tests(long)
    paired.to_csv(OUT / "paired_fu_kc_by_transformation.csv", index=False)
    print(paired.to_string(index=False), flush=True)
    packs = {"QATD": load_qatd(), "TalkMoves": load_talkmoves(), "Bridge": load_bridge()}
    print("adjustment C=1...", flush=True)
    adj = adjustment_c1(long, packs["QATD"])
    (OUT / "qatd_adjustment_C1.json").write_text(json.dumps(adj, indent=2))
    print(json.dumps(adj, indent=2), flush=True)
    print("collection size...", flush=True)
    coll = collection_size(packs)
    coll.to_csv(OUT / "collection_size_sensitivity.csv", index=False)
    struct = full_structural(packs)
    struct.to_csv(OUT / "structural_uniqueness_turns.csv", index=False)
    print(coll.to_string(index=False), flush=True)
    print(struct.to_string(index=False), flush=True)
    props = token_episode_props(packs)
    props.to_csv(OUT / "episode_prefix_retention.csv", index=False)
    print(props.to_string(index=False), flush=True)
    print("tvd modal...", flush=True)
    modal_df = tvd_modal(long)
    modal_df.to_csv(OUT / "tvd_modal_bootstrap.csv", index=False)
    print(modal_df.to_string(index=False), flush=True)
    rel = reliability_matrices()
    (OUT / "reliability_matrices.json").write_text(json.dumps(rel, indent=2))
    coders = kc_coders(long)
    pd.DataFrame(coders).to_csv(OUT / "talkmoves_kc_distortions_coders.csv", index=False)
    print(pd.DataFrame(coders).groupby(["transformation", "coder_T0", "coder_Tk", "T0", "Tk"]).size(), flush=True)
    ident = t3_packet_identity(packs)
    (OUT / "t3_packet_identity.json").write_text(json.dumps(ident, indent=2))
    print("T3 identity", ident, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
