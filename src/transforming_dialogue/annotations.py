"""Join returned annotation sheets with the regenerated item keys.

Annotation sheets are user-supplied inputs. They are never written by this
package and never committed (``annotations/`` is git-ignored). Expected files,
relative to ``annotations/``:

    qatd_transformation_coderA.csv      qatd_transformation_coderB.csv
    talkmoves_transformation_coderA.csv talkmoves_transformation_coderB.csv
    bridge_transformation_coderA.csv    bridge_transformation_coderB.csv
    qatd_reliability_coderA.csv         qatd_reliability_coderB.csv
    bridge_reliability_coderA.csv       bridge_reliability_coderB.csv

Every file uses the sheet layout documented in the README
(``item_id`` plus the eight code/confidence columns).
"""

from __future__ import annotations

import pandas as pd

from . import config

CONSTRUCTS = ("KC", "FU", "MR", "HS")
VALID = {
    "KC": {"KC0", "KC1", "KC2", "IE"},
    "FU": {"FU0", "FU1", "FU2", "FU3", "NA", "IE"},
    "MR": {"MR0", "MR1", "MR2", "MR3", "IE"},
    "HS": {"NA", "HS1", "HS2", "IE"},
}
TRANSFORMATION_SHEET = {
    "qatd": "qatd_transformation",
    "talkmoves": "talkmoves_transformation",
    "bridge": "bridge_transformation",
}
EPISODE_COL = {"qatd": "intervention_id", "talkmoves": "intervention_id", "bridge": "c_id"}


class AnnotationError(RuntimeError):
    pass


def annotations_available() -> bool:
    return all(
        config.annotation_path(TRANSFORMATION_SHEET[ds], c).exists() for ds in config.DATASETS for c in "AB"
    )


def read_sheet(path) -> pd.DataFrame:
    if not path.exists():
        raise AnnotationError(f"Missing annotation sheet: {path} (see README)")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in ("item_id",) + tuple(f"{c}_CODE" for c in CONSTRUCTS):
        if col not in df.columns:
            raise AnnotationError(f"{path.name}: missing column '{col}'")
    for c in df.columns:
        if c.endswith("_CODE") or c.endswith("_CONFIDENCE"):
            df[c] = df[c].str.strip()
    return df


def validate_codes(df: pd.DataFrame, label: str) -> None:
    for c in CONSTRUCTS:
        bad = sorted(set(df[f"{c}_CODE"]) - VALID[c])
        if bad:
            raise AnnotationError(f"{label}: invalid {c} codes {bad}")


def build_pairs(dataset: str) -> pd.DataFrame:
    """Paired T0/Tk table for one corpus (one row per episode)."""
    key = pd.read_csv(config.key_path(dataset), dtype=str, keep_default_na=False)
    name = TRANSFORMATION_SHEET[dataset]
    frames = []
    for coder in "AB":
        sheet = read_sheet(config.annotation_path(name, coder))
        validate_codes(sheet, f"{name}_coder{coder}")
        sheet["_coder"] = f"coder{coder}"
        frames.append(sheet)
    sheets = pd.concat(frames, ignore_index=True)
    if sheets.item_id.duplicated().any():
        raise AnnotationError(f"{name}: duplicated item ids across coders")
    merged = key.merge(sheets, on="item_id", how="left")
    if merged["_coder"].isna().any():
        raise AnnotationError(f"{name}: {int(merged['_coder'].isna().sum())} key items without annotation")
    if (merged["_coder"] != merged["assigned_coder"]).any():
        raise AnnotationError(f"{name}: item returned by a coder it was not assigned to")

    epi = EPISODE_COL[dataset]
    t0 = merged[merged.pair_role == "T0"].reset_index(drop=True)
    tk = merged[merged.pair_role == "TRANSFORM"].reset_index(drop=True)
    paired = t0.merge(tk, on=epi, suffixes=("_T0", "_Tk"))
    if len(paired) != len(t0) or len(t0) != len(tk):
        raise AnnotationError(f"{name}: unbalanced T0/Tk pairs")
    out = pd.DataFrame(
        {
            epi: paired[epi],
            "transform": paired["t_level_Tk"],
            "item_id_T0": paired["item_id_T0"],
            "item_id_Tk": paired["item_id_Tk"],
            "assigned_coder_T0": paired["assigned_coder_T0"],
            "assigned_coder_Tk": paired["assigned_coder_Tk"],
        }
    )
    if dataset == "qatd":
        out["n_turns_T0"] = paired["n_turns_T0"]
    for c in CONSTRUCTS:
        out[f"{c}_CODE_T0"] = paired[f"{c}_CODE_T0"]
        out[f"{c}_CODE_Tk"] = paired[f"{c}_CODE_Tk"]
        if dataset == "qatd":
            out[f"{c}_CONFIDENCE_T0"] = paired[f"{c}_CONFIDENCE_T0"]
            out[f"{c}_CONFIDENCE_Tk"] = paired[f"{c}_CONFIDENCE_Tk"]
    if dataset == "qatd":
        order = [epi, "transform", "item_id_T0", "item_id_Tk", "assigned_coder_T0", "assigned_coder_Tk", "n_turns_T0"]
        for c in CONSTRUCTS:
            order += [f"{c}_CODE_T0", f"{c}_CODE_Tk", f"{c}_CONFIDENCE_T0", f"{c}_CONFIDENCE_Tk"]
        out = out[order]
    return out


def build_all_pairs() -> dict[str, pd.DataFrame]:
    result = {}
    for ds in config.DATASETS:
        df = build_pairs(ds)
        df.to_csv(config.pairs_path(ds), index=False)
        result[ds] = df
    return result
