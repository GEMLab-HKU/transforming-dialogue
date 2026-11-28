"""Round-trip test of the annotation join using synthetic (non-study) codes."""

import pandas as pd
import pytest

from transforming_dialogue import annotations, config

from test_materials import _have_raw  # noqa: E402

pytestmark = pytest.mark.skipif(not _have_raw(), reason="raw corpora not found (see README)")


def test_join_on_synthetic_sheets(tmp_path, monkeypatch):
    from transforming_dialogue import materials

    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "ANNOTATIONS_DIR", tmp_path / "ann")
    (tmp_path / "ann").mkdir()
    materials.build_all()
    for ds in config.DATASETS:
        for coder in "AB":
            sheet = pd.read_csv(config.sheet_path(ds, coder), dtype=str, keep_default_na=False)
            sheet["KC_CODE"], sheet["FU_CODE"], sheet["MR_CODE"], sheet["HS_CODE"] = "KC0", "FU0", "MR0", "NA"
            for c in ("KC", "FU", "MR", "HS"):
                sheet[f"{c}_CONFIDENCE"] = "2"
            sheet.to_csv(config.annotation_path(annotations.TRANSFORMATION_SHEET[ds], coder), index=False)
    pairs = annotations.build_all_pairs()
    assert {k: len(v) for k, v in pairs.items()} == {"qatd": 250, "talkmoves": 120, "bridge": 48}
    assert (pairs["qatd"].KC_CODE_T0 == "KC0").all()


def test_invalid_code_is_rejected(tmp_path, monkeypatch):
    bad = pd.DataFrame({"item_id": ["x"], "KC_CODE": ["KC9"], "FU_CODE": ["FU1"], "MR_CODE": ["MR0"], "HS_CODE": ["NA"]})
    with pytest.raises(annotations.AnnotationError):
        annotations.validate_codes(bad, "synthetic")
