"""Materials regeneration checks. Skipped when the raw corpora are not available."""

import pandas as pd
import pytest

from transforming_dialogue import config


def _have_raw():
    try:
        for ds in config.DATASETS:
            config.resolve_raw(ds)
        return True
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _have_raw(), reason="raw corpora not found (see README)")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from transforming_dialogue import materials

    config.WORK_DIR = tmp_path_factory.mktemp("work")
    return materials.build_all()


def test_each_episode_has_t0_and_one_transformation(built):
    for ds, key in built.items():
        per = key.groupby(key.columns[1] if ds != "bridge" else "c_id")
        assert (per.size() == 2).all()
        assert set(key.pair_role) == {"T0", "TRANSFORM"}


def test_no_coder_sees_two_conditions_of_one_episode(built):
    for ds, key in built.items():
        epi = "c_id" if ds == "bridge" else "intervention_id"
        n = key.groupby(["assigned_coder", epi]).size()
        assert (n == 1).all()


def test_sheets_are_blank_and_item_ids_opaque(built):
    for ds in config.DATASETS:
        for coder in "AB":
            sheet = pd.read_csv(config.sheet_path(ds, coder), dtype=str, keep_default_na=False)
            for col in [c for c in sheet.columns if c.endswith("_CODE") or c.endswith("_CONFIDENCE")]:
                assert (sheet[col] == "").all()
            assert sheet.item_id.str.match(r"^I1[A-Z0-9]*-[0-9A-F]{10}$").all()


def test_t3_and_t4_sheets_match_rule_reconstruction(built):
    from transforming_dialogue.linkage import load_bridge, load_qatd, load_talkmoves, reconstruct_level

    packs = {"qatd": load_qatd(), "talkmoves": load_talkmoves(), "bridge": load_bridge()}
    for ds, pack in packs.items():
        q = pack["queries"]
        for level in ("T3", "T4"):
            sub = q[q.t_level == level]
            assert len(sub) > 0
            for eid, text in zip(sub.episode_id, sub.text):
                assert reconstruct_level(pack["t0_map"][str(eid)], level, pack["teacher_role"]).strip() == text.strip()


def test_bridge_selection_matches_frozen_design():
    from transforming_dialogue import materials

    _, tx = materials.select_bridge()
    design = pd.read_csv(config.DESIGN_DIR / "bridge_episodes.csv", dtype=str).episode_id.tolist()
    assert [r["c_id"] for r in tx] == design
