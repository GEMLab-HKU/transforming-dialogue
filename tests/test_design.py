"""Checks on the frozen episode manifests (no raw data required)."""

import pandas as pd

from transforming_dialogue import config

EXPECTED = {"qatd_episodes.csv": 250, "talkmoves_episodes.csv": 120, "bridge_episodes.csv": 48}


def test_manifest_sizes_and_uniqueness():
    for name, n in EXPECTED.items():
        df = pd.read_csv(config.DESIGN_DIR / name, dtype=str)
        assert list(df.columns) == ["episode_id"]
        assert len(df) == n
        assert df.episode_id.is_unique


def test_latin_square_blocks_cover_all_conditions():
    from transforming_dialogue.materials import _assignment

    for n in EXPECTED.values():
        conds = [_assignment(i) for i in range(n)]
        for t in config.T_LEVELS:
            count = sum(c[0] == t for c in conds)
            assert abs(count - n / 4) <= 1
        # opposite coders always see T0 and the transformed condition
        assert all(c[1] != c[2] for c in conds)
        for coder in "AB":
            t0 = sum(c[1] == coder for c in conds)
            assert abs(t0 - n / 2) <= 1


def test_checksum_table_lists_every_required_raw_file():
    ref = pd.read_csv(config.DESIGN_DIR / "raw_checksums.csv", dtype=str)
    assert "qatd2k/train.csv" in set(ref.file)
    assert {"bridge/official_hf/train.json", "bridge/official_hf/validation.json", "bridge/official_hf/test.json"} <= set(ref.file)
    assert sum(f.startswith("talkmoves/") for f in ref.file) == 120
    assert ref.sha256.str.len().eq(64).all()
