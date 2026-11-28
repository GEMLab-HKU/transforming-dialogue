"""Synthetic unit tests. These do not estimate study parameters."""

from transforming_dialogue.stats import (
    collision_summary,
    decompose,
    outcome_partition,
    truncate_stats,
    tvd,
    wilson_interval,
)


def test_decomposition_identity_and_triangle():
    cats = ["FU0", "FU1", "FU2"]
    t0 = ["FU1"] * 16 + ["FU0"] * 4 + ["FU2"] * 1
    # retain twelve FU1 episodes; nine of them are re-assigned to FU0 under the transformation
    t0_ret = ["FU1"] * 12
    tk_ret = ["FU1"] * 3 + ["FU0"] * 9
    d = decompose(t0, t0_ret, tk_ret, cats)
    assert d["defined"]
    assert d["triangle_holds"]
    for row in d["signed"]:
        assert abs(row["reconstruction_error"]) < 1e-12
        assert abs(row["overall"] - (row["selection"] + row["reassignment"])) < 1e-12
    assert 0 <= d["overall_tvd"] <= 1
    assert 0 <= d["selection_tvd"] <= 1
    assert 0 <= d["reassignment_tvd"] <= 1


def test_selection_tvd_zero_when_all_retained():
    cats = ["KC0", "KC1"]
    labels = ["KC0", "KC0", "KC1"]
    d = decompose(labels, labels, ["KC0", "KC1", "KC1"], cats)
    assert abs(d["selection_tvd"]) < 1e-12
    assert d["triangle_holds"]


def test_empty_retained_is_undefined():
    d = decompose(["KC0", "KC1"], [], [], ["KC0", "KC1"])
    assert d["defined"] is False


def test_omission_marker_not_counted_as_retained_token():
    tokens = ["Please", "compute", "12", "plus", "the", "area", "of", "triangle", "ABC", "now", "please"]
    st = truncate_stats(tokens, 8)
    assert st["truncated"] is True
    assert st["n_retained"] == 8
    assert st["n_removed"] == 3
    assert st["omission_in_retained_count"] is False
    assert st["retained_proportion"] == 8 / 11
    # number and capitalized name are replacements, not deletions
    assert st["n_placeholders_in_retained"] >= 1


def test_zero_token_denominator():
    st = truncate_stats([], 8)
    assert st["proportion_defined"] is False
    assert st["retained_proportion"] is None
    assert st["n_retained"] == 0


def test_outcome_partition_sums():
    specific = {"FU0", "FU1", "FU2", "FU3"}
    rows = [("FU1", "FU1"), ("FU1", "IE"), ("FU1", "FU0"), ("FU1", "NA")]
    got = [outcome_partition(a, b, specific) for a, b in rows]
    assert got == ["PRESERVED", "EVIDENCE_LOSS", "DISTORTION", "SPECIFIC_TO_NA"]
    assert outcome_partition("NA", "IE", specific) == "NOT_IN_PRIMARY"


def test_wilson_bounds():
    p, lo, hi = wilson_interval(0, 12)
    assert p == 0
    assert 0 <= lo <= hi <= 1
    p, lo, hi = wilson_interval(30, 62)
    assert lo < p < hi


def test_collision_ceiling():
    s = collision_summary(["a", "b", "c"], ["x", "y", "z"])
    assert s["unique_record_proportion"] == 1
    assert s["n_collision_groups"] == 0
    s2 = collision_summary(["a", "b", "c"], ["x", "x", "y"])
    assert s2["n_unique_records"] == 1
    assert s2["n_collision_groups"] == 1
    assert s2["max_group_size"] == 2


def test_tvd_identical_is_zero():
    p = {"A": 0.5, "B": 0.5}
    assert tvd(p, p, ["A", "B"]) == 0
