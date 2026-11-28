"""Unit tests for the deterministic transformations on synthetic text."""

import pandas as pd

from transforming_dialogue.transforms import (
    render,
    t1_pseudonymize,
    t2_generalize,
    t3_abstract,
    t4_rewrite,
    transform_episode,
)


def test_t1_replaces_names_with_stable_indices():
    names = ["Alice", "Bob", "Carol"]
    text = "Alice asked Bob and Carol; then alice thanked bob."
    out = t1_pseudonymize(text, names)
    assert "Alice" not in out and "Bob" not in out and "Carol" not in out
    assert out.count("STUDENT_") == 5


def test_t1_is_deterministic_for_equal_length_names():
    # Equal-length names must be numbered identically regardless of input order.
    a = t1_pseudonymize("Ann met Bob and Cat", ["Ann", "Bob", "Cat"])
    b = t1_pseudonymize("Ann met Bob and Cat", ["Cat", "Bob", "Ann"])
    assert a == b == "STUDENT_1 met STUDENT_2 and STUDENT_3"


def test_t1_masks_contact_strings():
    out = t1_pseudonymize("mail me at kid@example.com or 07700 900123 456", [])
    assert "[EMAIL]" in out and "[PHONE]" in out


def test_t2_generalizes_setting_cues():
    out = t2_generalize("In Year 9 on Monday at school we did work today")
    assert "secondary grade" in out
    assert "weekday" in out
    assert "educational institution" in out
    assert "a recent day" in out


def test_t3_keeps_only_role_and_act():
    assert t3_abstract("What is 3 + 4?", True) == "TUTOR performs a question move."
    assert t3_abstract("Because it is even", False) == "STUDENT performs a explanation move."
    assert "3" not in t3_abstract("It is 3", False)


def test_t4_keeps_eight_tokens_and_marks_omission():
    out = t4_rewrite("Please compute 12 plus the area of triangle ABC right now today")
    assert out.endswith("[specific problem content omitted]")
    assert "[NUM]" in out
    assert len(out.replace("[specific problem content omitted]", "").split()) == 8
    short = t4_rewrite("ok thanks")
    assert "omitted" not in short


def test_transform_episode_levels_and_roles():
    turns = pd.DataFrame(
        {
            "MessageString": ["Hi Maria, what is 2 + 2?", "Four because 2 and 2 make four", "Good, Maria."],
            "IsTutor": [1, 0, 1],
        }
    )
    levels = transform_episode(turns)
    assert set(levels) == {"T0", "T1", "T2", "T3", "T4"}
    assert render(levels["T0"], "tx").splitlines()[0].startswith("TUTOR: Hi Maria")
    assert "Maria" not in render(levels["T1"], "tx")
    t3 = render(levels["T3"], "tx").splitlines()
    assert t3[0] == "TUTOR: TUTOR performs a greeting move."
    assert len(t3) == 3
