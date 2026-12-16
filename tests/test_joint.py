import pytest

from pagetoframe.contracts import Interval
from pagetoframe.evaluation.joint import (
    MISSING,
    Citation,
    compare_values,
    summarize_documents,
    summarize_joint,
    swap_counts,
    video_ok,
)


@pytest.mark.parametrize(
    ("expected", "seen", "verdict"),
    [
        ("Grey", " gray ", "Match"),
        ("red", "Blue", "Mismatch"),
        (0, 0, "Match"),
        (1, 0, "Mismatch"),
        (1, True, MISSING),
        (False, 0, MISSING),
        (1, "1", MISSING),
        (1, 1.0, MISSING),
        (-1, -1, MISSING),
        ("unknown", "unknown", MISSING),
        (None, "white", MISSING),
        ("white", None, MISSING),
        (None, None, MISSING),
    ],
)
def test_verdict_requires_two_compatible_values(expected, seen, verdict):
    assert compare_values(expected, seen) == verdict


def test_document_scores_distinguish_invalid_output_from_an_absent_rule():
    red = Citation("red", "P1", True)
    missing = Citation(None, None, True)
    invalid = Citation(None, None, False)
    readings = {"G01": (red, missing), "G02": (invalid, invalid), "G03": (missing, missing)}
    refs = {"G01": ["red", "P1"], "G02": [None, None], "G03": [None, None]}
    assert summarize_documents(readings, refs) == {
        "total": 3,
        "raw": 2,
        "checked": 1,
        "present": [0, 1],
        "absent": [1, 2],
    }
    assert not red.matches("red", "P2")
    assert not Citation(True, "P1", True).matches(1, "P1")


@pytest.mark.parametrize(
    ("window", "interval", "grounded", "correct"),
    [
        ("W01", Interval(0, 4), True, True),
        ("W01", Interval(0, 4), False, False),
        ("W01", Interval(4, 8), True, False),
        ("W02", Interval(4, 8), True, False),
        (None, None, False, False),
    ],
)
def test_color_requires_the_accepted_window_interval_and_grounding(
    window, interval, grounded, correct
):
    assert (
        video_ok(
            Citation("white", window, True),
            reference="white",
            allowed=["W01"],
            shown={"W01": Interval(0, 4), "W02": Interval(4, 8)},
            interval=interval,
            requires_grounding=True,
            grounded=grounded,
        )
        is correct
    )


def test_missing_object_has_no_citation_or_interval():
    options = dict(reference=None, allowed=[], shown={}, requires_grounding=True, grounded=False)
    assert video_ok(Citation(None, None, True), interval=None, **options)
    assert not video_ok(Citation(None, "W01", True), interval=None, **options)
    assert not video_ok(Citation(None, None, True), interval=Interval(0, 4), **options)
    assert not video_ok(Citation(None, None, False), interval=None, **options)


def test_correct_abstention_can_still_fail_strict_scoring():
    rows = {
        "J01": {"case_id": "J01", "reference": MISSING, "verdict": MISSING, "passed": False},
        "J02": {"case_id": "J02", "reference": MISSING, "verdict": "Mismatch", "passed": False},
    }
    j1, diagnostics = summarize_joint(
        rows, invalid_guides=["G01"], invalid_video=[], guide_pairs=[], clip_pairs=[]
    )
    assert j1["verdict_only"] == diagnostics["abstained_on_missing"] == [1, 2]
    assert j1["strict_missing"] == [0, 2]
    assert j1["confident_on_missing"] == ["J02"]


@pytest.mark.parametrize("guide_swap", [True, False])
def test_swaps_require_both_correct_evidence_and_a_verdict_flip(guide_swap):
    a = dict(scene="V01", guide="G01", observed=1, verdict="Match", passed=True)
    b = dict(a, verdict="Mismatch")
    if guide_swap:
        b["guide"] = "G02"
    else:
        b.update(scene="V02", observed=2)
    rows = {"J01": a, "J02": b}
    assert swap_counts(rows, [[1, 2]], guide_swap=guide_swap) == ([1, 1], [1, 1])
    b["passed"] = False
    assert swap_counts(rows, [[1, 2]], guide_swap=guide_swap) == ([1, 1], [0, 1])
    with pytest.raises(ValueError, match="swap pair"):
        swap_counts(rows, [[1, 2], [2, 1]], guide_swap=guide_swap)
