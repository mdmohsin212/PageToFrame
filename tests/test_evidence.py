import pytest

from pagetoframe.contracts import Interval
from pagetoframe.verification.evidence import Detection, PresencePolicy, check_presence

SHOWN = {"W01": Interval(4, 8), "W02": Interval(8, 12)}
BOX = (20, 30, 70, 90)
POLICY = PresencePolicy(min_frames=2, min_score=0.5, min_span_s=0.5)


def hit(time_s, score=0.8, subject="cap", box=BOX):
    return Detection(subject, time_s, score, box)


def check(first, *, second=(), window_id="W01", policy=POLICY):
    return check_presence(
        subject="cap",
        window_id=window_id,
        shown=SHOWN,
        detections={"W01": first, "W02": second},
        policy=policy,
    )


def test_same_subject_in_two_windows_does_not_count_twice_in_either():
    for selected in SHOWN:
        result = check([hit(6)], second=[hit(9)], window_id=selected)
        assert result.status == "weak_evidence"
        assert not result.supported
        assert len(result.hits) == 1


def test_repeated_frame_and_multiple_boxes_count_once_even_with_no_span_requirement():
    strongest = hit(5, 0.99, box=(1, 2, 3, 4))
    result = check([hit(5), strongest, strongest], policy=PresencePolicy(2, 0.5, 0))
    assert result.hits == (strongest,)
    assert not result.supported


def test_support_is_chronological_and_includes_exact_thresholds():
    first = hit(4, 0.5, "  CAP ")
    last = hit(4.5)
    result = check([last, first], second=[hit(8)])
    assert result.supported
    assert result.hits == (first, last)


def test_policy_is_an_input_and_not_a_global_cutoff():
    frames = [hit(4), hit(5)]
    assert check(frames).supported
    assert not check(frames, policy=PresencePolicy(3, 0.5, 0.5)).supported


def test_decimal_time_boundary_is_inclusive_without_rounding_shorter_spans_up():
    policy = PresencePolicy(2, 0.5, 0.1)
    assert check([hit(4.2), hit(4.3)], policy=policy).supported
    assert not check([hit(4.2), hit(4.29999)], policy=policy).supported


def test_box_selection_does_not_depend_on_detector_order():
    a, b = hit(5), hit(5, box=(10, 10, 60, 60))
    assert check([a, b, hit(6)]) == check([hit(6), b, a])


@pytest.mark.parametrize(
    ("hits", "reason"),
    [
        ([], "no_detection"),
        ([hit(4, 0.49), hit(6, 0.3)], "no_detection"),
        ([hit(4, subject="baseball cap"), hit(5, subject="cup")], "no_detection"),
        ([hit(4, 1.0)], "weak_evidence"),
        ([hit(4), hit(4.49)], "weak_evidence"),
        ([hit(4), hit(6, subject="bucket")], "weak_evidence"),
    ],
)
def test_insufficient_support_has_an_explicit_reason(hits, reason):
    result = check(hits)
    assert not result.supported
    assert result.status == reason


@pytest.mark.parametrize(("window", "reason"), [(None, "no_window"), ("W03", "unknown_window")])
def test_no_fallback_to_other_windows(window, reason):
    result = check([hit(4), hit(5)], window_id=window)
    assert result.status == reason
    assert not result.hits


def test_missing_detector_output_is_different_from_no_hits():
    with pytest.raises(ValueError, match="missing detector record"):
        check_presence(subject="cap", window_id="W01", shown=SHOWN, detections={}, policy=POLICY)


@pytest.mark.parametrize("outside", [3.999, 8.0])
def test_wrong_frame_assignment_is_an_error(outside):
    with pytest.raises(ValueError, match="outside W01"):
        check([hit(4), hit(5), hit(outside)])


@pytest.mark.parametrize(
    "args",
    [
        {"time_s": True},
        {"time_s": float("nan")},
        {"time_s": -1},
        {"score": float("inf")},
        {"score": 1.01},
        {"subject": "  "},
        {"box": (1, 2, 1, 4)},
        {"box": (1, 4, 3, 2)},
        {"box": (1, 2, 3, float("nan"))},
        {"box": (-1, 0, 3, 4)},
    ],
)
def test_malformed_detection_is_rejected(args):
    with pytest.raises(ValueError):
        hit(**{"time_s": 5, **args})


@pytest.mark.parametrize("args", [(True, 0, 0), (0, 0, 0), (1, -0.1, 0), (2, 0.5, -1)])
def test_invalid_policy_is_rejected(args):
    with pytest.raises(ValueError):
        PresencePolicy(*args)
