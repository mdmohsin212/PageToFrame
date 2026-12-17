import json

import pytest

from pagetoframe.contracts import Interval
from pagetoframe.verification.comparator import compare_evidence
from pagetoframe.verification.evidence import Detection, PresencePolicy
from pagetoframe.verification.query import parse_question

CAP = parse_question("Is the cap blue?")
COUNT = parse_question("Are two people visible?")
SHOWN = {"W01": Interval(0, 4), "W02": Interval(4, 8)}
POLICY = PresencePolicy(min_frames=2, min_score=0.5, min_span_s=0.5)


def hit(time_s):
    return Detection("cap", time_s, 0.9, (10, 10, 30, 40))


def reply(value, window="W02"):
    return {"observed_value": value, "evidence_window_id": window}


def cap_result(required, detected, *, observed="white"):
    return compare_evidence(
        CAP,
        pages=["Instructions", f"Use a {required} cap."],
        document_reply={"expected_value": required, "page_id": "2"},
        video_reply=json.dumps(reply(observed)),
        shown=SHOWN,
        detections=detected,
        policy=POLICY,
    )


def test_swapping_only_the_guide_preserves_observation_and_flips_the_verdict():
    hits = {"W02": [hit(5), hit(6)]}
    white, blue = cap_result("white", hits), cap_result("blue", hits)
    assert white.observation == blue.observation
    assert white.observation.value == "white"
    assert white.observation.window.interval == SHOWN["W02"]
    assert blue.requirement.page_id == "P2"
    assert (white.verdict, blue.verdict) == ("Match", "Mismatch")


def test_swapping_video_evidence_preserves_document_and_can_flip_the_verdict():
    hits = {"W02": [hit(5), hit(6)]}
    white = cap_result("blue", hits)
    blue = cap_result("blue", hits, observed="blue")
    assert white.requirement == blue.requirement
    assert (white.verdict, blue.verdict) == ("Mismatch", "Match")


@pytest.mark.parametrize("required", ["white", "blue"])
def test_resolving_numeric_pages_cannot_turn_one_detection_into_a_decision(required):
    result = cap_result(required, {"W01": [hit(1)], "W02": [hit(5)]})
    assert result.requirement.status == "verified"
    assert result.verdict == "Insufficient evidence"
    assert result.reasons == ("video.weak_evidence",)
    assert result.observation.window is None and result.observation.value is None


def test_missing_detector_record_is_not_scored_as_a_model_abstention():
    with pytest.raises(ValueError, match="missing detector record"):
        cap_result("blue", {})


def count_result(raw, *, pages=("Visible people count = 0",)):
    return compare_evidence(
        COUNT,
        pages=pages,
        document_reply='{"expected_value":0,"page_id":1}',
        video_reply=raw,
        shown={"W02": SHOWN["W02"]},
    )


def test_zero_and_fenced_json_keep_the_correct_backend_time():
    raw = '```json\n{"observed_value":0,"evidence_window_id":"W02"}\n```'
    result = count_result(raw)
    assert result.verdict == "Match"
    assert result.observation.window.interval == Interval(4, 8)
    assert count_result(reply(1)).verdict == "Mismatch"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "not JSON",
        "[]",
        reply(False),
        reply(None),
        {"expected_value": 0, "page_id": "P1"},
        {**reply(0), "start_s": 4},
        {**reply(0), "verdict": "Match"},
        '{"observed_value":1,"observed_value":0,"evidence_window_id":"W02"}',
        '{"observed_value":0,"evidence_window_id":"W01","evidence_window_id":"W02"}',
    ],
)
def test_invalid_video_replies_cannot_produce_a_verdict(bad):
    result = count_result(bad)
    assert result.verdict == "Insufficient evidence"
    assert result.reasons == ("video.invalid_output",)


def test_unshown_window_is_rejected_even_if_value_is_correct():
    result = count_result(reply(0, "W01"))
    assert result.verdict == "Insufficient evidence"
    assert result.reasons == ("video.unknown_window",)
    assert result.observation.window is None


def test_each_source_retains_its_own_failure_reason():
    result = count_result(reply(None, None), pages=["Visible chairs count = 0"])
    assert result.reasons == ("document.unverified_source", "video.not_observed")
    assert result.verdict == "Insufficient evidence"


def test_video_evidence_does_not_override_a_conflicting_guide():
    result = count_result(reply(0), pages=["Visible people count = 0", "Visible people count = 2"])
    assert result.observation.status == "verified"
    assert result.verdict == "Insufficient evidence"
    assert result.reasons == ("document.conflicting_rules",)
