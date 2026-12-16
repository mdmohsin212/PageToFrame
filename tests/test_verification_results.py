import json
from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from pagetoframe import values
from pagetoframe.contracts import Interval
from pagetoframe.evaluation import joint
from pagetoframe.verification.evidence import Detection, PresencePolicy
from pagetoframe.verification.results import (
    Observation,
    Requirement,
    Target,
    VerificationResult,
    Window,
)

CAP = Target("cap", "color")
PEOPLE = Target("people", "count")
SHOWN = {"W01": Interval(4, 8), "W02": Interval(8, 12)}
POLICY = PresencePolicy(min_frames=2, min_score=0.5, min_span_s=0.5)


def reply(value, wid="W01"):
    return {"observed_value": value, "evidence_window_id": wid}


def hit(time_s, subject="cap"):
    return Detection(subject, time_s, 0.8, (4, 6, 40, 48))


def test_legacy_replay_and_verification_use_the_same_functions():
    assert joint.normalize is values.normalize
    assert joint.compare_values is values.compare_values


def test_target_contains_only_the_subject_and_attribute():
    assert asdict(Target("  Coffee   MUG ", "color")) == {
        "subject": "coffee mug",
        "attribute": "color",
    }


@pytest.mark.parametrize(
    ("subject", "attribute"), [("", "color"), ("  ", "count"), ("cap", "size")]
)
def test_bad_target_is_rejected(subject, attribute):
    with pytest.raises(ValueError):
        Target(subject, attribute)


@pytest.mark.parametrize("page", [None, 2, "2", "P0", "P4", "P02"])
def test_reader_must_resolve_pages_before_building_a_verified_requirement(page):
    with pytest.raises(ValueError, match="page ID"):
        Requirement(CAP, "verified", "blue", page, "Use a blue cap.")


def test_a_value_without_a_quote_cannot_be_verified():
    with pytest.raises(ValueError, match="quote"):
        Requirement(PEOPLE, "verified", 0, "P1", "  ")


@pytest.mark.parametrize("value", [False, True, -1, 1.0, "1", None])
def test_invalid_counts_do_not_become_zero(value):
    with pytest.raises(ValueError, match="value"):
        Requirement(PEOPLE, "verified", value, "P1", "Visible people count = 0")
    seen = Observation(PEOPLE, reply(value), SHOWN)
    assert seen.status == "invalid_output" and seen.value is None


@pytest.mark.parametrize(("number", "expected"), [(0, "Match"), (1, "Mismatch")])
def test_zero_is_a_valid_count_with_a_real_interval(number, expected):
    rule = Requirement(PEOPLE, "verified", 0, "P1", "Visible people count = 0")
    seen = Observation(PEOPLE, reply(number, "W02"), SHOWN)
    result = VerificationResult(rule, seen)
    assert seen.window == Window("W02", Interval(8, 12))
    assert result.verdict == expected and not result.reasons


def test_guide_swap_keeps_the_same_observation_and_backend_evidence():
    raw, shown = reply("Grey"), dict(SHOWN)
    seen = Observation(CAP, raw, shown, {"W01": [hit(5), hit(6)]}, POLICY)
    raw["observed_value"] = "blue"
    shown.clear()
    gray = Requirement(CAP, "verified", " GRAY ", "P2", "Use a gray cap.")
    blue = Requirement(CAP, "verified", "blue", "P2", "Use a blue cap.")
    assert seen.value == "gray" and seen.hits == (hit(5), hit(6))
    assert seen.window == Window("W01", Interval(4, 8))
    assert VerificationResult(gray, seen).verdict == "Match"
    assert VerificationResult(blue, seen).verdict == "Mismatch"


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (None, "invalid_output"),
        ({}, "invalid_output"),
        (reply(None, None), "not_observed"),
        (reply("blue", None), "invalid_output"),
        (reply("unknown"), "invalid_output"),
        (reply("red", "W03"), "unknown_window"),
        ({**reply("red"), "interval_s": [0, 4]}, "invalid_output"),
    ],
)
def test_bad_or_empty_reply_never_creates_a_citation(raw, reason):
    seen = Observation(CAP, raw, SHOWN)
    assert seen.status == reason
    assert seen.window is None and seen.value is None and not seen.hits


@pytest.mark.parametrize(
    ("hits", "reason"),
    [
        ([], "no_detection"),
        ([hit(5), hit(5)], "weak_evidence"),
        ([hit(5), hit(6, "bucket")], "weak_evidence"),
    ],
)
def test_a_valid_page_does_not_turn_weak_evidence_into_a_mismatch(hits, reason):
    rule = Requirement(CAP, "verified", "blue", "P2", "Use a blue cap.")
    seen = Observation(CAP, reply("white"), SHOWN, {"W01": hits, "W02": [hit(9)]}, POLICY)
    result = VerificationResult(rule, seen)
    assert result.verdict == "Insufficient evidence"
    assert result.reasons == (f"video.{reason}",)
    assert seen.value is None and seen.window is None


def test_detector_failure_is_an_execution_error():
    with pytest.raises(ValueError, match="presence policy"):
        Observation(CAP, reply("white"), SHOWN)
    with pytest.raises(ValueError, match="missing detector record"):
        Observation(CAP, reply("white"), SHOWN, {}, POLICY)


def test_unverified_rule_cannot_retain_a_value_or_citation():
    with pytest.raises(ValueError, match="unverified"):
        Requirement(PEOPLE, "missing_rule", 0)
    with pytest.raises(ValueError, match="unverified"):
        Requirement(CAP, "unverified_source", page_id="P1")


def test_both_reasons_are_preserved_and_the_verdict_cannot_be_overridden():
    rule = Requirement(CAP, "missing_rule")
    seen = Observation(CAP, reply(None, None), SHOWN)
    result = VerificationResult(rule, seen)
    record = json.loads(json.dumps(asdict(result)))
    assert record["reasons"] == ["document.missing_rule", "video.not_observed"]
    assert record["verdict"] == "Insufficient evidence"
    with pytest.raises(FrozenInstanceError):
        result.verdict = "Match"
    with pytest.raises((ValueError, TypeError), match="verdict"):
        replace(result, verdict="Match")


def test_do_not_compare_unrelated_targets():
    rule = Requirement(Target("chairs", "count"), "verified", 2, "P1", "Use two chairs.")
    with pytest.raises(ValueError, match="targets differ"):
        VerificationResult(rule, Observation(PEOPLE, reply(2), SHOWN))


@pytest.mark.parametrize(
    "status",
    [
        "missing_rule",
        "conflicting_rules",
        "unsupported_rule",
        "invalid_output",
        "unverified_source",
    ],
)
def test_good_video_cannot_substitute_for_unverified_document_evidence(status):
    rule = Requirement(PEOPLE, status)
    seen = Observation(PEOPLE, reply(2), SHOWN)
    result = VerificationResult(rule, seen)
    assert result.verdict == "Insufficient evidence"
    assert result.reasons == (f"document.{status}",)
    assert result.observation.window == Window("W01", Interval(4, 8))


def test_serialized_result_retains_evidence_and_excludes_unselected_inputs():
    rule = Requirement(CAP, "verified", "red", "P3", "Use a red cap.")
    detections = {"W01": [hit(5), hit(6)], "W02": [hit(9)]}
    seen = Observation(CAP, reply("red"), SHOWN, detections, POLICY)
    record = json.loads(json.dumps(asdict(VerificationResult(rule, seen))))
    assert record["requirement"]["page_id"] == "P3"
    assert record["observation"]["window"] == {
        "window_id": "W01",
        "interval": {"start_s": 4, "end_s": 8},
    }
    assert [h["time_s"] for h in record["observation"]["hits"]] == [5, 6]
    assert set(record["observation"]) == {"target", "status", "value", "window", "hits"}
