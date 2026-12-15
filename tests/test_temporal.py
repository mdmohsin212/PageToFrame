from dataclasses import FrozenInstanceError
from math import inf, nan, nextafter

import pytest

from pagetoframe.contracts import Interval, ReferenceSpan
from pagetoframe.evaluation.temporal import has_evidence, iop, overlap_seconds, score_interval, tiou


def test_interval_preserves_seconds_and_is_immutable() -> None:
    window = Interval(1.25, 5.5)
    assert window.duration_s == 4.25
    with pytest.raises(FrozenInstanceError):
        window.end_s = 6.0


@pytest.mark.parametrize(
    ("start", "end"), [(-0.01, 4), (2, 2), (3, 1), (nan, 1), (0, nan), (-inf, 1), (0, inf)]
)
def test_invalid_bounds_are_rejected(start: float, end: float) -> None:
    with pytest.raises(ValueError):
        Interval(start, end)


@pytest.mark.parametrize(("start", "end"), [(False, 1), (0, True), ("0", 4), (0, None)])
def test_non_numeric_bounds_are_rejected(start: object, end: object) -> None:
    with pytest.raises(TypeError):
        Interval(start, end)


def test_annotation_can_extend_before_zero_without_becoming_a_prediction() -> None:
    reference = ReferenceSpan(-0.2, 6)
    result = score_interval(Interval(0, 4), [reference])

    assert result.iop == 1
    assert result.tiou == pytest.approx(4 / 6.2)

    with pytest.raises(TypeError, match="Interval"):
        score_interval(reference, [reference])


def test_out_of_clip_reference_end_is_preserved() -> None:
    result = score_interval(Interval(6, 10), [ReferenceSpan(8, 10.25)])
    assert result.iop == 0.5
    assert result.tiou == pytest.approx(2 / 4.25)


@pytest.mark.parametrize(("start", "end"), [(0, 0), (3, -1), (nan, 1), (0, inf)])
def test_reference_must_still_be_finite_and_increasing(start: float, end: float) -> None:
    with pytest.raises(ValueError):
        ReferenceSpan(start, end)


def test_half_coverage_passes_even_when_tiou_is_lower() -> None:
    prediction, reference = Interval(0, 4), Interval(2, 6)
    result = score_interval(prediction, [reference])

    assert overlap_seconds(prediction, reference) == 2
    assert result.iop == 0.5
    assert result.tiou == pytest.approx(1 / 3)
    assert result.evidence_hit
    assert has_evidence([prediction], [reference])


def test_just_below_half_fails_without_rounding() -> None:
    prediction = Interval(0, 4)
    reference = Interval(0, nextafter(2.0, 0.0))
    result = score_interval(prediction, [reference])

    assert result.iop < 0.5
    assert not result.evidence_hit
    assert not has_evidence([prediction], [reference])


@pytest.mark.parametrize("start", [4, 5])
def test_touching_and_disjoint_windows_have_no_overlap(start: int) -> None:
    prediction, reference = Interval(0, 4), Interval(start, 8)
    assert overlap_seconds(prediction, reference) == 0
    assert iop(prediction, reference) == tiou(prediction, reference) == 0


def test_iop_uses_prediction_duration_while_tiou_is_symmetric() -> None:
    short, long = Interval(1, 2), Interval(0, 4)
    assert iop(short, long) == 1
    assert iop(long, short) == 0.25
    assert tiou(short, long) == tiou(long, short) == 0.25


def test_references_are_scored_independently_for_each_metric() -> None:
    refs = [Interval(0, 20), Interval(1, 4)]
    result = score_interval(Interval(0, 4), iter(refs))
    assert result.iop == 1
    assert result.tiou == 0.75
    assert result == score_interval(Interval(0, 4), reversed(refs))


def test_separate_fragments_do_not_combine_into_a_hit() -> None:
    result = score_interval(Interval(0, 4), [Interval(0, 1), Interval(3, 4)])
    assert result.iop == 0.25
    assert not result.evidence_hit


def test_shortlist_hit_does_not_guarantee_correct_selection() -> None:
    windows = [Interval(0, 4), Interval(8, 12)]
    refs = [Interval(20, 24), Interval(9, 12)]
    assert has_evidence(iter(windows), iter(refs))
    assert not score_interval(windows[0], refs).evidence_hit
    assert score_interval(windows[1], refs).iop == 0.75
    assert not has_evidence([], refs)


def test_missing_prediction_gets_no_evidence_credit() -> None:
    result = score_interval(None, [Interval(0, 4)])
    assert result.iop == result.tiou == 0
    assert not result.evidence_hit


def test_missing_annotations_raise_instead_of_silently_counting_as_misses() -> None:
    with pytest.raises(ValueError, match="reference"):
        score_interval(None, [])
    with pytest.raises(ValueError, match="reference"):
        has_evidence([], [])
