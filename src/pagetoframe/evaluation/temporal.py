from collections.abc import Iterable
from dataclasses import dataclass

from pagetoframe.contracts import Interval, ReferenceSpan

Span = Interval | ReferenceSpan
EVIDENCE_IOP_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class TemporalScore:
    iop: float
    tiou: float

    @property
    def evidence_hit(self) -> bool:
        return self.iop >= EVIDENCE_IOP_THRESHOLD


def overlap_seconds(first: Span, second: Span) -> float:
    start = max(first.start_s, second.start_s)
    end = min(first.end_s, second.end_s)
    return max(0.0, end - start)


def iop(prediction: Interval, reference: Span) -> float:
    if not isinstance(prediction, Interval):
        raise TypeError("A prediction must be a video Interval")
    return overlap_seconds(prediction, reference) / prediction.duration_s


def tiou(first: Span, second: Span) -> float:
    overlap = overlap_seconds(first, second)
    if overlap == 0:
        return 0.0
    union = max(first.end_s, second.end_s) - min(first.start_s, second.start_s)
    return overlap / union


def _references(intervals: Iterable[Span]) -> tuple[Span, ...]:
    refs = tuple(intervals)
    if not refs:
        raise ValueError("At least one reference interval is required")
    return refs


def score_interval(prediction: Interval | None, references: Iterable[Span]) -> TemporalScore:
    refs = _references(references)
    if prediction is None:
        return TemporalScore(iop=0.0, tiou=0.0)
    return TemporalScore(
        iop=max(iop(prediction, ref) for ref in refs),
        tiou=max(tiou(prediction, ref) for ref in refs),
    )


def has_evidence(windows: Iterable[Interval], references: Iterable[Span]) -> bool:
    refs = _references(references)
    return any(iop(window, ref) >= EVIDENCE_IOP_THRESHOLD for window in windows for ref in refs)
