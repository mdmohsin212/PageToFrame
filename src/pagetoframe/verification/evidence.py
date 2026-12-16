from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from typing import Literal

from pagetoframe.contracts import Interval


def _subject(label: str) -> str:
    if not isinstance(label, str) or not label.strip():
        raise ValueError("subject must be a non-empty label")
    return " ".join(label.casefold().split())


def _number(value: float, name: str, *, upper: float = float("inf")) -> None:
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True, slots=True)
class Detection:
    subject: str
    time_s: float
    score: float
    bbox_xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "subject", _subject(self.subject))
        _number(self.time_s, "time_s")
        _number(self.score, "score", upper=1)
        if not isinstance(self.bbox_xyxy, tuple) or len(self.bbox_xyxy) != 4:
            raise ValueError("bbox_xyxy must be a tuple of four coordinates")
        for coordinate in self.bbox_xyxy:
            _number(coordinate, "box coordinate")
        x1, y1, x2, y2 = self.bbox_xyxy
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box must have positive area")


@dataclass(frozen=True, slots=True)
class PresencePolicy:
    min_frames: int
    min_score: float
    min_span_s: float

    def __post_init__(self) -> None:
        if type(self.min_frames) is not int or self.min_frames < 1:
            raise ValueError("min_frames must be a positive integer")
        _number(self.min_score, "min_score", upper=1)
        _number(self.min_span_s, "min_span_s")


@dataclass(frozen=True, slots=True)
class PresenceCheck:
    status: Literal["no_window", "unknown_window", "no_detection", "weak_evidence", "supported"]
    hits: tuple[Detection, ...] = ()

    @property
    def supported(self) -> bool:
        return self.status == "supported"


def check_presence(
    *,
    subject: str,
    window_id: str | None,
    shown: Mapping[str, Interval],
    detections: Mapping[str, Sequence[Detection]],
    policy: PresencePolicy,
) -> PresenceCheck:
    target = _subject(subject)

    if window_id is None:
        return PresenceCheck("no_window")
    if not isinstance(window_id, str) or window_id not in shown:
        return PresenceCheck("unknown_window")
    if window_id not in detections:
        raise ValueError(f"missing detector record for {window_id}")

    interval = shown[window_id]
    best: dict[float, Detection] = {}

    for hit in detections[window_id]:
        if not interval.start_s <= hit.time_s < interval.end_s:
            raise ValueError(f"frame time outside {window_id}")
        if hit.subject != target or hit.score < policy.min_score:
            continue

        previous = best.get(hit.time_s)
        if previous is None or (hit.score, hit.bbox_xyxy) > (previous.score, previous.bbox_xyxy):
            best[hit.time_s] = hit

    if not best:
        return PresenceCheck("no_detection")

    hits = tuple(best[t] for t in sorted(best))
    span = hits[-1].time_s - hits[0].time_s

    enough_time = span >= policy.min_span_s or (
        span > 0 and isclose(span, policy.min_span_s, rel_tol=0, abs_tol=1e-9)
    )
    if len(hits) < policy.min_frames or not enough_time:
        return PresenceCheck("weak_evidence", hits)

    return PresenceCheck("supported", hits)
