from dataclasses import dataclass
from math import isfinite


def _validate_bounds(start_s: float, end_s: float) -> None:
    for name, value in (("start_s", start_s), ("end_s", end_s)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number in seconds")
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")

    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")


@dataclass(frozen=True, slots=True)
class Interval:
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        _validate_bounds(self.start_s, self.end_s)
        if self.start_s < 0:
            raise ValueError("start_s must be non-negative")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True, slots=True)
class ReferenceSpan:
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        _validate_bounds(self.start_s, self.end_s)
