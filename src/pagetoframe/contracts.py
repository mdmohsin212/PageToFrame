from dataclasses import dataclass
from math import isfinite

def _validation_bounds(start_s: float, end_s: float) -> None:
    for name, value in (("start_s", start_s), ("end_s", end_s)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number in seconds")
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")

    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")


@dataclass