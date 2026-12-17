from collections.abc import Sequence
from math import isfinite

from pagetoframe.contracts import Interval
from pagetoframe.evaluation.temporal import tiou
from pagetoframe.media.windows import WINDOW_BUDGET

DIVERSITY_IOU = 0.25


def _validate(pool: Sequence[Interval], benchmark: bool) -> None:
    if len(pool) == 0 or (benchmark and len(pool) < WINDOW_BUDGET):
        raise ValueError("insufficient windows for the selected mode")
    bounds = [(w.start_s, w.end_s) for w in pool]
    if bounds != sorted(set(bounds)):
        raise ValueError("candidate windows must be distinct and chronological")


def _numbered(windows: Sequence[Interval]) -> dict[str, Interval]:
    ordered = sorted(windows, key=lambda w: (w.start_s, w.end_s))
    return {f"W{i:02d}": w for i, w in enumerate(ordered, 1)}


def uniform(pool: Sequence[Interval], *, benchmark: bool = False) -> dict[str, Interval]:
    _validate(pool, benchmark)
    if len(pool) <= WINDOW_BUDGET:
        return _numbered(pool)
    step = (len(pool) - 1) / (WINDOW_BUDGET - 1)
    return _numbered([pool[round(i * step)] for i in range(WINDOW_BUDGET)])


def hybrid(
    pool: Sequence[Interval], scores: Sequence[float], *, benchmark: bool = False
) -> dict[str, Interval]:
    anchors = tuple(uniform(pool, benchmark=benchmark).values())
    if len(scores) != len(pool) or not all(isfinite(x) for x in scores):
        raise ValueError("expected one finite score per window")
    if len(pool) <= WINDOW_BUDGET:
        return _numbered(pool)

    ranked = sorted(range(len(pool)), key=scores.__getitem__, reverse=True)
    first = pool[ranked[0]]
    second = next(
        (pool[i] for i in ranked[1:] if tiou(first, pool[i]) <= DIVERSITY_IOU),
        pool[ranked[1]],
    )
    picked = [first, second]

    def distance(anchor: Interval) -> float:
        return min(abs(anchor.start_s - w.start_s) for w in picked)

    while len(picked) < WINDOW_BUDGET:
        picked.append(max((a for a in anchors if a not in picked), key=distance))
    return _numbered(picked)
