from math import ceil, isfinite

from pagetoframe.contracts import Interval

WINDOW_S = 4
STRIDE_S = 2
FRAMES_PER_WINDOW = 4
INDEX_SAMPLES = 8
WINDOW_BUDGET = 4


def _grid(duration: float, length: int, stride: int) -> tuple[Interval, ...]:
    if type(duration) not in (int, float) or not isfinite(duration) or duration <= 0:
        raise ValueError("invalid clip duration")

    last = max(0.0, float(duration) - length)
    starts = [float(s) for s in range(0, ceil(last), stride) if last - s >= 1e-6]
    return tuple(Interval(s, min(s + length, float(duration))) for s in [*starts, last])


def window_grid(duration: float) -> tuple[Interval, ...]:
    return _grid(duration, WINDOW_S, STRIDE_S)


def sample_times(window: Interval, count: int = FRAMES_PER_WINDOW) -> tuple[float, ...]:
    if type(count) is not int or count < 1:
        raise ValueError("sample count must be a positive integer")
    return tuple(window.start_s + (i + 0.5) * window.duration_s / count for i in range(count))


def index_times(duration: float) -> tuple[float, ...]:
    pool = window_grid(duration)
    grids = ((pool, FRAMES_PER_WINDOW), (pool, INDEX_SAMPLES), (_grid(duration, 2, 1), 4))
    return tuple(sorted({t for windows, n in grids for w in windows for t in sample_times(w, n)}))
