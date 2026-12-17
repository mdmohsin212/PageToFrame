import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from pathlib import Path

import av
from PIL import Image

from pagetoframe.contracts import Interval
from pagetoframe.media.windows import WINDOW_BUDGET, sample_times

IMAGE_CAP = 384
MAX_GAP_S = 0.25
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Frame:
    target_s: float
    time_s: float
    image: Image.Image = field(repr=False, compare=False)

    @property
    def fallback(self) -> bool:
        return self.time_s < self.target_s


def _stream(video):
    if not video.streams.video:
        raise ValueError("no video stream")
    return video.streams.video[0]


def clip_duration(path: Path | str) -> float:
    with av.open(str(path)) as video:
        stream = _stream(video)
        if stream.duration and stream.duration > 0 and stream.time_base:
            return float(stream.duration * stream.time_base)
        if video.duration and video.duration > 0:
            return video.duration / av.time_base
    raise ValueError("missing video duration")


def _sample(path: Path, times: Sequence[float], *, indexing: bool) -> Iterator[Frame]:
    pos = 0
    last, used = None, -float("inf")
    with av.open(str(path)) as video:
        stream = _stream(video)
        origin = float((stream.start_time or 0) * stream.time_base) if indexing else None
        for frame in video.decode(stream):
            if frame.time is None:
                continue
            if origin is None:
                origin = frame.time

            t = frame.time - origin
            if not isfinite(t):
                raise ValueError("invalid presentation time")
            last = frame
            if t < times[pos]:
                continue
            if indexing and t - times[pos] >= MAX_GAP_S:
                raise ValueError(f"frame gap in {path.name} at {times[pos]:.3f}s")

            image = frame.to_image()
            if not indexing:
                image.thumbnail((IMAGE_CAP, IMAGE_CAP))
            while pos < len(times) and t >= times[pos]:
                yield Frame(times[pos], t, image)
                pos += 1

            used = t
            if pos == len(times):
                return

        if (
            indexing
            and last is not None
            and pos == len(times) - 1
            and used < t
            and 0 < times[pos] - t < MAX_GAP_S
        ):
            _LOG.warning("%s: final index target %.6fs used %.6fs", path.name, times[pos], t)
            yield Frame(times[pos], t, last.to_image())
            return

    raise ValueError(f"decoded {pos}/{len(times)} targets in {path.name}")


def index_frames(path: Path | str, times: Sequence[float]) -> Iterator[Frame]:
    if not len(times) or any(not isfinite(t) or t < 0 for t in times):
        raise ValueError("expected finite nonnegative targets")
    if any(a >= b for a, b in pairwise(times)):
        raise ValueError("expected distinct increasing targets")
    return _sample(Path(path), times, indexing=True)


def decode_windows(path: Path | str, shown: Mapping[str, Interval]) -> dict[str, tuple[Frame, ...]]:
    if not 1 <= len(shown) <= WINDOW_BUDGET:
        raise ValueError("expected one to four windows")

    targets = {wid: sample_times(window) for wid, window in shown.items()}
    times = sorted({t for group in targets.values() for t in group})
    frames = {f.target_s: f for f in _sample(Path(path), times, indexing=False)}
    result = {}
    for wid, group in targets.items():
        samples = tuple(frames[t] for t in group)
        if any(f.time_s >= shown[wid].end_s for f in samples):
            raise ValueError(f"missing in-window frame for {wid}")
        result[wid] = samples
    return result
