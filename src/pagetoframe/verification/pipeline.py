from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from types import MappingProxyType

from PIL import Image

from pagetoframe.contracts import Interval
from pagetoframe.documents.pdf import read_pdf_pages
from pagetoframe.media.decode import Frame, clip_duration, decode_windows
from pagetoframe.media.windows import window_grid
from pagetoframe.retrieval.index import Encoder, build_index, retrieve
from pagetoframe.retrieval.selection import uniform
from pagetoframe.verification.comparator import compare_evidence
from pagetoframe.verification.evidence import Detection, PresencePolicy, check_presence
from pagetoframe.verification.query import (
    checked_windows,
    observer_prompt,
    parse_question,
    video_question,
)
from pagetoframe.verification.results import Target, VerificationResult

Frames = Mapping[str, tuple[Frame, ...]]
Reader = Callable[[Path, Target], object]
Observer = Callable[[str, Frames], object]
Detector = Callable[[str, Mapping[float, Image.Image]], Sequence[Detection]]


def _crop(frame: Frame, hit: Detection) -> Frame:
    left, top, right, bottom = hit.bbox_xyxy
    pad = round(0.2 * max(right - left, bottom - top))
    box = (
        max(0, floor(left) - pad),
        max(0, floor(top) - pad),
        min(frame.image.width, ceil(right) + pad),
        min(frame.image.height, ceil(bottom) + pad),
    )
    return Frame(frame.target_s, frame.time_s, frame.image.crop(box))


def _color_evidence(
    subject: str,
    shown: Mapping[str, Interval],
    frames: Frames,
    detector: Detector,
    policy: PresencePolicy,
) -> tuple[dict[str, tuple[Frame, ...]], dict[str, tuple[Detection, ...]]]:
    unique = {f.time_s: f.image for group in frames.values() for f in group}
    hits = tuple(detector(subject, MappingProxyType(unique)))

    for hit in hits:
        image = unique.get(hit.time_s)
        if image is None:
            raise ValueError("detector returned an unsampled time")
        if hit.bbox_xyxy[2] > image.width or hit.bbox_xyxy[3] > image.height:
            raise ValueError("detector box outside sampled image")

    crops, detections = {}, {}
    for wid, group in frames.items():
        by_time = {f.time_s: f for f in group}
        detections[wid] = tuple(h for h in hits if h.time_s in by_time)
        support = check_presence(
            subject=subject, window_id=wid, shown=shown, detections=detections, policy=policy
        )
        if support.supported:
            crops[wid] = tuple(_crop(by_time[h.time_s], h) for h in support.hits)
    return crops, detections


@dataclass(frozen=True, slots=True)
class VerificationPipeline:
    reader: Reader
    observer: Observer
    detector: Detector | None = None
    policy: PresencePolicy | None = None
    encoder: Encoder | None = None
    cache_dir: Path | None = None

    def select_windows(
        self, video: Path, target: Target, shown: Mapping[str, Interval] | None
    ) -> dict[str, Interval]:
        if shown is not None:
            windows = checked_windows(shown)
            duration = clip_duration(video)
            if any(w.end_s > duration for w in windows.values()):
                raise ValueError("shown window outside the clip")
            return windows

        if self.encoder is None:
            return uniform(window_grid(clip_duration(video)))
        index = build_index(video, self.encoder, cache_dir=self.cache_dir)
        return retrieve(index, self.encoder, [video_question(target)])[0]

    def verify(
        self,
        guide: Path | str,
        video: Path | str,
        question: str,
        *,
        shown: Mapping[str, Interval] | None = None,
    ) -> VerificationResult:
        target = parse_question(question)
        pages = read_pdf_pages(guide)
        windows = self.select_windows(Path(video), target, shown)
        detections = None

        if target.attribute == "color":
            if self.detector is None or self.policy is None:
                raise ValueError("color verification requires a detector and a presence policy")
            frames, detections = _color_evidence(
                target.subject, windows, decode_windows(video, windows), self.detector, self.policy
            )
        else:
            frames = decode_windows(video, windows)

        visible = {wid: windows[wid] for wid in frames}
        if visible:
            prompt = observer_prompt(target, visible)
            observation = self.observer(prompt, MappingProxyType(frames))
        else:
            observation = {"observed_value": None, "evidence_window_id": None}

        return compare_evidence(
            target,
            pages=pages,
            document_reply=self.reader(Path(guide), target),
            video_reply=observation,
            shown=visible or windows,
            detections=detections,
            policy=self.policy,
        )
