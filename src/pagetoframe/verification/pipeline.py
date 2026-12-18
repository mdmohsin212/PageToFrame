from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, floor
from pathlib import Path
from statistics import fmean
from time import perf_counter
from types import MappingProxyType

from PIL import Image

from pagetoframe.contracts import Interval
from pagetoframe.documents.pdf import read_pdf_pages
from pagetoframe.documents.source import verify_requirement
from pagetoframe.media.decode import Frame, clip_duration, decode_windows
from pagetoframe.media.windows import window_grid
from pagetoframe.replies import parse_object
from pagetoframe.retrieval.index import Encoder, build_index, retrieve
from pagetoframe.retrieval.selection import uniform
from pagetoframe.verification.comparator import compare_evidence
from pagetoframe.verification.evidence import (
    Detection,
    PresenceCheck,
    PresencePolicy,
    check_presence,
)
from pagetoframe.verification.query import (
    checked_windows,
    observer_prompt,
    parse_question,
    subject_status,
    video_question,
)
from pagetoframe.verification.results import Observation, Target, VerificationResult

Frames = Mapping[str, tuple[Frame, ...]]
Reader = Callable[[Path, Target], object]
Observer = Callable[[Target, str, Frames], object]
SubjectClassifier = Callable[[tuple[tuple[Frame, Frame], ...]], str]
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
    *,
    strongest_only: bool,
) -> tuple[dict[str, tuple[Frame, ...]], dict[str, PresenceCheck]]:
    unique = {f.time_s: f.image for group in frames.values() for f in group}
    hits = tuple(detector(subject, MappingProxyType(unique)))

    for hit in hits:
        image = unique.get(hit.time_s)
        if image is None:
            raise ValueError("detector returned an unsampled time")
        if hit.bbox_xyxy[2] > image.width or hit.bbox_xyxy[3] > image.height:
            raise ValueError("detector box outside sampled image")

    checks = {}
    for wid, group in frames.items():
        times = {f.time_s for f in group}
        checks[wid] = check_presence(
            subject=subject,
            window_id=wid,
            shown=shown,
            detections={wid: tuple(h for h in hits if h.time_s in times)},
            policy=policy,
        )

    eligible = [wid for wid, check in checks.items() if check.supported]
    if strongest_only and eligible:

        def strength(wid: str) -> tuple[int, float]:
            accepted = checks[wid].hits
            return len(accepted), fmean(hit.score for hit in accepted)

        eligible = [max(eligible, key=strength)]

    crops = {}
    for wid in eligible:
        by_time = {f.time_s: f for f in frames[wid]}
        crops[wid] = tuple(_crop(by_time[h.time_s], h) for h in checks[wid].hits)
    return crops, checks


@dataclass(frozen=True, slots=True)
class VerificationRun:
    result: VerificationResult
    candidates: Mapping[str, Interval]
    color_support: Mapping[str, PresenceCheck]
    observer_ids: tuple[str, ...]
    selection_s: float
    verification_s: float
    subject_checks: Mapping[str, str]
    subject_labels: Mapping[str, str]
    document_replies: tuple[object, ...] = field(repr=False)
    video_replies: tuple[object, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class VerificationPipeline:
    reader: Reader
    observer: Observer
    detector: Detector | None = None
    policy: PresencePolicy | None = None
    encoder: Encoder | None = None
    cache_dir: Path | None = None
    identify_subject: SubjectClassifier | None = None
    recheck_document: Callable[[Sequence[str], Target], object] | None = None
    retry_count: Observer | None = None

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
        return self.verify_detailed(guide, video, question, shown=shown).result

    def _observe(
        self, target: Target, visible: Mapping[str, Interval], frames: Frames
    ) -> tuple[object, ...]:
        if not visible:
            return ()
        first = self.observer(target, observer_prompt(target, visible), frames)
        if target.attribute == "count" and self.retry_count is not None:
            parsed = Observation(target, parse_object(first), visible)
            if parsed.status in {"invalid_output", "unknown_window"}:
                retry_prompt = observer_prompt(target, visible, count_retry=True)
                return first, self.retry_count(target, retry_prompt, frames)
        return (first,)

    def verify_detailed(
        self,
        guide: Path | str,
        video: Path | str,
        question: str,
        *,
        shown: Mapping[str, Interval] | None = None,
    ) -> VerificationRun:
        target = parse_question(question)
        start = perf_counter()
        windows = self.select_windows(Path(video), target, shown)
        ranked = perf_counter()
        pages = read_pdf_pages(guide)
        checks: dict[str, PresenceCheck] = {}
        subjects = {}
        labels = {}
        frames = decode_windows(video, windows)

        if target.attribute == "color":
            if self.detector is None or self.policy is None:
                raise ValueError("color verification requires a detector and a presence policy")
            crops, checks = _color_evidence(
                target.subject,
                windows,
                frames,
                self.detector,
                self.policy,
                strongest_only=shown is None,
            )
            if self.identify_subject is not None:
                for wid, group in crops.items():
                    original = {frame.time_s: frame for frame in frames[wid]}
                    pairs = tuple((original[crop.time_s], crop) for crop in group)
                    labels[wid] = self.identify_subject(pairs)
                    subjects[wid] = subject_status(target.subject, labels[wid])
                crops = {wid: group for wid, group in crops.items() if subjects[wid] == "present"}
            frames = crops

        visible = {wid: windows[wid] for wid in frames}
        attempts = self._observe(target, visible, MappingProxyType(frames))
        observation = (
            attempts[-1] if attempts else {"observed_value": None, "evidence_window_id": None}
        )

        replies = [self.reader(Path(guide), target)]
        if self.recheck_document is not None:
            first = verify_requirement(target, replies[0], pages)
            if first.status in {"unverified_source", "invalid_output"}:
                replies.append(self.recheck_document(pages, target))

        result = compare_evidence(
            target,
            pages=pages,
            document_reply=replies[-1],
            video_reply=observation,
            shown=visible or windows,
            detections={wid: check.hits for wid, check in checks.items()} if checks else None,
            policy=self.policy,
        )
        return VerificationRun(
            result=result,
            candidates=MappingProxyType(windows),
            color_support=MappingProxyType(checks),
            observer_ids=tuple(visible),
            selection_s=ranked - start,
            verification_s=perf_counter() - ranked,
            subject_checks=MappingProxyType(subjects),
            subject_labels=MappingProxyType(labels),
            document_replies=tuple(replies),
            video_replies=attempts,
        )
