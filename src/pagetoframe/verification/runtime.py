import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

from pagetoframe.contracts import Interval
from pagetoframe.documents.reader import DocumentReader
from pagetoframe.media.decode import Frame
from pagetoframe.models import detector, qwen, siglip
from pagetoframe.values import COLORS
from pagetoframe.verification.evidence import PresencePolicy
from pagetoframe.verification.pipeline import Frames, VerificationPipeline
from pagetoframe.verification.query import SUBJECT_LABELS
from pagetoframe.verification.results import Target

DEV_POLICY = PresencePolicy(min_frames=2, min_score=0.5, min_span_s=0.5)
PROTOCOL = "verification-dev-v2"
INFERENCE_REVISION = "blind-category-v2"


def measure_cuda(cuda, call: Callable):
    cuda.synchronize(0)
    cuda.reset_peak_memory_stats(0)
    start = perf_counter()

    result = call()
    cuda.synchronize(0)
    return result, {
        "seconds": round(perf_counter() - start, 5),
        "peak_allocated_gib": round(cuda.max_memory_allocated(0) / 2**30, 4),
    }


class VideoObserver:
    def __init__(self, model: qwen.Qwen):
        self.model = model

    def identify_subject(self, pairs: tuple[tuple[Frame, Frame], ...]) -> str:
        content = []
        for scene, crop in pairs:
            content.extend(
                [
                    {"type": "image", "image": scene.image},
                    {"type": "image", "image": crop.image},
                ]
            )
        prompt = (
            "Each pair shows a scene and a close-up from it. Identify the physical item "
            "centered in the close-ups. Use shape, depth and surrounding context. "
            "Classify the item itself, ignoring any images printed on it. "
            "A carton is a box. A display board or banner is a sign. "
            "Choose the most specific category visible in at least two distinct frames. "
            "Use other for an unlisted item or unclear if uncertain. "
            f"Return one category from {', '.join(SUBJECT_LABELS)}."
        )
        content.append({"type": "text", "text": prompt})
        return self.model.answer(content, SUBJECT_LABELS, adapted=False)

    def __call__(
        self, target: Target, prompt: str, frames: Frames, *, constrained: bool = False
    ) -> str:
        items = []
        for wid, group in frames.items():
            items.append({"type": "text", "text": f"Window {wid}"})
            items.extend({"type": "image", "image": frame.image} for frame in group)
        items.append({"type": "text", "text": prompt})
        counting = target.attribute == "count"
        if counting and not constrained:
            return self.model(items)
        values = range(10) if counting else sorted(COLORS)
        choices = [
            json.dumps({"observed_value": value, "evidence_window_id": wid})
            for value in values
            for wid in frames
        ]
        choices.append(json.dumps({"observed_value": None, "evidence_window_id": None}))
        return self.model.answer(
            items,
            choices,
            adapted=False,
            integer_prefix='{"observed_value": ' if counting else None,
        )


def load_pipeline(
    *,
    color: bool,
    retrieval: bool,
    cache_dir: Path | None,
    adapter: Path | None = None,
    detector_batch: int = 2,
    policy: PresencePolicy = DEV_POLICY,
) -> tuple[VerificationPipeline, qwen.Qwen]:
    model = qwen.Qwen.load(adapter)
    reader = DocumentReader(model)
    observer = VideoObserver(model)
    return VerificationPipeline(
        reader=reader,
        recheck_document=reader.recheck,
        observer=observer,
        retry_count=partial(observer, constrained=True),
        identify_subject=observer.identify_subject if color else None,
        detector=detector.GroundingDino.load(detector_batch) if color else None,
        policy=policy if color else None,
        encoder=siglip.SigLIP.load() if retrieval else None,
        cache_dir=cache_dir,
    ), model


def run_verification(
    pipeline: VerificationPipeline,
    guide: Path,
    video: Path,
    question: str,
    *,
    shown: Mapping[str, Interval] | None = None,
    include_replies: bool = False,
) -> dict:
    if shown is None and pipeline.encoder is None:
        raise ValueError("full-clip verification requires an encoder")
    run = pipeline.verify_detailed(guide, video, question, shown=shown)
    report = {
        "inference_revision": INFERENCE_REVISION,
        "mode": "controlled" if shown is not None else "R4_hybrid",
        "subject_checks": dict(run.subject_checks),
        "subject_labels": dict(run.subject_labels),
        "candidates_s": {wid: [w.start_s, w.end_s] for wid, w in run.candidates.items()},
        "observer_ids": list(run.observer_ids),
        "color_support": {
            wid: {
                "status": check.status,
                "hits": [{"time_s": h.time_s, "score": h.score} for h in check.hits],
            }
            for wid, check in run.color_support.items()
        },
        "selection_s": round(run.selection_s, 6),
        "verification_s": round(run.verification_s, 6),
        **asdict(run.result),
    }
    if include_replies:
        report["raw_replies"] = {
            "document": list(run.document_replies),
            "video": run.video_replies[-1] if run.video_replies else None,
            "video_attempts": list(run.video_replies),
        }
    return report
