"""Full-clip or controlled verification with the same reader and neutral observer."""

from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from pagetoframe.contracts import Interval
from pagetoframe.documents.reader import DocumentReader
from pagetoframe.models import detector, qwen, siglip
from pagetoframe.verification.evidence import PresencePolicy
from pagetoframe.verification.pipeline import Frames, VerificationPipeline
from pagetoframe.verification.query import parse_question

# Development operating point. Do not use it to rescore the frozen Notebook 09 results.
DEV_POLICY = PresencePolicy(min_frames=2, min_score=0.5, min_span_s=0.5)
PROTOCOL = "verification-dev-v1"


class VideoObserver:
    def __init__(self, generate: Callable[[list[dict]], str]):
        self.generate = generate

    def __call__(self, prompt: str, frames: Frames) -> str:
        items = []
        for wid, group in frames.items():
            items.append({"type": "text", "text": f"Window {wid}"})
            items.extend({"type": "image", "image": frame.image} for frame in group)
        return self.generate([*items, {"type": "text", "text": prompt}])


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
    return VerificationPipeline(
        reader=DocumentReader(model),
        observer=VideoObserver(model),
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
) -> dict:
    """Keep candidate intervals separate from the verified observation citation."""
    target = parse_question(question)
    if shown is None and pipeline.encoder is None:
        raise ValueError("full-clip verification requires an encoder")
    start = perf_counter()
    windows = pipeline.select_windows(video, target, shown)
    ranked = perf_counter()
    result = pipeline.verify(guide, video, question, shown=windows)
    return {
        "mode": "controlled" if shown is not None else "R4_hybrid",
        "candidates_s": {wid: [w.start_s, w.end_s] for wid, w in windows.items()},
        "selection_s": round(ranked - start, 6),
        "verification_s": round(perf_counter() - ranked, 6),
        **asdict(result),
    }
