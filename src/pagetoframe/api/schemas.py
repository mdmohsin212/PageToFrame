from typing import Literal

from pydantic import BaseModel

from pagetoframe.values import Value, Verdict
from pagetoframe.verification.results import RuleStatus, Target, VideoStatus, Window


class GuideEvidence(BaseModel):
    target: Target
    status: RuleStatus
    value: Value
    page_id: str | None
    quote: str | None


class VideoEvidence(BaseModel):
    target: Target
    status: VideoStatus
    value: Value
    window: Window | None


class Review(BaseModel):
    source: Literal["example", "inference"]
    question: str
    inference_revision: str | None
    requirement: GuideEvidence
    observation: VideoEvidence
    verdict: Verdict
    reasons: list[str]


class EvidenceResponse(BaseModel):
    review: Review
    page_count: int
    page_png_base64: str | None
