from collections.abc import Mapping, Sequence

from pagetoframe.contracts import Interval
from pagetoframe.documents.source import verify_requirement
from pagetoframe.replies import parse_object
from pagetoframe.verification.evidence import Detection, PresencePolicy
from pagetoframe.verification.query import checked_windows
from pagetoframe.verification.results import Observation, Target, VerificationResult


def compare_evidence(
    target: Target,
    *,
    pages: Sequence[str],
    document_reply: object,
    video_reply: object,
    shown: Mapping[str, Interval],
    detections: Mapping[str, Sequence[Detection]] | None = None,
    policy: PresencePolicy | None = None,
) -> VerificationResult:

    windows = checked_windows(shown)
    requirement = verify_requirement(target, document_reply, pages)
    observation = Observation(target, parse_object(video_reply), windows, detections, policy)
    return VerificationResult(requirement, observation)
