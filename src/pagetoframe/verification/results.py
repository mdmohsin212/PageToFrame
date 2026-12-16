from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from typing import Literal, get_args

from pagetoframe.contracts import Interval
from pagetoframe.values import MISSING, Value, Verdict, compare_values, normalize
from pagetoframe.verification.evidence import Detection, PresencePolicy, check_presence

RuleStatus = Literal[
    "verified",
    "missing_rule",
    "unsupported_rule",
    "conflicting_rules",
    "unverified_source",
    "invalid_output",
]
VideoStatus = Literal[
    "verified", "not_observed", "invalid_output", "unknown_window", "no_detection", "weak_evidence"
]


@dataclass(frozen=True, slots=True)
class Target:
    subject: str
    attribute: Literal["color", "count"]

    def __post_init__(self) -> None:
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError("subject must be a non-empty label")
        if self.attribute not in ("color", "count"):
            raise ValueError("attribute must be color or count")
        object.__setattr__(self, "subject", " ".join(self.subject.casefold().split()))


@dataclass(frozen=True, slots=True)
class Requirement:
    target: Target
    status: RuleStatus
    value: Value = None
    page_id: str | None = None
    quote: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target, Target) or self.status not in get_args(RuleStatus):
            raise ValueError("invalid requirement target or status")
        if self.status != "verified":
            if any(x is not None for x in (self.value, self.page_id, self.quote)):
                raise ValueError("an unverified rule cannot carry a value or citation")
            return

        value = normalize(self.value, self.target.attribute)
        if value is None:
            raise ValueError("invalid requirement value")
        if self.page_id not in ("P1", "P2", "P3"):
            raise ValueError("expected a canonical page ID from P1 to P3")
        if not isinstance(self.quote, str) or not self.quote.strip():
            raise ValueError("a verified rule requires a source quote")
        object.__setattr__(self, "value", value)


@dataclass(frozen=True, slots=True)
class Window:
    window_id: str
    interval: Interval

    def __post_init__(self) -> None:
        if self.window_id not in ("W01", "W02", "W03", "W04"):
            raise ValueError("invalid local window ID")
        if not isinstance(self.interval, Interval):
            raise TypeError("expected an Interval from the video backend")


@dataclass(frozen=True, slots=True)
class Observation:
    target: Target
    reply: InitVar[object]
    shown: InitVar[Mapping[str, Interval]]
    detections: InitVar[Mapping[str, Sequence[Detection]] | None] = None
    policy: InitVar[PresencePolicy | None] = None
    status: VideoStatus = field(init=False, default="invalid_output")
    value: Value = field(init=False, default=None)
    window: Window | None = field(init=False, default=None)
    hits: tuple[Detection, ...] = field(init=False, default=())

    def __post_init__(
        self,
        reply: object,
        shown: Mapping[str, Interval],
        detections: Mapping[str, Sequence[Detection]] | None,
        policy: PresencePolicy | None,
    ) -> None:
        if not isinstance(self.target, Target):
            raise TypeError("expected a neutral Target")
        if not isinstance(reply, Mapping) or reply.keys() != {
            "observed_value",
            "evidence_window_id",
        }:
            return

        raw = reply["observed_value"]
        wid = reply["evidence_window_id"]
        if raw is None and wid is None:
            object.__setattr__(self, "status", "not_observed")
            return

        value = normalize(raw, self.target.attribute)
        if value is None or not isinstance(wid, str):
            return
        if wid not in shown:
            object.__setattr__(self, "status", "unknown_window")
            return

        window = Window(wid, shown[wid])
        if self.target.attribute == "color":
            if detections is None or policy is None:
                raise ValueError("color verification requires detections and a presence policy")
            support = check_presence(
                subject=self.target.subject,
                window_id=wid,
                shown=shown,
                detections=detections,
                policy=policy,
            )
            if not support.supported:
                object.__setattr__(self, "status", support.status)
                return
            object.__setattr__(self, "hits", support.hits)

        object.__setattr__(self, "status", "verified")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "window", window)


@dataclass(frozen=True, slots=True)
class VerificationResult:
    requirement: Requirement
    observation: Observation
    verdict: Verdict = field(init=False)
    reasons: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        rule, seen = self.requirement, self.observation
        if not isinstance(rule, Requirement) or not isinstance(seen, Observation):
            raise TypeError("expected a Requirement and an Observation")
        if rule.target != seen.target:
            raise ValueError("document and video targets differ")

        reasons = []
        if rule.status != "verified":
            reasons.append(f"document.{rule.status}")
        if seen.status != "verified":
            reasons.append(f"video.{seen.status}")
        verdict = MISSING if reasons else compare_values(rule.value, seen.value)
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "reasons", tuple(reasons))
