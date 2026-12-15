import json
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from math import fsum

from pagetoframe.contracts import Interval
from pagetoframe.data.manifests import GoldLabel, QuestionKey
from pagetoframe.evaluation.temporal import TemporalScore, has_evidence, score_interval

LETTERS = ("A", "B", "C", "D", "E")
WINDOW_IDS = ("W01", "W02", "W03", "W04")
METRICS = ("valid", "qa", "gqa", "evidence", "hit_at_4", "pool_hit")


@dataclass(frozen=True, slots=True)
class VideoScore:
    answer_id: str | None
    evidence_window_id: str | None
    predicted_interval: Interval | None
    qa: bool
    temporal: TemporalScore
    hit_at_4: bool
    pool_hit: bool

    @property
    def valid(self) -> bool:
        return self.predicted_interval is not None

    @property
    def evidence(self) -> bool:
        return self.temporal.evidence_hit

    @property
    def gqa(self) -> bool:
        return self.qa and self.evidence

    @property
    def outcome(self) -> str:
        if not self.valid:
            return "invalid_output"
        if not self.pool_hit:
            return "pool_miss"
        if not self.hit_at_4:
            return "shortlist_miss"
        if not self.evidence:
            return "selection_miss"
        return "grounded_correct" if self.qa else "qa_miss"

    def as_record(self, key: QuestionKey) -> dict:
        window = self.predicted_interval
        return {
            "video_id": key[0],
            "qid": key[1],
            "answer_id": self.answer_id,
            "evidence_window_id": self.evidence_window_id,
            "predicted_interval": [window.start_s, window.end_s] if window else None,
            "iop": self.temporal.iop,
            "tiou": self.temporal.tiou,
            "outcome": self.outcome,
            **{field: getattr(self, field) for field in METRICS},
        }


def decode_record(text: str) -> dict:
    def unique(pairs: list[tuple[str, object]]) -> dict:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON field")
        return result

    value = json.loads(text, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _choice(raw: str, shown: Mapping[str, Interval]) -> tuple[str | None, str | None]:
    try:
        reply = decode_record(raw)
    except (ValueError, TypeError, RecursionError):
        return None, None
    if reply.keys() != {"answer_id", "evidence_window_id"}:
        return None, None

    answer, window = reply["answer_id"], reply["evidence_window_id"]
    if answer not in LETTERS or not isinstance(window, str) or window not in shown:
        return None, None
    return answer, window


def score_video(
    raw_output: str, *, gold: GoldLabel, shown: Mapping[str, Interval], pool: Collection[Interval]
) -> VideoScore:
    if gold.answer_id not in LETTERS or not gold.evidence:
        raise ValueError("scoring requires a gold answer and reference spans")
    if not shown or shown.keys() != set(WINDOW_IDS[: len(shown)]):
        raise ValueError("expected one to four consecutive window IDs starting at W01")

    windows = [shown[wid] for wid in WINDOW_IDS[: len(shown)]]
    if any(not isinstance(w, Interval) for w in pool):
        raise TypeError("the candidate pool must contain Interval objects")

    if len(set(windows)) != len(windows) or not set(windows).issubset(pool):
        raise ValueError("shown windows must be distinct members of the candidate pool")
    if windows != sorted(windows, key=lambda w: (w.start_s, w.end_s)):
        raise ValueError("shown windows must be chronological")

    answer, window_id = _choice(raw_output, shown)
    interval = shown[window_id] if window_id is not None else None

    return VideoScore(
        answer_id=answer,
        evidence_window_id=window_id,
        predicted_interval=interval,
        qa=answer == gold.answer_id,
        temporal=score_interval(interval, gold.evidence),
        hit_at_4=has_evidence(windows, gold.evidence),
        pool_hit=has_evidence(pool, gold.evidence),
    )


def summarize(scores: Mapping[QuestionKey, VideoScore]) -> dict:
    rows = scores.values()
    n = len(rows)
    if not n:
        raise ValueError("cannot summarize an empty evaluation")
    counts = {name: sum(getattr(row, name) for row in rows) for name in METRICS}
    return {
        "questions": n,
        **counts,
        "pct": {name: round(100 * count / n, 3) for name, count in counts.items()},
        "mean_iop": fsum(r.temporal.iop for r in rows) / n,
        "mean_tiou": fsum(r.temporal.tiou for r in rows) / n,
        "outcomes": dict(Counter(r.outcome for r in rows)),
    }
