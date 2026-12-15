import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pagetoframe.contracts import ReferenceSpan

Split = Literal["pilot", "val", "train", "test"]
QuestionKey = tuple[str, str]
OPTIONS = ("a0", "a1", "a2", "a3", "a4")
TEST_FIELDS = {"video_id", "qid", "source_path", "question", "split", *OPTIONS}


@dataclass(frozen=True, slots=True)
class VideoQuestion:
    video_id: str
    qid: str
    source_path: str
    question: str
    options: tuple[str, ...]

    @property
    def key(self) -> QuestionKey:
        return self.video_id, self.qid


@dataclass(frozen=True, slots=True)
class GoldLabel:
    answer_id: str
    evidence: tuple[ReferenceSpan, ...]


@dataclass(frozen=True, slots=True)
class Manifest:
    split: Split
    questions: Mapping[QuestionKey, VideoQuestion]
    labels: Mapping[QuestionKey, GoldLabel]
    sources: Mapping[str, str]
    fingerprint: str


def json_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def normalize_id(value: object, field: str) -> str:
    if type(value) in (str, int):
        text = str(value).strip()
        if text.isascii() and text.isdecimal() and (text == "0" or not text.startswith("0")):
            return text
    raise ValueError(f"invalid {field}: {value!r}")


def question_key(row: Mapping[str, object]) -> QuestionKey:
    return normalize_id(row.get("video_id"), "video_id"), normalize_id(row.get("qid"), "qid")


def clip_path(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("missing or invalid source_path")

    parts = value.replace("\\", "/").split("/")
    if any(part in {"", ".", ".."} or ":" in part or "\x00" in part for part in parts):
        raise ValueError(f"unsafe source_path: {value!r}")
    if not parts[-1].endswith(".mp4"):
        raise ValueError(f"expected an MP4 source_path: {value!r}")

    normalize_id(parts[-1][:-4], "clip ID")
    return "/".join(parts)


def _text(row: dict, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or empty {field}")
    return value.strip()


def _question(row: dict, split: Split) -> VideoQuestion:
    if row.get("split", split) != split:
        raise ValueError(f"expected split {split!r}")
    if split == "test" and (extra := row.keys() - TEST_FIELDS):
        raise ValueError(f"unexpected test fields: {sorted(extra)}")

    video_id, qid = question_key(row)
    source = clip_path(row.get("source_path"))

    if Path(source).stem != video_id:
        raise ValueError(f"source_path does not match video_id {video_id}")
    options = tuple(_text(row, name) for name in OPTIONS)
    if len(set(options)) != len(OPTIONS):
        raise ValueError("answer options must be distinct")

    return VideoQuestion(video_id, qid, source, _text(row, "question"), options)


def _label(row: dict, question: VideoQuestion, split: Split) -> GoldLabel:
    answer = _text(row, "answer")
    if answer not in question.options:
        raise ValueError("answer is missing from the five options")

    letter = "ABCDE"[question.options.index(answer)]
    if (split == "train" or "answer_id" in row) and row.get("answer_id") != letter:
        raise ValueError(f"answer_id must match option {letter}")

    if split == "train":
        if "evidence" in row:
            raise ValueError("M3 training rows must be QA-only")
        return GoldLabel(letter, ())

    spans = row.get("evidence")
    if not isinstance(spans, list) or not spans:
        raise ValueError("expected non-empty evidence")
    if any(not isinstance(pair, list) or len(pair) != 2 for pair in spans):
        raise ValueError("each evidence interval must contain two timestamps")

    return GoldLabel(letter, tuple(ReferenceSpan(*pair) for pair in spans))


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for field, value in pairs:
        if field in result:
            raise ValueError(f"duplicate JSON field {field!r}")
        result[field] = value
    return result


def load_manifest(path: Path, split: Split) -> Manifest:
    if split not in ("pilot", "val", "train", "test"):
        raise ValueError(f"unknown split: {split!r}")

    data = path.read_bytes()
    questions: dict[QuestionKey, VideoQuestion] = {}
    labels: dict[QuestionKey, GoldLabel] = {}
    sources: dict[str, str] = {}

    test_rows = []
    for number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_unique_fields)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")

            item = _question(row, split)
            if item.key in questions:
                raise ValueError(f"duplicate question {item.key}")
            if sources.setdefault(item.video_id, item.source_path) != item.source_path:
                raise ValueError(f"conflicting source paths for video {item.video_id}")

            questions[item.key] = item
            if split == "test":
                test_rows.append(row)
            else:
                labels[item.key] = _label(row, item, split)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc

    if not questions:
        raise ValueError(f"{path}: empty manifest")

    digest = json_digest(test_rows) if split == "test" else hashlib.sha256(data).hexdigest()
    return Manifest(split, questions, labels, sources, digest)
