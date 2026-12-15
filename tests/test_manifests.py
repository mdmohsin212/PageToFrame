import json
from pathlib import Path

import pytest

from pagetoframe.contracts import ReferenceSpan
from pagetoframe.data.manifests import GoldLabel, Split, load_manifest


def row(**changes: object) -> dict:
    return {
        "video_id": "123",
        "qid": "0",
        "source_path": "1001/123.mp4",
        "question": "What color is the cup?",
        "a0": "blue",
        "a1": "yellow",
        "a2": "red",
        "a3": "green",
        "a4": "gray",
        **changes,
    }


def write_rows(folder: Path, *rows: dict) -> Path:
    path = folder / "questions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("split", ["pilot", "val"])
def test_questions_and_gold_are_separate(tmp_path: Path, split: Split) -> None:
    record = row(split=split, answer="red", evidence=[[-0.2, 1.5], [2, 5]])
    manifest = load_manifest(write_rows(tmp_path, record), split)
    key = ("123", "0")
    question = manifest.questions[key]
    assert question.key == key
    assert question.options[2] == "red"
    assert not hasattr(question, "answer_id")
    assert not hasattr(question, "evidence")
    assert manifest.labels[key] == GoldLabel("C", (ReferenceSpan(-0.2, 1.5), ReferenceSpan(2, 5)))


def test_training_has_answer_letters_without_fabricated_timestamps(tmp_path: Path) -> None:
    path = write_rows(tmp_path, row(answer="yellow", answer_id="B"))
    assert load_manifest(path, "train").labels[("123", "0")] == GoldLabel("B", ())


def test_question_numbers_are_local_to_the_video(tmp_path: Path) -> None:
    path = write_rows(tmp_path, row(), row(video_id=456, qid=0, source_path="1002/456.mp4"))
    manifest = load_manifest(path, "test")
    assert set(manifest.questions) == {("123", "0"), ("456", "0")}
    assert not manifest.labels


def test_duplicate_question_reports_the_source_line(tmp_path: Path) -> None:
    path = write_rows(tmp_path, row(), row(video_id=123, qid=0))
    with pytest.raises(ValueError, match=r"questions\.jsonl:2: duplicate question"):
        load_manifest(path, "test")


def test_many_questions_can_share_a_video_but_must_agree_on_its_path(tmp_path: Path) -> None:
    path = write_rows(tmp_path, row(), row(qid=1, source_path=r"1001\123.mp4"))
    assert load_manifest(path, "test").sources == {"123": "1001/123.mp4"}
    path = write_rows(tmp_path, row(), row(qid=1, source_path="1002/123.mp4"))
    with pytest.raises(ValueError, match="conflicting source"):
        load_manifest(path, "test")


@pytest.mark.parametrize("field", ["answer", "answer_id", "evidence", "gold_window"])
def test_test_manifest_rejects_labels_even_when_null(tmp_path: Path, field: str) -> None:
    path = write_rows(tmp_path, row(**{field: None}))
    with pytest.raises(ValueError, match="unexpected test fields"):
        load_manifest(path, "test")


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"video_id": False}, "video_id"),
        ({"qid": 0.0}, "qid"),
        ({"source_path": "../123.mp4"}, "unsafe"),
        ({"source_path": r"C:\clips\123.mp4"}, "unsafe"),
        ({"source_path": "/1001/123.mp4"}, "unsafe"),
        ({"source_path": "1001/321.mp4"}, "does not match"),
        ({"split": "val"}, "split"),
        ({"question": "  "}, "empty question"),
        ({"a0": None}, "a0"),
        ({"a0": "red"}, "distinct"),
    ],
)
def test_invalid_question_inputs(tmp_path: Path, updates: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_manifest(write_rows(tmp_path, row(**updates)), "test")


@pytest.mark.parametrize(
    ("split", "fields", "message"),
    [
        ("train", {"answer": "blue", "answer_id": "D"}, "answer_id"),
        ("train", {"answer": "blue", "answer_id": "A", "evidence": [[0, 4]]}, "QA-only"),
        ("val", {"answer": "white", "evidence": [[0, 4]]}, "five options"),
        ("val", {"answer": "red", "evidence": []}, "evidence"),
        ("val", {"answer": "red", "evidence": [[0]]}, "two timestamps"),
        ("val", {"answer": "red", "evidence": [[3, 1]]}, "end_s"),
        ("val", {"answer": "red", "evidence": [[False, 1]]}, "number"),
    ],
)
def test_bad_labels_fail_at_load_time(
    tmp_path: Path, split: Split, fields: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_manifest(write_rows(tmp_path, row(**fields)), split)


@pytest.mark.parametrize("content", ["", "  \n", "{bad json", "[]"])
def test_empty_or_malformed_manifests_are_not_accepted(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl"):
        load_manifest(path, "val")


def test_repeated_json_field_cannot_overwrite_an_id(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.jsonl"
    path.write_text('{"qid": 0, "qid": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field"):
        load_manifest(path, "test")
