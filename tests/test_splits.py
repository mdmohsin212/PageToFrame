import hashlib
import json
import sys
from pathlib import Path

import pytest

from pagetoframe.data.manifests import Split
from pagetoframe.data.splits import (
    DEV_RESULTS,
    FILES,
    JOINT_RUN,
    VIDEO_RUN,
    audit_splits,
    load_video_splits,
    main,
    validate_disjoint,
)


def put(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value) + "\n").encode())


def signature(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    inputs = {}
    ids: dict[Split, str] = {"pilot": "11", "val": "22", "train": "33", "test": "44"}

    for split, vid in ids.items():
        row = {
            "video_id": vid,
            "qid": "0",
            "question": "Which café is visible?",
            "source_path": f"1001/{vid}.mp4",
            **{f"a{i}": f"Café {i}" for i in range(5)},
        }

        if split in ("pilot", "val"):
            row.update(answer="Café 0", evidence=[[1, 4]], split=split)
        elif split == "train":
            row.update(answer="Café 0", answer_id="A")

        path = tmp_path / FILES[split]
        put(path, row)
        if split != "test":
            inputs[split] = hashlib.sha256(path.read_bytes()).hexdigest()

    test_row = json.loads((tmp_path / FILES["test"]).read_bytes())
    video = {
        "retriever": {"inputs": inputs},
        "manifest": signature([test_row]),
        "exclusions": signature(["11", "22", "33"]),
        "videos": 1,
        "questions": 1,
    }

    put(tmp_path / VIDEO_RUN / "frozen_config.json", video)
    put(tmp_path / VIDEO_RUN / "test_summary.json", {"run": signature(video)})
    joint = {"scenes": {"V01": ["1001/55.mp4", "cap", 0, 4]}, "clips": {"V01": "example"}}

    put(tmp_path / JOINT_RUN / "frozen.json", joint)
    put(tmp_path / JOINT_RUN / "joint_test_summary.json", {"run": signature(joint)})
    put(tmp_path / DEV_RESULTS, {"video_ids": ["11"]})
    return tmp_path


def test_audit_allows_development_to_reuse_pilot_clips(project: Path) -> None:
    assert audit_splits(project) == {"pilot": 1, "val": 1, "train": 1, "test": 1, "joint_test": 1}


def test_new_clip_cannot_overlap_any_previous_split(project: Path) -> None:
    put(project / DEV_RESULTS, {"video_ids": ["66"]})
    audit_splits(project, new_dev=["77"])
    for vid in ("11", "22", "33", "44", "55", "66"):
        with pytest.raises(ValueError, match="new_dev"):
            audit_splits(project, new_dev=[vid])


def test_overlap_is_by_video_even_when_questions_are_different(project: Path) -> None:
    path = project / FILES["test"]
    row = json.loads(path.read_bytes())
    row.update(video_id="33", qid="9", source_path="1001/33.mp4")
    put(path, row)
    with pytest.raises(ValueError, match="video 33 occurs in both train and test"):
        load_video_splits(project)


def test_joint_test_cannot_reuse_benchmark_clips() -> None:
    with pytest.raises(ValueError, match="pilot and joint_test"):
        validate_disjoint({"pilot": ["11", "11"], "joint_test": [11]})


@pytest.mark.parametrize("vid", ["22", "33", "44", "55"])
def test_joint_development_cannot_reuse_test_clips(project: Path, vid: str) -> None:
    put(project / DEV_RESULTS, {"video_ids": [vid]})
    with pytest.raises(ValueError, match="joint_dev"):
        audit_splits(project)


@pytest.mark.parametrize("split", ["pilot", "val", "train", "test"])
def test_one_changed_question_breaks_the_freeze(project: Path, split: Split) -> None:
    path = project / FILES[split]
    row = json.loads(path.read_bytes())
    put(path, {**row, "question": "Different question?"})
    with pytest.raises(ValueError, match="differs from the frozen inputs"):
        audit_splits(project)


def test_test_manifest_signature_ignores_json_key_order(project: Path) -> None:
    path = project / FILES["test"]
    record = json.loads(path.read_bytes())
    put(path, dict(reversed(list(record.items()))))
    assert audit_splits(project)["test"] == 1


def test_video_and_joint_summaries_are_bound_to_their_runs(project: Path) -> None:
    put(project / JOINT_RUN / "joint_test_summary.json", {"run": "unrelated"})
    with pytest.raises(ValueError, match="frozen.json does not match"):
        audit_splits(project)
    put(project / VIDEO_RUN / "test_summary.json", {"run": "unrelated"})
    with pytest.raises(ValueError, match="frozen_config.json does not match"):
        load_video_splits(project)


def test_media_check_is_optional_and_includes_joint_clips(project: Path) -> None:
    folder = project / "raw/nextgqa/videos/1001"
    folder.mkdir(parents=True)
    for vid in ("11", "22", "33", "44"):
        (folder / f"{vid}.mp4").touch()

    with pytest.raises(FileNotFoundError, match="55.mp4"):
        audit_splits(project, check_clips=True)
    (folder / "55.mp4").touch()
    assert audit_splits(project, check_clips=True) == audit_splits(project)


def test_failed_cli_audit_returns_nonzero(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(sys, "argv", ["splits", str(project), "--check-clips"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code != 0
    assert "missing clip" in capsys.readouterr().err
