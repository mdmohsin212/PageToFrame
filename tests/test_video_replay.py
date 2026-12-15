import hashlib
import json
import sys
from pathlib import Path

import pytest

from pagetoframe.data.manifests import json_digest
from pagetoframe.data.splits import VIDEO_RUN
from pagetoframe.evaluation.video_replay import main, replay_video


def put(path: Path, value: object) -> None:
    path.write_bytes((json.dumps(value) + "\n").encode())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(row: dict) -> dict:
    return {**row, "checksum": json_digest(row)}


@pytest.fixture
def run(tmp_path: Path) -> Path:
    folder = tmp_path / VIDEO_RUN
    annotations = folder / "annotations"
    annotations.mkdir(parents=True)
    
    ids = {"video_id": "11", "qid": "0"}
    options = {f"a{i}": f"item{i}" for i in range(5)}
    question = {**ids, **options, "question": "Which item?", "source_path": "1001/11.mp4"}
    put(folder / "video_test.jsonl", question)
    
    (annotations / "test.csv").write_bytes(
        b"video_id,qid,question,a0,a1,a2,a3,a4,answer\n"
        b"11,0,Which item?,item0,item1,item2,item3,item4,item0\n"
    )
    
    put(annotations / "gsub_test.json", {"11": {"location": {"0": [[0, 4]]}}})
    clips = {"11": {"duration": 10.0}}
    put(folder / "clips.json", clips)
    systems = ["M1", "M2", "M3_1000"]
    
    config = {
        "version": "heldout08_r1",
        "systems": systems,
        "primary": "M2 vs M1",
        "targets": {"gqa_pp": 5, "qa_pp": -2, "valid_pct": 98},
        "videos": 1,
        "questions": 1,
        "clips": json_digest(clips),
        "manifest": json_digest([question]),
        "annotations": {path.name: sha(path) for path in annotations.iterdir()},
        "bootstrap": {"unit": "video", "seed": 42, "draws": 10}
    }
    
    put(folder / "frozen_config.json", config)
    run_id = json_digest(config)
    shown = {f"W0{i + 1}": [float(i * 2), float(i * 2 + 4)] for i in range(4)}
    
    index = {"11": seal({"run": run_id, "video_id": "11", "shown": {"0": shown}})}
    put(folder / "retrieval.json", index)
    put(folder / "shortlist_lock.json", {"hash": json_digest(index), "run": run_id})

    reply = {"answer_id": "A", "evidence_window_id": "W01"}
    flags = ("qa", "gqa", "hit_at_4", "evidence", "pool_hit", "valid")
    expected = {
        **ids,
        **reply,
        **dict.fromkeys(flags, True),
        "predicted_interval": [0.0, 4.0],
        "outcome": "grounded_correct",
        "iop": 1.0,
        "tiou": 1.0
    }
    for name in systems:
        raw = {
            **ids,
            "system": name,
            "run": run_id,
            "raw_output": json.dumps(reply),
            "shown": shown,
            "source": "same_M1" if name == "M2" else "new",
        }
        put(folder / f"{name}.jsonl", seal(raw))
        put(folder / f"scored_{name}.jsonl", expected)
        
    metrics = {
        **dict.fromkeys(flags, 1),
        "pct": dict.fromkeys(flags, 100.0),
        "questions": 1,
        "mean_iop": 1.0,
        "mean_tiou": 1.0,
        "outcomes": {"grounded_correct": 1},
    }
    
    tied = {"gains": 0, "drops": 0, "delta_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    pairs = ("M2 vs M1", "M3_1000 vs M2", "M3_1000 vs M1")
    summary = {
        "run": run_id,
        "primary": "M2 vs M1",
        "point_targets": {
            "gqa_gain_ge_5pp": False,
            "qa_drop_le_2pp": True,
            "valid_ge_98pct": True,
        },
        "questions": 1,
        "videos": 1,
        "predictions_sha256": {s: sha(folder / f"{s}.jsonl") for s in systems},
        "metrics": dict.fromkeys(systems, metrics),
        "paired": dict.fromkeys(pairs, dict.fromkeys(flags[:4], tied)),
    }
    put(folder / "test_summary.json", summary)
    return folder


def test_cli_is_read_only(run: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    before = {p: sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", ["video_replay", str(tmp_path)])
    main()
    assert "Verified 3 video scores and 12 paired comparisons" in capsys.readouterr().out
    assert before == {p: sha(p) for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("copies", [0, 2])
def test_missing_and_duplicate_scores_fail(run: Path, tmp_path: Path, copies: int) -> None:
    path = run / "scored_M1.jsonl"
    path.write_bytes(path.read_bytes() * copies)
    with pytest.raises(ValueError, match="missing|duplicate"):
        replay_video(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [("predicted_interval", [2.0, 6.0]), ("qa", 1), ("outcome", "qa_miss"), ("iop", 0.5)],
)
def test_saved_scores_are_recomputed(run, tmp_path, field, value) -> None:
    path = run / "scored_M3_1000.jsonl"
    put(path, {**json.loads(path.read_bytes()), field: value})
    with pytest.raises(ValueError, match="M3_1000.*saved score"):
        replay_video(tmp_path)


@pytest.mark.parametrize(
    ("file", "message"),
    [
        ("M2.jsonl", "prediction file hash"),
        ("annotations/test.csv", "annotation"),
        ("annotations/gsub_test.json", "annotation"),
        ("retrieval.json", "shortlist lock"),
        ("clips.json", "clip inventory"),
        ("frozen_config.json", "frozen video run"),
    ],
)
def test_damaged_inputs_fail(run, tmp_path, file, message) -> None:
    put(run / file, {})
    with pytest.raises(ValueError, match=message):
        replay_video(tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("run", "other", "wrong run"),
        ("system", "M3_1000", "wrong system"),
        ("shown", {"W01": [0, 3]}, "shown windows"),
        ("source", "new", "inconsistent M1 reuse"),
        ("raw_output", "{}", "inconsistent M1 reuse"),
    ],
)
def test_invalid_prediction_even_with_fresh_checksums(run, tmp_path, field, value, message):
    path = run / "M2.jsonl"
    row = json.loads(path.read_bytes())
    del row["checksum"]
    
    row[field] = value
    put(path, seal(row))
    report = run / "test_summary.json"
    data = json.loads(report.read_bytes())
    data["predictions_sha256"]["M2"] = sha(path)
    
    put(report, data)
    with pytest.raises(ValueError, match=message):
        replay_video(tmp_path)


@pytest.mark.parametrize("section", ["metrics", "paired", "point_targets"])
def test_changed_summary_cannot_print_success(run, tmp_path, section, monkeypatch, capsys):
    path = run / "test_summary.json"
    data = json.loads(path.read_bytes())
    
    if section == "metrics":
        data["metrics"]["M1"]["gqa"] = 0
    elif section == "point_targets":
        data["point_targets"]["gqa_gain_ge_5pp"] = True
    else:
        data["paired"]["M2 vs M1"]["qa"]["ci95_pp"] = [-1.0, 1.0]
        
    put(path, data)
    monkeypatch.setattr(sys, "argv", ["video_replay", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        main()
    captured = capsys.readouterr()
    assert not captured.out
    assert "video replay failed" in captured.err