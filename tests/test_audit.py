import json
import sys

import pytest

from pagetoframe.data.manifests import json_digest
from pagetoframe.data.splits import VIDEO_RUN
from pagetoframe.evaluation import audit
from pagetoframe.evaluation.report import _failure_group, _target, verify_summary


def call(seconds, *, cold=False):
    return dict(video_id="1", source="new", cold=cold, qwen_s=seconds, peak_gib=2.5)


def test_latency_excludes_cold_and_reused_calls_but_shares_ranking_across_questions():
    rows = [call(40.0, cold=True), call(3.0), call(5.0), {"video_id": "1", "source": "same_M1"}]
    cache = {"1": {"batch_rank_s": 2.0}}
    stats = audit._compute("M2", rows, cache)

    assert (stats["calls"], stats["warm_calls"], stats["reused"]) == (3, 2, 1)
    assert stats["total_qwen_s"] == 48.0
    assert stats["warm_qwen_p95_s"] == pytest.approx(4.9)
    assert stats["indexed_p95_estimate_s"] == pytest.approx(5.4)
    assert audit._compute("M1", rows[:3], {})["indexed_p95_estimate_s"] == pytest.approx(4.9)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_measurement_fails(value):
    with pytest.raises(ValueError, match="qwen_s"):
        audit._compute("M1", [call(value)], {})


def test_no_warm_queries_is_not_zero_latency():
    with pytest.raises(ValueError, match="no warm"):
        audit._compute("M1", [call(4.0, cold=True)], {})


@pytest.mark.parametrize(
    "pdf,video,expected",
    [
        (True, True, "Pass"),
        (True, False, "Video"),
        (False, True, "PDF"),
        (False, False, "PDF + Video"),
    ],
)
def test_failure_breakdown(pdf, video, expected):
    assert _failure_group({"document_ok": pdf, "video_ok": video}) == expected


def test_target_decisions_precede_display_rounding():
    row = _target("Gain", 4.99999, 5)
    assert row["Observed"] == "5.000" and row["Result"] == "Missed"
    assert _target("Latency", 12, 12, minimum=False)["Result"] == "Met"


@pytest.mark.parametrize("other", [{}, {"extra": 1, "paired": True}, {"paired": 1}])
def test_comparison_rejects_missing_extra_and_type_changes(other):
    with pytest.raises(ValueError, match="notebook 10"):
        verify_summary({"paired": True}, other)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture
def project(tmp_path, monkeypatch):
    validation = {"validation_only": True, "metrics": {"M2": {"qa": 1}}}
    config = {"validation": json_digest(validation)}
    video_id = json_digest(config)
    joint_id = "b" * 64

    write(tmp_path / audit.VALIDATION, validation)
    write(tmp_path / VIDEO_RUN / "frozen_config.json", config)
    write(tmp_path / VIDEO_RUN / "test_summary.json", {"run": video_id})

    expected = {
        "video_run": video_id,
        "joint_run": joint_id,
        "test_metrics": {"M2": {"questions": 2}},
        "paired": {"M2 vs M1": {"qa": {"delta_pp": 0.0}}},
        "joint_frozen": {"guides": 1, "cases": 2},
    }
    path = (
        tmp_path / "reports/final_10" / f"{video_id[:10]}_{joint_id[:10]}" / "verified_summary.json"
    )

    write(path, expected)
    monkeypatch.setattr(audit, "audit_splits", lambda root, check_clips: {"test": 1})
    monkeypatch.setattr(audit, "replay_video", lambda root: {"test": 1})
    monkeypatch.setattr(audit, "replay_joint", lambda root: {"test": 2})
    monkeypatch.setattr(audit, "_verified_compute", lambda run, summary: {})
    monkeypatch.setattr(audit, "build_summary", lambda **kwargs: expected)
    return path


def test_default_is_read_only_and_export_is_repeatable(project, tmp_path, monkeypatch, capsys):
    original = project.read_bytes()
    monkeypatch.setattr(sys, "argv", ["audit", str(tmp_path)])
    audit.main()

    assert not (tmp_path / "outputs").exists()
    assert "matches both replays" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["audit", str(tmp_path), "--export"])

    audit.main()
    audit.main()

    (exported,) = (tmp_path / "outputs").rglob("verified_summary.json")
    assert json.loads(exported.read_bytes()) == json.loads(original)
    assert project.read_bytes() == original
    exported.write_bytes(b"existing file")
    with pytest.raises(SystemExit, match="2"):
        audit.main()

    assert exported.read_bytes() == b"existing file"


@pytest.mark.parametrize("stage", ["splits", "validation", "video", "joint", "final"])
def test_failed_stage_prevents_success_message_and_export(
    project, tmp_path, monkeypatch, capsys, stage
):
    def fail(*args, **kwargs):
        raise ValueError("damaged input")

    if stage == "final":
        write(project, {"unexpected": True})
    elif stage == "validation":
        write(tmp_path / audit.VALIDATION, {"validation_only": True})
    else:
        method = {"splits": "audit_splits", "video": "replay_video", "joint": "replay_joint"}[stage]
        monkeypatch.setattr(audit, method, fail)

    monkeypatch.setattr(sys, "argv", ["audit", str(tmp_path), "--export"])
    with pytest.raises(SystemExit, match="2"):
        audit.main()
    output = capsys.readouterr()
    assert not output.out and "audit failed" in output.err
    assert not (tmp_path / "outputs").exists()
