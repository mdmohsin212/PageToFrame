import hashlib
import json
import sys
from pathlib import Path

import pytest

from pagetoframe.data.manifests import json_digest
from pagetoframe.data.splits import JOINT_RUN
from pagetoframe.evaluation.joint_replay import main, replay_joint


def put(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def run(tmp_path: Path) -> Path:
    folder = tmp_path / JOINT_RUN
    for stage in ("documents", "video", "guides"):
        (folder / stage).mkdir(parents=True)

    pdf = b"synthetic guide identity"
    (folder / "guides/G01.pdf").write_bytes(pdf)
    plan = {
        "protocol": "joint09_controlled_v1",
        "guides": {"G01": hashlib.sha256(pdf).hexdigest()},
        "clips": {"V01": "clip hash"},
        "scenes": {"V01": ["1001/11.mp4", "people", 0, 4]},
        "targets": {"people": ["visible people", "visible people", "count", None]},
        "targets_pct": {"checked_all": 85, "grounded_answerable": 80, "confident_missing": 0},
        "cases": {"J01": {"guide": "G01", "scene": "V01"}},
        "ref_doc": {"G01": [0, "P1"]},
        "ref_video": {"V01": [0, ["W02"]]},
        "ref_verdict": {"J01": "Match"},
        "guide_pairs": [],
        "clip_pairs": [],
    }
    put(folder / "frozen.json", plan)
    run_id = json_digest(plan)
    rule = "Visible people count = 0"
    doc = dict(
        raw_value=0,
        raw_page="P1",
        value=0,
        page_id="P1",
        schema_valid=True,
        rule=rule,
        render_s=0.1,
        read_s=1.0,
        check_s=0.0,
    )
    obs = dict(
        observed_value=0,
        window_id="W02",
        interval_s=[4, 8],
        schema_valid=True,
        shown={"W01": [0, 4], "W02": [4, 8]},
        grounding={},
        decode_s=0.0,
        detect_s=0.0,
        video_query_s=2.0,
    )
    for stage, key, data in (("documents", "G01", doc), ("video", "J01", obs)):
        body = dict(run=run_id, stage=stage, key=key, data=data)
        put(folder / stage / f"{key}.json", dict(body, checksum=json_digest(body)))
    row = dict(
        case_id="J01",
        guide="G01",
        scene="V01",
        video="1001/11.mp4",
        page="P1",
        rule=rule,
        expected=0,
        observed=0,
        window="W02",
        interval=[4, 8],
        verdict="Match",
        reference="Match",
        document_ok=True,
        video_ok=True,
        passed=True,
    )
    put(folder / "case_results.json", {"J01": row})
    summary = dict(
        run=run_id,
        evaluation="controlled excerpts",
        videos=1,
        guides=1,
        cases=1,
        failed=[],
        d1=dict(total=1, raw=1, checked=1, present=[1, 1], absent=[0, 0]),
        j1=dict(
            grounded=[1, 1],
            strict_missing=[0, 0],
            confident_on_missing=[],
            verdict_only=[1, 1],
            invalid_video=[],
            invalid_guides=[],
            guide_swap=[0, 0],
            clip_swap=[0, 0],
        ),
        targets=dict(requirement_page_85=True, grounded_80=True, zero_confident_on_missing=True),
        seconds=dict(
            render_s=0.1, read_s=1.0, check_s=0.0, decode_s=0.0, detect_s=0.0, video_query_s=2.0
        ),
    )
    put(folder / "joint_test_summary.json", summary)
    return folder


def test_replay_preserves_zero_and_is_read_only(run, tmp_path, monkeypatch, capsys):
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", ["joint_replay", str(tmp_path)])
    main()
    assert "All checks 1/1" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    ("file", "message"),
    [
        ("guides/G01.pdf", "PDF hash"),
        ("video/J01.json", "checksum"),
        ("documents/G01.json", "checksum"),
        ("frozen.json", "joint run"),
        ("case_results.json", "saved cases"),
    ],
)
def test_missing_or_changed_input(run, tmp_path, file, message):
    path = run / file
    if file.startswith(("video/", "documents/")):
        data = json.loads(path.read_bytes())
        put(path, dict(data, checksum="wrong"))
    else:
        put(path, {})
    with pytest.raises(ValueError, match=message):
        replay_joint(tmp_path)


@pytest.mark.parametrize(
    ("file", "field", "value", "message"),
    [
        ("documents/G01.json", "value", False, "normalized value"),
        ("documents/G01.json", "page_id", "1", "citation"),
        ("video/J01.json", "interval_s", [0, 4], "interval"),
        ("video/J01.json", "observed_value", True, "normalized value"),
        ("video/J01.json", "detect_s", -0.1, "timing"),
    ],
)
def test_inconsistent_checkpoint_with_new_checksum(run, tmp_path, file, field, value, message):
    path = run / file
    record = json.loads(path.read_bytes())
    del record["checksum"]
    record["data"][field] = value
    put(path, dict(record, checksum=json_digest(record)))
    with pytest.raises(ValueError, match=message):
        replay_joint(tmp_path)


@pytest.mark.parametrize("field,value", [("verdict", "Mismatch"), ("passed", 1), ("page", "P2")])
def test_changed_case_is_rejected(run, tmp_path, field, value):
    path = run / "case_results.json"
    data = json.loads(path.read_bytes())
    data["J01"][field] = value
    put(path, data)
    with pytest.raises(ValueError, match="J01: saved case"):
        replay_joint(tmp_path)


def test_cli_never_prints_success_for_a_changed_target(run, tmp_path, monkeypatch, capsys):
    path = run / "joint_test_summary.json"
    report = json.loads(path.read_bytes())
    report["targets"]["grounded_80"] = False
    put(path, report)
    monkeypatch.setattr(sys, "argv", ["joint_replay", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        main()
    output = capsys.readouterr()
    assert not output.out
    assert "summary differs in targets" in output.err
