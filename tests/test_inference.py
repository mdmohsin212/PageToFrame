import argparse
import json
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pagetoframe import __main__ as cli
from pagetoframe.contracts import Interval
from pagetoframe.data.manifests import VideoQuestion
from pagetoframe.media.decode import Frame
from pagetoframe.media.windows import window_grid
from pagetoframe.models import detector, qwen
from pagetoframe.verification.results import Target
from pagetoframe.verification.runtime import VideoObserver
from pagetoframe.video_qa import predict


@pytest.fixture
def fake_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))


class Batch(dict):
    input_ids = np.array([[7, 9]])

    def to(self, device):
        return self


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return bytes(ids.tolist()).decode()


def test_grammar_only_permits_complete_choices_after_prompt():
    allowed = qwen._allowed(Tokenizer(), ["AB", "AC", "Z"], 0, 2)

    def follow(s):
        return allowed(0, np.array([7, 9, *s.encode()]))

    assert follow("") == [65, 90]
    assert follow("A") == [66, 67]
    assert follow("AC") == [0]
    with pytest.raises(KeyError):
        follow("AX")
    with pytest.raises(ValueError):
        qwen._allowed(Tokenizer(), ["a" * 64], 0, 2)


def test_adapter_scope_restores_on_generate_error(fake_torch):
    calls = []

    class Model:
        device = "cpu"
        active = True
        generation_config = SimpleNamespace(eos_token_id=[0])

        @contextmanager
        def disable_adapter(self):
            self.active = False
            try:
                yield
            finally:
                self.active = True

        def generate(self, **kwargs):
            calls.append(self.active)
            assert kwargs["do_sample"] is False
            if len(calls) == 3:
                raise RuntimeError("generate failed")
            return np.array([[7, 9, 65]])

    model = Model()
    processor = SimpleNamespace(tokenizer=Tokenizer(), apply_chat_template=lambda *a, **kw: Batch())
    engine = qwen.Qwen(processor, model, has_adapter=True)
    assert engine([]) == "A"
    assert engine.answer([], ["A"], adapted=True) == "A"
    with pytest.raises(RuntimeError, match="generate failed"):
        engine.answer([], ["A"], adapted=False)
    assert model.active
    assert engine([]) == "A"
    assert calls == [False, True, False, False]
    with pytest.raises(ValueError):
        qwen.Qwen(processor, model).answer([], ["A"], adapted=True)


def test_wrong_adapter_is_rejected_before_loading_weights(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        qwen.verify_adapter(tmp_path)


def test_detector_batches_keep_timestamps_and_best_bounded_box(fake_torch):
    sizes = []

    class Processor:
        def __call__(self, images, text, return_tensors):
            sizes.append(len(images))
            assert text == [["a coffee mug"] for _ in images]
            return Batch()

        def post_process_grounded_object_detection(self, *args, target_sizes, **kwargs):
            assert target_sizes == [(12, 16)] * len(target_sizes)
            return [
                {"scores": np.array([0.6, 0.9]), "boxes": np.array([[0, 0, 5, 5], [-1, 3, 17, 10]])}
                for _ in target_sizes
            ]

    class Model:
        device = "cpu"

        def __call__(self, **kwargs):
            return None

    d = detector.GroundingDino(Processor(), Model())
    hits = d("mug", {t: Image.new("RGB", (16, 12)) for t in (2.1, 1.2, 0.5)})
    assert sizes == [2, 1]
    assert [h.time_s for h in hits] == [0.5, 1.2, 2.1]
    assert all(h.bbox_xyxy == (0, 3, 16, 10) for h in hits)


@pytest.mark.parametrize("box", [[1, 0, 1, 5], [-10, -10, -2, -2]])
def test_degenerate_boxes_are_not_evidence(box):
    hit = {"scores": np.array([0.9]), "boxes": np.array([box])}
    assert detector._best("cap", 1.0, (32, 32), hit) is None


def test_observer_receives_only_visible_ids_and_images():
    frame = Frame(1.5, 1.51, Image.new("RGB", (24, 24)))

    def answer(items, choices, *, adapted, integer_prefix):
        assert not adapted
        assert integer_prefix is None
        pairs = [tuple(json.loads(s).values()) for s in choices]
        assert ("white", "W03") in pairs and (None, None) in pairs
        assert all((v is None and w is None) or (v is not None and w == "W03") for v, w in pairs)
        return items

    model = SimpleNamespace(answer=answer)
    items = VideoObserver(model)(Target("cup", "color"), "Neutral question", {"W03": (frame,)})
    assert items == [
        {"type": "text", "text": "Window W03"},
        {"type": "image", "image": frame.image},
        {"type": "text", "text": "Neutral question"},
    ]


@pytest.mark.parametrize(
    "text",
    [
        '{"W01":[0,4],"W01":[1,5]}',
        '{"W05":[1,5]}',
        '{"W01":[0,0]}',
        '{"W01":[0,1,2]}',
        '{"W01":[0,true]}',
        '{"W01":[0,NaN]}',
        "{}",
    ],
)
def test_cli_rejects_malformed_windows(text):
    with pytest.raises(argparse.ArgumentTypeError):
        cli._windows(text)


def test_smoke_checks_grounding_not_only_the_verdict():
    run = {
        "verdict": "Match",
        "requirement": {"page_id": "P1", "value": "white"},
        "observation": {
            "value": "white",
            "window": {"window_id": "W01"},
            "hits": [{"time_s": 2.5}],
        },
    }
    assert not cli._mug_check(run, controlled=True)
    assert not cli._mug_check(run, controlled=False)
    run["observation"]["hits"][0]["time_s"] = 9.5
    assert cli._mug_check(run, controlled=False)


def test_qa_reuses_identical_prompt_and_checks_post_adapter_output(monkeypatch, tmp_path):
    question = VideoQuestion("9", "1", "9.mp4", "Who?", tuple("abcde"))
    pool = window_grid(14)
    shown = {f"W{i:02d}": w for i, w in enumerate(pool[:4], 1)}
    monkeypatch.setattr(predict, "build_index", lambda *a, **k: SimpleNamespace(pool=pool))

    def retrieve(index, encoder, questions, benchmark):
        assert questions == ["Who?"] and benchmark
        return [shown]

    monkeypatch.setattr(predict, "retrieve", retrieve)
    image = Image.new("RGB", (8, 8))

    def decode(path, windows):
        return {wid: (Frame(0.5, 0.52, image),) for wid in windows}

    monkeypatch.setattr(predict, "decode_windows", decode)
    calls = []

    class Model:
        has_adapter = True

        def answer(self, prompt, choices, *, adapted):
            calls.append((prompt, adapted))
            assert "0.52s" in prompt[1]["text"]
            assert len(choices) == 20
            return choices[-1 if adapted or len(calls) == 8 else 0]

    def run():
        return predict.predict_video(
            tmp_path / "9.mp4", question, Model(), None, check_isolation=True
        )

    result = run()
    assert calls[1][0] is calls[2][0] is calls[3][0]
    assert [a for _, a in calls] == [False, False, True, False]
    assert result["M2"]["shown"] == result["M3_1000"]["shown"]
    assert result["M3_1000"]["interval_s"] == [6, 10]
    with pytest.raises(RuntimeError, match="base prediction"):
        run()


def test_invalid_qa_output_rejected():
    bad = json.dumps({"answer_id": "A", "evidence_window_id": "W02"})
    model = SimpleNamespace(answer=lambda *a, **kw: bad)
    with pytest.raises(ValueError, match="constrained"):
        predict._predict(model, [], {"W01": Interval(0, 4)}, adapted=False)


def test_dev_resume_is_bound_to_inputs_and_detects_changed_predictions(tmp_path):
    from pagetoframe.evaluation.run_dev import _checkpoint, _resume

    path = tmp_path / "progress.json"
    identity = {"package": "v1", "manifest": "fixture"}
    jobs = {"J01": {}, "J02": {}}
    rows = {"J01": {"verdict": "Mismatch"}}
    assert _resume(path, identity, jobs) == {}
    _checkpoint(path, identity, rows)
    assert _resume(path, identity, jobs) == rows
    with pytest.raises(ValueError, match="checkpoint"):
        _resume(path, dict(identity, manifest="new"), jobs)
    with pytest.raises(ValueError, match="unexpected"):
        _resume(path, identity, {"J02": {}})
    path.write_text(path.read_text().replace("Mismatch", "Match"))
    with pytest.raises(ValueError, match="corrupted"):
        _resume(path, identity, jobs)


def test_detector_batch_summary_compares_each_scene_with_batch_two():
    from pagetoframe.evaluation.run_dev import _batch_summary

    rows = [
        dict(
            scene="V01",
            frames=12,
            seconds=2,
            peak_allocated_gib=3.5,
            batch=size,
            accepted_s=[] if size == 4 else [1.5],
        )
        for size in (1, 2, 4)
    ]
    summary = _batch_summary(rows)
    assert summary["2"]["frames_per_s"] == 6
    assert summary["1"]["different_hit_times"] == []
    assert summary["4"]["different_hit_times"] == ["V01"]


def test_count_grammar_keeps_zero_distinct_from_absence_and_allows_multiple_digits():
    def answer(content, choices, *, adapted, integer_prefix):
        assert not adapted and integer_prefix
        allowed = qwen._allowed(Tokenizer(), choices, 0, 2, integer_prefix=integer_prefix)

        def accepts(value, wid):
            message = json.dumps({"observed_value": value, "evidence_window_id": wid})
            ids = [42, 17]
            for token in [*message.encode(), 0]:
                if token not in allowed(0, np.array(ids)):
                    return False
                ids.append(token)
            return True

        for value in (0, 9, 10, 27, 101):
            assert accepts(value, "W02")
            assert accepts(value, "W04")
        assert accepts(None, None)
        for value, wid in ((None, "W02"), (0, None), (1, "W01"), (-1, "W02"), ("0", "W02")):
            assert not accepts(value, wid)
        after_zero = [42, 17, *(integer_prefix + "0").encode()]
        assert not set(b"0123456789").intersection(allowed(0, np.array(after_zero)))
        return "done"

    frame = Frame(0.5, 0.5, Image.new("RGB", (24, 24)))
    observer = VideoObserver(SimpleNamespace(answer=answer))
    assert (
        observer(
            Target("people", "count"), "count", {"W02": (frame,), "W04": (frame,)}, constrained=True
        )
        == "done"
    )


def test_category_check_does_not_receive_the_requested_subject_or_guide():
    from pagetoframe.verification.query import SUBJECT_LABELS, subject_status

    def answer(items, choices, *, adapted):
        assert not adapted and choices == SUBJECT_LABELS
        assert all(name in items[-1]["text"] for name in choices)
        assert [item["type"] for item in items] == ["image"] * 4 + ["text"]
        return "sign"

    model = VideoObserver(SimpleNamespace(answer=answer))
    frames = [Frame(t, t, Image.new("RGB", (32, 32))) for t in (1.0, 2.0)]
    label = model.identify_subject(tuple((f, f) for f in frames))
    assert subject_status("box", label) == "different"
    assert subject_status("coffee mug", "mug") == "present"
    assert subject_status("spacer under the bracket", "spacer") == "different"
    with pytest.raises(ValueError):
        subject_status("box", "unexpected")


def test_holdout_requires_frozen_inputs_and_package(tmp_path, monkeypatch):
    from pagetoframe.data.manifests import json_digest
    from pagetoframe.evaluation import run_holdout as runner

    folder = tmp_path / "manifests"
    folder.mkdir()
    dev = {"scenes": {}, "guides": {}, "split": "development"}
    test = dict(dev, split="held_out")
    monkeypatch.setattr(runner, "DEV_DIGEST", json_digest(dev))
    monkeypatch.setattr(runner, "TEST_DIGEST", json_digest(test))
    monkeypatch.setattr(runner, "package_digest", lambda: "pinned")
    dev_path = folder / "verification_dev_v2.json"
    test_path = folder / "verification_test_v2.json"
    dev_path.write_text(json.dumps(dev))
    test_path.write_text(json.dumps(dict(test, package_sha256="pinned")))
    assert runner.load_plan(tmp_path) == test

    test_path.write_text(json.dumps(dict(test, package_sha256="other")))
    with pytest.raises(ValueError, match="revision"):
        runner.load_plan(tmp_path)
    test_path.write_text(json.dumps(dict(test, package_sha256="pinned", cases=[])))
    with pytest.raises(ValueError, match="held-out manifest"):
        runner.load_plan(tmp_path)
    dev_path.write_text(json.dumps(test))
    with pytest.raises(ValueError, match="development manifest"):
        runner.load_plan(tmp_path)


@pytest.mark.parametrize(
    ("clip", "digest", "guide", "error"),
    [
        ("b/21.mp4", "new", "new", "both"),
        ("b/22.mp4", "same", "new", "different ID"),
        ("b/22.mp4", "new", "original", "guide reused"),
    ],
)
def test_holdout_rejects_development_overlap(clip, digest, guide, error):
    from pagetoframe.evaluation.run_holdout import _check_separation

    def plan(path, checksum, text):
        return {
            "scenes": {"V01": {"clip": path, "sha256": checksum}},
            "guides": {"G01": {"pages": [text]}},
        }

    with pytest.raises(ValueError, match=error):
        _check_separation(plan("a/21.mp4", "same", "original"), plan(clip, digest, guide))


@pytest.mark.parametrize("held_out", [False, True])
def test_reliability_modes_reject_the_other_split(tmp_path, held_out):
    from pagetoframe.evaluation.reliability import TEST_PROTOCOL, prepare
    from pagetoframe.verification.runtime import PROTOCOL

    plan = {
        "split": "development" if held_out else "held_out",
        "protocol": PROTOCOL if held_out else TEST_PROTOCOL,
    }
    with pytest.raises(ValueError, match="expected"):
        prepare(tmp_path, plan, tmp_path, held_out=held_out)


def test_reliability_targets_use_raw_counts():
    from pagetoframe.evaluation.run_dev import _targets

    scores = {"D1_checked": [17, 20], "J1": {"grounded": [8, 10], "confident_on_missing": []}}
    assert all(_targets(scores).values())
    scores = {"D1_checked": [10, 12], "J1": {"grounded": [9, 12], "confident_on_missing": ["J01"]}}
    assert not any(_targets(scores).values())
