from dataclasses import replace

import av
import numpy as np
import pymupdf
import pytest
from PIL import Image

from pagetoframe.contracts import Interval
from pagetoframe.verification.evidence import Detection, PresencePolicy
from pagetoframe.verification.pipeline import VerificationPipeline
from pagetoframe.verification.query import UnsupportedQuestion

POLICY = PresencePolicy(min_frames=2, min_score=0.5, min_span_s=0.5)
SHOWN = {"W01": Interval(0, 4), "W02": Interval(4, 8)}


def guide(path, text):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 80), text)
        pdf.save(path)
    return path


def clip(path, color="white"):
    with av.open(str(path), "w") as video:
        stream = video.add_stream("ffv1", rate=8)
        stream.width, stream.height, stream.pix_fmt = 48, 32, "bgr0"
        for i in range(96):
            image = Image.new("RGB", (48, 32), "black" if i < 32 else color)
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    return path


@pytest.fixture
def inputs(tmp_path):
    return guide(tmp_path / "guide.pdf", "Use a white cap."), clip(tmp_path / "clip.mkv")


def reader(path, target):
    assert target.subject == "cap"
    with pymupdf.open(path) as pdf:
        value = pdf[0].get_text().split()[2]
    return {"expected_value": value, "page_id": 1}


def observe(target, prompt, frames):
    assert list(frames) == ["W02"]
    assert "W02" in prompt and "W01" not in prompt
    sample = frames["W02"][0]
    assert sample.image.size == (14, 14)
    assert sample.time_s == 4.5
    color = "white" if sample.image.getpixel((0, 0))[0] > 128 else "blue"
    return {"observed_value": color, "evidence_window_id": "W02"}


def detect(subject, images):
    assert subject == "cap"
    return [Detection(subject, t, 0.9, (10, 10, 20, 20)) for t in images if t >= 4]


def fail(*args):
    pytest.fail("unexpected backend call")


def test_guide_swap_preserves_neutral_observer_input(inputs, tmp_path):
    white, video = inputs
    blue = guide(tmp_path / "blue.pdf", "Use a blue cap.")
    seen = []

    def observer(target, prompt, frames):
        assert "blue" not in prompt and "white" not in prompt
        seen.append((prompt, [f.image.tobytes() for f in frames["W02"]]))
        return observe(target, prompt, frames)

    pipeline = VerificationPipeline(reader, observer, detect, POLICY)
    a = pipeline.verify(white, video, "Is the cap blue?", shown=SHOWN)
    b = pipeline.verify(blue, video, "Is the cap white?", shown=SHOWN)
    assert seen[0] == seen[1]
    assert a.observation == b.observation
    assert a.requirement.page_id == "P1"
    assert a.observation.window.interval == SHOWN["W02"]
    assert len(a.observation.hits) == 4
    assert (a.verdict, b.verdict) == ("Match", "Mismatch")


def test_clip_swap_changes_observation_and_verdict(inputs, tmp_path):
    pdf, video = inputs
    blue = clip(tmp_path / "blue.mkv", "blue")
    pipeline = VerificationPipeline(reader, observe, detect, POLICY)
    a = pipeline.verify(pdf, video, "What color is the cap?", shown=SHOWN)
    b = pipeline.verify(pdf, blue, "What color is the cap?", shown=SHOWN)
    assert a.requirement == b.requirement
    assert (a.observation.value, b.observation.value) == ("white", "blue")
    assert (a.verdict, b.verdict) == ("Match", "Mismatch")


@pytest.mark.parametrize(
    "hits",
    [
        [],
        [Detection("cap", 4.5, 0.99, (0, 0, 4, 4))],
        [Detection("cap", t, 0.4, (0, 0, 4, 4)) for t in (4.5, 5.5)],
        [Detection("mug", t, 0.95, (0, 0, 4, 4)) for t in (4.5, 5.5)],
    ],
)
def test_no_supported_window_skips_color_call(inputs, hits):
    pipeline = VerificationPipeline(reader, fail, lambda *args: hits, POLICY)
    result = pipeline.verify(*inputs, "What color is the cap?", shown=SHOWN)
    assert result.verdict == "Insufficient evidence"
    assert result.reasons == ("video.not_observed",)
    assert result.observation.window is None


@pytest.mark.parametrize(
    "hit",
    [
        Detection("cap", 4.25, 0.9, (0, 0, 4, 4)),
        Detection("cap", 4.5, 0.9, (0, 0, 49, 10)),
    ],
)
def test_detector_requires_actual_sample_time_and_in_bounds_box(inputs, hit):
    pipeline = VerificationPipeline(reader, fail, lambda *args: [hit], POLICY)
    with pytest.raises(ValueError, match="detector"):
        pipeline.verify(*inputs, "What color is the cap?", shown=SHOWN)


def test_overlapping_windows_do_not_duplicate_detector_calls_or_hits(inputs):
    def detector(subject, images):
        assert sorted(images) == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
        return [Detection(subject, t, 0.9, (1, 1, 10, 10)) for t in (2.5, 3.5, 4.5)]

    def observer(target, prompt, frames):
        assert [f.time_s for f in frames["W01"]] == [2.5, 3.5]
        assert [f.time_s for f in frames["W02"]] == [2.5, 3.5, 4.5]
        return {"observed_value": "white", "evidence_window_id": "W02"}

    pipeline = VerificationPipeline(reader, observer, detector, POLICY)
    result = pipeline.verify(
        *inputs, "What color is the cap?", shown={"W01": Interval(0, 4), "W02": Interval(2, 6)}
    )
    assert len(result.observation.hits) == 3


def test_hidden_window_and_invalid_document_cannot_support_a_decision(inputs):
    pipeline = VerificationPipeline(
        lambda *_: {"expected_value": "red", "page_id": 1},
        lambda *_: {"observed_value": "red", "evidence_window_id": "W01"},
        detect,
        POLICY,
    )
    result = pipeline.verify(*inputs, "What color is the cap?", shown=SHOWN)
    assert result.verdict == "Insufficient evidence"
    assert result.observation.status == "unknown_window"
    assert result.requirement.status != "verified"


class NeutralEncoder:
    model_id, revision, preprocessing = "test", "v1", "rgb"
    calls = 0

    def encode_images(self, images):
        self.calls += 1
        return np.ones((len(images), 2), dtype=np.float32)

    def encode_texts(self, texts):
        assert texts == ["how many people are clearly visible at the same time?"]
        return np.ones((len(texts), 2), dtype=np.float32)


class ColorEncoder(NeutralEncoder):
    def encode_texts(self, texts):
        assert texts == ["what is the main color of the cap?"]
        return np.ones((len(texts), 2), dtype=np.float32)


@pytest.mark.parametrize(
    "early,late,expected",
    [
        ([0.99] * 2, [0.7] * 4, "W04"),
        ([0.7] * 4, [0.99] * 2, "W01"),
        ([0.99, 0.6, 0.6, 0.6], [0.8] * 4, "W04"),
        ([0.8] * 4, [0.8] * 4, "W01"),
        ([0.99], [0.4] * 4, None),
    ],
)
def test_full_color_ranks_distinct_frames_before_asking_for_color(inputs, early, late, expected):
    from pagetoframe.verification.runtime import run_verification

    def detector(subject, images):
        scores = {i + 0.5: s for i, s in enumerate(early)}
        scores.update({i + 8.5: s for i, s in enumerate(late)})
        hits = [Detection(subject, t, score, (1, 1, 10, 10)) for t, score in scores.items()]
        return hits + [hits[0]] * 5

    def observer(target, prompt, frames):
        assert expected and list(frames) == [expected]
        assert expected in prompt and "white" not in prompt
        return {"observed_value": "blue", "evidence_window_id": expected}

    pipeline = VerificationPipeline(reader, observer, detector, POLICY, encoder=ColorEncoder())
    run = run_verification(pipeline, *inputs, "Is the cap white?")
    assert len(run["candidates_s"]) == len(run["color_support"]) == 4
    assert len(run["color_support"]["W01"]["hits"]) == len(early)
    if expected is None:
        assert run["color_support"]["W01"]["status"] == "weak_evidence"
        assert run["observer_ids"] == []
        assert run["verdict"] == "Insufficient evidence"
    else:
        assert run["observer_ids"] == [expected]
        assert run["observation"]["window"]["window_id"] == expected
        assert run["verdict"] == "Mismatch"


def test_full_color_rejects_citation_to_supported_but_unshown_window(inputs):
    def observer(target, prompt, frames):
        assert list(frames) == ["W01"] and "W04" not in prompt
        return {"observed_value": "white", "evidence_window_id": "W04"}

    def detector(subject, images):
        return [Detection(subject, t, 0.9, (1, 1, 10, 10)) for t in images]

    run = VerificationPipeline(reader, observer, detector, POLICY).verify_detailed(
        *inputs, "What color is the cap?"
    )
    assert run.color_support["W04"].supported
    assert run.result.observation.status == "unknown_window"
    assert run.result.verdict == "Insufficient evidence"


def test_uniform_then_cached_retrieval_keep_hints_out_of_count_observer(inputs, tmp_path):
    _, video = inputs
    pdf = guide(tmp_path / "count.pdf", "Visible people count = 2")

    def observer(target, prompt, frames):
        assert "three" not in prompt and "two" not in prompt
        assert list(frames) == ["W01", "W02", "W03", "W04"]
        assert sum(map(len, frames.values())) == 16
        assert frames["W01"][0].image.size == (48, 32)
        return '{"observed_value":2,"evidence_window_id":"W04"}'

    pipeline = VerificationPipeline(
        lambda *_: {"expected_value": 2, "page_id": "P1"},
        observer,
        detector=fail,
    )
    assert pipeline.verify(pdf, video, "Are three people visible?").verdict == "Match"
    encoder = NeutralEncoder()
    pipeline = replace(pipeline, encoder=encoder, cache_dir=tmp_path / "cache")
    first = pipeline.verify(pdf, video, "Are three people visible?")
    calls = encoder.calls
    second = pipeline.verify(pdf, video, "Are two people visible?")
    assert calls > 0 and encoder.calls == calls
    assert first == second and first.verdict == "Match"


def test_configuration_and_decode_errors_are_not_silent_abstentions(inputs):
    pipeline = VerificationPipeline(fail, fail)
    with pytest.raises(UnsupportedQuestion):
        pipeline.verify(*inputs, "What happened?")
    with pytest.raises(ValueError, match="outside"):
        pipeline.verify(*inputs, "What color is the cap?", shown={"W01": Interval(10, 14)})
    with pytest.raises(ValueError, match="detector"):
        pipeline.verify(*inputs, "What color is the cap?")

    def broken(*args):
        raise RuntimeError("observer unavailable")

    with pytest.raises(RuntimeError, match="observer unavailable"):
        replace(pipeline, observer=broken).verify(*inputs, "How many people are visible?")


def test_runtime_renders_pdf_and_exposes_only_supported_citation(inputs, monkeypatch):
    from pagetoframe.verification import runtime

    def model(content):
        if content[0]["text"] == "Page P1":
            assert max(content[1]["image"].size) == 1152
            return '{"expected_value":"white","page_id":"1"}'
        assert content[0]["text"] == "Window W02"
        assert "blue" not in content[-1]["text"]
        return '{"observed_value":"white","evidence_window_id":"W02"}'

    def answer(content, choices, *, adapted, integer_prefix=None):
        assert not adapted
        if "unclear" in choices:
            assert "blue" not in content[-1]["text"]
            assert len(content) == 9
            assert content[0]["image"].size == (48, 32)
            assert content[1]["image"].size == (14, 14)
            return "cap"
        assert all("W01" not in option for option in choices)
        return model(content)

    model.answer = answer
    monkeypatch.setattr(runtime.qwen.Qwen, "load", lambda adapter: model)
    monkeypatch.setattr(runtime.detector.GroundingDino, "load", lambda size: detect)
    monkeypatch.setattr(runtime.siglip.SigLIP, "load", fail)
    pipeline, shared = runtime.load_pipeline(color=True, retrieval=False, cache_dir=None)
    assert shared is model
    result = runtime.run_verification(pipeline, *inputs, "Is the cap blue?", shown=SHOWN)
    assert result["mode"] == "controlled"
    assert "raw_replies" not in result
    assert result["subject_checks"] == {"W02": "present"}
    assert result["subject_labels"] == {"W02": "cap"}
    assert result["requirement"]["page_id"] == "P1"
    assert result["observation"]["window"]["interval"] == {"start_s": 4, "end_s": 8}
    assert result["verdict"] == "Match"
    empty = replace(pipeline, detector=lambda *a: [])
    missing = runtime.run_verification(empty, *inputs, "Is the cap blue?", shown=SHOWN)
    assert missing["observation"]["window"] is None
    assert missing["verdict"] == "Insufficient evidence"
    with pytest.raises(ValueError, match="encoder"):
        runtime.run_verification(pipeline, *inputs, "Is the cap blue?")


@pytest.mark.parametrize(("label", "status"), [("sign", "different"), ("unclear", "unclear")])
def test_a_repeated_false_detection_cannot_authorize_a_color(inputs, label, status):
    from pagetoframe.verification.runtime import run_verification

    def identify(pairs):
        assert len(pairs) == 4
        assert all(scene.time_s == crop.time_s for scene, crop in pairs)
        return label

    pipeline = VerificationPipeline(reader, fail, detect, POLICY, identify_subject=identify)
    run = run_verification(pipeline, *inputs, "Is the cap blue?", shown=SHOWN, include_replies=True)
    assert run["subject_checks"] == {"W02": status}
    assert run["subject_labels"] == {"W02": label}
    assert run["color_support"]["W02"]["status"] == "supported"
    assert run["observer_ids"] == []
    assert run["raw_replies"]["video"] is None
    assert run["observation"]["status"] == "not_observed"
    assert run["observation"]["window"] is None
    assert run["verdict"] == "Insufficient evidence"


def test_controlled_color_excludes_only_the_rejected_subject(inputs):
    def detector(subject, images):
        return [Detection(subject, t, 0.9, (10, 10, 20, 20)) for t in images]

    def identify(pairs):
        return "cap" if pairs[0][0].time_s >= 4 else "other"

    pipeline = VerificationPipeline(reader, observe, detector, POLICY, identify_subject=identify)
    run = pipeline.verify_detailed(*inputs, "What color is the cap?", shown=SHOWN)
    assert run.subject_checks == {"W01": "different", "W02": "present"}
    assert run.observer_ids == ("W02",)
    assert run.result.verdict == "Match"


@pytest.mark.parametrize(
    ("text", "second", "expected"),
    [
        ("Use a white hat.", None, "missing_rule"),
        ("Use a white cap.", None, "unverified_source"),
        ("Use a white hat.", "white", "unverified_source"),
        ("Use a white cap.", "white", "verified"),
    ],
)
def test_one_document_recheck_still_requires_independent_source_support(
    inputs, tmp_path, text, second, expected
):
    from pagetoframe.verification.runtime import run_verification

    pdf = guide(tmp_path / "other.pdf", text)
    first = {"expected_value": "red", "page_id": "P1"}
    retry = {"expected_value": second, "page_id": None if second is None else "P1"}
    pipeline = VerificationPipeline(
        lambda *_: first,
        observe,
        detect,
        POLICY,
        recheck_document=lambda *_: retry,
    )
    run = run_verification(
        pipeline, pdf, inputs[1], "What color is the cap?", shown=SHOWN, include_replies=True
    )
    assert run["requirement"]["status"] == expected
    assert run["raw_replies"]["document"] == [first, retry]
    assert run["raw_replies"]["video"]["observed_value"] == "white"
    assert run["verdict"] == ("Match" if expected == "verified" else "Insufficient evidence")


def test_recheck_does_not_override_conflicting_rules_or_verified_rules(inputs, tmp_path):
    both = guide(tmp_path / "both.pdf", "Use a white cap.\nUse a red cap.")
    pipeline = VerificationPipeline(reader, observe, detect, POLICY, recheck_document=fail)
    assert pipeline.verify(*inputs, "What color is the cap?", shown=SHOWN).verdict == "Match"
    conflict = pipeline.verify(both, inputs[1], "What color is the cap?", shown=SHOWN)
    assert conflict.requirement.status == "conflicting_rules"


@pytest.mark.parametrize("value", [0, 1, 10, None])
def test_valid_count_or_abstention_is_preserved_without_a_retry(inputs, tmp_path, value):
    pdf = guide(tmp_path / "people.pdf", "Visible people count = 1")
    reply = {"observed_value": value, "evidence_window_id": None if value is None else "W01"}
    pipeline = VerificationPipeline(
        lambda *_: {"expected_value": 1, "page_id": 1},
        lambda *_: reply,
        retry_count=fail,
    )
    run = pipeline.verify_detailed(pdf, inputs[1], "How many people are visible?", shown=SHOWN)
    assert run.video_replies == (reply,)
    assert run.result.observation.value == value
    assert run.result.observation.status == ("not_observed" if value is None else "verified")


@pytest.mark.parametrize("first", ["invalid", {"observed_value": 3, "evidence_window_id": "W04"}])
def test_count_retry_uses_same_frames_and_preserves_both_attempts(inputs, tmp_path, first):
    from pagetoframe.verification.runtime import run_verification

    pdf = guide(tmp_path / "people.pdf", "Visible people count = 0")
    seen = []
    second = {"observed_value": 0, "evidence_window_id": "W02"}

    def initial(target, prompt, frames):
        seen.append((target, prompt, frames))
        return first

    def retry(target, prompt, frames):
        [(original_target, original_prompt, original_frames)] = seen
        assert original_frames is frames and original_target == target
        assert "give 0" in prompt and "give 0" not in original_prompt
        return second

    pipeline = VerificationPipeline(
        lambda *_: {"expected_value": 0, "page_id": 1}, initial, retry_count=retry
    )
    result = run_verification(
        pipeline,
        pdf,
        inputs[1],
        "Are exactly three people visible?",
        shown=SHOWN,
        include_replies=True,
    )
    assert result["raw_replies"]["video_attempts"] == [first, second]
    assert result["observation"]["window"]["window_id"] == "W02"
    assert result["verdict"] == "Match"


def test_document_retry_excludes_unrelated_lines_and_preserves_page_ids():
    from pagetoframe.documents.reader import DocumentReader
    from pagetoframe.verification.results import Target

    def generate(content):
        [item] = content
        assert item["type"] == "text"
        assert "P2" in item["text"] and "Keep the mug upright." in item["text"]
        assert all(word not in item["text"] for word in ("P1", "red bottle", "mugshot"))
        return '{"expected_value":null,"page_id":null}'

    DocumentReader(generate).recheck(
        ("Use a red bottle.", "Keep the mug upright.\nSave a mugshot."), Target("mug", "color")
    )
