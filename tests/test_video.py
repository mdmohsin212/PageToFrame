import json

import pytest

from pagetoframe.contracts import Interval, ReferenceSpan
from pagetoframe.data.manifests import GoldLabel
from pagetoframe.evaluation.paired import paired_comparison
from pagetoframe.evaluation.video import VideoScore, score_video, summarize

POOL = (Interval(0, 4), Interval(4, 8), Interval(8, 12))
SHOWN = {"W01": POOL[0], "W02": POOL[1]}
GOLD = GoldLabel("A", (ReferenceSpan(2, 6),))


def predict(answer="A", window="W01", gold=GOLD) -> VideoScore:
    raw = json.dumps({"answer_id": answer, "evidence_window_id": window})
    return score_video(raw, gold=gold, shown=SHOWN, pool=POOL)


def test_grounded_at_exact_threshold_with_unrounded_reference() -> None:
    score = predict()
    assert score.valid and score.qa and score.evidence and score.gqa
    assert score.temporal.iop == 0.5
    assert score.temporal.tiou == pytest.approx(1 / 3)
    assert score.as_record(("11", "0"))["predicted_interval"] == [0, 4]
    assert not predict(gold=GoldLabel("A", (ReferenceSpan(2.000001, 6),))).gqa


@pytest.mark.parametrize(
    ("span", "answer", "outcome", "pool_hit", "hit_at_4", "evidence"),
    [
        ((12, 14), "A", "pool_miss", False, False, False),
        ((9, 12), "A", "shortlist_miss", True, False, False),
        ((4, 8), "A", "selection_miss", True, True, False),
        ((0, 4), "B", "qa_miss", True, True, True),
        ((0, 4), "A", "grounded_correct", True, True, True),
    ],
)
def test_first_failed_stage(span, answer, outcome, pool_hit, hit_at_4, evidence) -> None:
    score = predict(answer, gold=GoldLabel("A", (ReferenceSpan(*span),)))
    assert score.outcome == outcome
    assert (score.pool_hit, score.hit_at_4, score.evidence) == (pool_hit, hit_at_4, evidence)
    assert score.qa == (answer == "A")
    assert score.gqa == (outcome == "grounded_correct")


@pytest.mark.parametrize(
    "raw",
    [
        "plain text",
        "null",
        "[]",
        '{"answer_id":"A"}',
        '{"answer_id":"a","evidence_window_id":"W01"}',
        '{"answer_id":"AB","evidence_window_id":"W01"}',
        '{"answer_id":true,"evidence_window_id":"W01"}',
        '{"answer_id":"A","evidence_window_id":["W01"]}',
        '{"answer_id":"A","evidence_window_id":"W03"}',
        '{"answer_id":"A","evidence_window_id":"W01","extra":0}',
        '{"answer_id":"E","answer_id":"A","evidence_window_id":"W01"}',
    ],
)
def test_invalid_reply_loses_credit_but_preserves_retrieval_metrics(raw: str) -> None:
    score = score_video(raw, gold=GOLD, shown=SHOWN, pool=POOL)
    assert score.outcome == "invalid_output"
    assert not any((score.valid, score.qa, score.gqa, score.evidence))
    assert score.pool_hit and score.hit_at_4
    assert score.answer_id is score.evidence_window_id is score.predicted_interval is None
    assert score.temporal.iop == score.temporal.tiou == 0.0


@pytest.mark.parametrize(
    "shown",
    [
        {},
        {"W02": POOL[0]},
        {"W01": POOL[0], "W02": POOL[0]},
        {"W01": POOL[1], "W02": POOL[0]},
        {"W01": Interval(0, 3)},
        {f"W{i:02d}": POOL[0] for i in range(1, 6)},
    ],
)
def test_bad_shortlist_is_an_input_error(shown: dict) -> None:
    with pytest.raises(ValueError):
        score_video("{}", gold=GOLD, shown=shown, pool=POOL)


def test_training_labels_cannot_be_used_as_grounding_labels() -> None:
    with pytest.raises(ValueError, match="reference spans"):
        predict(gold=GoldLabel("A", ()))


def test_multiple_references_preserve_original_times() -> None:
    gold = GoldLabel("A", (ReferenceSpan(-2, 0), ReferenceSpan(4, 12)))
    score = predict(window="W02", gold=gold)
    assert score.gqa and score.predicted_interval == POOL[1]
    assert score.temporal.tiou == 0.5


def test_summary_includes_invalid_rows_in_denominator() -> None:
    stats = summarize({("9", "0"): predict(), ("9", "1"): predict(window="W99")})
    assert stats["pct"]["qa"] == stats["pct"]["gqa"] == 50.0
    assert stats["hit_at_4"] == 2
    assert stats["mean_iop"] == 0.25
    assert stats["outcomes"] == {"grounded_correct": 1, "invalid_output": 1}
    with pytest.raises(ValueError, match="empty"):
        summarize({})


def test_bootstrap_preserves_video_clusters_and_question_weights() -> None:
    win, miss = predict(), predict("B")
    # Three questions gain two points together. The other video's only question drops.
    keys = [("1", "0"), ("1", "1"), ("1", "2"), ("2", "0")]
    old = dict(zip(keys, [miss, miss, miss, win], strict=True))
    new = dict(zip(keys, [win, win, miss, miss], strict=True))
    result = paired_comparison(new, old, seed=42, draws=1000)
    assert result["gqa"] == {
        "gains": 2,
        "drops": 1,
        "delta_pp": 25.0,
        "ci95_pp": [-100.0, 66.667],
    }
    assert result["evidence"]["ci95_pp"] == [0.0, 0.0]
    assert paired_comparison(dict(reversed(new.items())), old, seed=42, draws=1000) == result


def test_paired_comparison_rejects_different_keys_or_invalid_draws() -> None:
    one = {("1", "0"): predict()}
    with pytest.raises(ValueError, match="question set"):
        paired_comparison(one, {("2", "0"): predict()}, draws=100, seed=42)
    with pytest.raises(ValueError, match="draws"):
        paired_comparison(one, one, draws=0, seed=42)
