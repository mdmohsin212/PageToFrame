import json
from collections.abc import Mapping
from pathlib import Path

from pagetoframe.contracts import Interval
from pagetoframe.data.manifests import VideoQuestion
from pagetoframe.evaluation.video import LETTERS
from pagetoframe.media.decode import decode_windows
from pagetoframe.models.qwen import Qwen
from pagetoframe.retrieval.index import Encoder, build_index, retrieve
from pagetoframe.retrieval.selection import uniform

INSTRUCTION = (
    "Choose one answer letter and one shown window that best supports it. "
    "Return only a JSON object with the keys answer_id and evidence_window_id. "
    "Use a letter A-E for answer_id and a shown window ID for evidence_window_id."
)


def _prompt(path: Path, question: VideoQuestion, shown: Mapping[str, Interval]) -> list[dict]:
    frames = decode_windows(path, shown)
    content = []

    for wid, w in shown.items():
        header = f"\nWindow {wid}: {w.start_s:.2f}–{w.end_s:.2f} seconds."
        content.append({"type": "text", "text": header})
        for frame in frames[wid]:
            content.append({"type": "text", "text": f"Frame at {frame.time_s:.2f}s:"})
            content.append({"type": "image", "image": frame.image})

    choices = "\n".join(f"{c}. {s}" for c, s in zip(LETTERS, question.options, strict=True))
    text = f"\nQuestion: {question.question}\n{choices}\n{INSTRUCTION}"
    return [*content, {"type": "text", "text": text}]


def _predict(qwen: Qwen, prompt: list[dict], shown: Mapping[str, Interval], *, adapted: bool):
    choices = [
        json.dumps({"answer_id": c, "evidence_window_id": wid}) for c in LETTERS for wid in shown
    ]
    raw = qwen.answer(prompt, choices, adapted=adapted)

    if raw not in choices:
        raise ValueError("QA output outside the constrained choices")
    result = json.loads(raw)
    window = shown[result["evidence_window_id"]]
    return {
        **result,
        "interval_s": [window.start_s, window.end_s],
        "raw_output": raw,
        "shown": {wid: [w.start_s, w.end_s] for wid, w in shown.items()},
    }


def predict_video(
    video: Path,
    question: VideoQuestion,
    qwen: Qwen,
    encoder: Encoder,
    *,
    cache_dir: Path | None = None,
    check_isolation: bool = False,
) -> dict:
    if check_isolation and not qwen.has_adapter:
        raise ValueError("adapter isolation check requires M3")
    if video.stem != question.video_id:
        raise ValueError("video and question IDs differ")

    index = build_index(video, encoder, cache_dir=cache_dir)
    baseline = uniform(index.pool, benchmark=True)
    selected = retrieve(index, encoder, [question.question], benchmark=True)[0]

    m1 = _predict(qwen, _prompt(video, question, baseline), baseline, adapted=False)
    content = _prompt(video, question, selected)
    m2 = _predict(qwen, content, selected, adapted=False)
    results = {"M1": m1, "M2": m2}

    if qwen.has_adapter:
        results["M3_1000"] = _predict(qwen, content, selected, adapted=True)
    if check_isolation and _predict(qwen, content, selected, adapted=False) != m2:
        raise RuntimeError("base prediction changed after M3")

    return results
