import argparse
import csv
import hashlib
from math import ceil, isclose, isfinite
from pathlib import Path

from pagetoframe.contracts import Interval, ReferenceSpan
from pagetoframe.data.manifests import (
    OPTIONS,
    GoldLabel,
    Manifest,
    QuestionKey,
    json_digest,
    load_manifest,
    question_key,
)
from pagetoframe.data.splits import FILES, VIDEO_RUN
from pagetoframe.evaluation.paired import paired_comparison
from pagetoframe.evaluation.video import (
    LETTERS,
    WINDOW_IDS,
    VideoScore,
    decode_record,
    score_video,
    summarize,
)

SYSTEMS = ("M1", "M2", "M3_1000")
PAIRS = (("M2", "M1"), ("M3_1000", "M2"), ("M3_1000", "M1"))


def _read(path: Path) -> dict:
    return decode_record(path.read_text(encoding="utf-8-sig"))


def _rows(path: Path, manifest: Manifest, digest: str | None = None) -> dict[QuestionKey, dict]:
    data = path.read_bytes()
    if digest is not None and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name}: prediction file hash differs")

    rows = {}
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = decode_record(line)
        key = question_key(row)
        if key in rows:
            raise ValueError(f"{path.name}: duplicate question {key}")

        rows[key] = row
    if rows.keys() != manifest.questions.keys():
        raise ValueError(f"{path.name}: missing or unexpected questions")
    return rows


def _annotation(root: Path, name: str, digest: str) -> Path:
    for directory in (root / VIDEO_RUN, root / "raw/nextgqa"):
        path = directory / "annotations" / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return path
    raise ValueError(f"{name}: missing annotation or frozen hash mismatch")


def _labels(root: Path, manifest: Manifest, hashes: dict) -> dict[QuestionKey, GoldLabel]:
    spans = _read(_annotation(root, "gsub_test.json", hashes["gsub_test.json"]))
    path = _annotation(root, "test.csv", hashes["test.csv"])
    labels = {}

    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = question_key(row)
            if key not in manifest.questions:
                continue
            question = manifest.questions[key]
            options = tuple(row[column].strip() for column in OPTIONS)

            if (
                key in labels
                or options != question.options
                or row["question"].strip() != question.question
            ):
                raise ValueError(f"duplicate or misaligned annotation for {key}")

            answer = row["answer"].strip()
            if options.count(answer) != 1:
                raise ValueError(f"missing or ambiguous answer for {key}")

            refs = spans[key[0]]["location"][key[1]]
            labels[key] = GoldLabel(
                LETTERS[options.index(answer)], tuple(ReferenceSpan(*pair) for pair in refs)
            )

    if labels.keys() != manifest.questions.keys():
        raise ValueError("missing official labels")
    return labels


def _pool(duration: float) -> tuple[Interval, ...]:
    if isinstance(duration, bool) or not isfinite(duration) or duration <= 0:
        raise ValueError("invalid clip duration")

    last = max(0.0, duration - 4.0)
    starts = [float(s) for s in range(0, ceil(last), 2) if last - s >= 1e-6]
    return tuple(Interval(s, min(s + 4.0, duration)) for s in [*starts, last])


def _uniform(pool: tuple[Interval, ...]) -> dict[str, list[float]]:
    windows = {}
    for i, name in enumerate(WINDOW_IDS):
        window = pool[round(i * (len(pool) - 1) / 3)]
        windows[name] = [window.start_s, window.end_s]
    return windows


def _verify_record(record: dict, run_id: str, context: str) -> None:
    content = {k: v for k, v in record.items() if k != "checksum"}
    if record["run"] != run_id or record["checksum"] != json_digest(content):
        raise ValueError(f"{context}: wrong run or checksum")


def _shortlists(run: Path, manifest: Manifest, run_id: str) -> dict[QuestionKey, dict]:
    cache = _read(run / "retrieval.json")
    lock = _read(run / "shortlist_lock.json")

    if lock != {"run": run_id, "hash": json_digest(cache)}:
        raise ValueError("retrieval cache differs from shortlist lock")
    if cache.keys() != manifest.sources.keys():
        raise ValueError("retrieval video IDs differ from manifest")

    result = {}
    for vid, item in cache.items():
        _verify_record(item, run_id, vid)
        if item["video_id"] != vid:
            raise ValueError(f"wrong retrieval video ID for {vid}")
        if not isinstance(item["shown"], dict):
            raise ValueError(f"malformed shortlist for video {vid}")

        for qid, shown in item["shown"].items():
            if not isinstance(shown, dict) or shown.keys() != set(WINDOW_IDS):
                raise ValueError(f"expected four windows for {(vid, qid)}")
            result[vid, qid] = shown

    if result.keys() != manifest.questions.keys():
        raise ValueError("retrieval question IDs differ from manifest")
    return result


def _predictions(
    run: Path,
    manifest: Manifest,
    summary: dict,
    uniform: dict[str, dict],
    retrieved: dict[QuestionKey, dict],
) -> dict[str, dict[QuestionKey, dict]]:
    predictions = {}
    for name in SYSTEMS:
        rows = _rows(run / f"{name}.jsonl", manifest, summary["predictions_sha256"][name])

        for key, row in rows.items():
            _verify_record(row, summary["run"], f"{name} {key}")
            baseline = uniform[key[0]]
            expected = baseline if name == "M1" else retrieved[key]
            if row["system"] != name or json_digest(row["shown"]) != json_digest(expected):
                raise ValueError(f"{name} {key}: wrong system or shown windows")

            reuse = name == "M2" and expected == baseline
            if row["source"] != ("same_M1" if reuse else "new") or (
                reuse and row["raw_output"] != predictions["M1"][key]["raw_output"]
            ):
                raise ValueError(f"{name} {key}: inconsistent M1 reuse")

        predictions[name] = rows
    return predictions


def _check_metrics(actual: dict, saved: dict, name: str) -> None:
    saved = saved.copy()
    for field in ("mean_iop", "mean_tiou"):
        if not isclose(actual[field], saved[field], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{name}: {field} differs")
        saved[field] = actual[field]
    if json_digest(actual) != json_digest(saved):
        raise ValueError(f"{name}: aggregate metrics differ")


def _check_targets(config: dict, metrics: dict, comparisons: dict, summary: dict) -> None:
    if config["primary"] != "M2 vs M1" or summary["primary"] != config["primary"]:
        raise ValueError("unexpected primary comparison")
    primary = comparisons[config["primary"]]
    targets = config["targets"]
    actual = {
        "gqa_gain_ge_5pp": primary["gqa"]["delta_pp"] >= targets["gqa_pp"],
        "qa_drop_le_2pp": primary["qa"]["delta_pp"] >= targets["qa_pp"],
        "valid_ge_98pct": all(
            100 * m["valid"] / m["questions"] >= targets["valid_pct"] for m in metrics.values()
        ),
    }
    if json_digest(actual) != json_digest(summary["point_targets"]):
        raise ValueError("reported target decisions differ from the scores")


def replay_video(root: Path) -> dict[str, dict]:
    run = root / VIDEO_RUN
    config = _read(run / "frozen_config.json")
    summary = _read(run / "test_summary.json")
    run_id = json_digest(config)

    if run_id != summary["run"] or config["version"] != "heldout08_r1":
        raise ValueError("unexpected frozen video run")
    if tuple(config["systems"]) != SYSTEMS or config["bootstrap"]["unit"] != "video":
        raise ValueError("unexpected systems or bootstrap unit")

    manifest = load_manifest(root / FILES["test"], "test")
    if manifest.fingerprint != config["manifest"]:
        raise ValueError("test manifest differs from frozen inputs")

    for field, size in (("questions", len(manifest.questions)), ("videos", len(manifest.sources))):
        if size != config[field] or size != summary[field]:
            raise ValueError(f"incorrect number of {field}")

    clips = _read(run / "clips.json")
    if json_digest(clips) != config["clips"] or clips.keys() != manifest.sources.keys():
        raise ValueError("clip inventory differs from frozen inputs")

    pools = {vid: _pool(clip["duration"]) for vid, clip in clips.items()}
    uniform = {vid: _uniform(pool) for vid, pool in pools.items()}
    retrieved = _shortlists(run, manifest, run_id)
    predictions = _predictions(run, manifest, summary, uniform, retrieved)
    labels = _labels(root, manifest, config["annotations"])

    scores: dict[str, dict[QuestionKey, VideoScore]] = {}
    metrics = {}
    for name, rows in predictions.items():
        saved = _rows(run / f"scored_{name}.jsonl", manifest)
        scores[name] = {}
        for key, row in rows.items():
            score = score_video(
                row["raw_output"],
                gold=labels[key],
                shown={wid: Interval(*pair) for wid, pair in row["shown"].items()},
                pool=pools[key[0]],
            )
            if json_digest(score.as_record(key)) != json_digest(saved[key]):
                raise ValueError(f"{name} {key}: saved score differs from prediction")

            scores[name][key] = score
        metrics[name] = summarize(scores[name])
        _check_metrics(metrics[name], summary["metrics"][name], name)

    bootstrap = config["bootstrap"]
    comparisons = {
        f"{a} vs {b}": paired_comparison(
            scores[a], scores[b], draws=bootstrap["draws"], seed=bootstrap["seed"]
        )
        for a, b in PAIRS
    }

    if json_digest(comparisons) != json_digest(summary["paired"]):
        raise ValueError("paired comparisons differ from saved results")
    _check_targets(config, metrics, comparisons, summary)
    return {"metrics": metrics, "paired": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Project data root containing reports/")
    args = parser.parse_args()
    try:
        result = replay_video(args.root)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as exc:
        parser.error(f"video replay failed: {exc}")
    for name, row in result["metrics"].items():
        print(f"{name:8} QA {row['qa']}/{row['questions']}  GQA {row['gqa']}/{row['questions']}")

    for pair, fields in result["paired"].items():
        gqa = fields["gqa"]
        print(f"{pair}: GQA {gqa['delta_pp']:+.3f} pp, 95% CI {gqa['ci95_pp']}")

    total = sum(row["questions"] for row in result["metrics"].values())
    checks = sum(len(pair) for pair in result["paired"].values())
    print(f"Verified {total:,} video scores and {checks} paired comparisons.")


if __name__ == "__main__":
    main()
