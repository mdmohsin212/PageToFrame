import argparse
import csv
import hashlib
import json
from collections import Counter
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from pagetoframe.data.manifests import json_digest
from pagetoframe.data.splits import VIDEO_RUN, audit_splits
from pagetoframe.evaluation.joint_replay import replay_joint
from pagetoframe.evaluation.report import build_summary, verify_summary
from pagetoframe.evaluation.video import decode_record
from pagetoframe.evaluation.video_replay import SYSTEMS, replay_video

VALIDATION = Path("reports/video/v2/validation_07_R4_hybrid/comparison344.json")


def _read(path: Path) -> dict:
    return decode_record(path.read_text(encoding="utf-8-sig"))


def _duration(row: dict, field: str) -> float:
    value = row[field]
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"invalid measurement for {field}")
    return value


def _compute(name: str, rows: list[dict], retrieval: dict) -> dict:
    counts = Counter(row["video_id"] for row in rows)
    calls = [row for row in rows if row["source"] == "new"]
    warm, indexed = [], []

    for row in calls:
        if type(row["cold"]) is not bool:
            raise ValueError(f"{name}: invalid cold-start flag")
        if row["cold"]:
            continue
        vid = row["video_id"]
        ranking = 0.0 if name == "M1" else _duration(retrieval[vid], "batch_rank_s") / counts[vid]
        elapsed = _duration(row, "qwen_s")
        warm.append(elapsed)
        indexed.append(elapsed + ranking)

    if not warm:
        raise ValueError(f"{name}: no warm calls for latency verification")
    return {
        "calls": len(calls),
        "reused": len(rows) - len(calls),
        "warm_calls": len(warm),
        "total_qwen_s": fsum(_duration(r, "qwen_s") for r in calls),
        "warm_qwen_p95_s": float(np.percentile(warm, 95)),
        "indexed_p95_estimate_s": float(np.percentile(indexed, 95)),
        "peak_allocated_gib": max(_duration(r, "peak_gib") for r in calls),
    }


def _verified_compute(run: Path, summary: dict) -> dict:
    retrieval = _read(run / "retrieval.json")
    if json_digest(retrieval) != _read(run / "shortlist_lock.json")["hash"]:
        raise ValueError("retrieval cache changed during audit")

    compute = {}
    for name in SYSTEMS:
        raw = (run / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != summary["predictions_sha256"][name]:
            raise ValueError(f"{name}: predictions changed during audit")
        rows = [
            decode_record(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()
        ]
        compute[name] = _compute(name, rows, retrieval)

    compute["retriever"] = {
        "index_s": fsum(_duration(r, "index_s") for r in retrieval.values()),
        "ranking_s": fsum(_duration(r, "batch_rank_s") for r in retrieval.values()),
        "peak_allocated_gib": max(_duration(r, "peak_gib") for r in retrieval.values()),
    }

    for name, metrics in compute.items():
        for field, value in metrics.items():
            saved = summary["compute"][name][field]
            if type(saved) is not type(value) or not isclose(saved, value, rel_tol=1e-12):
                raise ValueError(f"{name}: recorded {field} differs from logs")

    return compute


def _run_folder(report: dict) -> str:
    return f"{report['video_run'][:10]}_{report['joint_run'][:10]}"


def audit_project(root: Path, *, check_clips: bool = False) -> dict:
    splits = audit_splits(root, check_clips=check_clips)
    run = root / VIDEO_RUN
    config = _read(run / "frozen_config.json")
    validation = _read(root / VALIDATION)

    if json_digest(validation) != config["validation"] or validation["validation_only"] is not True:
        raise ValueError("notebook 07 validation differs from notebook 08 frozen inputs")

    video = replay_video(root)
    joint = replay_joint(root)
    saved = _read(run / "test_summary.json")

    if saved["run"] != json_digest(config):
        raise ValueError("video run changed during audit")

    summary = build_summary(
        config=config,
        validation=validation,
        video=video,
        compute=_verified_compute(run, saved),
        joint=joint,
    )

    snapshot = root / "reports/final_10" / _run_folder(summary) / "verified_summary.json"
    verify_summary(summary, _read(snapshot))
    return {"splits": splits, "summary": summary}


def _export(root: Path, summary: dict) -> Path:
    path = root / "outputs/audit" / _run_folder(summary) / "verified_summary.json"
    data = (json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise FileExistsError(f"refusing to overwrite a different export: {path}") from None
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("root", type=Path, help="Project data root with reports/ and manifests/")
    parser.add_argument(
        "--check-clips", action="store_true", help="Also check that MP4 paths exist"
    )
    parser.add_argument(
        "--export", action="store_true", help="Save verified JSON in outputs/audit/"
    )

    args = parser.parse_args()
    try:
        result = audit_project(args.root, check_clips=args.check_clips)
        summary = result["summary"]
        export = _export(args.root, summary) if args.export else None
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error) as exc:
        parser.error(f"audit failed: {exc}")

    splits = result["splits"]
    total = sum(row["questions"] for row in summary["test_metrics"].values())
    pairs = sum(len(table) for table in summary["paired"].values())
    joint = summary["joint_frozen"]

    print(f"Splits: {sum(splits.values())} distinct videos across {len(splits)} splits")
    print(f"Video: {total:,} scores and {pairs} paired comparisons verified")
    print(f"Joint: {joint['guides']} guides and {joint['cases']} cases verified")
    print("Notebook 10: verified_summary.json matches both replays")

    if export:
        print(f"Saved {export}")


if __name__ == "__main__":
    main()
