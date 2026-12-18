import argparse
import hashlib
import json
import platform
import tempfile
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

from pagetoframe.contracts import Interval
from pagetoframe.data.manifests import json_digest
from pagetoframe.evaluation.reliability import evaluate, prepare
from pagetoframe.evaluation.video import decode_record
from pagetoframe.media.decode import decode_windows
from pagetoframe.models import detector, qwen, siglip
from pagetoframe.verification.query import parse_question
from pagetoframe.verification.runtime import (
    DEV_POLICY,
    INFERENCE_REVISION,
    load_pipeline,
    measure_cuda,
    run_verification,
)

BATCH = 2


def package_digest() -> str:
    package = Path(__file__).resolve().parents[1]
    code = {
        p.relative_to(package).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted(package.rglob("*.py"))
    }
    return json_digest(code)


def _identity(plan, work, cuda):
    return {
        "protocol": plan["protocol"],
        "inference_revision": INFERENCE_REVISION,
        "manifest": json_digest(plan),
        "package": package_digest(),
        "pdfs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in work.glob("*.pdf")},
        "gpu": cuda.get_device_name(0),
        "python": platform.python_version(),
        "versions": {
            k: version(k)
            for k in (
                "torch",
                "torchvision",
                "transformers",
                "accelerate",
                "peft",
                "bitsandbytes",
                "av",
                "Pillow",
                "PyMuPDF",
                "numpy",
            )
        },
        "models": {m.MODEL_ID: m.REVISION for m in (qwen, siglip, detector)},
        "adapter": None,
        "batch": BATCH,
        "policy": asdict(DEV_POLICY),
        "thresholds": [detector.BOX_THRESHOLD, detector.TEXT_THRESHOLD],
    }


def _save(path: Path, data: dict) -> None:
    text = json.dumps(data, indent=2, allow_nan=False)
    staging = path.with_suffix(".part")
    staging.write_text(text + "\n", encoding="utf-8")
    staging.replace(path)


def _resume(path: Path, identity: dict, jobs: dict) -> dict:
    if not path.exists():
        return {}
    state = decode_record(path.read_text(encoding="utf-8"))
    if state.pop("checksum") != json_digest(state) or state["identity"] != identity:
        raise ValueError("different or corrupted reliability checkpoint")
    saved = state["predictions"]
    if not isinstance(saved, dict) or not saved.keys() <= jobs.keys():
        raise ValueError("unexpected case in checkpoint")
    return saved


def _checkpoint(path: Path, identity: dict, predictions: dict) -> None:
    state = {"identity": identity, "predictions": predictions}
    _save(path, {**state, "checksum": json_digest(state)})


def _probe(cuda, dino, work, plan, jobs, saved):
    examples = {}
    for cid, job in jobs.items():
        sid = job["scene"]
        target = parse_question(plan["scenes"][sid]["question"])
        if target.attribute == "color":
            examples.setdefault(sid, (target.subject, saved[cid]["candidates_s"]))

    timings = []
    batches = [1, 2, 4]
    for i, (sid, (subject, candidates)) in enumerate(examples.items()):
        windows = {k: Interval(*bounds) for k, bounds in candidates.items()}
        frames = decode_windows(work / f"{sid}.mp4", windows)
        unique = {f.time_s: f.image for group in frames.values() for f in group}

        for size in batches:
            model = detector.GroundingDino(dino.processor, dino.model, batch_size=size)
            if i == 0:
                model(subject, unique)
            hits, elapsed = measure_cuda(cuda, partial(model, subject, unique))
            accepted = sorted(h.time_s for h in hits if h.score >= DEV_POLICY.min_score)
            timings.append(
                dict(scene=sid, batch=size, frames=len(unique), accepted_s=accepted, **elapsed)
            )

        batches = batches[1:] + batches[:1]
    return timings


def _batch_summary(timings):
    by_scene = {row["scene"]: row["accepted_s"] for row in timings if row["batch"] == BATCH}
    result = {}
    for size in sorted({row["batch"] for row in timings}):
        group = [r for r in timings if r["batch"] == size]
        result[str(size)] = {
            "frames_per_s": round(
                sum(r["frames"] for r in group) / sum(r["seconds"] for r in group), 2
            ),
            "peak_gib": max(r["peak_allocated_gib"] for r in group),
            "different_hit_times": [
                r["scene"] for r in group if r["accepted_s"] != by_scene[r["scene"]]
            ],
        }
    return result


def _request_summary(saved: dict) -> dict:
    summary = {}
    for reused, name in ((False, "new_index"), (True, "cached_index")):
        rows = [r for r in saved.values() if r["index_reused"] == reused]
        if rows:
            summary[name] = {
                "requests": len(rows),
                "median_s": round(median(r["seconds"] for r in rows), 3),
                "peak_gib": max(r["peak_allocated_gib"] for r in rows),
            }
    return summary


def _targets(scores: dict) -> dict[str, bool]:
    checked, guides = scores["D1_checked"]
    grounded, answerable = scores["J1"]["grounded"]
    return {
        "requirement_page_85": 100 * checked >= 85 * guides,
        "grounded_80": 100 * grounded >= 80 * answerable,
        "zero_confident_on_missing": not scores["J1"]["confident_on_missing"],
    }


def run(
    root: Path,
    plan: dict,
    work: Path,
    *,
    check_only: bool = False,
    skip_probe: bool = False,
    held_out: bool = False,
) -> None:
    jobs = prepare(root, plan, work, held_out=held_out)
    print(
        plan["split"],
        plan["protocol"],
        INFERENCE_REVISION,
        "|",
        len(plan["scenes"]),
        "clips |",
        len(plan["guides"]),
        "guides |",
        len(jobs),
        "cases | sources verified",
        flush=True,
    )
    if check_only:
        return

    import torch

    cuda = torch.cuda
    if not cuda.is_available():
        raise RuntimeError("Enable a CUDA GPU for inference")

    identity = _identity(plan, work, cuda)
    if held_out:
        skip_probe = True
        identity["split"] = plan["split"]
        output = root / "outputs" / "reliability_test" / identity["manifest"][:16]
    else:
        output = root / "outputs" / "reliability_dev" / json_digest(identity)[:16]
    output.mkdir(exist_ok=True, parents=True)

    checkpoint = output / "progress.json"
    summary = output / "summary.json"
    print("Output", output, flush=True)

    if summary.exists() and not checkpoint.exists():
        raise ValueError("missing checkpoint for completed run")
    saved = _resume(checkpoint, identity, jobs)
    print(len(saved), "saved |", len(jobs) - len(saved), "pending", flush=True)

    if summary.exists():
        previous = decode_record(summary.read_text(encoding="utf-8"))
        if (
            previous["identity"] != identity
            or previous["predictions_sha256"] != json_digest(saved)
            or previous["scores"] != evaluate(plan, saved)
            or (held_out and previous["targets"] != _targets(previous["scores"]))
        ):
            raise ValueError("saved summary disagrees with checkpoint")
        if skip_probe or previous["detector_trials"]:
            print("Already complete", previous["scores"]["J1"])
            return
        print("Scoring complete. Running only the detector probe.")

    if held_out and not checkpoint.exists():
        _checkpoint(checkpoint, identity, saved)

    (pipeline, _), loading = measure_cuda(
        cuda,
        lambda: load_pipeline(
            color=True, retrieval=True, cache_dir=work / "index", detector_batch=BATCH
        ),
    )
    indexed = set()
    for cid, job in jobs.items():
        if cid in saved:
            continue
        sid = job["scene"]
        pdf, video = work / f"{job['guide']}.pdf", work / f"{sid}.mp4"
        question = plan["scenes"][sid]["question"]
        result, timing = measure_cuda(
            cuda,
            partial(run_verification, pipeline, pdf, video, question, include_replies=True),
        )
        saved[cid] = {**result, **timing, "index_reused": sid in indexed}
        indexed.add(sid)
        _checkpoint(checkpoint, identity, saved)
        if held_out:
            print(f"{len(saved)}/{len(jobs)} saved", flush=True)
            continue
        print(
            cid,
            result["verdict"],
            "|",
            result["requirement"]["status"],
            result["observation"]["status"],
            result["observation"]["value"],
            result["subject_labels"],
            "document/observer attempts",
            len(result["raw_replies"]["document"]),
            len(result["raw_replies"]["video_attempts"]),
            "|",
            timing["seconds"],
            "s",
            flush=True,
        )

    scores = evaluate(plan, saved)
    probes = [] if skip_probe else _probe(cuda, pipeline.detector, work, plan, jobs, saved)
    batches = _batch_summary(probes)

    report = dict(
        identity=identity,
        predictions_sha256=json_digest(saved),
        last_load=loading,
        scores=scores,
        requests=_request_summary(saved),
        detector_batches=batches,
        detector_trials=probes,
    )
    if held_out:
        report["targets"] = _targets(scores)
        print("Point targets", report["targets"])
        print("Abstained on missing", scores["abstained_on_missing"])
    _save(summary, report)
    print("D1 checked", scores["D1_checked"], "| J1", scores["J1"])
    print("All checks", scores["all_checks"], "| failed", scores["failed"])
    print("Full requests", report["requests"])
    print("Detector only", batches or "skipped")
    print("Saved", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="validate sources without a GPU")
    parser.add_argument("--skip-probe", action="store_true", help="skip detector timing trials")
    args = parser.parse_args()
    plan = decode_record(args.manifest.read_text(encoding="utf-8-sig"))
    with tempfile.TemporaryDirectory() as tmp:
        run(args.root, plan, Path(tmp), check_only=args.check_only, skip_probe=args.skip_probe)


if __name__ == "__main__":
    main()
