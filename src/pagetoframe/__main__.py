import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from pagetoframe.contracts import Interval
from pagetoframe.data.manifests import load_manifest
from pagetoframe.data.splits import FILES
from pagetoframe.documents.pdf import read_pdf_pages
from pagetoframe.evaluation.video import decode_record
from pagetoframe.media.decode import clip_duration
from pagetoframe.models import detector, qwen, siglip
from pagetoframe.verification.query import checked_windows, parse_question
from pagetoframe.verification.runtime import PROTOCOL, load_pipeline, run_verification
from pagetoframe.video_qa.predict import predict_video


def _windows(text: str) -> dict[str, Interval]:
    try:
        data = decode_record(text)
        if any(not isinstance(w, list) or len(w) != 2 for w in data.values()):
            raise ValueError("each window needs two bounds")
        return checked_windows({k: Interval(*v) for k, v in data.items()})
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid windows: {exc}") from exc


def _measure(cuda, call):
    cuda.synchronize(0)
    cuda.reset_peak_memory_stats(0)
    start = perf_counter()

    result = call()
    cuda.synchronize(0)
    return result, {
        "seconds": round(perf_counter() - start, 5),
        "peak_allocated_gib": round(cuda.max_memory_allocated(0) / 2**30, 4),
    }


def _mug_check(run: dict, *, controlled: bool) -> bool:
    rule, seen = run["requirement"], run["observation"]
    if (
        run["verdict"] != "Match"
        or rule["page_id"] != "P1"
        or rule["value"] != "white"
        or seen["value"] != "white"
        or not seen["window"]
    ):
        return False
    if controlled:
        return seen["window"]["window_id"] == "W02"
    return any(8 <= hit["time_s"] < 12 for hit in seen["hits"])


def _decision(run: dict) -> tuple:
    observed = run["observation"]
    return (
        run["verdict"],
        run["requirement"],
        observed["status"],
        observed["value"],
        observed["window"],
        run["reasons"],
    )


def _run(args, cuda, cache: Path) -> dict:
    smoke = args.command == "smoke"
    adapter = None
    if smoke:
        root = args.root
        pilot = load_manifest(root / FILES["pilot"], "pilot")
        qa = pilot.questions["2401167740", "7"]

        video = root / "raw/nextgqa/videos" / qa.source_path
        guide = root / "reports/replay_v2/guides/guides/j1_smoke/mug_white.pdf"
        question = "What color is the mug?"

        shown = {"W01": Interval(0, 4), "W02": Interval(8, 12)}
        adapter = root / "reports/video/m3/full_1000_v1/adapter"
    else:
        video, guide, question, shown = args.video, args.pdf, args.question, args.windows

    target = parse_question(question)
    read_pdf_pages(guide)
    duration = clip_duration(video)

    if shown and any(w.end_s > duration for w in shown.values()):
        raise ValueError("controlled window outside video")

    color = target.attribute == "color"
    retrieve = smoke or shown is None
    (pipeline, model), loading = _measure(
        cuda,
        lambda: load_pipeline(
            color=color,
            retrieval=retrieve,
            cache_dir=cache,
            adapter=adapter,
            detector_batch=args.detector_batch,
        ),
    )

    report = {
        "protocol": PROTOCOL,
        "gpu": cuda.get_device_name(0),
        "versions": {k: version(k) for k in ("torch", "transformers", "peft", "bitsandbytes")},
        "models": {qwen.MODEL_ID: qwen.REVISION},
        "load": loading,
        "duration_s": duration,
        "runs": {},
    }
    if retrieve:
        report["models"][siglip.MODEL_ID] = siglip.REVISION
    if color:
        report["models"][detector.MODEL_ID] = detector.REVISION
        report["detection"] = {
            "batch": args.detector_batch,
            "threshold": detector.BOX_THRESHOLD,
            "text_threshold": detector.TEXT_THRESHOLD,
            "policy": asdict(pipeline.policy),
        }

    def run(name, windows):
        result, timing = _measure(
            cuda, lambda: run_verification(pipeline, guide, video, question, shown=windows)
        )
        report["runs"][name] = {**result, **timing}
        return result

    if not smoke:
        run("request", shown)
        return report

    first = run("full_cold", None)
    warm = run("full_warm", None)
    if first["candidates_s"] != warm["candidates_s"]:
        raise RuntimeError("retrieval changed on warm cache")
    control = run("controlled", shown)
    predictions, timing = _measure(
        cuda,
        lambda: predict_video(
            video, qa, model, pipeline.encoder, cache_dir=cache, check_isolation=True
        ),
    )
    report["benchmark"] = {
        "key": qa.key,
        "systems": predictions,
        "base_control_passed": True,
        "adapter_sha256": qwen.ADAPTER_SHA256,
        **timing,
    }
    report["checks"] = {
        "repeatable_result": _decision(first) == _decision(warm),
        "controlled_match": _mug_check(control, controlled=True),
        "full_match": all(_mug_check(run, controlled=False) for run in (first, warm)),
    }
    return report


def _summary(report, output):
    print("Saved", output)
    print(report["protocol"], "|", report["gpu"], "| model load", report["load"]["seconds"], "s")
    for name, run in report["runs"].items():
        rule, seen = run["requirement"], run["observation"]
        window = seen["window"]
        interval = window["interval"] if window else None
        print(
            name,
            "|",
            run["verdict"],
            "|",
            rule["value"],
            rule["page_id"],
            "|",
            seen["value"],
            interval,
            "|",
            run["seconds"],
            "s",
            "|",
            run["peak_allocated_gib"],
            "GiB",
            *run["reasons"],
        )
        if run["color_support"]:
            counts = {wid: len(row["hits"]) for wid, row in run["color_support"].items()}
            print("  Frames per candidate", counts, "| shown", run["observer_ids"])
        if name in ("full_cold", "full_warm"):
            times = [hit["time_s"] for hit in seen["hits"]]
            print("  Cited detections (s)", times, "| expected a hit in [8, 12)")
    if "benchmark" in report:
        for name, row in report["benchmark"]["systems"].items():
            print(name, row["answer_id"], row["evidence_window_id"], row["interval_s"])
        print("Base control", report["benchmark"]["base_control_passed"], report["checks"])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pagetoframe")
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="run one development guide and pilot QA")
    smoke.add_argument("--root", type=Path, required=True, help="private PageToFrame data root")

    verify = commands.add_parser("verify", help="verify one guide and clip")
    verify.add_argument("--pdf", type=Path, required=True)
    verify.add_argument("--video", type=Path, required=True)
    verify.add_argument("--question", required=True)
    verify.add_argument("--windows", type=_windows, help='controlled JSON, e.g. {"W01":[0,4]}')
    verify.add_argument("--cache", type=Path, default=Path("cache/siglip"))

    for sub in (verify, smoke):
        sub.add_argument("--detector-batch", type=int, choices=(1, 2, 4), default=2)
        sub.add_argument("--output", type=Path, help="also save a new private JSON file")

    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("output already exists, choose a new filename")

    try:
        import torch

        if not torch.cuda.is_available():
            parser.error("enable a CUDA GPU for inference")
        if args.command == "smoke":
            with tempfile.TemporaryDirectory() as cache:
                report = _run(args, torch.cuda, Path(cache))
        else:
            report = _run(args, torch.cuda, args.cache)
    except ImportError as exc:
        parser.error(f'install the inference extra with pip install ".[inference]" ({exc})')
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            print(text, file=f)
        _summary(report, args.output)
    else:
        print(text)
    if "checks" in report and not all(report["checks"].values()):
        print("Smoke run completed with failed checks. Inspect the evidence.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
