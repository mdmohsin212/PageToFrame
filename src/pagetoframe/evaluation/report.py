from collections import Counter

from pagetoframe.data.manifests import json_digest


def _target(name: str, observed: float, goal: float, *, minimum: bool = True) -> dict:
    met = observed >= goal if minimum else observed <= goal
    return {
        "Measure": name,
        "Observed": f"{observed:.3f}",
        "Goal": f"{'≥' if minimum else '≤'} {goal}",
        "Result": "Met" if met else "Missed",
    }


def _video_targets(video: dict, config: dict, compute: dict) -> list[dict]:
    limits = config["targets"]
    pair = video["paired"][config["primary"]]
    valid = min(m["pct"]["valid"] for m in video["metrics"].values())

    p95 = max(compute[m]["indexed_p95_estimate_s"] for m in video["metrics"])
    peak = max(compute[m]["peak_allocated_gib"] for m in video["metrics"])

    return [
        _target("M2 − M1 GQA (pp)", pair["gqa"]["delta_pp"], limits["gqa_pp"]),
        _target("M2 − M1 QA (pp)", pair["qa"]["delta_pp"], limits["qa_pp"]),
        _target("Lowest valid (%)", valid, limits["valid_pct"]),
        _target("Max indexed P95 (s)", p95, limits["p95_s"], minimum=False),
        _target("Max peak GiB", peak, limits["peak_gib"], minimum=False),
    ]


def _joint_counts(joint: dict) -> dict:
    report = joint["summary"]
    d1, j1 = report["d1"], report["j1"]
    diagnostics = joint["diagnostics"]

    return {
        "D1 raw, strict schema": [d1["raw"], d1["total"]],
        "D1 source-checked": [d1["checked"], d1["total"]],
        "Explicit rule + page": d1["present"],
        "Rule absent": d1["absent"],
        "Grounded answerable": j1["grounded"],
        "Abstained on missing": diagnostics["abstained_on_missing"],
        "Strict missing": j1["strict_missing"],
        "Confident on missing": [len(j1["confident_on_missing"]), j1["strict_missing"][1]],
        "Verdict only": j1["verdict_only"],
        "All checks": diagnostics["all_checks"],
        "Stable value, guide swap": diagnostics["stable_on_guide_swap"],
        "Strict guide swap": j1["guide_swap"],
        "Changed value, clip swap": diagnostics["changed_on_clip_swap"],
        "Strict clip swap": j1["clip_swap"],
    }


def _failure_group(row: dict) -> str:
    if not row["document_ok"]:
        return "PDF" if row["video_ok"] else "PDF + Video"
    return "Pass" if row["video_ok"] else "Video"


def build_summary(
    *, config: dict, validation: dict, video: dict, compute: dict, joint: dict
) -> dict:
    seconds = joint["summary"]["seconds"]
    total = sum(seconds.values())

    if total <= 0:
        raise ValueError("joint timing total must be positive")
    failures = Counter(_failure_group(row) for row in joint["cases"].values())

    return {
        "video_run": json_digest(config),
        "joint_run": joint["summary"]["run"],
        "primary": config["primary"],
        "test_metrics": video["metrics"],
        "paired": video["paired"],
        "video_targets": _video_targets(video, config, compute),
        "validation": validation["metrics"],
        "joint_frozen": joint["summary"],
        "joint_counts": _joint_counts(joint),
        "joint_failure_breakdown": dict(failures),
        "detector_time_pct": round(100 * seconds["detect_s"] / total, 2),
    }


def verify_summary(actual: dict, published: dict) -> None:
    if actual.keys() != published.keys():
        fields = sorted(actual.keys() ^ published.keys())
        raise ValueError(f"missing or unexpected notebook 10 sections: {fields}")
    for name, value in actual.items():
        if json_digest(value) != json_digest(published[name]):
            raise ValueError(f"notebook 10 differs in {name}")
