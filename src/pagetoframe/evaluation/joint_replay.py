import argparse
import hashlib
import re
from math import isfinite
from pathlib import Path

from pagetoframe.contracts import Interval
from pagetoframe.data.manifests import json_digest
from pagetoframe.data.splits import JOINT_RUN
from pagetoframe.evaluation.joint import (
    Citation,
    compare_values,
    normalize,
    summarize_documents,
    summarize_joint,
    video_ok,
)
from pagetoframe.evaluation.video import decode_record


def _read(path: Path) -> dict:
    return decode_record(path.read_text(encoding="utf-8-sig"))


def _checkpoint(folder: Path, key: str, run_id: str) -> dict:
    record = _read(folder / f"{key}.json")
    digest = record.pop("checksum", None)
    identity = record.get("run"), record.get("stage"), record.get("key")

    if identity != (run_id, folder.name, key) or json_digest(record) != digest:
        raise ValueError(f"{folder.name}/{key}: wrong run, stage, ID or checksum")
    if not isinstance(record.get("data"), dict):
        raise ValueError(f"{folder.name}/{key}: missing checkpoint data")

    return record["data"]


def _inventory(run: Path, plan: dict) -> dict[str, str]:
    guides, scenes, cases = plan["guides"], plan["scenes"], plan["cases"]
    if not cases or cases.keys() != plan["ref_verdict"].keys():
        raise ValueError("case IDs differ from verdict references")
    if scenes.keys() != plan["ref_video"].keys() or scenes.keys() != plan["clips"].keys():
        raise ValueError("scene IDs differ from clip or video references")

    for ids, prefix in ((guides, "G"), (cases, "J"), (scenes, "V")):
        if not all(re.fullmatch(prefix + r"[0-9]{2}", key) for key in ids):
            raise ValueError(f"invalid {prefix} identifier")

    for folder, suffix, ids in (
        ("guides", "pdf", guides),
        ("documents", "json", guides),
        ("video", "json", cases),
    ):
        if {p.stem for p in (run / folder).glob(f"*.{suffix}")} != ids.keys():
            raise ValueError(f"{folder}: missing or unexpected files")

    attributes = {}
    for case in cases.values():
        guide = case["guide"]
        target = scenes[case["scene"]][1]
        attribute = plan["targets"][target][2]

        if (
            attribute not in {"color", "count"}
            or attributes.setdefault(guide, attribute) != attribute
        ):
            raise ValueError(f"{guide}: inconsistent attribute")

    if attributes.keys() != guides.keys() or {c["scene"] for c in cases.values()} != scenes.keys():
        raise ValueError("guide or scene coverage differs from frozen cases")
    for guide, expected in guides.items():
        pdf = run / "guides" / f"{guide}.pdf"
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{guide}: PDF hash mismatch")

    return attributes


def _citation(value, source, valid, attribute: str, allowed: set[str]) -> Citation:
    if type(valid) is not bool:
        raise ValueError("schema_valid must be a boolean")
    if value is None and source is None:
        return Citation(None, None, valid)
    if not valid or source not in allowed or value is None or normalize(value, attribute) != value:
        raise ValueError("inconsistent normalized value or citation")
    return Citation(value, source, True)


def _document(data: dict, attribute: str) -> tuple[Citation, Citation]:
    pages = {"P1", "P2", "P3"}
    valid = data["schema_valid"]
    raw = _citation(data["raw_value"], data["raw_page"], valid, attribute, pages)

    checked = _citation(data["value"], data["page_id"], valid, attribute, pages)
    rule = data["rule"]

    if checked.value is None:
        if rule is not None:
            raise ValueError("rule without a checked citation")
    elif checked != raw or not isinstance(rule, str) or not rule.strip():
        raise ValueError("checked citation differs from the parsed rule")
    return raw, checked


def _case(cid: str, plan: dict, doc: dict, reading: Citation, obs: dict) -> dict:
    case = plan["cases"][cid]
    guide, scene = case["guide"], case["scene"]
    path, target, start1, start2 = plan["scenes"][scene]

    attribute = plan["targets"][target][2]
    shown = {"W01": [start1, start1 + 4], "W02": [start2, start2 + 4]}
    if json_digest(obs["shown"]) != json_digest(shown):
        raise ValueError(f"{cid}: shown windows differ from the frozen scene")

    windows = {wid: Interval(*bounds) for wid, bounds in shown.items()}
    seen = _citation(
        obs["observed_value"], obs["window_id"], obs["schema_valid"], attribute, set(shown)
    )
    bounds = obs["interval_s"]
    interval = None if bounds is None else Interval(*bounds)

    if interval != windows.get(seen.source):
        raise ValueError(f"{cid}: window and interval disagree")

    grounding = obs["grounding"]
    if not isinstance(grounding, dict) or not grounding.keys() <= windows.keys():
        raise ValueError(f"{cid}: unexpected grounding windows")
    if any(not isinstance(hits, list) for hits in grounding.values()):
        raise ValueError(f"{cid}: invalid grounding records")

    verdict = compare_values(reading.value, seen.value)
    expected, page = plan["ref_doc"][guide]
    reference, allowed = plan["ref_video"][scene]
    gold = compare_values(expected, reference)

    if gold != plan["ref_verdict"][cid]:
        raise ValueError(f"{cid}: inconsistent reference verdict")
    doc_hit = reading.matches(expected, page)

    video_hit = video_ok(
        seen,
        reference=reference,
        allowed=allowed,
        shown=windows,
        interval=interval,
        requires_grounding=target != "people",
        grounded=bool(grounding.get(seen.source)),
    )
    return {
        "case_id": cid,
        "guide": guide,
        "scene": scene,
        "video": path,
        "page": reading.source,
        "rule": doc["rule"],
        "expected": reading.value,
        "observed": seen.value,
        "window": seen.source,
        "interval": bounds,
        "verdict": verdict,
        "reference": gold,
        "document_ok": doc_hit,
        "video_ok": video_hit,
        "passed": doc_hit and video_hit and verdict == gold,
    }


def _timings(records: dict, fields: tuple[str, ...]) -> dict:
    totals = {}
    for field in fields:
        samples = [data[field] for data in records.values()]
        if any(type(t) not in (int, float) or not isfinite(t) or t < 0 for t in samples):
            raise ValueError(f"invalid timing for {field}")
        totals[field] = round(sum(samples), 3)
    return totals


def replay_joint(root: Path) -> dict:
    run = root / JOINT_RUN
    plan = _read(run / "frozen.json")
    summary = _read(run / "joint_test_summary.json")
    run_id = json_digest(plan)

    if plan.get("protocol") != "joint09_controlled_v1" or summary.get("run") != run_id:
        raise ValueError("unexpected frozen joint run")

    attributes = _inventory(run, plan)
    docs = {g: _checkpoint(run / "documents", g, run_id) for g in sorted(attributes)}
    readings = {g: _document(data, attributes[g]) for g, data in docs.items()}

    d1 = summarize_documents(readings, plan["ref_doc"])
    observations = {c: _checkpoint(run / "video", c, run_id) for c in sorted(plan["cases"])}
    saved = _read(run / "case_results.json")

    if saved.keys() != observations.keys():
        raise ValueError("missing or unexpected saved cases")

    rows = {}
    for cid, obs in observations.items():
        guide = plan["cases"][cid]["guide"]
        row = _case(cid, plan, docs[guide], readings[guide][1], obs)
        if json_digest(row) != json_digest(saved[cid]):
            raise ValueError(f"{cid}: saved case differs from recomputed verdict or evidence")
        rows[cid] = row

    j1, diagnostics = summarize_joint(
        rows,
        invalid_guides=[g for g, d in docs.items() if not d["schema_valid"]],
        invalid_video=[c for c, o in observations.items() if not o["schema_valid"]],
        guide_pairs=plan["guide_pairs"],
        clip_pairs=plan["clip_pairs"],
    )

    goals = plan["targets_pct"]
    hits, total = j1["grounded"]
    if not total:
        raise ValueError("missing answerable cases")
    targets = {
        "requirement_page_85": 100 * d1["checked"] >= goals["checked_all"] * d1["total"],
        "grounded_80": 100 * hits >= goals["grounded_answerable"] * total,
        "zero_confident_on_missing": len(j1["confident_on_missing"]) == goals["confident_missing"],
    }

    times = _timings(docs, ("render_s", "read_s", "check_s"))
    times.update(_timings(observations, ("decode_s", "detect_s", "video_query_s")))
    actual = {
        "run": run_id,
        "evaluation": "controlled excerpts",
        "videos": len(plan["scenes"]),
        "guides": len(docs),
        "cases": len(rows),
        "d1": d1,
        "j1": j1,
        "targets": targets,
        "seconds": times,
        "failed": [cid for cid, row in rows.items() if not row["passed"]],
    }

    for field, value in actual.items():
        if field not in summary or json_digest(value) != json_digest(summary[field]):
            raise ValueError(f"joint summary differs in {field}")
    return {"summary": actual, "diagnostics": diagnostics, "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Project data root containing reports/")
    args = parser.parse_args()

    try:
        result = replay_joint(args.root)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError) as exc:
        parser.error(f"joint replay failed: {exc}")

    report = result["summary"]
    d1, j1 = report["d1"], report["j1"]
    print(f"D1 checked {d1['checked']}/{d1['total']}")

    for name, (hits, total) in (
        ("J1 grounded", j1["grounded"]),
        ("Strict missing", j1["strict_missing"]),
        ("Verdict only", j1["verdict_only"]),
        ("All checks", result["diagnostics"]["all_checks"]),
        ("Guide swap", j1["guide_swap"]),
        ("Clip swap", j1["clip_swap"]),
    ):
        print(f"{name} {hits}/{total}")

    print("Confident on missing:", ", ".join(j1["confident_on_missing"]) or "none")
    print(f"Verified {report['guides']} guides and {report['cases']} joint cases.")


if __name__ == "__main__":
    main()
