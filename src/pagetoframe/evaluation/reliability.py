import hashlib
import re
import shutil
from pathlib import Path

import pymupdf

from pagetoframe.contracts import Interval
from pagetoframe.data.manifests import clip_path
from pagetoframe.data.splits import audit_splits
from pagetoframe.documents.source import check_page_count
from pagetoframe.evaluation.joint import Citation, summarize_joint, swap_counts, video_ok
from pagetoframe.media.decode import clip_duration
from pagetoframe.values import compare_values, normalize
from pagetoframe.verification.evidence import Detection, check_presence
from pagetoframe.verification.query import checked_windows, parse_question
from pagetoframe.verification.runtime import DEV_POLICY, PROTOCOL

TEST_PROTOCOL = "verification-test-v2"


def _guide(path: Path, pages: list[str]) -> None:
    check_page_count(len(pages))
    with pymupdf.open() as pdf:
        for number, text in enumerate(pages, 1):
            page = pdf.new_page(width=520, height=340)
            page.draw_rect((0, 0, 520, 6), color=None, fill=(0.02, 0.44, 0.42))
            page.insert_text((32, 48), "Recording guide", fontsize=21, fontname="hebo")
            page.insert_text((446, 47), f"Page {number}", fontsize=11)
            available = page.insert_textbox(
                (32, 94, 493, 305), text, fontsize=16, fontname="cour", lineheight=1.6
            )
            if not text.strip() or available < 0:
                raise ValueError("empty or overflowing guide page")
        pdf.save(path, no_new_id=True)


def cases(plan: dict) -> dict[str, dict]:
    return {
        f"J{i:02d}": {"guide": guide, "scene": scene, "reference": verdict}
        for i, (guide, scene, verdict) in enumerate(plan["cases"], 1)
    }


def prepare(root: Path, plan: dict, work: Path, *, held_out: bool = False) -> dict[str, dict]:
    split = "held_out" if held_out else "development"
    protocol = TEST_PROTOCOL if held_out else PROTOCOL
    if plan["split"] != split or plan["protocol"] != protocol:
        raise ValueError(f"expected a {split} plan for {protocol}")

    guides, scenes = plan["guides"], plan["scenes"]
    jobs = cases(plan)
    pairs = {(j["guide"], j["scene"]) for j in jobs.values()}

    if not jobs or len(pairs) != len(jobs):
        raise ValueError("duplicate or missing cases")
    for key, entries, pattern in [("guide", guides, r"G[0-9]{2}"), ("scene", scenes, r"V[0-9]{2}")]:
        if set(entries) != {j[key] for j in jobs.values()} or any(
            not re.fullmatch(pattern, name) for name in entries
        ):
            raise ValueError(f"invalid {key} inventory")

    paths = {sid: Path(clip_path(s["clip"])) for sid, s in scenes.items()}
    ids = {p.stem for p in paths.values()}

    if len(ids) != len(scenes):
        raise ValueError("repeated source clip")

    audit_splits(root, new_dev=ids)
    source = (root / "raw/nextgqa/videos").resolve()

    for sid, relative in paths.items():
        video = (source / relative).resolve()
        if not video.is_relative_to(source):
            raise ValueError("clip outside source directory")

        local = work / f"{sid}.mp4"
        shutil.copyfile(video, local)
        scene = scenes[sid]

        if hashlib.sha256(local.read_bytes()).hexdigest() != scene["sha256"]:
            raise ValueError(f"clip fingerprint mismatch for {sid}")
        span = scene["evidence_s"]

        if (span is None) != (scene["value"] is None):
            raise ValueError(f"inconsistent evidence for {sid}")
        duration = clip_duration(local)
        if span not in (None, "all") and Interval(*span).end_s > duration:
            raise ValueError(f"reference outside {sid}")

    for gid, guide in guides.items():
        _guide(work / f"{gid}.pdf", guide["pages"])
        allowed = {f"P{n + 1}" for n in range(len(guide["pages"]))}
        if guide["page"] not in (allowed if guide["value"] is not None else {None}):
            raise ValueError(f"invalid reference page for {gid}")

    targets = {}
    for job in jobs.values():
        gid, sid = job["guide"], job["scene"]
        scene = scenes[sid]
        target = parse_question(scene["question"])

        if targets.setdefault(gid, target) != target:
            raise ValueError("one guide must refer to one target")

        expected, observed = guides[gid]["value"], scene["value"]
        for value in (expected, observed):
            if value is not None and normalize(value, target.attribute) != value:
                raise ValueError("noncanonical reference value")
        if compare_values(expected, observed) != job["reference"]:
            raise ValueError("reference verdict disagrees with labels")

    gold = {
        k: dict(j, observed=scenes[j["scene"]]["value"], verdict=j["reference"], passed=True)
        for k, j in jobs.items()
    }
    for kind in ("guide", "clip"):
        _, (ok, total) = swap_counts(gold, plan[kind + "_pairs"], guide_swap=kind == "guide")
        if ok != total:
            raise ValueError(f"invalid {kind} counterfactuals")
    return jobs


def _video_pass(run: dict, scene: dict) -> bool:
    obs, ref = run["observation"], scene["value"]
    if ref is None:
        return (
            obs["status"] == "not_observed"
            and obs["window"] is None
            and obs["value"] is None
            and not obs["hits"]
        )
    if obs["status"] != "verified" or not obs["window"]:
        return False
    shown = checked_windows({k: Interval(*v) for k, v in run["candidates_s"].items()})
    wid = obs["window"]["window_id"]
    interval = Interval(**obs["window"]["interval"])

    target = parse_question(scene["question"])
    color = target.attribute == "color"
    span = interval if scene["evidence_s"] == "all" else Interval(*scene["evidence_s"])
    grounded = False

    if color:
        hits = [
            Detection(h["subject"], h["time_s"], h["score"], tuple(h["bbox_xyxy"]))
            for h in obs["hits"]
            if span.start_s <= h["time_s"] < span.end_s
        ]
        grounded = check_presence(
            subject=target.subject,
            window_id=wid,
            shown=shown,
            detections={wid: hits},
            policy=DEV_POLICY,
        ).supported
    elif not (span.start_s <= interval.start_s and interval.end_s <= span.end_s):
        return False

    return video_ok(
        Citation(obs["value"], wid, True),
        reference=ref,
        allowed=run["observer_ids"],
        shown=shown,
        interval=interval,
        requires_grounding=color,
        grounded=grounded,
    )


def evaluate(plan: dict, predictions: dict) -> dict:
    rows = cases(plan)
    if rows.keys() != predictions.keys():
        raise ValueError("incomplete or extra predictions")
    invalid_docs, invalid_video = set(), []

    for cid, row in rows.items():
        run = predictions[cid]
        guide = plan["guides"][row["guide"]]
        doc, obs = run["requirement"], run["observation"]

        if doc["status"] == "invalid_output":
            invalid_docs.add(row["guide"])
        if obs["status"] in {"invalid_output", "unknown_window"}:
            invalid_video.append(cid)

        status = "verified" if guide["value"] is not None else "missing_rule"
        rule_ok = Citation(doc["value"], doc["page_id"], doc["status"] == status).matches(
            guide["value"], guide["page"]
        )
        seen_ok = _video_pass(run, plan["scenes"][row["scene"]])
        row.update(
            case_id=cid,
            observed=obs["value"],
            verdict=run["verdict"],
            document_ok=rule_ok,
            video_ok=seen_ok,
            passed=rule_ok and seen_ok and run["verdict"] == row["reference"],
        )
    joint, detail = summarize_joint(
        rows,
        invalid_guides=sorted(invalid_docs),
        invalid_video=invalid_video,
        guide_pairs=plan["guide_pairs"],
        clip_pairs=plan["clip_pairs"],
    )
    failed = {r["guide"] for r in rows.values() if not r["document_ok"]}
    total = len(plan["guides"])
    return {
        "D1_checked": [total - len(failed), total],
        "J1": joint,
        **detail,
        "failed": [k for k, r in rows.items() if not r["passed"]],
        "cases": rows,
    }
