"""Build a standalone, read-only HTML review from three saved parcel inferences."""

import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pagetoframe.api.app import _response, _web_dir
from pagetoframe.api.examples import QUESTION, Example, guide_pdf
from pagetoframe.api.schemas import Review
from pagetoframe.documents.pdf import verify_pdf
from pagetoframe.media.decode import clip_duration
from pagetoframe.values import MISSING, compare_values, normalize
from pagetoframe.verification.query import parse_question

WEB = _web_dir()


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def record(key: Example, path: Path, duration: float) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    review = Review.model_validate(raw)
    rule, seen = review.requirement, review.observation
    if (
        review.source != "inference"
        or not review.inference_revision
        or review.question != QUESTION
        or review.model_dump(mode="json") != raw
        or rule.target != parse_question(QUESTION)
        or rule.target != seen.target
    ):
        raise ValueError(f"Expected a live parcel export for {key}")
    if seen.status == "verified":
        if not seen.window or normalize(seen.value, "color") is None:
            raise ValueError(f"Missing observation evidence for {key}")
    elif seen.value is not None or seen.window is not None:
        raise ValueError(f"Unexpected observation evidence for {key}")
    issues = [
        f"{source}.{item.status}"
        for source, item in (("document", rule), ("video", seen))
        if item.status != "verified"
    ]
    verdict = MISSING if issues else compare_values(rule.value, seen.value)
    if review.verdict != verdict or review.reasons != issues:
        raise ValueError(f"Verdict or reasons disagree with the evidence for {key}")
    if seen.window and seen.window.interval.end_s > duration:
        raise ValueError(f"Evidence outside the sample clip for {key}")

    pdf = guide_pdf(key)
    with TemporaryDirectory() as tmp:
        guide = Path(tmp) / "guide.pdf"
        guide.write_bytes(pdf)
        if rule.status == "verified":
            checked = verify_pdf(
                guide, rule.target, {"expected_value": rule.value, "page_id": rule.page_id}
            )
            if checked.status != "verified" or checked.quote != rule.quote:
                raise ValueError(f"Citation does not match the {key} guide")
        elif any(item is not None for item in (rule.value, rule.page_id, rule.quote)):
            raise ValueError(f"Unexpected citation for {key}")
        response = _response(review, guide, 2).model_dump(mode="json")
    return {**response, "pdf": encoded(pdf)}


def build(blue: Path, orange: Path, unspecified: Path) -> str:
    clip = WEB / "parcel.mp4"
    duration = clip_duration(clip)
    cases = {
        "blue": record("blue", blue, duration),
        "orange": record("orange", orange, duration),
        "unspecified": record("unspecified", unspecified, duration),
    }
    revisions = {item["review"]["inference_revision"] for item in cases.values()}
    if len(revisions) != 1:
        raise ValueError("Do not mix inference revisions")
    data = json.dumps(
        {"clip": encoded(clip.read_bytes()), "examples": cases}, separators=(",", ":")
    )
    data = data.replace("<", "\\u003c")
    html = (WEB / "index.html").read_text(encoding="utf-8")
    html = html.replace("PageToFrame · Evidence review", "PageToFrame · Recorded review")
    css = (WEB / "app.css").read_text(encoding="utf-8")
    js = (WEB / "app.js").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="/assets/app.css">', f"<style>{css}</style>")
    html = html.replace('<script defer src="/assets/app.js"></script>', "")
    if "/assets/" in html or html.count("</body>") != 1:
        raise ValueError("Review the web template before packaging")
    payload = f'<script type="application/json" id="recording">{data}</script>'
    return html.replace("</body>", f"{payload}\n<script>{js}</script>\n</body>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("blue", "orange", "unspecified", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    output = args.output
    if output.suffix.lower() != ".html":
        parser.error("Choose an .html output file")
    html = build(args.blue, args.orange, args.unspecified)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
