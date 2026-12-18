from dataclasses import asdict
from pathlib import Path
from typing import Literal

import pymupdf

from pagetoframe.api.schemas import Review
from pagetoframe.contracts import Interval
from pagetoframe.documents.pdf import read_pdf_pages
from pagetoframe.verification.comparator import compare_evidence
from pagetoframe.verification.evidence import Detection
from pagetoframe.verification.query import parse_question
from pagetoframe.verification.runtime import DEV_POLICY

Example = Literal["blue", "orange", "unspecified"]
QUESTION = "Is the box the correct color?"


def guide_pdf(example: Example) -> bytes:
    ink, muted, accent = (0.09, 0.15, 0.23), (0.31, 0.38, 0.47), (0.04, 0.41, 0.39)
    with pymupdf.open() as pdf:
        for page_no in (1, 2):
            page = pdf.new_page(width=720, height=405)

            def text(x, y, value, size=18, color=ink, bold=False, page=page):
                font = "hebo" if bold else "helv"
                page.insert_text((x, y), value, fontname=font, fontsize=size, color=color)

            text(48, 52, "DISPATCH   /   PACKAGING", 14, accent, True)
            text(606, 52, f"0{page_no}  /  02", 14, muted, True)
            page.draw_line((48, 72), (672, 72), color=(0.83, 0.86, 0.89))
            if page_no == 1:
                text(48, 137, "Packing guide", 38, bold=True)
                text(48, 207, "Keep the packing station clear.")
                text(48, 245, "Check the carton before sealing it.")
                text(48, 283, "See page 2 for the dispatch requirements.")
                continue

            text(48, 128, "Packing requirements", 32, bold=True)
            text(48, 163, "Check each item before it leaves the station.", 19, muted)
            line = "Use a blue box." if example == "blue" else "Use an orange box."
            if example == "unspecified":
                line = "Keep the box upright."
            else:
                page.draw_rect((46, 192, 674, 246), fill=(0.88, 0.96, 0.94), color=None)
                page.draw_rect((46, 192, 51, 246), fill=accent, color=None)
            for n, rule in enumerate([line, "Seal the top seam.", "Attach the shipping label."]):
                y = 219 + n * 55
                page.draw_rect((74, y - 9, 92, y + 9), color=muted, width=1.5)
                text(119, 226 + 55 * n, rule, 21, ink, n == 0)
        return pdf.tobytes(garbage=3, deflate=True, no_new_id=True)


def example_review(example: Example, guide: Path) -> Review:
    value = None if example == "unspecified" else example
    hits = [Detection("box", t, 1.0, (120, 45, 245, 165)) for t in (3.5, 4.5)]
    result = compare_evidence(
        parse_question(QUESTION),
        pages=read_pdf_pages(guide),
        document_reply={"expected_value": value, "page_id": "P2" if value else None},
        video_reply={"observed_value": "orange", "evidence_window_id": "W02"},
        shown={"W02": Interval(2, 6)},
        detections={"W02": hits},
        policy=DEV_POLICY,
    )
    return Review(source="example", question=QUESTION, inference_revision=None, **asdict(result))
