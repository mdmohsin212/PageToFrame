from collections.abc import Callable
from pathlib import Path

import pymupdf
from PIL import Image

from pagetoframe.documents.source import check_page_count
from pagetoframe.verification.results import Target

LONG_EDGE = 1152


def render_pages(path: Path) -> dict[str, Image.Image]:
    with pymupdf.open(path) as pdf:
        if not pdf.is_pdf or pdf.needs_pass:
            raise ValueError("expected an unlocked PDF guide")
        check_page_count(len(pdf))
        pages = {}
        for number, page in enumerate(pdf, start=1):
            scale = LONG_EDGE / max(page.rect.width, page.rect.height)
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False
            )
            pages[f"P{number}"] = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return pages


class DocumentReader:
    def __init__(self, generate: Callable[[list[dict]], str]):
        self.generate = generate

    def __call__(self, path: Path, target: Target) -> str:
        content = []
        for page_id, image in render_pages(path).items():
            content.append({"type": "text", "text": f"Page {page_id}"})
            content.append({"type": "image", "image": image})
        value_type = "a basic English color string" if target.attribute == "color" else "an integer"
        prompt = (
            f"Find the explicit required {target.attribute} for {target.subject} in the guide. "
            "Ignore rules about other objects. Return only JSON with expected_value and page_id. "
            f"Use {value_type} and copy one shown page ID such as P1. "
            "If the rule is missing, unclear or conflicting, return "
            '{"expected_value": null, "page_id": null}.'
        )
        content.append({"type": "text", "text": prompt})
        return self.generate(content)
