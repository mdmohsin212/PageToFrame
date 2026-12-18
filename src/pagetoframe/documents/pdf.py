from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pymupdf

from pagetoframe.documents.source import check_page_count, verify_requirement
from pagetoframe.verification.results import Requirement, Target


def _page_text(page: pymupdf.Page) -> str:
    if any(span["type"] == 3 or span["opacity"] == 0 for span in page.get_texttrace()):
        return ""
    return page.get_text("text", sort=True)


@contextmanager
def open_guide(path: Path | str) -> Iterator[pymupdf.Document]:
    data = Path(path).read_bytes()
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError("expected an unlocked PDF guide")
        check_page_count(len(document))
        yield document


def read_pdf_pages(path: Path | str) -> tuple[str, ...]:
    with open_guide(path) as document:
        return tuple(_page_text(page) for page in document)


def verify_pdf(path: Path | str, target: Target, reply: object) -> Requirement:
    return verify_requirement(target, reply, read_pdf_pages(path))
