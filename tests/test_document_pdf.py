import pymupdf
import pytest

from pagetoframe.contracts import Interval
from pagetoframe.documents.pdf import read_pdf_pages, verify_pdf
from pagetoframe.verification.evidence import Detection, PresencePolicy
from pagetoframe.verification.results import Observation, Target, VerificationResult

CAP = Target("cap", "color")
REPLY = {"expected_value": "blue", "page_id": "2"}


def guide(tmp_path, *texts):
    path = tmp_path / "short guide.pdf"
    with pymupdf.open() as doc:
        for text in texts:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        doc.save(path)
    return path


def test_numeric_citation_and_weak_video_must_be_checked_together(tmp_path):
    path = guide(tmp_path, "Recording guide", "Use a blue cap.")
    rule = verify_pdf(path, CAP, REPLY)
    assert (rule.status, rule.page_id, rule.quote) == ("verified", "P2", "Use a blue cap.")

    def observe(times):
        return Observation(
            CAP,
            {"observed_value": "white", "evidence_window_id": "W01"},
            {"W01": Interval(0, 4)},
            {"W01": [Detection("cap", t, 0.8, (1, 2, 5, 6)) for t in times]},
            PresencePolicy(min_frames=2, min_score=0.5, min_span_s=0.5),
        )

    weak = VerificationResult(rule, observe([1]))
    assert weak.verdict == "Insufficient evidence"
    assert weak.reasons == ("video.weak_evidence",)
    assert VerificationResult(rule, observe([1, 2])).verdict == "Mismatch"


def test_table_citation_uses_the_physical_page_index(tmp_path):
    path = guide(tmp_path, "Page 3 of 3", "Reference", "Cap | Blue\nMug | White")
    raw = {"expected_value": "blue", "page_id": 3}
    rule = verify_pdf(path, CAP, raw)
    assert (rule.page_id, rule.quote) == ("P3", "Cap | Blue")


def test_unreadable_page_is_not_dropped_or_renumbered(tmp_path):
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        scan = doc.new_page()
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 8, 8), 0)
        pixmap.clear_with(200)
        scan.insert_image(scan.rect, pixmap=pixmap)
        doc.new_page().insert_text((72, 72), "Use a blue cap.")
        doc.save(path)
    assert len(read_pdf_pages(path)) == 2
    assert verify_pdf(path, CAP, REPLY).status == "unsupported_rule"


def test_hidden_pdf_text_is_not_a_visible_citation(tmp_path):
    path = tmp_path / "hidden.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Use a blue cap.", render_mode=3)
        doc.save(path)
    result = verify_pdf(path, CAP, {**REPLY, "page_id": 1})
    assert result.status == "unsupported_rule" and result.quote is None


def test_oversized_guide_is_not_silently_truncated(tmp_path):
    path = guide(tmp_path, "One", "Cap | Blue", "Three", "Cap | Red")
    with pytest.raises(ValueError, match="one to three"):
        verify_pdf(path, CAP, REPLY)


def test_two_column_table_keeps_the_printed_row_as_evidence(tmp_path):
    path = tmp_path / "equipment.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for y, (label, value) in enumerate(
            [("Item", "Color"), ("Cup", "Red"), ("Cap", "Blue")], start=1
        ):
            page.insert_text((60, 24 * y), label)
            page.insert_text((190, 24 * y), value)
        doc.save(path)
    rule = verify_pdf(path, CAP, {**REPLY, "page_id": 1})
    assert rule.status == "verified"
    assert rule.quote in read_pdf_pages(path)[0].splitlines()
    assert rule.quote.split() == ["Cap", "Blue"]
    other = verify_pdf(path, CAP, {"expected_value": "red", "page_id": 1})
    assert other.status == "unverified_source"


@pytest.mark.parametrize("broken", [False, True])
def test_pdf_read_and_render_do_not_hold_a_file_handle(tmp_path, monkeypatch, broken):
    from pagetoframe.documents.reader import render_pages

    original = pymupdf.open
    path = guide(tmp_path, "Use a blue cap.")
    if broken:
        path.write_bytes(b"%PDF-bad")
    data = path.read_bytes()

    def from_memory(*, stream, filetype):
        assert stream == data and filetype == "pdf"
        return original(stream=stream, filetype=filetype)

    monkeypatch.setattr(pymupdf, "open", from_memory)
    for read in (read_pdf_pages, render_pages):
        path.write_bytes(data)
        if broken:
            with pytest.raises(pymupdf.FileDataError) as failure:
                read(path)
            path.unlink()
            assert failure.value is not None
        else:
            assert len(read(path)) == 1
            path.unlink()
