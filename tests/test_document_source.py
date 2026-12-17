import pytest

from pagetoframe.documents.source import resolve_page_id, verify_requirement
from pagetoframe.verification.results import Requirement, Target

CAP = Target("cap", "color")
PEOPLE = Target("visible people", "count")


def reply(value, page="P1"):
    return {"expected_value": value, "page_id": page}


def assert_abstained(result, status):
    assert result.status == status
    assert (result.value, result.page_id, result.quote) == (None, None, None)


@pytest.mark.parametrize("page", [2, "2", "P2", " 2 "])
def test_resolve_only_existing_pages(page):
    assert resolve_page_id(page, 2) == "P2"
    assert resolve_page_id(page, 1) is None


@pytest.mark.parametrize("page", [True, 2.0, -1, 0, 4, "02", "P02", "P1/P2", "p.2", [2], None])
def test_reject_ambiguous_or_invalid_pages(page):
    assert resolve_page_id(page, 3) is None


def test_fenced_json_cites_the_original_line_even_after_normalizing_the_color():
    raw = '```json\n{"expected_value":"gray","page_id":"2"}\n```'
    pages = ["Use a blue mug.", "Equipment\nUse a GREY cap."]
    checked = verify_requirement(CAP, raw, pages)
    assert checked == Requirement(CAP, "verified", "gray", "P2", "Use a GREY cap.")


def test_a_correct_value_on_another_page_does_not_rescue_a_wrong_citation():
    pages = ["The tag must be blue.", "The cap must be blue."]
    assert_abstained(verify_requirement(CAP, reply("blue", 1), pages), "unverified_source")
    assert_abstained(verify_requirement(CAP, reply("red", 2), pages), "unverified_source")


def test_only_the_model_cited_page_supplies_the_quote():
    pages = ["Cap | Red", "The cap shall be red."]
    result = verify_requirement(CAP, reply("Red", "2"), pages)
    assert (result.page_id, result.quote) == ("P2", pages[1])


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        "null",
        "[]",
        "not JSON",
        '{"expected_value":"red","page_id":2,"page_id":1}',
        {"expected_value": "red"},
        {**reply("red"), "quote": "Use a red cap."},
        reply(None, "P1"),
        reply("red", None),
        reply("red", "P2"),
        reply("unknown"),
    ],
)
def test_invalid_output_is_distinct_from_valid_abstention(bad):
    assert_abstained(verify_requirement(CAP, bad, ["Use a red cap."]), "invalid_output")


def test_null_does_not_trigger_source_only_recovery():
    raw = reply(None, None)
    assert_abstained(verify_requirement(CAP, raw, ["Wash the cap."]), "missing_rule")
    assert_abstained(verify_requirement(CAP, raw, ["Cap: green"]), "unverified_source")


@pytest.mark.parametrize(
    ("target", "line", "value"),
    [
        (CAP, "Cap colour: Grey", "gray"),
        (Target("the bucket", "color"), "Bucket | Yellow", "yellow"),
        (
            Target("the spacer beneath the bracket", "color"),
            "Install a blue spacer beneath the bracket.",
            "blue",
        ),
        (PEOPLE, "Exactly one person must be visible.", 1),
        (PEOPLE, "Visible people count = 0", 0),
        (
            Target("visible bolts on the panel", "count"),
            "Exactly two bolts must be visible on the panel.",
            2,
        ),
    ],
)
def test_explicit_rules_require_the_requested_subject_and_attribute(target, line, value):
    result = verify_requirement(target, reply(value), [line])
    assert result == Requirement(target, "verified", value, "P1", line)


@pytest.mark.parametrize("value", [False, "0", -1, 0.0])
def test_zero_is_not_inferred_from_invalid_count_types(value):
    doc = ["Visible people count = 0"]
    assert_abstained(verify_requirement(PEOPLE, reply(value), doc), "invalid_output")


@pytest.mark.parametrize(
    ("target", "value", "text"),
    [
        (CAP, "red", "Mug | Red\nCap | Blue"),
        (CAP, "red", "Use a red capsule."),
        (CAP, "red", "Cap\nLabel | Red"),
        (PEOPLE, 3, "Exactly three chairs must be visible."),
        (PEOPLE, 1, "Page 1 of 1\nKeep visible people in focus."),
    ],
)
def test_unrelated_source_text_cannot_confirm_an_answer(target, value, text):
    assert_abstained(verify_requirement(target, reply(value), [text]), "unverified_source")


@pytest.mark.parametrize("pages", [["Cap: red\nCap: blue"], ["Cap: red", "Use a blue cap."]])
def test_conflicts_on_any_page_block_the_citation(pages):
    assert_abstained(verify_requirement(CAP, reply("red"), pages), "conflicting_rules")


@pytest.mark.parametrize(
    "ambiguous",
    [
        "Do not use a red cap.",
        "Use a red or blue cap.",
        "If needed, use a red cap.",
        "Use a blue cap instead.",
        "The cap can be green.",
        "",
    ],
)
def test_ambiguous_instructions_or_unreadable_pages_prevent_confirmation(ambiguous):
    pages = ["Use a red cap.", ambiguous]
    assert_abstained(verify_requirement(CAP, reply("red"), pages), "unsupported_rule")


def test_page_collection_must_be_ordered_and_in_scope():
    for pages in ([], ["cap"] * 4):
        with pytest.raises(ValueError, match="one to three"):
            verify_requirement(CAP, reply("red"), pages)
    for pages in ("Use a red cap.", [None], {"P1": "Cap | Red"}):
        with pytest.raises(TypeError):
            verify_requirement(CAP, reply("red"), pages)


def test_scoped_exception_heading_cannot_authorize_a_match():
    pages = ["Forbidden examples:\nUse a red cap."]
    assert_abstained(verify_requirement(CAP, reply("red"), pages), "unsupported_rule")


def test_whitespace_columns_with_wrong_header_are_not_color_evidence():
    pages = ["Item     Storage bin\nCap      Red"]
    assert_abstained(verify_requirement(CAP, reply("red"), pages), "unsupported_rule")
