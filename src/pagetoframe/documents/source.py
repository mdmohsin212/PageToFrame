import json
import re
from collections.abc import Iterator, Mapping, Sequence

from pagetoframe.values import COLORS, Value, normalize
from pagetoframe.verification.results import Requirement, Target

_NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_TOKEN = r"(?P<value>[a-z]+|[0-9]+)"
_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.IGNORECASE | re.DOTALL)
_AMBIGUOUS = re.compile(
    r"\b(no|not|never|avoid|forbidden|prohibited|except|without|or|optional|instead|"
    r"unless|if|examples?|cannot|alternative|don't)\b"
)


def check_page_count(count: int) -> None:
    if type(count) is not int or not 1 <= count <= 3:
        raise ValueError("a guide must contain one to three pages")


def resolve_page_id(raw: object, page_count: int) -> str | None:
    check_page_count(page_count)
    if type(raw) is int:
        return f"P{raw}" if 1 <= raw <= page_count else None
    if isinstance(raw, str) and (match := re.fullmatch(r"P?([1-3])", raw.strip())):
        number = int(match[1])
        return f"P{number}" if number <= page_count else None
    return None


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate reply field")
    return result


def _reply(raw: object) -> Mapping | None:
    if isinstance(raw, str):
        text = raw.strip()
        if match := _FENCE.fullmatch(text):
            text = match[1]
        try:
            raw = json.loads(text, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            return None
    if isinstance(raw, Mapping) and raw.keys() == {"expected_value", "page_id"}:
        return raw
    return None


def _grammar(target: Target) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    name = re.sub(r"^(?:the|an?) ", "", target.subject)
    if target.attribute == "count":
        name = name.removeprefix("visible ")
        parts = re.split(r" (?=(?:on|under|beneath|in|above) )", name, maxsplit=1)
        noun = r"(?:person|people)" if parts[0] in ("person", "people") else re.escape(parts[0])

        location = re.escape(" " + parts[1]) if len(parts) > 1 else ""
        key = rf"(?:visible )?{noun}{location}(?: (?:quantity|count))?"
        directive = rf"exactly {_TOKEN} {noun} must be visible{location}"
    else:
        noun = re.escape(name)
        key = rf"{noun}(?: colou?r)?"
        directive = rf"(?:use|install|choose|fit|select) (?:an? |the )?{_TOKEN} {noun}"

    row = rf"(?:the )?{key}(?: *[|:=] *| (?:must be|shall be|is) ){_TOKEN}"
    mentions = re.compile(rf"(?<!\w){noun}(?!\w)")
    return mentions, re.compile(row), re.compile(directive)


def _source_value(token: str, attribute: str) -> Value:
    if attribute == "color":
        return normalize(token, attribute)
    if token in _NUMBERS:
        return _NUMBERS.index(token)
    if token.isdecimal():
        try:
            return int(token)
        except ValueError:
            return None
    return None


def _lines(text: str, attribute: str) -> Iterator[tuple[str, str]]:
    label = "colou?r" if attribute == "color" else "(?:quantity|count)"
    header = re.compile(rf"(?:item|object|subject) (?:required )?{label}")
    table = False

    for raw in text.splitlines():
        original = raw.strip()
        if not original:
            continue

        cells = re.split(r" {2,}|\t+", original.casefold())
        line = " ".join(original.casefold().split()).removesuffix(".")
        if len(cells) == 2 and header.fullmatch(line):
            table = True
            continue
        if table and len(cells) == 2:
            line = " | ".join(cells).removesuffix(".")
        else:
            table = False
        yield line, original


def _find_rules(target: Target, pages: Sequence[str]) -> tuple[list[tuple[str, Value, str]], bool]:
    mentions, row, directive = _grammar(target)
    found = []
    ambiguous = False

    for index, page in enumerate(pages, 1):
        for line, original in _lines(page, target.attribute):
            relevant = mentions.search(line)
            if _AMBIGUOUS.search(line) and (relevant or line.endswith(":")):
                ambiguous = True
                continue
            if not relevant:
                continue
            if match := row.fullmatch(line) or directive.fullmatch(line):
                value = _source_value(match["value"], target.attribute)
                if value is None:
                    ambiguous = True
                else:
                    found.append((f"P{index}", value, original))
                continue

            tokens = set(re.findall(r"[a-z]+|[0-9]+", line))
            if target.attribute == "color":
                ambiguous |= bool(tokens & (COLORS | {"grey"}))
            else:
                ambiguous |= any(t.isdecimal() or t in _NUMBERS for t in tokens)
    return found, ambiguous


def verify_requirement(target: Target, reply: object, pages: Sequence[str]) -> Requirement:
    if not isinstance(target, Target):
        raise TypeError("expected a Target")
    if isinstance(pages, (str, bytes)) or not isinstance(pages, Sequence):
        raise TypeError("expected ordered page texts")

    check_page_count(len(pages))
    if not all(isinstance(page, str) for page in pages):
        raise TypeError("every page must be text")

    parsed = _reply(reply)
    if parsed is None:
        return Requirement(target, "invalid_output")

    raw, page = parsed["expected_value"], parsed["page_id"]
    value = normalize(raw, target.attribute)
    cited = resolve_page_id(page, len(pages))

    abstained = raw is None and page is None
    if not abstained and (value is None or cited is None):
        return Requirement(target, "invalid_output")

    if any(not page.strip() for page in pages):
        return Requirement(target, "unsupported_rule")

    rules, ambiguous = _find_rules(target, pages)
    if len({v for _, v, _ in rules}) > 1:
        return Requirement(target, "conflicting_rules")
    if ambiguous:
        return Requirement(target, "unsupported_rule")

    if abstained and not rules:
        return Requirement(target, "missing_rule")

    for page_id, candidate, quote in rules:
        if page_id == cited and candidate == value:
            return Requirement(target, "verified", candidate, page_id, quote)
    return Requirement(target, "unverified_source")
