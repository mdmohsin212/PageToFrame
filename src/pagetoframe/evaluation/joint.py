from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pagetoframe.contracts import Interval

Value = int | str | None
Verdict = Literal["Match", "Mismatch", "Insufficient evidence"]
MISSING = "Insufficient evidence"

COLORS = frozenset(
    "black white gray red green blue yellow orange purple brown pink beige gold silver "
    "cyan magenta teal navy violet maroon olive turquoise tan lime indigo lavender "
    "peach cream burgundy".split()
)


def normalize(value: object, attribute: str) -> Value:
    if attribute == "count":
        return value if type(value) is int and value >= 0 else None
    if attribute == "color" and isinstance(value, str):
        color = " ".join(value.casefold().split())
        color = "gray" if color == "grey" else color
        return color if color in COLORS else None
    return None


def compare_values(expected: Value, observed: Value) -> Verdict:
    attribute = "count" if type(expected) is int else "color"
    expected = normalize(expected, attribute)
    observed = normalize(observed, attribute)
    if expected is None or observed is None:
        return MISSING
    return "Match" if expected == observed else "Mismatch"


@dataclass(frozen=True, slots=True)
class Citation:
    value: Value
    source: str | None
    valid: bool

    def matches_value(self, reference: Value) -> bool:
        return (
            self.valid
            and type(self.value) is type(reference)
            and self.value == reference
            and (self.value is None) == (self.source is None)
        )

    def matches(self, reference: Value, source: str | None) -> bool:
        return self.matches_value(reference) and self.source == source


def summarize_documents(
    readings: dict[str, tuple[Citation, Citation]], references: dict[str, list]
) -> dict:
    if not readings or readings.keys() != references.keys():
        raise ValueError("guide IDs do not match the document references")

    raw = checked = present = explicit = 0
    for guide, (original, verified) in readings.items():
        value, page = references[guide]
        raw += original.matches(value, page)

        hit = verified.matches(value, page)
        checked += hit

        if value is not None:
            present += 1
            explicit += hit
    return {
        "total": len(readings),
        "raw": raw,
        "checked": checked,
        "present": [explicit, present],
        "absent": [checked - explicit, len(readings) - present],
    }


def video_ok(
    observation: Citation,
    *,
    reference: Value,
    allowed: list[str],
    shown: Mapping[str, Interval],
    interval: Interval | None,
    requires_grounding: bool,
    grounded: bool,
) -> bool:
    window = observation.source
    if not observation.matches_value(reference):
        return False
    if reference is None:
        return interval is None

    return (
        window in allowed
        and window in shown
        and shown[window] == interval
        and (not requires_grounding or grounded)
    )


def _tally(rows: list[dict], field: str) -> list[int]:
    return [sum(row[field] for row in rows), len(rows)]


def swap_counts(
    rows: dict[str, dict], pairs: list[list[int]], *, guide_swap: bool
) -> tuple[list[int], list[int]]:
    fixed, changed = ("scene", "guide") if guide_swap else ("guide", "scene")
    motion = passed = 0
    seen = set()

    for left, right in pairs:
        pair = tuple(sorted((left, right)))
        a, b = rows[f"J{left:02d}"], rows[f"J{right:02d}"]
        if pair in seen or a[fixed] != b[fixed] or a[changed] == b[changed]:
            raise ValueError(f"invalid swap pair {pair}")

        seen.add(pair)
        expected_motion = (a["observed"] == b["observed"]) == guide_swap
        flip = {a["verdict"], b["verdict"]} == {"Match", "Mismatch"}
        motion += expected_motion
        passed += expected_motion and flip and a["passed"] and b["passed"]

    return [motion, len(pairs)], [passed, len(pairs)]


def summarize_joint(
    rows: dict[str, dict],
    *,
    invalid_guides: list[str],
    invalid_video: list[str],
    guide_pairs: list[list[int]],
    clip_pairs: list[list[int]],
) -> tuple[dict, dict]:
    if not rows:
        raise ValueError("empty joint evaluation")

    answerable = [r for r in rows.values() if r["reference"] != MISSING]
    missing = [r for r in rows.values() if r["reference"] == MISSING]
    confident = [r["case_id"] for r in missing if r["verdict"] != MISSING]

    stable, guide_swap = swap_counts(rows, guide_pairs, guide_swap=True)
    changed, clip_swap = swap_counts(rows, clip_pairs, guide_swap=False)
    verdicts = sum(r["verdict"] == r["reference"] for r in rows.values())

    j1 = {
        "grounded": _tally(answerable, "passed"),
        "strict_missing": _tally(missing, "passed"),
        "confident_on_missing": sorted(confident),
        "verdict_only": [verdicts, len(rows)],
        "invalid_video": sorted(invalid_video),
        "invalid_guides": sorted(invalid_guides),
        "guide_swap": guide_swap,
        "clip_swap": clip_swap,
    }

    diagnostics = {
        "all_checks": _tally(list(rows.values()), "passed"),
        "abstained_on_missing": [len(missing) - len(confident), len(missing)],
        "stable_on_guide_swap": stable,
        "changed_on_clip_swap": changed,
    }
    return j1, diagnostics
