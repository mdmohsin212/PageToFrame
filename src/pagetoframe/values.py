from typing import Literal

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
