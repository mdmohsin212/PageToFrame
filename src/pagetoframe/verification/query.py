import re
from collections.abc import Mapping

from pagetoframe.contracts import Interval
from pagetoframe.values import COUNT_WORDS, normalize
from pagetoframe.verification.results import Target, Window

_COLOR_SUBJECTS = {
    "cap": "cap",
    "baseball cap": "cap",
    "mug": "mug",
    "coffee mug": "mug",
    "cup": "cup",
    "bucket": "bucket",
    "bottle": "bottle",
    "box": "box",
    "spacer": "spacer",
    "spacer beneath the bracket": "spacer under bracket",
    "spacer under the bracket": "spacer under bracket",
}
SUBJECT_LABELS = tuple(
    sorted(
        set(_COLOR_SUBJECTS.values())
        | {"bag", "bowl", "can", "clothing", "label", "screen", "sign"}
    )
) + ("other", "unclear")
_COUNT_SUBJECTS = frozenset(
    {
        "people",
        "chairs",
        "cameras",
        "bolts",
        "mounting bolts",
        "mounting bolts on the bracket",
    }
)
_ARTICLE = r"(?:(?:the|an?) )?"
_COLOR_QUESTIONS = (
    rf"(?:what colou?r is|what is the (?:main )?colou?r of) {_ARTICLE}(?P<subject>[a-z ]+)",
    rf"is {_ARTICLE}(?P<subject>[a-z ]+) the (?:correct|required) colou?r",
    rf"does {_ARTICLE}(?P<subject>[a-z ]+) match the (?:required|specified) colou?r",
    rf"is {_ARTICLE}(?P<subject>[a-z ]+) (?P<hint>[a-z]+)",
    rf"is {_ARTICLE}(?P<hint>[a-z]+) (?P<subject>[a-z ]+?) (?:being )?used",
)
_COUNT_QUESTIONS = (
    r"how many (?P<subject>[a-z ]+) are",
    r"(?:are|is)(?: there)? (?:exactly )?(?P<hint>[a-z]+|[0-9]+) (?P<subject>[a-z ]+)",
)
_VISIBLE = r" (?:clearly )?visible(?P<location> on the bracket)?(?: at the same time)?"


class UnsupportedQuestion(ValueError):
    """The question cannot be mapped safely to one supported target."""


def parse_question(question: str) -> Target:
    if not isinstance(question, str):
        raise TypeError("expected a question string")
    text = " ".join(question.casefold().split()).removesuffix("?").rstrip()

    for pattern in _COLOR_QUESTIONS:
        match = re.fullmatch(pattern, text)
        if not match:
            continue
        hint = match.groupdict().get("hint")
        if hint is not None and normalize(hint, "color") is None:
            continue
        subject = match["subject"]
        if subject in _COLOR_SUBJECTS:
            return Target(subject, "color")

    for prefix in _COUNT_QUESTIONS:
        match = re.fullmatch(prefix + _VISIBLE, text)
        if not match:
            continue
        hint = match.groupdict().get("hint")
        if hint and not hint.isdecimal() and hint not in COUNT_WORDS:
            continue
        subject = match["subject"] + (match["location"] or "")
        if subject == "person":
            subject = "people"
        if subject in _COUNT_SUBJECTS:
            return Target(subject, "count")

    raise UnsupportedQuestion(
        "Ask about the color or visible count of one supported subject, "
        "for example 'What color is the cap?' or 'How many people are visible?'"
    )


def video_question(target: Target) -> str:
    if not isinstance(target, Target):
        raise TypeError("expected a Target")
    if target.attribute == "color" and target.subject in _COLOR_SUBJECTS:
        return f"What is the main color of the {target.subject}?"
    if target.attribute == "count" and target.subject in _COUNT_SUBJECTS:
        noun, separator, place = target.subject.partition(" on ")
        return f"How many {noun} are clearly visible{separator}{place} at the same time?"
    raise UnsupportedQuestion("unsupported subject or attribute for a neutral video request")


def checked_windows(shown: Mapping[str, Interval]) -> dict[str, Interval]:
    if not isinstance(shown, Mapping) or not 1 <= len(shown) <= 4:
        raise ValueError("expected one to four shown windows")
    windows = [Window(wid, interval) for wid, interval in shown.items()]
    ordered = {win.window_id: win.interval for win in sorted(windows, key=lambda w: w.window_id)}
    bounds = [(x.start_s, x.end_s) for x in ordered.values()]
    if bounds != sorted(set(bounds)):
        raise ValueError("shown intervals must be distinct and chronological by window ID")
    return ordered


def subject_status(subject: str, label: str) -> str:
    if label not in SUBJECT_LABELS:
        raise ValueError("invalid subject label")
    if label == "unclear":
        return "unclear"
    matches = label == _COLOR_SUBJECTS[subject]
    if subject == "spacer" and label == "spacer under bracket":
        matches = True
    return "present" if matches else "different"


def observer_prompt(
    target: Target, shown: Mapping[str, Interval], *, count_retry: bool = False
) -> str:
    question = video_question(target)
    ids = ", ".join(checked_windows(shown))
    if target.attribute == "count":
        instruction = (
            "Use the largest simultaneous count in a single frame. "
            "Never add counts across frames. Give a nonnegative integer."
        )
        if count_retry:
            instruction += (
                " If the view is clear and none are visible, give 0 and a supporting window ID. "
                "An unclear view is different from a visible count of 0."
            )
    else:
        instruction = (
            "Report the main exterior body color in one basic English word. "
            "Ignore labels, logos, accessories and the background. "
            "If the object or its body color is ambiguous, abstain."
        )
    return (
        f"{question}\n{instruction}\n"
        "Use only the shown frames. Return exactly one JSON object with keys "
        f"observed_value and evidence_window_id. Choose the supporting ID from {ids}. "
        'If unclear, return {"observed_value":null,"evidence_window_id":null}.'
    )
