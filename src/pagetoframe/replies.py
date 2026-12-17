import json
import re
from collections.abc import Mapping

_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.IGNORECASE | re.DOTALL)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate reply field")
    return result


def parse_object(raw: object) -> Mapping[str, object] | None:
    if isinstance(raw, str):
        text = raw.strip()
        if match := _FENCE.fullmatch(text):
            text = match[1]
        try:
            raw = json.loads(text, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            return None
    return raw if isinstance(raw, Mapping) else None
