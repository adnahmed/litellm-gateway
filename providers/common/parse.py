"""Recursive-object and number-parsing helpers shared by the updaters.

These show up in nearly every ``update_*.py`` (as ``walk``, ``number`` /
``parse_num`` / ``as_number`` / ``numeric`` / ``parse_human_number``, and
``first``). Consolidated here.
"""
from __future__ import annotations

import re
from typing import Any, Iterable


def walk(obj: Any) -> Iterable[Any]:
    """Depth-first yield of ``obj`` and every nested dict/list child.

    Included verbatim from the many inlined copies. Callers use it to scan an
    arbitrary JSON payload for dict nodes that mention a model/rate field.
    """
    yield obj
    if isinstance(obj, dict):
        for value in obj.values():
            yield from walk(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk(value)


def number(value: Any) -> float | None:
    """Coerce ``value`` to a scaled number, or None.

    Handles int/float passthrough, the literal string ``"free"`` -> 0.0, and
    ``$``/`,` stripped strings. ``bool`` is deliberately rejected (``True`` is
    not ``1`` for quotas). This is the pre-refactor ``number``/``numeric``
    helper used for price fields.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().lower()
    if text == "free":
        return 0.0

    text = text.replace("$", "").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def parse_num(
    value: Any,
    *,
    suffixes: dict[str, float] | None = None,
) -> int | float | None:
    """Parse a human number like ``"1.5M"`` / ``"300"`` into int/float or None.

    Matches the pre-refactor ``parse_num`` (poolside/orcarouter/siliconflow/
    sensenova) and ``num`` (zai) helpers: a single signed number followed by an
    optional ``[kKmMbB]`` suffix. Returns an int when the result is integral.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value

    text = str(value).strip().replace(",", "")
    if not text:
        return None

    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kKmMbB])?", text)
    if not m:
        return None

    scale = (suffixes or {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}).get(
        (m.group(2) or "").lower(), 1
    )
    val = float(m.group(1)) * scale
    return int(val) if val.is_integer() else val


def first(obj: dict[str, Any], names: tuple[str, ...]) -> Any:
    """Return the first present value whose (case-insensitive) key is in names.

    Case-insensitive so both ``requestsPerMinute`` and ``requests_per_minute``
    match ``"requests_per_minute"`` in the names tuple.
    """
    wanted = {name.lower() for name in names}
    for key, value in obj.items():
        if str(key).lower() in wanted:
            return value
    return None
