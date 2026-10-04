"""Filesystem + timestamp helpers shared by every provider updater.

Every ``update_*.py`` inlined these (some as ``now_utc``, some as ``now``,
some as ``load``/``save``, some as ``load_json``/``save_json``). They are all
the same logic; this module is the single source of truth.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any


def now_utc() -> str:
    """Current UTC time as an ISO-8601 string (second precision), UTC-aware.

    This is what the legacy ``now_utc``, ``now`` and ``utc_now`` helpers all
    produced. Stored in committed JSON as ``last_refresh_utc`` etc.
    """
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def today_iso() -> str:
    """Today's UTC calendar date as ``YYYY-MM-DD`` (for ``verified_on``)."""
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file; return {} when it is absent or unreadable.

    Mirrors the pre-refactor behavior: a missing file returns an empty dict and
    a corrupt file raises (callers generally want to know about corruption).
    """
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write a JSON file (tmp file + replace) as UTF-8, 2-space.

    ``path.parent`` is created if needed. Mirrors the pre-refactor ``save_json`` /
    ``save`` / ``save_json`` helpers which all used the temp-then-replace trick
    so a failed run never leaves a half-written JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
