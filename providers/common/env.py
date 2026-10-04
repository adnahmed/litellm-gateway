"""~/.applypilot/.env loader (used by refresh_all.py and the updaters).

This is the ``load_env`` helper that refresh_all.py inlines. Moved here so the
orchestrator and any other tool share one implementation.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_env(path: Path) -> dict[str, str]:
    """Parse a dotenv-style file into a ``{name: value}`` dict.

    Supports ``export NAME=value`` lines, ``NAME=value``, quoted values, and
    ``#`` comments. Non-existent files return ``{}``. This is the pre-refactor
    ``load_env`` from refresh_all.py moved verbatim.
    """
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1]
        out[k.strip()] = v
    return out


def merged_env(loaded: dict[str, str]) -> dict[str, str]:
    """Merge parsed env values into ``os.environ`` without overriding the shell.

    In-shell exports win over the loaded file, matching refresh_all.py's
    ``merged_env``.
    """
    m = dict(os.environ)
    for k, v in loaded.items():
        m.setdefault(k, v)
    return m
