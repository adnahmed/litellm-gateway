"""Shared infrastructure for the provider updater scripts.

Every ``update_*.py`` used to re-implement the same HTTP/JSON/parse/YAML/
Playwright helpers inline (17 copies of ~30 identical functions). This package
centralizes that repeated infrastructure while keeping provider-specific
parsing in each provider's own ``update_*.py``.

Modules
-------
fs         : UTC timestamps + atomic JSON read/write
http       : urllib wrapper (bearer auth, header capture, HTTP/URLError -> RuntimeError)
parse      : dict/list walking, human-number parsing, first-key lookup
html       : tag/source stripping + HTML table extraction
yaml       : LiteLLM fragment helpers
playwright : persistent-profile browser + network capture helpers
probe      : one-request inference probe for rate/quota response headers
env        : ~/.applypilot/.env loader (also used by refresh_all.py)
"""
from __future__ import annotations

from . import fs, http, parse, html, yaml, playwright, probe, env, contracts  # noqa: F401

__all__ = ["fs", "http", "parse", "html", "yaml", "playwright", "probe", "env", "contracts"]

# Import convention for the provider scripts
# ------------------------------------------
# Each ``update_*.py`` sits one level under ``docs/providers/`` (a sibling of
# ``common/``) and is run with cwd set to its own directory (by refresh_all.py)
# or anywhere (standalone per the README). So no provider script can rely on the
# import path varying with cwd. Before ``import common``, each script inserts
# its own parent dir (``docs/providers/``) at the front of ``sys.path``:
#
#   sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
#   from common import fs, http, parse, ...
#
# That makes ``common`` importable regardless of how or where the script runs.
