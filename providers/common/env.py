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
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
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


# Catalog updaters use a single conventional key, while the gateway's
# deployment config uses numbered credential slots. Resolve a representative
# configured slot only for discovery; do not change the original .env or
# the serving deployment's credential identities.
def refresh_credentials(environment: dict[str, str]) -> dict[str, str]:
    result = dict(environment)
    aliases = {
        "AGNES_API_KEY": "AGNES_KEY_",
        "GEMINI_API_KEY": "GEMINI_KEY_",
        "GROQ_API_KEY": "GROQ_KEY_",
        "KILO_API_KEY": "KILO_KEY_",
        "MISTRAL_API_KEY": "MISTRAL_KEY_",
        "OPENROUTER_API_KEY": "OPENROUTER_KEY_",
        "OPENXLAB_INTERN_API_KEY": "OPENXLAB_INTERN_KEY_",
        "ORCAROUTER_API_KEY": "ORCAROUTER_KEY_",
        "POOLSIDE_API_KEY": "POOLSIDE_KEY_",
        "REQUESTY_API_KEY": "REQUESTY_KEY_",
        "SENSENOVA_API_KEY": "SENSENOVA_KEY_",
        "SILICONFLOW_API_KEY": "SILICONFLOW_KEY_",
        "ZAI_API_KEY": "ZAI_KEY_",
        "OPENCODE_ZEN_API_KEY": "ZEN_KEY_",
    }

    def slots(prefix):
        return sorted(
            (int(k[len(prefix):]), v) for k, v in result.items()
            if k.startswith(prefix) and k[len(prefix):].isdigit() and v
        )

    if not result.get("GEMINI_API_KEY") and result.get("GOOGLE_API_KEY"):
        result["GEMINI_API_KEY"] = result["GOOGLE_API_KEY"]
    for target, prefix in aliases.items():
        if not result.get(target):
            candidates = slots(prefix)
            if candidates:
                result[target] = candidates[0][1]

    # Cloudflare tokens are account-affine: select the matching account and
    # token together, never combine a numbered token with an unrelated ID.
    if not result.get("CLOUDFLARE_ACCOUNT_ID") and result.get("CF_ACCOUNT_ID"):
        result["CLOUDFLARE_ACCOUNT_ID"] = result["CF_ACCOUNT_ID"]
    if not result.get("CLOUDFLARE_API_TOKEN"):
        explicit = result.get("CLOUDFLARE_API_KEY") or result.get("CF_API_TOKEN")
        if explicit:
            result["CLOUDFLARE_API_TOKEN"] = explicit
        else:
            for slot, token in slots("CLOUDFLARE_KEY_"):
                account = result.get(f"CLOUDFLARE_ACCOUNT_ID_{slot}")
                if account:
                    result["CLOUDFLARE_ACCOUNT_ID"] = account
                    result["CLOUDFLARE_API_TOKEN"] = token
                    break
    return result
