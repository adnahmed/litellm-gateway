"""Cloudflare Workers AI account-safe URL binding (never handles token values)."""
from __future__ import annotations

import os
import re
from urllib.parse import urlsplit

_ACCOUNT = re.compile(r"[a-fA-F0-9]{32}\Z")
_BASE = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"


def _account(value: str | None, label: str) -> str | None:
    if not value:
        return None
    if not _ACCOUNT.fullmatch(value):
        raise ValueError(f"{label} must be the 32-character Cloudflare Account ID")
    return value.lower()


def account_from_base(value: str, label: str) -> str:
    url = urlsplit(value.strip().rstrip("/"))
    match = re.fullmatch(r"/client/v4/accounts/([a-fA-F0-9]{32})/ai/v1", url.path)
    if (url.scheme != "https" or url.netloc != "api.cloudflare.com" or
            url.username or url.password or url.query or url.fragment or not match):
        raise ValueError(f"{label} must be the official Cloudflare Workers AI /accounts/ACCOUNT_ID/ai/v1 URL")
    return match.group(1).lower()


def base_for_slot(slot: int, env: dict[str, str] | None = None) -> str | None:
    """Resolve a slot URL; reject ambiguous account mismatches, never guess IDs."""
    if slot not in range(1, 8):
        raise ValueError("Cloudflare slot must be in 1..7")
    env = os.environ if env is None else env
    account_slot = _account(env.get(f"CLOUDFLARE_ACCOUNT_ID_{slot}"),
                            f"CLOUDFLARE_ACCOUNT_ID_{slot}")
    base_slot = env.get(f"CLOUDFLARE_WORKERS_AI_OPENAI_BASE_{slot}") or None
    if base_slot:
        actual = account_from_base(base_slot, f"CLOUDFLARE_WORKERS_AI_OPENAI_BASE_{slot}")
        if account_slot and actual != account_slot:
            raise ValueError(f"Cloudflare slot {slot}: account ID conflicts with its endpoint")
        return _BASE.format(account=actual)
    if account_slot:
        return _BASE.format(account=account_slot)
    account_global = _account(env.get("CLOUDFLARE_ACCOUNT_ID"), "CLOUDFLARE_ACCOUNT_ID")
    base_global = env.get("CLOUDFLARE_WORKERS_AI_OPENAI_BASE") or None
    if base_global:
        actual = account_from_base(base_global, "CLOUDFLARE_WORKERS_AI_OPENAI_BASE")
        if account_global and actual != account_global:
            raise ValueError("Cloudflare shared account ID conflicts with its endpoint")
        return _BASE.format(account=actual)
    if account_global:
        return _BASE.format(account=account_global)
    return None


def configure_cloudflare_bases() -> None:
    """Set per-slot env refs before router loads, preserving single-account users."""
    for slot in range(1, 8):
        name = f"CLOUDFLARE_WORKERS_AI_OPENAI_BASE_{slot}"
        # An empty slot must not block valid slots because the shared default
        # still contains the .env.example placeholder. It has no bearer token.
        if not (os.getenv(f"CLOUDFLARE_KEY_{slot}") or
                os.getenv(f"CLOUDFLARE_ACCOUNT_ID_{slot}") or os.getenv(name)):
            os.environ[name] = ""
            continue
        base = base_for_slot(slot)
        if base:
            os.environ[name] = base
        elif os.getenv(f"CLOUDFLARE_KEY_{slot}"):
            raise ValueError(
                f"Cloudflare credential slot {slot} is configured without an Account ID / Workers AI URL"
            )
        else:
            # Preserve pre-existing empty/unconfigured slots; no credentials are
            # created and requests on them are never authenticated by this helper.
            os.environ.setdefault(name, "")


def migrate_cloudflare_base_aliases(config: dict) -> bool:
    """Update saved immutable revisions without changing credentials or IDs."""
    changed = False
    for row in config.get("model_list", []):
        info = row.get("model_info") or {}
        if info.get("provider") != "cloudflare":
            continue
        match = re.fullmatch(r"CLOUDFLARE_KEY_([1-7])", str(info.get("credential_slot") or ""))
        if match is None:
            continue
        params = row.get("litellm_params") or {}
        desired = "os.environ/CLOUDFLARE_WORKERS_AI_OPENAI_BASE_" + match.group(1)
        if params.get("api_base") != desired:
            params["api_base"] = desired
            changed = True
    return changed
