"""Gateway-owned OpenCode session identity, persistent per actual credential.

Redis SET NX converges concurrent workers on one random ID. No request, error,
quota reset, alias change, or caller-supplied header rotates this identity.
Credential replacement or deliberate namespace/store reset can change it.
Durability follows the configured Redis persistence; no session TTL is installed.
No provider secrets or session IDs are logged.
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import time
from typing import Any

SESSION_RE = re.compile(r"ses_[A-Za-z0-9]{26}\Z")
_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_last_timestamp = 0
_counter = 0


def _new_session() -> str:
    """OpenCode's SessionID.descending(): ses_ + 12 inverted-time hex + 14 random base62."""
    global _last_timestamp, _counter
    timestamp = int(time.time() * 1000)
    if timestamp != _last_timestamp:
        _last_timestamp = timestamp
        _counter = 0
    _counter += 1
    value = ~(timestamp * 0x1000 + _counter)
    time_part = "".join(f"{(value >> (40 - 8 * index)) & 0xFF:02x}" for index in range(6))
    random_part = "".join(_CHARS[byte % 62] for byte in secrets.token_bytes(14))
    return "ses_" + time_part + random_part


def _secret(value: Any) -> str:
    if hasattr(value, "get_secret_value"):
        value = value.get_secret_value()
    if not isinstance(value, str):
        return ""
    if value.startswith("os.environ/"):
        return os.getenv(value.split("/", 1)[1], "")
    return value


class CredentialSessions:
    def __init__(self, redis: Any, prefix: str):
        self.redis = redis
        self.prefix = prefix
        self._cache: dict[str, str] = {}

    async def for_deployment(self, data: dict[str, Any], credential_slot: str) -> str:
        # Prefer the configured, selected slot to client-controlled metadata.
        key = os.getenv(credential_slot, "") if credential_slot != "unknown" else ""
        if not key:
            llp = data.get("litellm_params") or {}
            key = _secret(data.get("api_key")) or _secret(llp.get("api_key"))
        if not key or key.startswith("os.environ/"):
            raise ValueError("OpenCode deployment has no resolved credential")
        fingerprint = hashlib.sha256(b"applypilot:opencode-session:v1\0" + key.encode()).hexdigest()
        cached = self._cache.get(fingerprint)
        if cached:
            return cached
        redis_key = self.prefix + ":" + fingerprint
        # No TTL: quota resets and restarts must not rotate the session.
        candidate = _new_session()
        await self.redis.set(redis_key, candidate, nx=True)
        session = await self.redis.get(redis_key)
        if isinstance(session, bytes):
            session = session.decode("ascii")
        if not isinstance(session, str) or not SESSION_RE.fullmatch(session):
            raise ValueError("Stored OpenCode session is invalid; deliberate operator repair is required")
        self._cache[fingerprint] = session
        return session
