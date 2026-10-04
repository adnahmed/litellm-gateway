from __future__ import annotations

import time
from enum import Enum
from typing import Any

DEFAULT_VERIFICATION_TTL = int(3600 * 24)  # 24h
DEFAULT_EXPIRES_AFTER = int(3600 * 24)     # record considered stale past this age

# Backward-compat: callers still write/read the legacy string states.
_LEGACY_STATES: dict[str, "WorkerState"] = {}


class WorkerState(str, Enum):
    """Lifecycle states of an egress worker (the registry's unit of record).

    The lifecycle is deliberately distinct from the *candidate* pool: a candidate only
    becomes a ``Worker`` once a controller has materialized it (tunnel + proxy) and the
    broker has observed it here. The five states:

    AVAILABLE     -- healthy, exit verified, within TTL, currently unowned -> leaseable.
    LEASED        -- held by one credential (broker reserved worker/exit ownership).
    DRAINING      -- one suspicious probe/failure; not leased but not destroyed.
    QUARANTINED   -- repeated failures or filtered; unavailable until quarantine_until.
    DEAD          -- terminal; controller must replace it with a fresh candidate.
    """

    AVAILABLE = "available"
    LEASED = "leased"
    DRAINING = "draining"
    QUARANTINED = "quarantined"
    DEAD = "dead"

    def __new__(cls, value: str) -> "WorkerState":
        obj = str.__new__(cls)
        obj._value_ = value
        return obj

    @classmethod
    def parse(cls, raw: str | None) -> WorkerState:
        value = (raw or "available").strip().lower()
        if value in _LEGACY_STATES:
            return _LEGACY_STATES[value]
        for member in cls:
            if member.value == value:
                return member
        return cls.AVAILABLE

    @classmethod
    def from_record(cls, record: dict[str, str]) -> WorkerState:
        return cls.parse(record.get("state"))

    def is_leaseable(self, record: dict[str, str], now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if self is not WorkerState.AVAILABLE:
            return False
        if not _truthy(record.get("exit_verified")):
            return False
        if not record.get("exit_ip"):
            return False
        if _expired(record, now):
            return False
        quarantine = _float(record.get("quarantine_until"), 0.0)
        if quarantine and now < quarantine:
            return False
        return True


_LEGACY_STATES.update(
    {
        "active": WorkerState.AVAILABLE,
        "quarantined": WorkerState.QUARANTINED,
        "draining": WorkerState.DRAINING,
    }
)


def _truthy(value: str | None) -> bool:
    return (value or "").lower() in {"1", "true", "yes", "on"}


def _float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _expired(record: dict[str, str], now: float) -> bool:
    """True when the worker record should no longer be trusted for allocation.

    Covers both an explicit ``expires_at`` (set by the controller) and a
    ``verification_ttl`` beyond ``verified_at`` (stale verified exits must be re-verified
    instead of leased forever from stale Redis state).
    """
    expires_at = _float(record.get("expires_at"), 0.0)
    if expires_at and now > expires_at:
        return True
    verified_at = _float(record.get("verified_at"), 0.0)
    ttl = _float(record.get("verification_ttl"), float(DEFAULT_VERIFICATION_TTL))
    if verified_at and ttl and (now - verified_at) > ttl:
        return True
    return False


def leaseable(record: dict[str, str], now: float | None = None) -> bool:
    """Backend-agnostic availability gate used by the broker on the hot path.

    The broker must only allocate a worker that is:
      - AVAILABLE (healthy, not leased, not quarantined/draining/dead)
      - exit_verified (a real public exit was confirmed)
      - within its verification TTL / not expired (evidence is fresh)
      - not under a quarantine ban.
    """
    return WorkerState.from_record(record).is_leaseable(record, now=now)


def lifecycle_meta() -> list[str]:
    return [
        "backend",
        "verified_at",
        "verification_ttl",
        "expires_at",
        "quarantine_until",
        "generation",
    ]


def default_record_meta(
    *,
    backend: str | None = None,
    verified_at: float | None = None,
    verification_ttl: int | None = None,
    expires_at: float | None = None,
    quarantine_until: float | None = None,
    generation: int = 0,
) -> dict[str, Any]:
    now = time.time()
    return {
        "backend": backend or "",
        "verified_at": f"{now:.6f}" if verified_at is None and backend else (f"{verified_at:.6f}" if verified_at is not None else "0"),
        "verification_ttl": str(verification_ttl or DEFAULT_VERIFICATION_TTL),
        "expires_at": f"{expires_at:.6f}" if expires_at is not None else "0",
        "quarantine_until": f"{quarantine_until:.6f}" if quarantine_until is not None else "0",
        "generation": str(generation),
    }
