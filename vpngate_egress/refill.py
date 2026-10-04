"""Deficit-driven refill, without repeatedly downloading unchanged feeds.

This cache contains CANDIDATES, never health evidence. A cache hit cannot renew a
worker's verification timestamp or grant a lease. Existing backend targets stay intact.
"""
from __future__ import annotations

import os
import time
from typing import Any, Awaitable, Callable


class DiscoveryCache:
    def __init__(self, *, ttl: float | None = None, max_stale: float | None = None) -> None:
        self.ttl = max(1.0, float(ttl if ttl is not None else os.getenv("EGRESS_FEED_REFRESH_SECONDS", "300")))
        self.max_stale = max(self.ttl, float(max_stale if max_stale is not None else os.getenv("EGRESS_FEED_MAX_STALE_SECONDS", "3600")))
        self.value: Any = None
        self.report: dict = {}
        self.loaded_at = 0.0
        self.attempted_at: float | None = None
        self.cache_hit = False
        self.last_error = ""
        self.retry_seconds = max(1.0, float(os.getenv("EGRESS_FEED_RETRY_SECONDS", "10")))
        self.next_attempt_at = 0.0

    async def get(self, fetch: Callable[[dict], Awaitable[Any]]) -> tuple[Any, dict]:
        now = time.monotonic()
        if self.value is not None and self.attempted_at is not None and now < self.next_attempt_at and (not self.value or now-self.loaded_at <= self.max_stale):
            self.cache_hit = True
            return self.value if self.value is not None else [], self.report
        self.cache_hit = False
        self.attempted_at = now
        self.next_attempt_at = now + min(self.ttl, self.retry_seconds)
        report: dict = {}
        try:
            value = await fetch(report)
        except Exception as exc:
            self.last_error = type(exc).__name__
            if self.value and now-self.loaded_at <= self.max_stale:
                self.cache_hit = True
                return self.value, self.report
            self.value = None
            raise
        if value:
            self.value, self.report, self.loaded_at = value, report, time.monotonic()
            failed = any(row.get("fetch_failed") or row.get("error_type") or not row.get("candidates") for row in report.values() if isinstance(row,dict))
            self.last_error = "partial_feed_refresh" if failed else ""
            self.next_attempt_at = time.monotonic() + (min(self.ttl, self.retry_seconds) if failed else self.ttl)
        elif self.value and now-self.loaded_at <= self.max_stale:
            self.cache_hit = True
            self.last_error = "empty_refresh_retained_candidates"
        else:
            self.value, self.report = value, report
            self.last_error = "empty_feed"
        return self.value, self.report

    def describe(self) -> dict:
        return {"cache_hit": self.cache_hit, "refresh_seconds": self.ttl,
                "candidate_age_seconds": round(max(0, time.monotonic()-self.loaded_at), 1) if self.loaded_at else None,
                "last_error_type": self.last_error, "retry_seconds": self.retry_seconds,
                "next_fetch_in_seconds": round(max(0, self.next_attempt_at-time.monotonic()), 1)}


def refill_delay(fresh: int, target: int, poll_interval: float, *, errors: int = 0) -> float:
    """Do not sleep 5 minutes when short; dispatch mode is controlled separately.

    Errors exponentially back off so broken configuration cannot busy-loop.
    A controller at its target retains the operator's normal poll interval.
    """
    normal = max(1.0, poll_interval)
    refill = max(1.0, float(os.getenv("EGRESS_REFILL_SECONDS", "5")))
    if fresh >= target and not errors:
        return normal
    return min(normal, refill * 2 ** min(max(0, errors), 6))
