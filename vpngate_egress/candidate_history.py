"""Persistent per-candidate learning: success/failure counts, verified exit, bans.

A JSON sidecar (not a DB) keyed by ``(source, endpoint)`` records what we've seen each
candidate do across runs. It lets the pool:
  * stop re-offering junk (``failures >= N -> ban for a while``),
  * promote dependable candidates (``success_count >= N`` -> reputation boost),
  * remember the verified exit IP so dupes can be avoided before re-probing.

The file is append/snapshot style and never fails the pool -- worst case it's empty.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
import threading
import time
from pathlib import Path

BAN_AFTER_FAILURES = 3
BAN_DURATION_SECONDS = 6 * 3600  # 6h
PROMOTE_AFTER_SUCCESSES = 10


def _key(source: str, endpoint: str) -> str:
    return f"{source}|{endpoint}"


class CandidateHistory:
    """Thread-safe, load-once JSON store. Defaults to an in-memory-only store when no
    path is given (useful for tests / read-only runs)."""

    def __init__(self, path: Path | str | None = None, *,
                 ban_after_failures: int = BAN_AFTER_FAILURES,
                 ban_duration_seconds: float = BAN_DURATION_SECONDS,
                 promote_after_successes: int = PROMOTE_AFTER_SUCCESSES) -> None:
        self._path = Path(path) if path else None
        self._ban_after = ban_after_failures
        self._ban_seconds = ban_duration_seconds
        self._promote_after = promote_after_successes
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        self._batch_depth = 0
        self._dirty = False
        if self._path is not None:
            self._load()

    def _load(self) -> None:
        try:
            if self._path.exists():
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
        except Exception:
            self._data = {}

    def _save(self) -> None:
        # record_* already holds _lock. One pass can change hundreds of records;
        # serializing the entire history after EVERY result stalls the event loop.
        if self._batch_depth:
            self._dirty = True
            return
        self._save_now()

    @contextmanager
    def batch(self):
        """Persist once on exit, including cancellation/error; nesting is supported."""
        with self._lock:
            self._batch_depth += 1
        try:
            yield self
        finally:
            with self._lock:
                self._batch_depth -= 1
                if self._batch_depth == 0 and self._dirty:
                    self._dirty = False
                    self._save_now()

    def _save_now(self) -> None:
        if self._path is None:
            return
        try:
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8"
            )
            tmp.replace(self._path)
        except Exception:
            pass

    # --- accessors ---------------------------------------------------------

    def get(self, source: str, endpoint: str) -> dict:
        with self._lock:
            return dict(self._data.get(_key(source, endpoint), {}))

    def record_success(self, source: str, endpoint: str, *,
                       exit_ip: str | None = None, latency_ms: float | None = None) -> None:
        with self._lock:
            rec = self._data.setdefault(_key(source, endpoint), {})
            rec["success_count"] = int(rec.get("success_count", 0)) + 1
            rec.setdefault("failure_count", 0)
            rec["consecutive_failures"] = 0
            rec["last_success_at"] = time.time()
            if exit_ip:
                rec["verified_exit_ip"] = exit_ip
            if latency_ms is not None:
                rec["latency"] = latency_ms
            rec.pop("ban_until", None)
            rec.pop("ban_reason", None)
            self._save()

    def record_failure(self, source: str, endpoint: str, *, reason: str = "") -> None:
        with self._lock:
            rec = self._data.setdefault(_key(source, endpoint), {})
            rec["failure_count"] = int(rec.get("failure_count", 0)) + 1
            rec.setdefault("success_count", 0)
            consecutive = int(rec.get("consecutive_failures", 0)) + 1
            rec["consecutive_failures"] = consecutive
            rec["last_failure_at"] = time.time()
            if consecutive >= self._ban_after:
                rec["ban_until"] = time.time() + self._ban_seconds
                rec["ban_reason"] = reason or f"{consecutive} consecutive failures"
                # Stand down the consecutive counter but keep the cumulative tally for
                # reputation; otherwise a single good run un-bans history instantly.
                rec["consecutive_failures"] = 0
            self._save()

    def is_banned(self, source: str, endpoint: str) -> bool:
        with self._lock:
            rec = self._data.get(_key(source, endpoint))
        if not rec:
            return False
        until = rec.get("ban_until")
        if not until:
            return False
        return time.time() < float(until)

    def reputation(self, source: str, endpoint: str) -> float:
        """A 0..1 reliability estimate from history; 0.5 default for unknown."""
        with self._lock:
            rec = self._data.get(_key(source, endpoint))
        if not rec:
            return 0.5
        success = int(rec.get("success_count", 0))
        failure = int(rec.get("failure_count", 0))
        total = success + failure
        if total == 0:
            return 0.5
        return success / total

    def is_promoted(self, source: str, endpoint: str) -> bool:
        rec = self.get(source, endpoint)
        return int(rec.get("success_count", 0)) >= self._promote_after

    def verified_exit_ip(self, source: str, endpoint: str) -> str | None:
        rec = self.get(source, endpoint)
        return rec.get("verified_exit_ip")

    def snapshot(self) -> dict:
        with self._lock:
            return {k: dict(v) for k, v in self._data.items()}
