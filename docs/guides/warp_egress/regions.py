"""Positive Gemini region admission using fresh observations through each proxy.

Feed country labels, WARP colo, and proxy server locations are NOT exit evidence.
Unknown/stale/mismatched countries fail closed for Gemini, not for other providers.
Geo reflectors do not receive provider keys or inference requests. IP geolocation is
an observation, not a guarantee of Google's own destination-specific classification.
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import os
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from vpngate_egress.verification import error_kind, _verified_tls_context
from vpngate_egress.parallelism import concurrency_gate, concurrency_limit, read_concurrency, unbounded, http_limits, request_slot, probe_lane, bounded_map, bounded_int, parallelism_status

import httpx

COUNTRY_TTL = max(120, min(3600, int(os.getenv("GEMINI_EGRESS_COUNTRY_TTL_SECONDS", "600"))))
NEGATIVE_RECHECK = 120
REFLECTORS = (
    ("ifconfig", "https://ifconfig.co/json", "country_iso"),
    ("myip", "https://api.myip.com/", "cc"),
    ("ipwhois", "https://ipwho.is/", "country_code"),
)
COUNTRY_QUORUM = 2  # Never admit single-source geography.
GEO_TIMEOUT = 12.0
MAX_GEO_BODY = 16384



@lru_cache(maxsize=1)
def gemini_countries() -> frozenset[str]:
    path = Path(os.getenv("GEMINI_REGION_POLICY_FILE") or Path(__file__).with_name("gemini_regions.json"))
    policy = json.loads(path.read_text(encoding="utf-8"))
    rows = policy.get("countries")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Gemini region policy is missing its positive country list")
    values = [r.get("code") if isinstance(r, dict) else None for r in rows]
    if any(not isinstance(c, str) or re.fullmatch(r"[A-Z]{2}", c) is None for c in values):
        raise ValueError("Gemini region policy has an invalid country code")
    return frozenset(values)


def is_gemini_request(data: dict[str, Any], slot: str | None = None) -> bool:
    if slot and slot.startswith("GEMINI_"):
        return True
    llp = data.get("litellm_params") or {}
    for container in (data, llp):
        if not isinstance(container, dict):
            continue
        if str(container.get("model", "")).startswith("gemini/") or container.get("custom_llm_provider") == "gemini":
            return True
        for info in (container.get("model_info"), container.get("metadata")):
            if isinstance(info, dict) and (info.get("provider") == "gemini" or info.get("quota_provider") == "gemini"):
                return True
    return False


def region_eligible(worker: Any, countries: frozenset[str] | set[str], now: float | None = None) -> bool:
    now = time.time() if now is None else now
    stamp = getattr(worker, "country_verified_at", 0.0)
    return bool(worker and worker.exit_verified and worker.exit_ip
                and getattr(worker, "country_code", "") in countries
                and getattr(worker, "country_exit_ip", None) == worker.exit_ip
                and stamp > 0 and 0 <= now - stamp <= COUNTRY_TTL)


def denied_exit_key(prefix: str, exit_ip: str) -> str:
    return prefix + ":gemini_region_denied:" + hashlib.sha256(exit_ip.encode()).hexdigest()


def country_reflectors() -> tuple[tuple[str, str, str], ...]:
    """Validate distinct HTTPS authorities; aliases must not cast extra votes."""
    hosts: set[str] = set()
    names: set[str] = set()
    rows = []
    for source, url, field in REFLECTORS:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                or parsed.password or parsed.fragment or not field
                or source in names or parsed.hostname in hosts):
            raise ValueError("invalid_or_duplicate_country_reflector")
        hosts.add(parsed.hostname)
        names.add(source)
        rows.append((source, url, field))
    if len(rows) < COUNTRY_QUORUM:
        raise ValueError("country_reflector_quorum_unavailable")
    return tuple(rows)


async def probe_country(proxy_url: str, expected_ip: str, *, timeout: float = GEO_TIMEOUT,
                        blocked_sources: set[str] | None = None) -> dict[str, Any]:
    """Two HTTPS authorities must agree on country AND the expected public IP.

    A third authority provides outage tolerance, not a deciding vote: any observed
    IP mismatch or country disagreement vetoes admission even with two positives.
    Responses are bounded and redacted. No API keys, provider requests or direct
    fallback. This function is read-only; the controller owns cache/backoff writes.
    """
    if not 0 < timeout <= 60:
        raise ValueError("country_timeout_must_be_in_0_to_60_seconds")
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    cancelled = 0
    early_quorum = False
    base = {"country_code": "", "country_exit_ip": "", "country_verified_at": 0,
            "country_source": "unverified"}

    def finish(**fields: Any) -> dict[str, Any]:
        checked = time.time()
        return {**base, "country_checked_at": checked, "quorum": COUNTRY_QUORUM,
                "reflectors": rows, "latency_ms": round((time.monotonic()-started)*1000, 1),
                "pending_requests_cancelled": cancelled, "early_quorum": early_quorum,
                **fields}

    try:
        expected = ipaddress.ip_address(expected_ip)
        if not expected.is_global:
            return finish(error="expected_ip_not_public")
        reflectors = country_reflectors()
    except (ValueError, TypeError) as exc:
        return finish(error="invalid_country_probe_configuration", error_type=type(exc).__name__)

    deadline_error = None
    allow_early_quorum = os.getenv("GEMINI_EGRESS_EARLY_QUORUM", "true").lower() in {"1", "true", "yes", "on"}
    try:
        async with asyncio.timeout(timeout + 1):
            async with httpx.AsyncClient(proxy=proxy_url, timeout=timeout, trust_env=False,
                                         follow_redirects=False, verify=_verified_tls_context(),
                                         limits=http_limits(3, 0),
                                         headers={"Accept": "application/json", "User-Agent": "applypilot-egress/5.0"}) as client:
                async def fetch(source: str, url: str, country_field: str) -> dict[str, Any]:
                    begin = time.monotonic()
                    row: dict[str, Any] = {"source": source, "host": urlsplit(url).hostname,
                                           "ok": False, "error_type": None}
                    if source in (blocked_sources or set()):
                        return {**row, "error_type": "reflector_backoff", "elapsed_ms": 0}
                    try:
                        async with asyncio.timeout(timeout):
                            async with client.stream("GET", url) as response:
                                row["status"] = response.status_code
                                if response.status_code == 429:
                                    # Missing/unparseable Retry-After: back off a full day;
                                    # never try a different exit to evade this response.
                                    from email.utils import parsedate_to_datetime
                                    raw = response.headers.get("retry-after", "")
                                    try:
                                        retry = float(raw)
                                    except ValueError:
                                        try:
                                            retry = parsedate_to_datetime(raw).timestamp() - time.time()
                                        except (ValueError, TypeError, OverflowError):
                                            retry = 86400.0
                                    if not math.isfinite(retry):
                                        retry = 86400.0
                                    row["retry_after_seconds"] = max(120, min(604800, int(retry)))
                                response.raise_for_status()
                                body = bytearray()
                                async for chunk in response.aiter_bytes():
                                    if len(body) + len(chunk) > MAX_GEO_BODY:
                                        row["error_type"] = "body_too_large"
                                        return row
                                    body.extend(chunk)
                            record = json.loads(body)
                            if not isinstance(record, dict):
                                row["error_type"] = "invalid_json_shape"
                                return row
                            if record.get("success") is False or record.get("error"):
                                row["error_type"] = "reflector_api_error"
                                return row
                            ip = ipaddress.ip_address(str(record.get("ip", "")))
                            row["observed_ip"] = str(ip)
                            if ip != expected or not ip.is_global:
                                row["error_type"] = "ip_mismatch"
                                return row
                            code = str(record.get(country_field, "")).upper()
                            if re.fullmatch(r"[A-Z]{2}", code) is None or code in {"XX", "ZZ"}:
                                row["error_type"] = "missing_or_unknown_country"
                                return row
                            row.update(ok=True, country_code=code)
                    except json.JSONDecodeError:
                        row["error_type"] = "invalid_json"
                    except Exception as exc:
                        row["error_type"] = error_kind(exc)
                    finally:
                        row["elapsed_ms"] = round((time.monotonic()-begin)*1000, 1)
                    return row
                # Append on completion so a deadline preserves already collected evidence.
                async def collect(item: tuple[str, str, str]) -> None:
                    with probe_lane("country"):
                        async with request_slot():
                            rows.append(await fetch(*item))
                pending = {asyncio.create_task(collect(item)) for item in reflectors}
                try:
                    while pending:
                        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                        for task in done:
                            task.result()
                        codes = {row["country_code"] for row in rows if row.get("ok")}
                        if any(row.get("error_type") == "ip_mismatch" for row in rows) or len(codes) > 1:
                            break
                        if allow_early_quorum and sum(bool(row.get("ok")) for row in rows) >= COUNTRY_QUORUM and len(codes) == 1:
                            early_quorum = bool(pending)
                            break
                finally:
                    cancelled = sum(not task.done() for task in pending)
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
    except Exception as exc:
        deadline_error = error_kind(exc)

    codes = {row["country_code"] for row in rows if row.get("ok")}
    if any(row.get("error_type") == "ip_mismatch" for row in rows) or len(codes) > 1:
        return finish(country_source="conflicting_exit_evidence", error="conflicting_exit_evidence")
    positive = [row for row in rows if row.get("ok")]
    if len(positive) >= COUNTRY_QUORUM and len(codes) == 1 and not deadline_error:
        checked = time.time()
        return finish(country_code=codes.pop(), country_exit_ip=str(expected),
                      country_verified_at=checked, error=None,
                      country_source="+".join(sorted(row["source"] for row in positive)))
    return finish(error="country_probe_setup_or_deadline" if deadline_error else "country_quorum_not_reached",
                  error_type=deadline_error, preserve_previous=True, observed_country=next(iter(codes), ""))


# Never attach country evidence to a worker which changed proxy/exit during the probe.
_STORE_COUNTRY = """
if redis.call('hget', KEYS[1], 'exit_ip') ~= ARGV[1] or
   redis.call('hget', KEYS[1], 'proxy_url') ~= ARGV[2] or
   redis.call('hget', KEYS[1], 'exit_verified') ~= '1' then return 0 end
if tonumber(redis.call('hget', KEYS[1], 'country_checked_at') or '0') > tonumber(ARGV[6]) then return 0 end
redis.call('hset', KEYS[1], 'country_code', ARGV[3], 'country_exit_ip', ARGV[4],
 'country_verified_at', ARGV[5], 'country_checked_at', ARGV[6], 'country_source', ARGV[7],
 'country_probe_details', ARGV[8])
return 1
"""


def _geo_backoff_key(state: Any, ip: str, source: str) -> str:
    return state.prefix + ":geo_backoff:" + hashlib.sha256((ip + ":" + source).encode()).hexdigest()


async def refresh_country_evidence(state: Any, *, diagnostics: dict[str, Any] | None = None) -> dict[str, int]:
    """Enrich fresh exits and report every stage, including individual task errors.

    The caller may receive a completed scan with no eligible exits. Liveness must
    not be confused with successful country probes or stored evidence.
    """
    from .state import _is_available, _stale_exit
    now = time.time()
    workers = [w for w in await state.workers()
               if _is_available(w) and w.exit_verified and w.exit_ip and not _stale_exit(w, now)]
    concurrency = read_concurrency("GEMINI_EGRESS_GEO_CONCURRENCY", 16)
    sem = concurrency_gate(concurrency)
    counters: Counter[str] = Counter({"fresh_workers": len(workers), "due": 0, "attempted": 0,
        "throttled": 0, "stored": 0, "store_race_skipped": 0, "verified": 0,
        "preserved": 0, "unverified": 0, "conflicting": 0, "task_errors": 0})
    source_errors: Counter[str] = Counter()
    task_errors: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    seen: set[str] = set()

    async def refresh(worker: Any) -> None:
        async with sem:
            cooldown = state.prefix + ":country_probe:" + hashlib.sha256(worker.exit_ip.encode()).hexdigest()
            if not await state.redis.set(cooldown, "1", nx=True, ex=NEGATIVE_RECHECK):
                counters["throttled"] += 1
                return
            counters["attempted"] += 1
            blocked = {source for source, _, _ in country_reflectors()
                       if await state.redis.get(_geo_backoff_key(state, worker.exit_ip, source))}
            result = await probe_country(worker.proxy_url, worker.exit_ip, blocked_sources=blocked)
            for row in result.get("reflectors", []):
                if row.get("error_type"):
                    source_errors[row["source"] + ":" + row["error_type"]] += 1
                if row.get("status") == 429:
                    await state.redis.set(_geo_backoff_key(state, worker.exit_ip, row["source"]), "1",
                                          ex=int(row["retry_after_seconds"]))
            if result.get("error_type"):
                source_errors["probe:" + result["error_type"]] += 1
            if (result.get("preserve_previous") and worker.country_verified_at
                    and worker.country_exit_ip == worker.exit_ip
                    and 0 <= result["country_checked_at"] - worker.country_verified_at <= COUNTRY_TTL
                    and result.get("observed_country", "") in {"", worker.country_code}):
                result.update(country_code=worker.country_code, country_exit_ip=worker.country_exit_ip,
                              country_verified_at=worker.country_verified_at,
                              country_source=worker.country_source)
                counters["preserved"] += 1
            elif result.get("country_verified_at"):
                counters["verified"] += 1
            elif result.get("country_source") == "conflicting_exit_evidence":
                counters["conflicting"] += 1
            else:
                counters["unverified"] += 1
            details = {"expected_ip": worker.exit_ip, **result}
            stored = await state.redis.eval(_STORE_COUNTRY, 1, state.worker_key(worker.worker_id),
                worker.exit_ip, worker.proxy_url, str(result.get("country_code", "")),
                str(result.get("country_exit_ip", "")), str(result.get("country_verified_at", 0)),
                str(result["country_checked_at"]), str(result.get("country_source", "unverified")),
                json.dumps(details, sort_keys=True))
            counters["stored" if stored else "store_race_skipped"] += 1
            if len(samples) < 5:
                samples.append({"worker": worker.worker_id, "stored": bool(stored), "result": details})

    due = []
    for worker in sorted(workers, key=lambda w: (-w.country_verified_at, w.worker_id)):
        if worker.exit_ip in seen:
            continue
        seen.add(worker.exit_ip)
        next_check = worker.country_checked_at + NEGATIVE_RECHECK
        if worker.country_verified_at and worker.country_exit_ip == worker.exit_ip:
            # A failed refresh advances checked_at but preserves verified_at.
            # Retry it on the negative cadence instead of postponing renewal
            # another half TTL and letting still-usable country evidence expire.
            next_check = max(
                worker.country_verified_at + COUNTRY_TTL / 2,
                worker.country_checked_at + min(NEGATIVE_RECHECK, COUNTRY_TTL / 2),
            )
        if now >= next_check:
            due.append(worker)
    counters["due"] = len(due)
    if due:
        outcomes = await bounded_map(refresh, due, concurrency, return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                counters["task_errors"] += 1
                task_errors[type(outcome).__name__] += 1
    if diagnostics is not None:
        diagnostics.update(**dict(counters), source_errors=dict(source_errors),
                           task_error_types=dict(task_errors), probe_samples=samples, concurrency=concurrency_limit(concurrency), parallelism_mode="unbounded" if unbounded() else "bounded",
                           parallelism=parallelism_status())
    return await country_status(state)


async def country_status(state: Any) -> dict[str, int]:
    from .state import _is_available, _stale_exit
    countries = gemini_countries()
    workers = [w for w in await state.workers()
               if _is_available(w) and w.exit_verified and w.exit_ip and not _stale_exit(w, time.time())]
    statuses = Counter({"eligible": 0, "unknown_or_stale": 0, "unsupported": 0, "google_rejected": 0})
    if not workers:
        return dict(statuses)
    denied = await state.redis.mget([denied_exit_key(state.prefix, w.exit_ip) for w in workers])
    # One public exit counts once, regardless of how many worker aliases expose it.
    classified: dict[str, str] = {}
    for worker, blocked in zip(workers, denied):
        if blocked:
            label = "google_rejected"
        elif region_eligible(worker, countries):
            label = "eligible"
        elif (worker.country_code and worker.country_code not in countries
              and region_eligible(worker, {worker.country_code})):
            label = "unsupported"
        else:
            label = "unknown_or_stale"
        previous = classified.get(worker.exit_ip)
        if previous is None or label == "google_rejected" or (label == "eligible" and previous != "google_rejected"):
            classified[worker.exit_ip] = label
    statuses.update(classified.values())
    return dict(statuses)
