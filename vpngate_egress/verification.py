"""Bounded, explicitly proxied HTTPS IPv4 quorum with incremental evidence.

Start two independent hosts, hedge onto alternatives only when needed, and cancel
outstanding work after quorum. A partial observation is NOT a verified exit and
cannot renew a TTL, but is not mislabeled as a dead worker either.
"""
from __future__ import annotations
import asyncio
import ipaddress
import os
import socket
import ssl
import time
from collections import Counter
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit
import certifi
import httpx
from .network_diagnostics import exception_chain, exception_details, LOCAL_RESOURCE_ERRNOS
from .parallelism import request_slot, read_concurrency, unbounded, http_limits

REFLECTOR_V4_URLS = tuple(x.strip() for x in os.getenv(
    "EGRESS_IPV4_REFLECTORS",
    "https://api.ipify.org,https://ipv4.icanhazip.com,https://ifconfig.co/ip,https://checkip.amazonaws.com,https://ifconfig.me/ip",
).split(",") if x.strip())
REFLECTOR_QUORUM = int(os.getenv("EGRESS_IPV4_REFLECTOR_QUORUM", "2"))
HEDGE_DELAY = float(os.getenv("EGRESS_REFLECTOR_HEDGE_SECONDS", "0.5"))


@lru_cache(maxsize=1)
def _verified_tls_context() -> ssl.SSLContext:
    # Same CA trust as HTTPX verify=True, loaded once rather than for every
    # short-lived proxied client. Never mutate this context after construction.
    return ssl.create_default_context(cafile=certifi.where())


def _is_ipv4(value: str | None) -> bool:
    try:
        ip = ipaddress.ip_address((value or "").strip())
        return ip.version == 4 and ip.is_global
    except ValueError:
        return False


def error_kind(exc: BaseException) -> str:
    """Do not return exception text: it may contain proxy credentials or URLs."""
    chain = exception_chain(exc)
    if any(getattr(e, "errno", None) in LOCAL_RESOURCE_ERRNOS for e in chain):
        return "local_resource_exhaustion"
    if any(isinstance(e, socket.gaierror) for e in chain):
        return "dns_error"
    if any(isinstance(e, (ssl.SSLError, ssl.CertificateError)) for e in chain):
        return "tls_error"
    if any(isinstance(e, ImportError) for e in chain):
        return "missing_dependency"
    if any(isinstance(e, (TimeoutError, httpx.TimeoutException)) for e in chain):
        return "timeout"
    if any(isinstance(e, ConnectionRefusedError) for e in chain):
        return "connection_refused"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    return type(exc).__name__


def reflector_urls() -> tuple[str, ...]:
    hosts, urls = set(), []
    for url in REFLECTOR_V4_URLS:
        p = urlsplit(url)
        if p.scheme != "https" or not p.hostname or p.username or p.password:
            raise ValueError("reflectors must be credential-free HTTPS URLs")
        if p.hostname not in hosts:
            hosts.add(p.hostname); urls.append(url)
    if not 2 <= REFLECTOR_QUORUM <= len(urls):
        raise ValueError("reflector quorum requires at least two distinct HTTPS hosts")
    return tuple(urls)


async def verify_public_ipv4(proxy_url: str, *, timeout: float) -> dict[str, Any]:
    started = time.monotonic()
    votes: dict[str, int] = {}
    errors: dict[str, str] = {}
    observations: list[dict[str, Any]] = []
    pending: set[asyncio.Task] = set()
    setup_error: str | None = None
    attempted = 0
    cancelled = 0
    deadline_hit = False
    urls: tuple[str, ...] = ()
    try:
        if timeout <= 0:
            raise ValueError("verification timeout must be positive")
        urls = reflector_urls()
        async with httpx.AsyncClient(
            proxy=proxy_url, timeout=timeout, trust_env=False,
            verify=_verified_tls_context(), follow_redirects=False,
            headers={"User-Agent": "litellm-egress/5.0"},
            limits=http_limits(3, 0),
        ) as client:
            deadline = time.monotonic() + timeout

            async def fetch(url: str) -> None:
                begin = time.monotonic()
                row: dict[str, Any] = {"host": urlsplit(url).hostname}
                ip, error = None, None
                network_started = False
                try:
                    async with asyncio.timeout(max(.001, deadline-time.monotonic())):
                        async with request_slot():
                            network_started = True
                            async with client.stream("GET", url) as response:
                                row["status"] = response.status_code
                                response.raise_for_status()
                                body = bytearray()
                                async for chunk in response.aiter_bytes():
                                    if len(body) + len(chunk) > 256:
                                        error = "body_too_large"
                                        break
                                    body.extend(chunk)
                                text = body.decode("ascii", errors="replace").strip()
                                if not error:
                                    if len(text) > 64 or not _is_ipv4(text):
                                        error = "not_public_ipv4"
                                    else:
                                        ip = str(ipaddress.ip_address(text))
                except asyncio.CancelledError:
                    # Only a verification deadline contributes timeout evidence.
                    # Quorum/external cancellation is not a worker/reflector failure.
                    if not deadline_hit:
                        raise
                    error = "timeout" if network_started else "local_budget_wait"
                except Exception as exc:
                    row.update(exception_details(exc))
                    error = "local_budget_wait" if not network_started and isinstance(exc, TimeoutError) else error_kind(exc)
                row.update(ok=bool(ip), error_type=error,
                           elapsed_ms=round((time.monotonic()-begin)*1000, 1))
                if ip:
                    row["observed_ip"] = ip
                    votes[ip] = votes.get(ip, 0) + 1
                elif error:
                    errors[url] = error
                observations.append(row)

            def launch() -> None:
                nonlocal attempted
                pending.add(asyncio.create_task(fetch(urls[attempted])))
                attempted += 1

            configured_inflight = read_concurrency("EGRESS_REFLECTOR_MAX_INFLIGHT", 3)
            max_inflight = max(REFLECTOR_QUORUM, configured_inflight) if configured_inflight else len(urls)
            try:
                for _ in range(len(urls) if unbounded() else REFLECTOR_QUORUM):
                    launch()
                while pending:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        deadline_hit = True
                        break
                    delay = min(max(.001, HEDGE_DELAY), remaining)
                    done, waiting = await asyncio.wait(pending, timeout=delay,
                                                       return_when=asyncio.FIRST_COMPLETED)
                    # Observe ALL tasks completed in this turn before deciding on quorum.
                    for task in done:
                        task.result()
                    pending = set(waiting)
                    if len(votes) > 1:
                        break  # Any observed conflicting exit fails closed.
                    best = max(votes.values(), default=0)
                    if best >= REFLECTOR_QUORUM:
                        break
                    # Replace failures immediately. A timed hedge lets another host
                    # rescue a slow/unreachable primary without starting five at once.
                    if len(pending) < max_inflight and attempted < len(urls) and (not done or best+len(pending) < REFLECTOR_QUORUM):
                        launch()
                    while len(pending) < max_inflight and attempted < len(urls) and best+len(pending) < REFLECTOR_QUORUM:
                        launch()
            finally:
                cancelled = sum(not task.done() for task in pending)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
    except Exception as exc:
        setup_error = error_kind(exc)

    exit_ip, count = max(votes.items(), key=lambda item: item[1]) if votes else (None, 0)
    verified = count >= REFLECTOR_QUORUM and len(votes) == 1 and not setup_error
    reason = None if verified else (
        "client_setup:" + setup_error if setup_error else
        "reflector_quorum_not_reached" + (":ip_mismatch" if len(votes) > 1 else ""))
    has_http_response = any("status" in row for row in observations)
    # Destination HTTP errors, partial IPv4 evidence, TLS failures or local client
    # setup do NOT establish failed worker connectivity. They remain inadmissible
    # without quorum; existing evidence may age out, never be renewed here.
    inconclusive = bool(not verified and len(votes) <= 1 and (
        votes or has_http_response or setup_error or "tls_error" in errors.values() or "local_budget_wait" in errors.values() or "local_resource_exhaustion" in errors.values() or "dns_error" in errors.values()))
    outcome = ("verified" if verified else "identity_conflict" if len(votes)>1 else
               "inconclusive" if inconclusive else "transport_failure")
    return {
        "exit_ip": exit_ip if verified else None, "verified": bool(verified),
        "error": reason, "outcome": outcome,
        "worker_penalty": outcome in {"transport_failure", "identity_conflict"},
        "reflector_votes": votes, "reflector_errors": errors,
        "reflectors": observations, "error_counts": dict(Counter(errors.values())),
        "reflector_attempts": attempted, "reflector_requests_cancelled": cancelled,
        "reflector_hosts_available": len(urls), "deadline_hit": deadline_hit,
        "checked_at": time.time(),
        "latency_ms": round((time.monotonic()-started)*1000, 1),
    }


def inconclusive_for(result: dict, expected_ip: str | None) -> bool:
    """Do not preserve old evidence when even a partial probe contradicts it."""
    return result.get("worker_penalty") is False and not result.get("verified") and not any(
        ip != expected_ip for ip in result.get("reflector_votes", {}))


class ProbeSummary:
    """Bounded pass-level numbers; no proxy URLs, response bodies or credentials."""
    def __init__(self) -> None:
        self.outcomes: Counter = Counter()
        self.completed = self.observed = self.quorum = self.requests = 0
        self.latencies: list[float] = []

    def observe(self, result: dict) -> None:
        self.completed += 1
        self.observed += bool(result.get("reflector_votes") or result.get("exit_ip"))
        self.quorum += bool(result.get("verified"))
        self.requests += int(result.get("reflector_attempts", 0))
        self.outcomes[result.get("outcome") or ("verified" if result.get("verified") else result.get("error") or "unknown")] += 1
        if isinstance(result.get("latency_ms"), (int, float)):
            self.latencies.append(float(result["latency_ms"]))

    def report(self) -> dict:
        import statistics
        values = sorted(self.latencies)
        return {"completed_candidates": self.completed,
                "candidates_with_public_ip_observation": self.observed,
                "quorum_verified_candidates_before_dedupe": self.quorum,
                "reflector_http_attempts": self.requests, "outcomes": dict(self.outcomes),
                "latency_ms_p50": round(statistics.median(values), 1) if values else None,
                "latency_ms_p95": round(values[min(len(values)-1, int(len(values)*.95))], 1) if values else None}
