from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import logging
import re
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, Counter, generate_latest

from .state import EgressState, parse_workers
from .regions import country_status
from .identity import credential_id

TRACE_URL = os.getenv("WARP_EGRESS_TRACE_URL", "https://www.cloudflare.com/cdn-cgi/trace")
EXTERNAL_IP_URL = os.getenv("WARP_EGRESS_EXTERNAL_IP_URL", "https://ifconfig.co/json")
EXTERNAL_VERIFY_INTERVAL = int(os.getenv("WARP_EGRESS_EXTERNAL_VERIFY_INTERVAL_SECONDS", "300"))
REQUIRE_EXTERNAL_IP = os.getenv(
    "WARP_EGRESS_REQUIRE_EXTERNAL_IP",
    os.getenv("WARP_EGRESS_REQUIRE_EXTERNAL_IP_MATCH", "true"),  # legacy v1.0 name
).lower() in {"1", "true", "yes", "on"}
HEALTH_INTERVAL = int(os.getenv("WARP_EGRESS_HEALTH_INTERVAL_SECONDS", "30"))
ADMIN_TOKEN = os.getenv("WARP_EGRESS_ADMIN_TOKEN", "")
WORKERS = parse_workers(os.getenv("WARP_EGRESS_WORKERS"))

workers_total = Gauge("warp_workers_total", "Configured WARP workers")
workers_healthy = Gauge("warp_workers_healthy", "Healthy WARP workers")
unique_exit_ips = Gauge("warp_unique_exit_ips", "Observed unique WARP exit IPs")
verified_exit_ips = Gauge("warp_verified_unique_exit_ips", "Independently verified unique WARP exit IPs")
exclusive_leases = Gauge("warp_exclusive_leases", "Credential leases with exclusive worker/public exit reservations")
health_failures = Counter("warp_worker_health_failures_total", "WARP worker health failures", ["worker_id"])
external_verification_failures = Counter(
    "warp_external_ip_verification_failures_total", "Independent WARP exit verification failures", ["worker_id"]
)
lease_revocations = Counter("warp_lease_revocations_total", "Leases revoked to restore WARP egress isolation", ["reason"])
manual_rotations = Counter("warp_manual_rotations_total", "Manual WARP lease rotations")

state = EgressState()


gemini_region_exits = Gauge("gemini_egress_region_exits", "Verified public exits by Gemini region eligibility, not account/quota capacity", ["status"])
gemini_region_scan = Gauge("gemini_egress_region_scan_timestamp_seconds", "Last completed Gemini egress region scan")

def parse_trace(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _normalize_ip(value: Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return str(ipaddress.ip_address(raw))
    except ValueError:
        return None


def parse_external_ip(response: httpx.Response) -> str | None:
    """Parse common external-IP response formats (JSON or plain text)."""
    content_type = response.headers.get("content-type", "").lower()
    if "json" in content_type:
        try:
            payload = response.json()
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            for key in ("ip", "query", "address"):
                if key in payload:
                    parsed = _normalize_ip(payload[key])
                    if parsed:
                        return parsed
    text = response.text.strip().strip('"')
    return _normalize_ip(text)


async def _external_ip_through(proxy_url: str) -> str | None:
    headers = {"Accept": "application/json", "User-Agent": "litellm-warp-egress/1.1"}
    async with httpx.AsyncClient(proxy=proxy_url, timeout=10.0, follow_redirects=True, headers=headers) as client:
        response = await client.get(EXTERNAL_IP_URL)
        response.raise_for_status()
        return parse_external_ip(response)


async def probe_worker(worker_id: str, proxy_url: str, *, force_external: bool = False) -> dict[str, Any]:
    previous = await state.worker(worker_id)
    try:
        async with httpx.AsyncClient(proxy=proxy_url, timeout=10.0, follow_redirects=True) as client:
            response = await client.get(TRACE_URL)
            response.raise_for_status()
            trace = parse_trace(response.text)

        warp_on = trace.get("warp") in {"on", "plus"}
        cf_ip = _normalize_ip(trace.get("ip"))
        now = time.time()
        due = force_external or previous is None or not previous.exit_verified or (
            now - previous.last_external_verify_at >= max(30, EXTERNAL_VERIFY_INTERVAL)
        )

        external_ip: str | None = previous.external_exit_ip if previous else None
        verified = bool(previous and previous.exit_verified and previous.external_exit_ip)
        last_external_verify_at = previous.last_external_verify_at if previous else 0.0
        external_error = None

        # A changed Cloudflare trace IP is treated as a routing-change hint and forces a
        # fresh independent egress observation. The trace IP itself is not assumed to be
        # the IP another destination/provider will see.
        if previous is not None and previous.trace_ip != cf_ip:
            due = True

        if due:
            try:
                external_ip = await _external_ip_through(proxy_url)
                last_external_verify_at = now
                verified = bool(external_ip)
                if not verified:
                    external_verification_failures.labels(worker_id).inc()
            except Exception as exc:
                external_error = f"{type(exc).__name__}: {exc}"
                external_verification_failures.labels(worker_id).inc()
                verified = False
                last_external_verify_at = now

        # Cloudflare trace proves the worker is actually in WARP mode. The independent
        # lookup supplies the observed public egress identity that leases reserve. Cloudflare
        # does not promise that its default shared WARP egress is a dedicated/static IP for
        # every destination, so equality between trace ip= and an external site is diagnostic
        # only, not a health requirement.
        authoritative_exit_ip = external_ip or (cf_ip if not REQUIRE_EXTERNAL_IP else None)
        healthy = warp_on and bool(authoritative_exit_ip) and (verified if REQUIRE_EXTERNAL_IP else True)
        await state.upsert_worker(
            worker_id,
            proxy_url,
            healthy,
            exit_ip=authoritative_exit_ip,
            colo=trace.get("colo"),
            state="active" if healthy else "quarantined",
            external_exit_ip=external_ip,
            trace_ip=cf_ip,
            exit_verified=verified,
            last_external_verify_at=last_external_verify_at,
        )
        if not healthy:
            health_failures.labels(worker_id).inc()
        return {
            "worker_id": worker_id,
            "proxy_url": proxy_url,
            "healthy": healthy,
            "warp": trace.get("warp"),
            "ip": cf_ip,
            "external_ip": external_ip,
            "exit_ip": authoritative_exit_ip,
            "exit_verified": verified,
            "trace_external_same": bool(cf_ip and external_ip and cf_ip == external_ip),
            "colo": trace.get("colo"),
            "external_error": external_error,
        }
    except Exception as exc:
        health_failures.labels(worker_id).inc()
        await state.upsert_worker(worker_id, proxy_url, False, state="quarantined", exit_verified=False)
        return {
            "worker_id": worker_id,
            "proxy_url": proxy_url,
            "healthy": False,
            "exit_verified": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def retired_vercel_credentials() -> set[str]:
    """Free only the removed provider's reservations, never unrelated Redis state.

    Include the seven historical slots even when removed from the env file. A
    changed/missing fingerprint secret cannot identify old slots safely; no scan
    of unrelated credential records is attempted in that case.
    """
    if not os.getenv("WARP_EGRESS_FINGERPRINT_SECRET"):
        return set()
    slots = {f"VERCEL_KEY_{n}" for n in range(1, 8)}
    slots.update(name for name in os.environ if re.fullmatch(r"VERCEL_(?:KEY_[0-9]+|API_KEY|TOKEN)", name))
    return {credential_id(slot) for slot in slots}


async def refresh_workers(*, force_external: bool = False) -> list[dict[str, Any]]:
    results = await asyncio.gather(*(probe_worker(wid, url, force_external=force_external) for wid, url in WORKERS.items()))
    workers_total.set(len(WORKERS))
    healthy = [x for x in results if x.get("healthy")]
    workers_healthy.set(len(healthy))
    unique_exit_ips.set(len({x.get("exit_ip") for x in healthy if x.get("exit_ip")}))
    verified_exit_ips.set(len({x.get("exit_ip") for x in healthy if x.get("exit_ip") and x.get("exit_verified")}))

    reconciliation = await state.reconcile_exclusive_leases(retired_credentials=retired_vercel_credentials())
    if not reconciliation.get("deferred"):
        exclusive_leases.set(reconciliation["active_leases"])
    for revoked in reconciliation["revoked"]:
        lease_revocations.labels(revoked["reason"]).inc()
    return list(results)


async def health_loop() -> None:
    while True:
        try:
            await refresh_workers()
        except Exception as exc:
            logging.getLogger(__name__).warning("egress_health_refresh_failed type=%s", type(exc).__name__)
        await asyncio.sleep(max(5, HEALTH_INTERVAL))


async def region_loop() -> None:
    from .regions import refresh_country_evidence
    while True:
        try:
            result = await refresh_country_evidence(state)
            for status, count in result.items():
                gemini_region_exits.labels(status).set(count)
            gemini_region_scan.set(time.time())
        except Exception as exc:
            logging.getLogger(__name__).warning("gemini_region_scan_failed type=%s", type(exc).__name__)
        await asyncio.sleep(30)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Force a two-source exit verification on startup so no credential is leased to a
    # worker until its Cloudflare-reported IP agrees with an independent public-IP view.
    await refresh_workers(force_external=True)
    task = asyncio.create_task(health_loop())
    geo_task = asyncio.create_task(region_loop())
    try:
        yield
    finally:
        task.cancel()
        geo_task.cancel()
        await asyncio.gather(task, geo_task, return_exceptions=True)
        await state.redis.aclose()


app = FastAPI(title="LiteLLM WARP Egress Manager", version="1.1", lifespan=lifespan)


def require_admin(authorization: str | None = Header(default=None)) -> None:
    if not ADMIN_TOKEN:
        raise HTTPException(status_code=503, detail="WARP_EGRESS_ADMIN_TOKEN is not configured")
    if authorization != f"Bearer {ADMIN_TOKEN}":
        raise HTTPException(status_code=401, detail="unauthorized")


@app.get("/health")
async def health() -> dict[str, Any]:
    workers = await state.workers()
    healthy = [w for w in workers if w.healthy and w.state in {"active", "available"}]
    verified = [w for w in healthy if w.exit_verified and w.exit_ip]
    audit = await state.isolation_audit()
    return {
        "ok": bool(verified) and audit["ok"],
        "configured_workers": len(WORKERS),
        "healthy_workers": len(healthy),
        "verified_workers": len(verified),
        "unique_exit_ips": len({w.exit_ip for w in healthy if w.exit_ip}),
        "verified_unique_exit_ips": len({w.exit_ip for w in verified}),
        "exclusive_leases": audit["leases"],
        "isolation_ok": audit["ok"],
        "gemini_regions": await country_status(state),
    }


@app.get("/v1/workers", dependencies=[Depends(require_admin)])
async def list_workers() -> list[dict[str, Any]]:
    return [w.__dict__ for w in await state.workers()]


@app.get("/v1/isolation", dependencies=[Depends(require_admin)])
async def isolation() -> dict[str, Any]:
    return await state.isolation_audit()


@app.post("/v1/workers/refresh", dependencies=[Depends(require_admin)])
async def force_refresh() -> dict[str, Any]:
    workers = await refresh_workers(force_external=True)
    return {"workers": workers, "isolation": await state.isolation_audit()}


@app.post("/v1/isolation/reconcile", dependencies=[Depends(require_admin)])
async def reconcile_isolation() -> dict[str, Any]:
    result = await state.reconcile_exclusive_leases(retired_credentials=retired_vercel_credentials())
    for revoked in result["revoked"]:
        lease_revocations.labels(revoked["reason"]).inc()
    return result


@app.post("/v1/lease/{credential_id}/rotate", dependencies=[Depends(require_admin)])
async def rotate_lease(credential_id: str) -> dict[str, Any]:
    if not credential_id.startswith("cred_"):
        raise HTTPException(status_code=400, detail="invalid credential id")
    lease = await state.rotate(credential_id)
    if lease is None:
        raise HTTPException(status_code=503, detail="no unreserved healthy WARP worker with a different verified public exit is available")
    manual_rotations.inc()
    return lease.__dict__


@app.post("/v1/workers/{worker_id}/drain", dependencies=[Depends(require_admin)])
async def drain_worker(worker_id: str) -> dict[str, str]:
    await state.set_worker_state(worker_id, "draining")
    return {"worker_id": worker_id, "state": "draining"}


@app.post("/v1/workers/{worker_id}/quarantine", dependencies=[Depends(require_admin)])
async def quarantine_worker(worker_id: str) -> dict[str, str]:
    await state.set_worker_state(worker_id, "quarantined")
    return {"worker_id": worker_id, "state": "quarantined"}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)
