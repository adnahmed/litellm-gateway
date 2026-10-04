"""FastAPI egress manager for the VPNGate worker pool.

This is a backend-specific manager that reuses the exact Redis lease/isolation/state
machinery from the WARP egress system (``warp_egress.state.EgressState``) but health-
probes workers with the VPNGate external-IP method instead of the Cloudflare trace.

Why a separate module rather than overloading the WARP manager? The WARP manager couples
its health signal to ``warp=on/plus`` in a Cloudflare trace, which is meaningless for
OpenVPN relays. Keeping two small managers that share ``EgressState`` avoids breaking
the WARP path while giving the VPNGate pool a truthful health signal.

Exposes the same endpoint contract: /health, /v1/workers, /v1/isolation,
/v1/workers/refresh, /v1/isolation/reconcile, /v1/lease/{id}/rotate, /metrics -- so a
front controller can treat either backend uniformly.
"""
from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, Counter, generate_latest

from warp_egress.state import EgressState, parse_workers

from .health import probe_exit_ip

BACKEND = os.getenv("WARP_EGRESS_BACKEND", "vpngate")  # informational
HEALTH_INTERVAL = int(os.getenv("WARP_EGRESS_HEALTH_INTERVAL_SECONDS", "30"))
EXTRA_REFRESH_INTERVAL = int(os.getenv("WARP_EGRESS_EXTERNAL_VERIFY_INTERVAL_SECONDS", "300"))
ADMIN_TOKEN = os.getenv("WARP_EGRESS_ADMIN_TOKEN", "")
WORKERS = parse_workers(os.getenv("WARP_EGRESS_WORKERS"))

workers_total = Gauge("warp_workers_total", "Configured egress workers")
workers_healthy = Gauge("warp_workers_healthy", "Healthy egress workers")
unique_exit_ips = Gauge("warp_unique_exit_ips", "Observed unique egress exit IPs")
verified_exit_ips = Gauge("warp_verified_unique_exit_ips", "Verified unique egress exit IPs")
exclusive_leases = Gauge("warp_exclusive_leases", "Credential leases with exclusive worker/public exit reservations")
health_failures = Counter("warp_worker_health_failures_total", "Egress worker health failures", ["worker_id"])
lease_revocations = Counter("warp_lease_revocations_total", "Leases revoked to restore egress isolation", ["reason"])
manual_rotations = Counter("warp_manual_rotations_total", "Manual egress lease rotations")

state = EgressState()


async def probe_worker(worker_id: str, proxy_url: str, *, force: bool = False) -> dict[str, Any]:
    """Probe a single VPNGate worker: verify its proxy reaches an external IP endpoint
    and record the observed public exit. The observed exit is treated as fully verified
    for lease-exclusivity purposes (a real, distinct source network)."""
    previous = await state.worker(worker_id)
    now = time.time()
    due = force or previous is None or not previous.exit_verified or (
        now - (previous.last_external_verify_at or 0) >= max(30, EXTRA_REFRESH_INTERVAL)
    )

    res = await probe_exit_ip(proxy_url, timeout=12.0)
    exit_ip = res.get("exit_ip")
    verified = bool(res.get("verified") and exit_ip)
    error = res.get("error")

    healthy = verified
    await state.upsert_worker(
        worker_id,
        proxy_url,
        healthy,
        exit_ip=exit_ip,
        state="active" if healthy else "quarantined",
        external_exit_ip=exit_ip,
        trace_ip=exit_ip,  # for VPNGate we do not have a separate trace; reuse field
        exit_verified=verified,
        last_external_verify_at=now,
        backend="openvpn",
    )
    if not healthy:
        health_failures.labels(worker_id).inc()
        # If we have a stale previous verified exit, keep it as a hint but mark unhealthy
        if not exit_ip and previous and previous.exit_ip:
            return {
                "worker_id": worker_id, "proxy_url": proxy_url, "healthy": False,
                "exit_ip": previous.exit_ip, "exit_verified": previous.exit_verified,
                "error": error or "probe failed",
            }
    return {
        "worker_id": worker_id,
        "proxy_url": proxy_url,
        "healthy": healthy,
        "exit_ip": exit_ip,
        "exit_verified": verified,
        "error": error,
    }


async def refresh_workers(*, force: bool = False) -> list[dict[str, Any]]:
    results = await asyncio.gather(*(probe_worker(wid, url, force=force) for wid, url in WORKERS.items()))
    workers_total.set(len(WORKERS))
    healthy = [x for x in results if x.get("healthy")]
    workers_healthy.set(len(healthy))
    unique_exit_ips.set(len({x.get("exit_ip") for x in healthy if x.get("exit_ip")}))
    verified_exit_ips.set(len({x.get("exit_ip") for x in healthy if x.get("exit_ip") and x.get("exit_verified")}))
    reconciliation = await state.reconcile_exclusive_leases()
    if not reconciliation.get("deferred"):
        exclusive_leases.set(reconciliation["active_leases"])
    for revoked in reconciliation["revoked"]:
        lease_revocations.labels(revoked["reason"]).inc()
    return list(results)


async def health_loop() -> None:
    while True:
        await refresh_workers()
        await asyncio.sleep(max(5, HEALTH_INTERVAL))


@asynccontextmanager
async def lifespan(app: FastAPI):
    await refresh_workers(force=True)
    task = asyncio.create_task(health_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await state.redis.aclose()


app = FastAPI(title="LiteLLM VPNGate Egress Manager", version="1.0", lifespan=lifespan)


def require_admin(authorization: str | None = Header(default=None)) -> None:
    if not ADMIN_TOKEN:
        raise HTTPException(status_code=503, detail="WARP_EGRESS_ADMIN_TOKEN is not configured")
    if authorization != f"Bearer {ADMIN_TOKEN}":
        raise HTTPException(status_code=401, detail="unauthorized")


@app.get("/health")
async def health() -> dict[str, Any]:
    workers = await state.workers()
    healthy = [w for w in workers if w.healthy and w.state == "active"]
    verified = [w for w in healthy if w.exit_verified and w.exit_ip]
    audit = await state.isolation_audit()
    return {
        "ok": bool(verified) and audit["ok"],
        "backend": BACKEND,
        "configured_workers": len(WORKERS),
        "healthy_workers": len(healthy),
        "verified_workers": len(verified),
        "unique_exit_ips": len({w.exit_ip for w in healthy if w.exit_ip}),
        "verified_unique_exit_ips": len({w.exit_ip for w in verified}),
        "exclusive_leases": audit["leases"],
        "isolation_ok": audit["ok"],
    }


@app.get("/v1/workers", dependencies=[Depends(require_admin)])
async def list_workers() -> list[dict[str, Any]]:
    return [w.__dict__ for w in await state.workers()]


@app.get("/v1/isolation", dependencies=[Depends(require_admin)])
async def isolation() -> dict[str, Any]:
    return await state.isolation_audit()


@app.post("/v1/workers/refresh", dependencies=[Depends(require_admin)])
async def force_refresh() -> dict[str, Any]:
    workers = await refresh_workers(force=True)
    return {"workers": workers, "isolation": await state.isolation_audit()}


@app.post("/v1/isolation/reconcile", dependencies=[Depends(require_admin)])
async def reconcile_isolation() -> dict[str, Any]:
    result = await state.reconcile_exclusive_leases()
    for revoked in result["revoked"]:
        lease_revocations.labels(revoked["reason"]).inc()
    return result


@app.post("/v1/lease/{credential_id}/rotate", dependencies=[Depends(require_admin)])
async def rotate_lease(credential_id: str) -> dict[str, Any]:
    if not credential_id.startswith("cred_"):
        raise HTTPException(status_code=400, detail="invalid credential id")
    lease = await state.rotate(credential_id)
    if lease is None:
        raise HTTPException(status_code=503, detail="no unreserved healthy egress worker with a different verified public exit is available")
    manual_rotations.inc()
    return lease.__dict__


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)
