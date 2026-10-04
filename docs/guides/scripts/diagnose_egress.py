#!/usr/bin/env python3
"""Read-only egress inventory; optional keyless probes from the LiteLLM container.

Does not assign/release leases, mark success/failure, modify geo evidence, call an
inference endpoint, or send provider API keys. A separate exec process cannot
prove routing of an earlier application request: use the live transport logs too.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import ipaddress
import json
import logging
import os
import socket
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from warp_egress.identity import credential_id, short_credential_id
from warp_egress.observability import safe_proxy_endpoint
from warp_egress.regions import COUNTRY_TTL, country_status, denied_exit_key, gemini_countries, region_eligible, probe_country, country_reflectors
from warp_egress.state import EgressState, Worker, _is_available, _stale_exit, backend_allowed
from vpngate_egress.verification import error_kind

ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/models",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models",
}


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _fresh(worker: Worker, now: float) -> bool:
    return bool(_is_available(worker) and not _stale_exit(worker, now) and worker.exit_verified and worker.exit_ip)


def _age(stamp: Any, now: float) -> float | None:
    try:
        return round(max(0, now - float(stamp)), 1) if float(stamp) > 0 else None
    except (TypeError, ValueError):
        return None


async def inventory(state: EgressState, args: argparse.Namespace) -> tuple[dict[str, Any], list[Worker]]:
    now = time.time()
    workers = await state.workers()
    by_backend: dict[str, Counter] = defaultdict(Counter)
    fresh: list[Worker] = []
    for worker in workers:
        counts = by_backend[worker.backend or "untyped"]
        counts["registered"] += 1
        if not backend_allowed(worker):
            counts["backend_disallowed"] += 1
        elif not _is_available(worker):
            counts["unhealthy_or_unavailable"] += 1
        elif _stale_exit(worker, now):
            counts["verification_stale"] += 1
        elif not worker.exit_verified or not worker.exit_ip:
            counts["exit_unverified"] += 1
        else:
            counts["fresh_verified"] += 1
            fresh.append(worker)

    owned, free, eligible, free_eligible = set(), set(), set(), set()
    ownership: dict[str, str | None] = {}
    countries = gemini_countries()
    for worker in fresh:
        worker_owner, exit_owner, blocked = await state.redis.mget([
            state.worker_owner_key(worker.worker_id), state.exit_owner_key(worker.exit_ip),
            denied_exit_key(state.prefix, worker.exit_ip),
        ])
        owner = worker_owner or exit_owner
        ownership[worker.worker_id] = owner
        (owned if owner else free).add(worker.exit_ip)
        if region_eligible(worker, countries, now) and not blocked:
            eligible.add(worker.exit_ip)
            if not owner:
                free_eligible.add(worker.exit_ip)

    scan = await state.redis.hgetall(f"{state.prefix}:region_controller:status")
    scan_age = _age(scan.get("last_completed_at"), time.time())
    try:
        geo_diagnostics = json.loads(scan.get("diagnostics", "{}"))
    except (ValueError, TypeError):
        geo_diagnostics = {"error_type": "invalid_diagnostic_record"}
    lease_count = 0
    async for _ in state.redis.scan_iter(f"{state.prefix}:lease:*"):
        lease_count += 1
    report: dict[str, Any] = {
        "scope": "read-only Redis snapshot; optional probes use this exec process, not the running server process",
        "configuration": {
            "egress_enabled": os.getenv("EGRESS_ENABLED", os.getenv("WARP_EGRESS_ENABLED", "false")).lower() in {"1", "true", "yes", "on"},
            "fail_open": state.fail_open,
            "require_unique_exit": state.require_unique_exit,
            "allowed_backends": os.getenv("EGRESS_ALLOWED_BACKENDS", "singbox,raw_proxy,openvpn"),
            "country_ttl_seconds": COUNTRY_TTL,
            "versions": {p: _version(p) for p in ("litellm", "httpx", "socksio")},
        },
        "by_backend": {key: dict(value) for key, value in sorted(by_backend.items())},
        "capacity": {
            "registered_workers": len(workers), "fresh_verified_workers": len(fresh),
            "fresh_verified_unique_exits": len({w.exit_ip for w in fresh}),
            "owned_unique_exits": len(owned), "free_unique_exits": len(free - owned),
            "gemini_eligible_unique_exits": len(eligible),
            "gemini_free_eligible_unique_exits": len(free_eligible - owned),
            "lease_records_not_necessarily_valid": lease_count,
        },
        "gemini_regions": await country_status(state),
        "region_controller": {
            "heartbeat_present": bool(scan), "last_completed_age_seconds": scan_age,
            "heartbeat_fresh": scan_age is not None and 0 <= scan_age <= COUNTRY_TTL,
            "last_error_type": scan.get("last_error_type", ""),
            "diagnostics": geo_diagnostics,
            "reflectors": [{"source": source, "host": urlsplit(url).hostname}
                           for source, url, _ in country_reflectors()],
        },
    }
    # Count references and nonempty environment slots, never print their values.
    try:
        import yaml
        config = yaml.safe_load(Path(args.config).read_text()) or {}
        slots = {key.removeprefix("os.environ/") for deployment in config.get("model_list", [])
                 if isinstance(deployment, dict)
                 and isinstance(key := (deployment.get("litellm_params") or {}).get("api_key"), str)
                 and key.startswith("os.environ/")}
        report["configured_demand"] = {
            "distinct_credential_slot_references": len(slots),
            "nonempty_environment_slots": sum(bool(os.getenv(slot, "").strip()) for slot in slots),
            "note": "Configured references and nonempty slots are not simultaneous traffic demand or valid-key checks.",
        }
        # Controller status below is authoritative for overrides inside each
        # controller container; this section deliberately uses config demand.
        demand = len(slots)
        unique = len({w.exit_ip for w in fresh})
        report["credential_coverage"] = {
            "required_credential_slots": demand,
            "fresh_unique_exits": unique,
            "shortfall_to_one_exit_per_credential": max(0, demand-unique),
            "capacity_ready_before_provider_region_checks": unique >= demand and demand > 0,
            "identity_unit": "credential_slot_not_model_alias",
            "credential_exclusivity": "worker_owner_and_exit_owner",
            "note": "Capacity only, not proof all credentials have leases, region eligibility, valid keys or successful inference. Controller targets are per backend, not a shared aggregate cap.",
        }
    except Exception as exc:
        # Optional config diagnostics must not hide an otherwise useful inventory.
        report["configured_demand"] = {"error_type": type(exc).__name__}
    if args.slot:
        cid = credential_id(args.slot)
        lease = await state.get_lease(cid)
        report["selected_credential"] = {
            "credential_id": short_credential_id(cid),
            "valid_lease": lease is not None,
            "worker": lease.worker_id if lease else None,
            "region_policy": await state.redis.get(f"{state.prefix}:region_policy:{cid}"),
        }
        sample = [w for w in workers if lease is not None and w.worker_id == lease.worker_id]
    elif args.worker:
        sample = [w for w in workers if w.worker_id == args.worker]
        if not sample:
            report["selection_error"] = "requested_worker_not_found"
    else:
        # Prefer leased workers: a random free proxy does not diagnose a used lease.
        sample = sorted(fresh, key=lambda w: (not bool(ownership.get(w.worker_id)), w.worker_id))[:args.limit]

    report["controllers"] = {}
    for backend in ("singbox", "raw_proxy"):
        fields = await state.redis.hgetall(f"{state.prefix}:controller:{backend}:status")
        decoded = {}
        for key, value in fields.items():
            try:
                decoded[key] = json.loads(value)
            except (ValueError, TypeError):
                decoded[key] = value
        status_now = time.time()
        age = _age(fields.get("heartbeat_at"), status_now)
        decoded.update(heartbeat_fresh=age is not None and 0 <= age <= 60,
                       heartbeat_age_seconds=age,
                       last_completed_age_seconds=_age(fields.get("last_completed_at"), status_now),
                       maintenance_age_seconds=_age(fields.get("last_maintenance_at"), status_now),
                       pass_age_seconds=_age(fields.get("pass_started_at"), status_now) if fields.get("phase") in {"fetching", "probing"} else None)
        report["controllers"][backend] = decoded
    if not args.slot and not args.worker and (not sample or getattr(args, "probe_stale", False)):
        # Even with zero capacity show the newest stale/unavailable evidence.
        choices = [w for w in workers if backend_allowed(w) and w.proxy_url]
        if getattr(args, "probe_stale", False):
            choices = [w for w in choices if not _fresh(w, now)]
        sample = sorted(choices, key=lambda w: (-w.verified_at, w.worker_id))[:args.limit]
        report["sample_note"] = "Inventory fallback to stale/unavailable rows; this does not make them leaseable."
    report["sample_workers"] = [{
        "worker": w.worker_id, "backend": w.backend,
        "proxy": safe_proxy_endpoint(w.proxy_url), "exit_ip": w.exit_ip,
        "fresh_verified": _fresh(w, now), "country": w.country_code or None,
        "state": w.state, "healthy": w.healthy,
        "verification_age_seconds": _age(w.verified_at, now),
        "verification_ttl_seconds": w.verification_ttl,
        "expires_in_seconds": round(w.expires_at-now, 1) if w.expires_at else None,
        "quarantine_remaining_seconds": max(0, round(w.quarantine_until-now, 1)),
        "country_age_seconds": _age(w.country_verified_at, now),
        "country_last_checked_age_seconds": _age(w.country_checked_at, now),
        "country_matches_exit": bool(w.exit_ip and w.country_exit_ip == w.exit_ip),
        "country_source": w.country_source,
        "consecutive_failures": w.consecutive_failures,
    } for w in sample]
    for entry in report["sample_workers"]:
        fields = await state.redis.hgetall(state.worker_key(entry["worker"]))
        entry["last_failure_reason"] = fields.get("last_failure_reason")
        entry["last_failure_age_seconds"] = _age(fields.get("last_failure_at"), now)
        if fields.get("country_probe_details"):
            try:
                details = json.loads(fields["country_probe_details"])
                entry["country_probe_details"] = details
                entry["country_probe_matches_current_exit"] = details.get("expected_ip") == entry["exit_ip"]
            except (ValueError, TypeError):
                entry["country_probe_details"] = {"error_type": "invalid_diagnostic_record"}
        if fields.get("last_inconclusive_details"):
            try:
                entry["last_inconclusive_details"] = json.loads(fields["last_inconclusive_details"])
                entry["last_inconclusive_age_seconds"] = _age(fields.get("last_inconclusive_at"), now)
            except (ValueError, TypeError):
                entry["last_inconclusive_details"] = {"error_type": "truncated_record"}
        if fields.get("last_probe_details"):
            try:
                entry["last_probe_details"] = json.loads(fields["last_probe_details"])
                entry["last_probe_details_note"] = "Historical failure sample, not necessarily the latest probe. Compare timestamps with verification_age_seconds."
            except ValueError:
                entry["last_probe_details"] = {"error_type": "truncated_record"}
    report["snapshot_note"] = "Redis records are read sequentially, not atomically; counts and controller timestamps can move during collection."
    return report, sample


async def probe_proxy_tcp(proxy_url: str, timeout: float) -> dict[str, Any]:
    """Single keyless listener check; TCP acceptance is not tunnel verification."""
    started = time.monotonic()
    writer = None
    row: dict[str, Any] = {"note": "TCP listener reachability only; not SOCKS/CONNECT, TLS or inference verification."}
    try:
        address = urlsplit(proxy_url)
        host = address.hostname
        port = address.port or {"http": 80, "https": 443, "socks5": 1080, "socks5h": 1080}.get(address.scheme)
        if not host or not port:
            raise ValueError("invalid_proxy_url")
        row.update(host=host, port=port)
        async with asyncio.timeout(timeout):
            addresses = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
            row["resolved_addresses"] = sorted({item[4][0] for item in addresses})
            _, writer = await asyncio.open_connection(host, port)
        row["ok"] = True
    except Exception as exc:
        row.update(ok=False, error_type=error_kind(exc))
    finally:
        if writer is not None:
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            except Exception:
                pass
        row["elapsed_ms"] = round((time.monotonic()-started)*1000, 1)
    return row


async def probe(state: EgressState, worker: Worker, provider: str, timeout: float) -> dict[str, Any]:
    import httpx
    from warp_egress.context import EgressContext, current_egress
    from warp_egress.transport_patch import install_transport_patch
    row: dict[str, Any] = {"worker": worker.worker_id, "provider": provider}
    if not _fresh(worker, time.time()):
        return {**row, "skipped": "worker_not_fresh_verified"}
    if provider == "gemini" and (not region_eligible(worker, gemini_countries()) or
            await state.redis.get(denied_exit_key(state.prefix, worker.exit_ip or ""))):
        return {**row, "skipped": "gemini_region_policy"}
    row["proxy_tcp"] = await probe_proxy_tcp(worker.proxy_url, timeout)
    install_transport_patch()
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    # Construct outside the route context so the default client is never tied to
    # this worker. The patched client property must select the proxied client.
    handler = AsyncHTTPHandler(timeout=httpx.Timeout(timeout), ssl_verify=True)
    token = current_egress.set(EgressContext("diagnostic", "diagnostic", worker.worker_id, worker.proxy_url, worker.exit_ip))
    try:
        try:
            response = await asyncio.wait_for(handler.get("https://api.ipify.org", follow_redirects=False), timeout=timeout)
            response.raise_for_status()
            observed = str(ipaddress.ip_address(response.text.strip()))
            row["reflector"] = {"observed_ip": observed, "matches_registered_exit": observed == worker.exit_ip,
                                "proxy_hook_observed": "applypilot_egress_route" in response.request.extensions}
        except Exception as exc:
            row["reflector"] = {"error_type": error_kind(exc)}
        try:
            # No Authorization header, API key, inference body or redirects.
            response = await asyncio.wait_for(handler.get(ENDPOINTS[provider], follow_redirects=False), timeout=timeout)
            row["provider_probe"] = {
                "http_response_received": True, "status": response.status_code,
                "proxy_hook_observed": "applypilot_egress_route" in response.request.extensions,
                "inference_verified": False,
                "note": "A keyless 401/403 demonstrates an HTTPS response, not account/region/model eligibility.",
            }
        except Exception as exc:
            row["provider_probe"] = {"http_response_received": False, "error_type": error_kind(exc)}
    finally:
        current_egress.reset(token)
        await handler.close()
    return row


def compact_report(report: dict[str, Any]) -> dict[str, Any]:
    """Small read-only view; distinguishes current progress from completed batches."""
    keys = ("phase", "heartbeat_fresh", "last_completed_age_seconds", "last_error_type",
            "target_active", "target_healthy", "candidate_batch_limit", "candidate_concurrency",
            "current_pass_completed", "current_pass_probe_summary", "probe_summary",
            "next_discovery_delay_seconds", "pass_age_seconds", "pass_duration_seconds",
            "maintenance_errors", "parallelism", "parallelism_mode", "candidate_universe", "feed_cache", "network_resources")
    out = {k: report[k] for k in ("capacity", "credential_coverage", "by_backend", "gemini_regions") if k in report}
    out["controllers"] = {name: {k: row[k] for k in keys if k in row}
                          for name, row in report.get("controllers", {}).items()}
    for name, row in report.get("controllers", {}).items():
        sources = row.get("sources", {})
        out["controllers"][name]["feed_health"] = {
            "configured": len(sources),
            "with_candidates": sum(bool(v.get("candidates")) for v in sources.values()),
            "failed": sum(bool(v.get("fetch_failed") or v.get("error_type")) for v in sources.values()),
            "cached_candidates": sum(int(v.get("retained_candidates", 0)) for v in sources.values()),
            "empty_sources": [k for k,v in sources.items() if not v.get("candidates")],
        }
    region = report.get("region_controller", {})
    out["region_controller"] = {k: region[k] for k in ("heartbeat_fresh", "last_error_type", "last_completed_age_seconds") if k in region}
    out["scope"] = "read-only Redis snapshot; no discovery, leases, provider requests or probes triggered"
    out["snapshot_note"] = report.get("snapshot_note", "Non-atomic snapshot; controllers advance independently.")
    return out


async def main(args: argparse.Namespace) -> int:
    state = EgressState()
    try:
        report, sample = await inventory(state, args)
        if getattr(args, "probe_exits", False) or getattr(args, "probe_stale", False):
            from vpngate_egress.verification import verify_public_ipv4
            report["exit_probes"] = [{"worker": w.worker_id,
                "note": "keyless reflector probe only; no lease/health/TTL updates and no provider request",
                **await verify_public_ipv4(w.proxy_url, timeout=args.timeout)} for w in sample]
        if getattr(args, "probe_country", False):
            report["country_probes"] = [{"worker": worker.worker_id,
                "note": "Keyless HTTPS country probe through this worker; no Redis/lease/health/TTL writes. Do not repeat within 120 seconds.",
                **(await probe_country(worker.proxy_url, worker.exit_ip, timeout=args.timeout)
                   if _fresh(worker, time.time()) else {"skipped": "worker_not_fresh_verified"})}
                for worker in sample]
        if args.probe:
            report["probes"] = [await probe(state, worker, args.provider, args.timeout) for worker in sample]
            if not sample:
                report["probe_note"] = "No matching existing lease or fresh worker. No lease was allocated."
        print(json.dumps(compact_report(report) if getattr(args, "summary", False) else report, indent=2, sort_keys=True))
        # Inventory is informational, not a readiness gate.
        return 0
    except Exception as exc:
        print(json.dumps({"error_type": type(exc).__name__, "note": "Run inside the LiteLLM container with its Redis settings and pinned dependencies."}), file=sys.stderr)
        return 2
    finally:
        await state.redis.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--slot", help="existing credential SLOT NAME, e.g. GROQ_KEY_1; never paste an API key")
    select.add_argument("--worker", help="one registered worker ID")
    parser.add_argument("--config", default="/app/config.yaml", help="LiteLLM config used to count credential-slot references")
    parser.add_argument("--limit", type=int, default=3, help="sample size when no slot or worker is specified")
    parser.add_argument("--summary", action="store_true", help="compact read-only capacity/progress view; cannot combine with probes")
    parser.add_argument("--probe", action="store_true", help="keyless HTTPS probes through the patched LiteLLM transport")
    parser.add_argument("--probe-country", action="store_true", help="keyless country-quorum diagnostics; no Redis writes; use sparingly")
    parser.add_argument("--probe-exits", action="store_true", help="keyless quorum probes only; never changes Redis")
    parser.add_argument("--probe-stale", action="store_true", help="select stale/unavailable rows and probe reflectors, not providers")
    parser.add_argument("--provider", choices=sorted(ENDPOINTS), default="groq")
    parser.add_argument("--timeout", type=float, default=12.0)
    options = parser.parse_args()
    if options.summary and (options.probe or options.probe_country or options.probe_exits or options.probe_stale):
        parser.error("--summary is read-only and cannot be combined with probes")
    if options.probe_stale and options.probe:
        parser.error("--probe-stale cannot be combined with provider --probe")
    if options.limit < 1 or options.limit > 20 or not 0 < options.timeout <= 60:
        parser.error("limit must be 1..20 and timeout must be in (0, 60] seconds")
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(asyncio.run(main(options)))
