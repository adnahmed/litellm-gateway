#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
from collections import defaultdict

import httpx

from warp_egress.manager import parse_trace
from warp_egress.state import parse_workers


def normalize_ip(value: object) -> str | None:
    if value is None:
        return None
    raw = str(value).strip().strip('"')
    try:
        return str(ipaddress.ip_address(raw))
    except ValueError:
        return None


def external_ip(response: httpx.Response) -> str | None:
    try:
        payload = response.json()
    except (json.JSONDecodeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        for key in ("ip", "query", "address"):
            parsed = normalize_ip(payload.get(key))
            if parsed:
                return parsed
    return normalize_ip(response.text)


async def probe(worker_id: str, proxy: str, trace_url: str, external_url: str) -> dict[str, object]:
    try:
        async with httpx.AsyncClient(proxy=proxy, timeout=12, follow_redirects=True, headers={"User-Agent": "litellm-warp-egress-verifier/1.1"}) as client:
            trace_r, external_r = await asyncio.gather(client.get(trace_url), client.get(external_url))
            trace_r.raise_for_status()
            external_r.raise_for_status()
            trace = parse_trace(trace_r.text)
            cf_ip = normalize_ip(trace.get("ip"))
            ext_ip = external_ip(external_r)
            match = bool(cf_ip and ext_ip and cf_ip == ext_ip)
            return {
                "worker": worker_id,
                "warp": trace.get("warp"),
                "cf_ip": cf_ip,
                "external_ip": ext_ip,
                "match": match,
                "verified": bool(trace.get("warp") in {"on", "plus"} and ext_ip),
                "colo": trace.get("colo"),
                "proxy": proxy,
                "error": None,
            }
    except Exception as exc:
        return {
            "worker": worker_id,
            "warp": "error",
            "cf_ip": None,
            "external_ip": None,
            "match": False,
            "verified": False,
            "colo": None,
            "proxy": proxy,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def main() -> None:
    ap = argparse.ArgumentParser(description="Verify each WARP worker using Cloudflare trace plus an independent public-IP lookup.")
    ap.add_argument("--workers", default=os.getenv("WARP_EGRESS_WORKERS", ""))
    ap.add_argument("--trace-url", default=os.getenv("WARP_EGRESS_TRACE_URL", "https://www.cloudflare.com/cdn-cgi/trace"))
    ap.add_argument("--external-ip-url", default=os.getenv("WARP_EGRESS_EXTERNAL_IP_URL", "https://ifconfig.co/json"))
    ap.add_argument("--require-all-unique", action="store_true", help="exit non-zero if any verified workers share a public IP")
    args = ap.parse_args()
    workers = parse_workers(args.workers)
    if not workers:
        raise SystemExit("No workers configured. Set WARP_EGRESS_WORKERS.")

    rows = await asyncio.gather(*(probe(wid, proxy, args.trace_url, args.external_ip_url) for wid, proxy in workers.items()))
    print(f"{'WORKER':<12} {'WARP':<6} {'CF EXIT':<39} {'EXT EXIT':<39} {'MATCH':<6} {'COLO':<6} PROXY")
    for row in rows:
        print(
            f"{str(row['worker']):<12} {str(row['warp']):<6} {str(row['cf_ip'] or '-'): <39} "
            f"{str(row['external_ip'] or '-'): <39} {('yes' if row['match'] else 'NO'):<6} "
            f"{str(row['colo'] or '-'): <6} {row['proxy']}"
        )
        if row["error"]:
            print(f"  error: {row['error']}")

    verified = [r for r in rows if r["verified"] and r["external_ip"]]
    groups: dict[str, list[str]] = defaultdict(list)
    for row in verified:
        groups[str(row["external_ip"])].append(str(row["worker"]))
    duplicates = {ip: ids for ip, ids in groups.items() if len(ids) > 1}

    print(f"\nworkers={len(rows)} verified_workers={len(verified)} unique_verified_exits={len(groups)}")
    if duplicates:
        print("duplicate verified exits:")
        for ip, ids in sorted(duplicates.items()):
            print(f"  {ip}: {', '.join(ids)}")
    else:
        print("duplicate verified exits: none")

    mismatches = [r for r in verified if not r["match"]]
    if mismatches:
        print(
            f"note: {len(mismatches)} verified worker(s) had a Cloudflare trace ip= different "
            "from the independent destination's observed IP; this is diagnostic and is not "
            "treated as failure because default WARP egress is shared/destination-dependent."
        )

    if args.require_all_unique and (duplicates or len(verified) != len(rows)):
        raise SystemExit(2)


if __name__ == "__main__":
    asyncio.run(main())
