#!/usr/bin/env python3
"""Source, DNS and sing-box configuration checks. No Redis writes or provider keys.

--fetch downloads public candidate feeds, not proof of proxy reachability.
--config-check validates isolated generated configs without starting a tunnel.
--self-check uses a synthetic config and no network; suitable for image builds.
"""
from __future__ import annotations
import argparse
import asyncio
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import httpx
from vpngate_egress.sources import build_sources, fetch_all
from vpngate_egress.sources.singbox import build_singbox_sources
from vpngate_egress.singbox_controller import _build_node_config, _node_key, child_error_category, SINGBOX_BIN
from vpngate_egress.scheduling import proxy_universe
from vpngate_egress.source_quality import quality_proxy_universe, CHECKED_PRIORS
from vpngate_egress.parallelism import read_concurrency, unbounded
from vpngate_egress.network_diagnostics import exception_details, process_resources
from vpngate_egress.sources.transport import FeedClient
from vpngate_egress.verification import reflector_urls, error_kind
from warp_egress.regions import country_reflectors


def config_check(ob: dict) -> dict:
    if not shutil.which(SINGBOX_BIN):
        return {"ok": False, "error_type": "sing_box_binary_not_found"}
    try:
        cfg = _build_node_config(ob, 29999)
        with tempfile.TemporaryDirectory(prefix="egress-config-check-") as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(cfg)); path.chmod(0o600)
            result = subprocess.run([SINGBOX_BIN, "check", "-c", str(path)], capture_output=True, timeout=20)
        return {"ok": result.returncode == 0, "return_code": result.returncode,
                "error_type": child_error_category(result.stderr.decode(errors="replace")) if result.returncode else None}
    except Exception as exc:
        return {"ok": False, "error_type": type(exc).__name__}


def binary_version() -> dict:
    try:
        res = subprocess.run([SINGBOX_BIN, "version"], capture_output=True, timeout=10)
        return {"ok": res.returncode == 0, "version": res.stdout.decode(errors="replace")[:1500]}
    except Exception as exc:
        return {"ok": False, "error_type": type(exc).__name__}


async def main(args) -> int:
    if args.self_check:
        row = config_check({"type": "trojan", "tag": "fixture", "server": "example.invalid", "server_port": 443,
                            "password": "non-secret-build-fixture", "tls": {"enabled": True, "server_name": "example.invalid"}})
        print(json.dumps({"scope": "synthetic config validation; no network or provider requests", "check": row}))
        return 0 if row["ok"] else 1
    report = {"scope": "read-only public-source/config/DNS diagnostics; not inference or live-exit certification"}
    raw_concurrency = read_concurrency("EGRESS_PROBE_CONCURRENCY", 96)
    sing_concurrency = read_concurrency("EGRESS_SINGBOX_SPAWN_CONCURRENCY", 48)
    report["process_configuration"] = {
        "scope": "environment of this exec process; not another container's live limits",
        "parallelism_mode": "unbounded" if unbounded() else "bounded", "zero_limit_means": "unlimited",
        "source_fetch_concurrency": read_concurrency("EGRESS_SOURCE_CONCURRENCY", 16),
        "raw_discovery_concurrency": raw_concurrency, "singbox_discovery_concurrency": sing_concurrency,
        "maintenance_concurrency": read_concurrency("EGRESS_MAINTENANCE_CONCURRENCY", 16),
        "discovery_http_limit": read_concurrency("EGRESS_DISCOVERY_HTTP_CONCURRENCY", 192),
        "maintenance_http_limit": read_concurrency("EGRESS_MAINTENANCE_HTTP_CONCURRENCY", 48),
        "country_worker_concurrency": read_concurrency("GEMINI_EGRESS_GEO_CONCURRENCY", 16),
        "country_http_limit": read_concurrency("GEMINI_EGRESS_HTTP_CONCURRENCY", 48),
    }
    report["network_environment"] = process_resources()
    report["versions"] = {n: importlib.metadata.version(n) for n in ("httpx",)}
    report["sing_box"] = (binary_version() if args.backend in {"all", "singbox"}
                          else {"applicable": False, "note": "Raw-proxy container does not require the sing-box binary."})
    geo_hosts = {urlsplit(url).hostname for _, url, _ in country_reflectors()}
    report["country_reflector_configuration"] = {"hosts": sorted(geo_hosts), "quorum": 2}
    try:
        reflectors = reflector_urls()
        report["reflector_configuration"] = {"valid": True, "hosts": [urlsplit(u).hostname for u in reflectors]}
    except Exception as exc:
        reflectors = ()
        report["reflector_configuration"] = {"valid": False, "error_type": type(exc).__name__}
    if args.dns:
        hosts = {"raw.githubusercontent.com", "cdn.jsdelivr.net", "egress-singbox-controller"} | {urlsplit(u).hostname for u in reflectors} | geo_hosts
        async def resolve(host):
            try:
                rows = await asyncio.wait_for(asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM), 5)
                return host, {"ok": True, "addresses": sorted({r[4][0] for r in rows})}
            except Exception as exc:
                return host, {"ok": False, "error_type": error_kind(exc), **exception_details(exc)}
        report["dns"] = dict(await asyncio.gather(*(resolve(h) for h in sorted(hosts))))
    async with FeedClient() as client:
        sources = []
        if args.backend in {"all", "raw_proxy"}:
            sources += build_sources(client=client, exclude={"vpngate", "vpnbook"})
        if args.backend in {"all", "singbox"}:
            sources += build_singbox_sources(client)
        report["configured_sources"] = [s.name for s in sources]
        if args.fetch:
            stats = {}
            candidates = await fetch_all(sources, report=stats)
            report["sources"] = stats
            nodes, seen = [], set()
            for c in candidates:
                ob = c.extra.get("singbox_outbound")
                if ob and (key := _node_key(ob)) not in seen:
                    seen.add(key); nodes.append((c.source, ob))
            report["parsed"] = {"total_candidates": len(candidates), "by_source": dict(Counter(c.source for c in candidates)),
                "unique_raw_proxy_urls": len(proxy_universe(candidates)), "unique_standalone_singbox_configs": len(nodes),
                "note": "These are parsed candidates, NOT verified public exits. WARP/WireGuard endpoints and chained outbounds are excluded."}
            report["quality_selection"] = {
                "dedup_owner_by_source": dict(Counter(c.source for c in quality_proxy_universe(candidates))),
                "publisher_checked_priority_sources": [s.name for s in sources if s.name in CHECKED_PRIORS],
                "note": "Publisher labels/scores affect scheduling only; not exit or country verification.",
            }
            if args.config_check:
                report["config_checks"] = [{"source": s, "type": ob.get("type"), **await asyncio.to_thread(config_check, ob)}
                                           for s, ob in nodes[:args.limit]]
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["all", "raw_proxy", "singbox"], default="all")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--dns", action="store_true")
    p.add_argument("--config-check", action="store_true")
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--limit", type=int, default=5)
    a = p.parse_args()
    if not 1 <= a.limit <= 20 or (a.config_check and not a.fetch):
        p.error("limit must be 1..20; --config-check requires --fetch")
    raise SystemExit(asyncio.run(main(a)))
