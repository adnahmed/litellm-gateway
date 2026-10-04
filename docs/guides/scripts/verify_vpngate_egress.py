#!/usr/bin/env python3
"""Verify each VPNGate worker proxy: probe its public exit IP and report duplicates.

This is the VPNGate analogue of scripts/verify_warp_egress.py. Exit: 0 if all workers
have a verified unique exit AND none is unreachable; 1 otherwise.

    python scripts/verify_vpngate_egress.py --require-all-unique
"""
from __future__ import annotations

import argparse
import asyncio
import os

from vpngate_egress.health import group_by_exit, probe_workers
from vpngate_egress.state import parse_egress_workers


async def main() -> int:
    ap = argparse.ArgumentParser(description="Verify VPNGate worker exit IPs")
    ap.add_argument("--workers", default=os.getenv("WARP_EGRESS_WORKERS", os.getenv("EGRESS_WORKERS", "")),
                    help="comma-separated worker-id=http://host:port")
    ap.add_argument("--require-all-unique", action="store_true",
                    help="exit non-zero if any verified worker shares an exit IP or any worker is unreachable")
    args = ap.parse_args()
    workers = parse_egress_workers(args.workers)
    if not workers:
        print("No workers configured (set EGRESS_WORKERS)", file=__import__("sys").stderr)
        return 2

    results = await probe_workers(workers)
    print(f"{'WORKER':<10} {'VERIFIED':<9} {'EXIT IP':<39} ERROR")
    for wid in sorted(results):
        res = results[wid]
        print(f"{wid:<10} {'yes' if res['verified'] else 'NO':<9} {str(res.get('exit_ip') or '-'):<39} {res.get('error') or ''}")

    healthy = {wid: res for wid, res in results.items() if res.get("verified") and res.get("exit_ip")}
    groups = group_by_exit(healthy)
    duplicates = {ip: ids for ip, ids in groups.items() if len(ids) > 1}

    print(f"\nworkers={len(results)} verified={len(healthy)} distinct_exits={len({r['exit_ip'] for r in healthy.values()})}")
    if duplicates:
        print("duplicate verified exits:")
        for ip, ids in sorted(duplicates.items()):
            print(f"  {ip}: {', '.join(ids)}")
    else:
        print("duplicate verified exits: none")

    dead = [wid for wid, res in results.items() if not res.get("verified")]
    if args.require_all_unique and (duplicates or dead):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
