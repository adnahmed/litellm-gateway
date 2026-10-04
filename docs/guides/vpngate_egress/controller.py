"""Duplicate-IP self-healing controller for the VPNGate worker pool.

The operator runs this loop (e.g. in a sidecar container, or on the host) continuously.
It:

  1. Reads the current worker→exit-IP state (either by probing the proxies directly, or
     from the manager's Redis lease state).
  2. Groups healthy workers by exit IP.
  3. Declares readiness only when there are >= REQUIRE_UNIQUE count of distinct verified
     exit IPs.
  4. For any duplicate, or a worker whose assignment is dead, it:
       - removes the current per-worker assignment,
       - chooses an unassigned VPNGate profile (by distinct server IP),
       - rewrites the worker's .ovpn file,
       - restarts the worker container,
       - re-verifies.

This is the 'IP acquisition controller' that guarantees we never accept two workers on
the same VPNGate server and keeps trying until the pool reaches N unique exits (or the
healthy server supply is exhausted).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vpngate_egress.assign import DEFAULT_ASSIGNMENTS_DIR, DEFAULT_PROFILES_DIR, writable_ovpn
from vpngate_egress.fetch import ServerProfile, parse_vpngate_csv, select_distinct
from vpngate_egress.health import probe_workers
from vpngate_egress.capacity import target_unique_exits

CONTROLLER_POLL_INTERVAL = int(os.getenv("EGRESS_CONTROLLER_INTERVAL_SECONDS", "15"))
CONTROLLER_RESTART_CMD = os.getenv("VPNGATE_RESTART_CMD", "docker")
MAX_REASSIGN_ATTEMPTS = int(os.getenv("VPNGATE_MAX_REASSIGN_ATTEMPTS", "10"))


async def run_controller(
    workers: dict[str, str],
    *,
    target_count: int | None = None,
    assignments_dir: Path = DEFAULT_ASSIGNMENTS_DIR,
    profiles_dir: Path = DEFAULT_PROFILES_DIR,
    compose_project: str = "vpngate",
    restart_cmd: str = CONTROLLER_RESTART_CMD,
    max_attempts: int = MAX_REASSIGN_ATTEMPTS,
    profile_cache: list[ServerProfile] | None = None,
) -> int:
    """Run one full reconciliation pass. Returns the number of distinct verified exits
    after the pass. The caller loops this until ready or server pool is exhausted."""
    if target_count is None:
        target_count = target_unique_exits()
    current = await probe_workers(workers)
    groups = _group(current)
    distinct = sum(1 for ip, ids in groups.items() if len(ids) >= 1)
    healthy_ids = [wid for wid, res in current.items() if res.get("verified") and res.get("exit_ip")]
    print(f"[controller] healthy workers: {len(healthy_ids)} "
          f"distinct exits: {distinct} target: {target_count}")

    if distinct >= target_count:
        print("[controller] pool ready (unique exits >= target)")
        return distinct

    profiles = profile_cache or _load_or_fetch_profiles(profiles_dir)

    # Relay IPs already assigned to a healthy worker must never be given to another
    # worker, or the two workers would land on the same relay and likely share an exit.
    # Read them from each healthy worker's on-disk assignment (authoritative relay).
    healthy_relay_ips = _assigned_relay_ips(healthy_ids, assignments_dir)

    # Relays held by a currently-DEAD worker are evidence they don't complete an OpenVPN
    # tunnel (that worker is restart-looping: `tun0 never came up`). Excluding them lets
    # the controller learn which TCP-reachable-but-handshake-failing relays to avoid,
    # instead of cycling back onto a relay that already failed for somebody.
    dead_ids = [wid for wid, res in current.items() if not res.get("verified")]
    dead_relay_ips = _assigned_relay_ips(dead_ids, assignments_dir)
    if dead_relay_ips:
        print(f"[controller] excluding {len(dead_relay_ips)} suspect relay(s) from dead workers: "
              f"{sorted(dead_relay_ips)}")

    # Verified exit IPs already held by the healthy set (advisory secondary guard).
    taken_ips = {str(res["exit_ip"]) for res in current.values() if res.get("verified") and res.get("exit_ip")}

    # Build the full pool of distinct-server profiles, then carve out the ones already
    # carrying a healthy verified exit IP (best effort -- this is advisory since a server
    # relaying many IPs is hard to know in advance).
    try:
        pool = select_distinct(profiles, len(profiles))
    except ValueError:
        # select_distinct with count=len(profiles) may raise if not all supports_openvpn;
        # just use all distinct-capable ones.
        from vpngate_egress.fetch import dedupe_by_server, supports_openvpn
        pool = dedupe_by_server([p for p in profiles if supports_openvpn(p)])

    # Workers to (re)assign: all that are dead/unverified OR part of a duplicate group.
    reassign_ids = _reassign_candidates(current)
    if not reassign_ids:
        print("[controller] no workers need reassignment but pool not ready; "
              "either servers are exhausted or probe undercounted")
        return distinct

    print(f"[controller] reassigning {len(reassign_ids)} worker(s)")

    passed_ip: set[str] = set()
    for wid in reassign_ids:
        if distinct >= target_count:
            break
        profile = await _pick_viable(pool, taken_ips, healthy_relay_ips | dead_relay_ips | passed_ip)
        if profile is None:
            print("[controller] no viable unreachable-server profile remains; pool exhausted")
            break
        print(f"[controller] chose {profile.server_ip} ({profile.country_short}) for {wid}")
        _assign_worker(wid, profile, assignments_dir)
        _restart_worker(wid, compose_project, restart_cmd)
        taken_ips.add(profile.server_ip)
        passed_ip.add(profile.server_ip)
        await asyncio.sleep(1.5)  # stagger restarts so the daemon isn't thundering

    # Wait a short settle window then re-probe to report progress.
    await asyncio.sleep(15)
    after = await probe_workers(workers)
    groups = _group(after)
    distinct = sum(1 for ids in groups.values() if len(ids) >= 1)
    print(f"[controller] after reassignment: healthy={len([r for r in after.values() if r['verified']])}, "
          f"distinct exits={distinct}")
    return distinct


async def _pick_viable(
    pool: list[ServerProfile],
    taken_ips: set[str],
    assigned_server_ips: set[str],
) -> ServerProfile | None:
    """Pick the best candidate profile that (a) isn't already assigned to a healthy or
    freshly-picked worker, and (b) is actually reachable. Reachability is checked by
    opening a connection to the relay's `remote ip port` with the config's `proto` --
    VPNGate's live list includes many dead relays, and they must be skipped rather than
    silently re-serving an unreachable assignment (which is what the naive pick did)."""
    candidates: list[ServerProfile] = []
    seen: set[str] = set()
    for p in pool:
        if p.server_ip in assigned_server_ips or p.server_ip in taken_ips or p.server_ip in seen:
            continue
        seen.add(p.server_ip)
        candidates.append(p)

    # Group candidate endpoints and probe them concurrently, best-score first.
    endpoints: dict[str, tuple[ServerProfile, tuple[str, int, str] | None]] = {}
    for p in candidates:
        ep = _ovpn_endpoint(p)
        if ep is None:
            continue
        endpoints.setdefault(p.server_ip, (p, ep))

    reachable = await _probe_reachable(endpoints)

    for p in candidates:  # keep deterministic best-first order
        ep = _ovpn_endpoint(p)
        if ep is None:
            continue
        if reachable.get(p.server_ip):
            return p
    # Nothing reachable in the pool.
    return None


def _ovpn_endpoint(profile: ServerProfile) -> tuple[str, int, str] | None:
    """Return (ip, port, proto) from a profile's OpenVPN config, or None if it can't be
    determined. Mirrors what the worker's `remote` + `proto` actually connect to."""
    cfg = profile.ovpn_config
    import re
    m = re.search(r"(?mi)^\s*remote\s+([0-9a-fA-F.:]+)\s+(\d+)", cfg)
    if not m:
        return None
    ip, port = m.group(1), int(m.group(2))
    pm = re.search(r"(?mi)^\s*proto\s+(tcp|udp)", cfg)
    proto = pm.group(1).lower() if pm else "udp"
    return ip, port, proto


async def _probe_reachable(endpoints: dict[str, tuple[ServerProfile, tuple[str, int, str]]]) -> dict[str, bool]:
    """Probe a batch of relay endpoints for reachability. TCP relays use a raw socket
    connect; UDP relays are unverifiable cheaply, so we optimistically treat them as
    reachable (assignment will be re-checked by the worker health probe)."""
    import socket

    async def _one(server_ip: str, entry: tuple[ServerProfile, tuple[str, int, str]]) -> tuple[str, bool]:
        _, (ip, port, proto) = entry
        if proto == "tcp":
            loop = asyncio.get_event_loop()
            try:
                await asyncio.wait_for(
                    loop.run_in_executor(None, _tcp_connect, ip, port),
                    timeout=5.0,
                )
                return server_ip, True
            except asyncio.TimeoutError:
                return server_ip, False
            except OSError:
                return server_ip, False
        # UDP: best effort -- connect() on a UDP socket is non-blocking and system-local,
        # so it tells us nothing about reachability. Trust the worker probe to validate.
        return server_ip, True

    results = await asyncio.gather(*[_one(sip, entry) for sip, entry in endpoints.items()])
    return dict(results)


def _tcp_connect(host: str, port: int) -> None:
    import socket
    with socket.create_connection((host, port), timeout=4.0):
        pass


def _assigned_relay_ips(worker_ids: list[str], assignments_dir: Path) -> set[str]:
    """Return the set of relay server IPs currently assigned to the given (healthy) workers,
    read from their on-disk .ovpn files. This is the authoritative 'already in use' set the
    assignment logic must never double up on."""
    import re
    used: set[str] = set()
    for wid in worker_ids:
        path = assignments_dir / f"{wid}.ovpn"
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        m = re.search(r"(?mi)^\s*remote\s+([0-9a-fA-F.:]+)\s+(\d+)", text)
        if m:
            used.add(m.group(1))
    return used


def _group(current: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for wid, res in current.items():
        if res.get("verified") and res.get("exit_ip"):
            groups.setdefault(str(res["exit_ip"]), []).append(wid)
    return groups


def _reassign_candidates(current: dict[str, dict[str, Any]]) -> list[str]:
    """Workers that need reassignment: unverified (dead) OR duplicated on an exit."""
    candidates: list[str] = []
    unverified = [wid for wid, res in current.items() if not res.get("verified")]
    candidates.extend(unverified)
    groups = _group(current)
    for ids in groups.values():
        if len(ids) > 1:
            candidates.extend(ids[1:])  # keep the first, reassign the rest
    # dedupe preserving order
    seen: set[str] = set()
    out: list[str] = []
    for wid in candidates:
        if wid not in seen:
            seen.add(wid)
            out.append(wid)
    return out


def _assign_worker(worker_id: str, profile: ServerProfile, assignments_dir: Path) -> None:
    dest = assignments_dir / f"{worker_id}.ovpn"
    dest.write_text(writable_ovpn(profile, worker_id), encoding="utf-8")
    print(f"[controller] wrote {dest} -> {profile.server_ip} ({profile.country_short})")


def _restart_worker(worker_id: str, compose_project: str, restart_cmd: str) -> None:
    """Restart one worker container. With the default 'docker' helper we use
    `docker compose -p <project> up -d --force-recreate <worker_id>` which rebuilds and
    remounts the new assignment read-only. The restart_cmd override lets an operator
    provide a wrapper script.
    """
    if restart_cmd == "docker":
        cmd = ["docker", "compose", "-p", compose_project, "up", "-d", "--force-recreate", worker_id]
    else:
        # custom wrapper: append worker id
        cmd = restart_cmd.split() + [worker_id]
    print(f"[controller] restart: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)


def _load_or_fetch_profiles(profiles_dir: Path) -> list[ServerProfile]:
    """Try to load cached parsed JSON profiles first, else fetch live from VPNGate."""
    cached = sorted(profiles_dir.glob("*.json")) if profiles_dir.is_dir() else []
    if cached:
        import json
        profiles: list[ServerProfile] = []
        for path in cached:
            for item in json.loads(path.read_text(encoding="utf-8")):
                profiles.append(ServerProfile(**item))
        if profiles:
            return profiles
    # Live fetch
    import urllib.request
    from vpngate_egress.fetch import VPNGATE_URL
    print("[controller] fetching live VPNGate list")
    try:
        with urllib.request.urlopen(VPNGATE_URL, timeout=30) as resp:
            text = resp.read().decode("utf-8")
        return parse_vpngate_csv(text)
    except Exception as exc:
        print(f"[controller] live fetch failed: {exc}")
        return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VPNGate duplicate-IP self-healing controller")
    ap.add_argument("--workers", default=os.getenv("WARP_EGRESS_WORKERS", ""),
                    help="comma-separated worker-id=http://host:port list (default WARP_EGRESS_WORKERS)")
    ap.add_argument("--target", type=int,
                    default=target_unique_exits(),
                    help="target distinct exits")
    ap.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS_DIR)
    ap.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES_DIR)
    ap.add_argument("--compose-project", default=os.getenv("VPNGATE_COMPOSE_PROJECT", "vpngate"))
    ap.add_argument("--once", action="store_true", help="run a single pass and exit")
    args = ap.parse_args(argv)

    from vpngate_egress.state import parse_egress_workers
    workers = parse_egress_workers(args.workers)
    if not workers:
        print("No workers configured (empty WARP_EGRESS_WORKERS).", file=sys.stderr)
        return 2

    async def _loop() -> int:
        while True:
            try:
                distinct = await run_controller(
                    workers,
                    target_count=args.target,
                    assignments_dir=args.assignments,
                    profiles_dir=args.profiles,
                    compose_project=args.compose_project,
                )
                if distinct >= args.target or args.once:
                    return 0 if distinct >= args.target or args.once else 1
            except Exception as exc:
                print(f"[controller] pass error: {exc}")
            if args.once:
                return 0
            await asyncio.sleep(CONTROLLER_POLL_INTERVAL)

    return asyncio.run(_loop())


if __name__ == "__main__":
    raise SystemExit(main())
