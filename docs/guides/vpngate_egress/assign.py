"""Generate per-worker .ovpn assignments and the docker-compose service blocks.

assign.py takes the downloaded profile list, picks N distinct-VPNGate-servers, writes
one assignment file per worker slot, and can render the matching docker-compose service
block (so you do not hand-write dozens of near-identical service definitions).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow direct execution as both `python -m vpngate_egress.assign` and
# `python vpngate_egress/assign.py` by putting the package's parent on sys.path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vpngate_egress.fetch import ServerProfile, select_distinct
from vpngate_egress.pool import resolve_target_active, resolve_target_healthy

HERE = Path(__file__).resolve().parent
DEFAULT_ASSIGNMENTS_DIR = HERE.parent / "vpngate" / "assignments"
DEFAULT_PROFILES_DIR = HERE.parent / "vpngate" / "profiles"


def default_worker_count() -> int:
    target_active = resolve_target_active()
    return resolve_target_healthy(target_active)


def writable_ovpn(profile: ServerProfile, worker_id: str) -> str:
    """Return the OpenVPN config with a couple of hardening flags appended. We do NOT
    rewrite the `remote` line -- assignment by distinct server IP is done at selection
    time -- but we add flags that make headless operation reliable."""
    # VPNGate configs may or may not include an auth-user-pass; the volunteers accept
    # anonymous connections, so any embedded credentials are fine to keep. Add:
    #  - suppress the (harmless) "TLS error" retry noise is unnecessary; keep minimal.
    flags = [
        "",
        "# --- applypilot hardening (appended) ---",
        "verb 1",
        "auth-nocache",
        "mute-replay-warnings",
        "# assigned worker: " + worker_id,
    ]
    body = profile.ovpn_config.rstrip()
    # Move `-client` markers / remove duplicate blank runs for cleanliness.
    return body + "\n".join(flags) + "\n"


def assign(
    profiles: list[ServerProfile],
    worker_count: int | None = None,
    assignments_dir: Path = DEFAULT_ASSIGNMENTS_DIR,
    *,
    prefix: str = "vpn",
) -> list[str]:
    """Select distinct servers and write assignment files for each worker slot.

    Returns the list of worker ids (e.g. ['vpn-01', ...]). Raises ValueError if there
    are not enough distinct servers.
    """
    if worker_count is None:
        worker_count = default_worker_count()
    selected = select_distinct(profiles, worker_count)
    assignments_dir.mkdir(parents=True, exist_ok=True)
    worker_ids: list[str] = []
    for i, profile in enumerate(selected, start=1):
        wid = f"{prefix}-{i:02d}"
        dest = assignments_dir / f"{wid}.ovpn"
        dest.write_text(writable_ovpn(profile, wid), encoding="utf-8")
        worker_ids.append(wid)
    return worker_ids


def render_workers_env(worker_ids: list[str]) -> str:
    """Render the EGRESS_WORKERS value (name=http://host:port) for all workers."""
    return ",".join(f"{wid}=http://{wid}:8080" for wid in worker_ids)


def render_compose_block(worker_ids: list[str], context: str = "./workers/vpngate") -> str:
    """Render the docker-compose YAML service blocks for the given worker ids."""
    lines: list[str] = []
    for wid in worker_ids:
        lines.append(f"  {wid}:")
        lines.append(f"    build:")
        lines.append(f"      context: {context}")
        lines.append(f"    restart: unless-stopped")
        lines.append(f"    cap_add:")
        lines.append(f"      - NET_ADMIN")
        lines.append(f"    devices:")
        lines.append(f"      - /dev/net/tun:/dev/net/tun")
        lines.append(f"    volumes:")
        lines.append(f"      - ./vpngate/assignments/{wid}.ovpn:/config/worker.ovpn:ro")
        lines.append(f"    extra_hosts:")
        lines.append(f"      - host.docker.internal:host-gateway")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate per-worker VPNGate .ovpn assignments from parsed profiles."
    )
    ap.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES_DIR,
                    help="dir containing parsed profile JSON files (or use --csv)")
    ap.add_argument("--csv", type=Path, default=None,
                    help="path to a saved VPNGate CSV (skips download parsing redo)")
    ap.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS_DIR,
                    help="output dir for worker .ovpn files")
    ap.add_argument("--workers", type=int, default=None,
                    help="number of worker slots (default: dynamically derived healthy-exit target)")
    ap.add_argument("--prefix", type=str, default="vpn", help="worker id prefix")
    ap.add_argument("--compose", action="store_true",
                    help="also print the docker-compose service block")
    args = ap.parse_args(argv)

    from vpngate_egress.fetch import parse_vpngate_csv

    if args.csv:
        text = args.csv.read_text(encoding="utf-8")
        profiles = parse_vpngate_csv(text)
    else:
        profiles = []
        if args.profiles.is_dir():
            for p in sorted(args.profiles.glob("*.json")):
                profiles.extend(_profiles_from_json(p))
    if not profiles:
        print("No profiles provided. Pass --csv <file> with downloaded VPNGate CSV.", file=sys.stderr)
        return 2

    try:
        worker_ids = assign(
            profiles,
            args.workers,
            args.assignments,
            prefix=args.prefix,
        )
    except ValueError as exc:
        print(f"assignment failed: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {len(worker_ids)} assignment files to {args.assignments}")
    print("EGRESS_WORKERS=" + render_workers_env(worker_ids))
    if args.compose:
        print("\n" + render_compose_block(worker_ids))
    return 0


def _profiles_from_json(path: Path) -> list[ServerProfile]:
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for item in data:
        out.append(ServerProfile(**item))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
