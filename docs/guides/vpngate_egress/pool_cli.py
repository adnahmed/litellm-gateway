#!/usr/bin/env python3
"""Operator CLI for the multi-source egress pool.

Lets you run just discovery, or the full discover -> filter -> dedupe -> probe -> select
pipeline, and print a diversity report. Run::

    python vpngate_egress/pool_cli.py --discover-only        # just fetch feeds
    python vpngate_egress/pool_cli.py --target 48            # full pipeline
    python vpngate_egress/pool_cli.py --no-probe             # metadata only
    python vpngate_egress/pool_cli.py --source monosans --source proxyscrape  # subset
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vpngate_egress.candidate_history import CandidateHistory
from vpngate_egress.sources import build_sources, fetch_all
from vpngate_egress.pool import (  # noqa: E402
    dedupe,
    filter_metadata,
    probe_candidates,
    render_worker_env,
    resolve_target_active,
    resolve_target_healthy,
    select_pool,
)

DEFAULT_HISTORY = Path(__file__).resolve().parent.parent / "vpngate_egress_state" / "candidate_history.json"


def _cli_defaults() -> tuple[int, int]:
    """Resolve target_active / target_healthy at CLI start (runtime, config expected)."""
    target_active = resolve_target_active()
    target_healthy = resolve_target_healthy(target_active)
    return target_active, target_healthy


def _history_file(args) -> Path | None:
    if args.no_history:
        return None
    return Path(args.history) if args.history else DEFAULT_HISTORY


async def _discover(args) -> list:
    srcs = build_sources(
        include=set(args.source) if args.source else None,
        exclude=set(args.exclude) if args.exclude else None,
    )
    raw = await fetch_all(srcs)
    return raw


async def run(args) -> int:
    raw = await _discover(args)
    print(f"discovered {len(raw)} raw candidates")

    if args.discover_only:
        print("(discovery only; not probing)")
        return 0

    if args.dump:
        Path(args.dump).write_text(
            json.dumps([c.__dict__ for c in raw], indent=2, default=str), encoding="utf-8"
        )
        print(f"dumped raw candidates to {args.dump}")

    filtered = filter_metadata(raw)
    print(f"after metadata filter: {len(filtered)}")
    deduped = dedupe(filtered)
    print(f"after dedupe: {len(deduped)}")

    if args.no_probe:
        print("(probe disabled via --no-probe)")
        return 0

    history = CandidateHistory(_history_file(args)) if _history_file(args) else None
    cap = args.max_candidates if args.max_candidates else len(deduped)
    probed = await probe_candidates(deduped[:cap], history=history)
    verified = [p for p in probed if p.verified and p.exit_ip]
    print(f"probed {len(probed)}; verified unique exits: {len({p.exit_ip for p in verified})}")

    sel = select_pool(probed, target_active=args.target, target_healthy=args.target + args.spares,
                      history=history)
    print(f"active={len(sel.active)} spares={len(sel.spares)}")
    print("diversity:")
    print(json.dumps(sel.stats["report"], indent=2))
    print("EGRESS_WORKERS=" + render_worker_env(sel))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-source egress pool operator")
    ap.add_argument("--discover-only", action="store_true", help="just fetch feeds, no probe")
    ap.add_argument("--no-probe", action="store_true", help="metadata filter + dedupe only")
    ap.add_argument("--no-history", action="store_true", help="do not read/write history")
    ap.add_argument("--history", type=str, default=None, help="path to candidate_history.json")
    target_active, target_healthy = _cli_defaults()
    ap.add_argument("--target", type=int, default=target_active, help="target active exits")
    ap.add_argument("--spares", type=int, default=max(0, target_healthy - target_active),
                    help="warm spare buffer")
    ap.add_argument("--max-candidates", type=int, default=0, help="cap on probed candidates")
    ap.add_argument("--source", action="append", default=None, help="enable only these sources")
    ap.add_argument("--exclude", action="append", default=None, help="skip these sources")
    ap.add_argument("--dump", type=str, default=None, help="write raw candidates to file")
    args = ap.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
