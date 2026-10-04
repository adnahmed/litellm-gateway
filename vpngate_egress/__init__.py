"""Egress worker pool across multiple independent relay ecosystems.

Originally a 48-worker VPNGate OpenVPN pool (a backend alternative to the Cloudflare
WARP workers). Each VPNGate worker connects to a *different* volunteer VPN server, so
it can genuinely produce up to 48 distinct public exit IPs -- instead of WARP's 1-2 IPs
collapsing onto shared egress.

Over time the pool has grown from a single VPNGate feed into a multi-source candidate
pool: VPNGate + VPNBook supply OpenVPN routes (deployed as OpenVPN+tinyproxy worker
containers), while ProxyScrape / IPLocate / monosans / Proxio supply raw HTTP/SOCKS5
proxy endpoints that the manager can consume directly. ``sources/`` holds one adapter
per feed, all normalizing into ``sources.base.EgressCandidate``; ``pool.py`` runs the
discover -> filter -> dedupe -> probe -> score -> select pipeline, and
``candidate_history.py`` persists what we've learned about each candidate across runs.

The existing LiteLLM WARP egress manager/state/callback code is reused unchanged for
leasing, stickiness, and exclusive-exit isolation -- only the health probe differs.

Modules:
    fetch.py            -- VPNGate CSV parser + dedupe/diversity selection (legacy)
    assign.py           -- choose N distinct OpenVPN servers, write per-worker .ovpn
    health.py           -- probe a proxy for its public exit IP (dual-reflector)
    controller.py       -- duplicate-IP self-healing loop for the OpenVPN fleet
    candidate_history.py-- persistent per-candidate success/failure/ban learning
    pool.py             -- multi-source discover -> filter -> dedupe -> probe -> select
    sources/            -- one adapter per feed (vpngate, vpnbook, proxyscrape,
                           iplocate, monosans, proxio)
"""

__all__ = ["fetch", "assign", "health", "controller", "pool", "candidate_history"]
