"""Tests for the multi-source egress pool: candidate model, adapters, dedupe, probing,
scoring and selection."""
from __future__ import annotations

import asyncio
import base64

import pytest

from vpngate_egress.sources.base import EgressCandidate, apply_anonymity_filter
from vpngate_egress.sources import (
    VPNGateSource,
    ProxyScrapeSource,
    IPLocateSource,
    MonosansSource,
    ProxioSource,
    VPNBookSource,
    GeonodeSource,
    ProxiflySource,
    RelayglassSource,
    DatabaySource,
    JetKaiSource,
    HProxySource,
    TheSpeedXSource,
    Zaeem20Source,
    ShiftyTRSource,
    DpangestuwSource,
    WorldpoolSource,
    OpenProxyHubSource,
    ClearProxySource,
    VPSLabSource,
    VakhovSource,
    fetch_all,
    build_sources,
)
from vpngate_egress.pool import (
    filter_metadata,
    dedupe,
    dedupe_report,
    probe_candidates,
    score_candidate,
    select_pool,
    render_worker_env,
)
from vpngate_egress.candidate_history import CandidateHistory


# ---------------------------------------------------------------------------
# EgressCandidate model
# ---------------------------------------------------------------------------

def test_candidate_proxy_url_socks5h():
    c = EgressCandidate(source="monosans", protocol="socks5", endpoint="1.2.3.4:1080")
    assert c.proxy_url == "socks5h://1.2.3.4:1080"


def test_candidate_proxy_url_http():
    c = EgressCandidate(source="proxyscrape", protocol="http", endpoint="1.2.3.4:8080")
    assert c.proxy_url == "http://1.2.3.4:8080"


def test_candidate_openvpn_has_no_proxy_url():
    c = EgressCandidate(source="vpngate", protocol="openvpn", endpoint="5.6.7.8:1194",
                        ovpn_config="client\nremote 5.6.7.8 1194\nproto udp\n")
    assert c.is_openvpn
    assert not c.is_proxy
    assert c.proxy_url is None


def test_candidate_dedup_endpoint_key_host_port():
    c = EgressCandidate(source="x", protocol="http", endpoint="1.2.3.4:8080")
    assert c.dedup_endpoint_key == ("proxy", "1.2.3.4", "8080")


def test_anonymity_filter():
    c = EgressCandidate(source="x", protocol="http", endpoint="1.2.3.4:80", anonymity="elite")
    assert apply_anonymity_filter(c, {"elite", "anonymous"})
    c2 = EgressCandidate(source="x", protocol="http", endpoint="1.2.3.4:80", anonymity="transparent")
    assert not apply_anonymity_filter(c2, {"elite", "anonymous"})


# ---------------------------------------------------------------------------
# VPNGate adapter
# ---------------------------------------------------------------------------

def _ovpn(remote: str, proto: str = "udp") -> str:
    return (
        "client\n"
        "dev tun\n"
        f"proto {proto}\n"
        "remote-cert-tls server\n"
        f"remote {remote}\n"
        "nobind\n"
        "persist-key\n"
        "persist-tun\n"
        "cipher AES-256-CBC\n"
    )


def _row(ip: str, *, score: float = 1.0, uptime: float = 10.0, country: str = "Japan",
         host: str | None = None, proto: str = "udp") -> str:
    host = host or f"jp-{ip.replace('.', '-')}.opengw.net"
    cfg = _ovpn(f"{ip} 1194", proto)
    b64 = base64.b64encode(cfg.encode()).decode()
    return ",".join([host, ip, f"{score}", "50", "100", country, "JP", "5",
                     f"{uptime}", "1", "240", "2", "Free", "message", b64])


class _FakeClient:
    """Minimal stand-in for httpx.AsyncClient in adapter tests."""

    def __init__(self, body: str = "") -> None:
        self._body = body

    async def get(self, url, timeout=None, follow_redirects=True):
        return _FakeResponse(self._body)


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self):
        return None


def test_vpngate_adapter_normalizes_profiles():
    body = "*vpn_servers\n" + _row("1.2.3.4", proto="tcp") + "\n" + _row("5.6.7.8") + "\n"
    src = VPNGateSource(client=_FakeClient(body))
    cands = asyncio.run(src.fetch())

    by_ip = {c.host: c for c in cands}
    assert "1.2.3.4" in by_ip
    assert "5.6.7.8" in by_ip
    c = by_ip["1.2.3.4"]
    assert c.source == "vpngate"
    assert c.protocol == "openvpn"
    assert c.is_openvpn
    assert c.country == "JP"
    assert c.ovpn_config and "remote 1.2.3.4 1194" in c.ovpn_config


def test_vpngate_adapter_skips_unsupported_proto():
    # No 'proto' line in config -> supports_openvpn rejects it.
    cfg = "client\ndev tun\nremote 9.9.9.9 1194\n"
    b64 = base64.b64encode(cfg.encode()).decode()
    body = "*vpn_servers\n" + "x,9.9.9.9,1,50,100,JP,JP,5,10,1,240,2,Free,msg," + b64 + "\n"
    src = VPNGateSource(client=_FakeClient(body))
    cands = asyncio.run(src.fetch())
    assert cands == []


# ---------------------------------------------------------------------------
# monosans adapter
# ---------------------------------------------------------------------------

def test_monosans_json_parse_with_exit_ip():
    payload = [
        # Real monosans JSON shape.
        {"host": "1.2.3.4", "port": 1080, "protocol": "socks5",
         "timeout": 0.21, "exit_ip": "9.9.9.9",
         "asn": {"autonomous_system_number": 12345,
                 "autonomous_system_organization": "Example Networks"},
         "geolocation": {"country": {"iso_code": "US", "names": {"en": "United States"}}}},
        {"host": "2.3.4.5", "port": 8080, "protocol": "http",
         "timeout": 0.90, "exit_ip": "8.8.8.8",
         "asn": {"autonomous_system_number": 678,
                 "autonomous_system_organization": "Other"},
         "geolocation": {"country": {"iso_code": "DE", "names": {"en": "Germany"}}}},
        {"host": "3.3.3.3", "port": 443, "protocol": "tcp", "timeout": 0.05},
    ]
    import json
    src = MonosansSource(client=_FakeClient(json.dumps(payload)))
    cands = asyncio.run(src.fetch())
    assert len(cands) == 2  # the tcp entry is rejected
    c = cands[0]
    assert c.source == "monosans"
    assert c.protocol == "socks5"
    assert c.reported_exit_ip == "9.9.9.9"
    assert c.asn == "AS12345"
    assert c.country == "US"
    assert c.latency_ms == pytest.approx(210.0)  # timeout seconds -> ms
    assert c.proxy_url == "socks5h://1.2.3.4:1080"


def test_monosans_asn_passthrough_when_plain_string():
    src = MonosansSource(client=_FakeClient(
        '[{"host":"1.1.1.1","port":1080,"protocol":"socks5","asn":"AS42"}]'
    ))
    cands = asyncio.run(src.fetch())
    assert cands[0].asn == "AS42"


def test_monosans_txt_fallback():
    src = MonosansSource(client=_FakeClient("socks5://4.4.4.4:1080\nhttp://5.5.5.5:8080\n"))
    src.url = "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies.json"
    # Force the txt path by making json path fail.
    cands = asyncio.run(src.fetch())
    assert len(cands) == 2


# ---------------------------------------------------------------------------
# ProxyScrape / IPLocate / Proxio
# ---------------------------------------------------------------------------

def test_proxyscrape_json():
    import json
    payload = {"proxies": [
        {"ip": "1.1.1.1", "port": 1080, "protocol": "socks5", "country": "US",
         "latency": 300, "uptime": 98.5, "alive": 88, "asn": "AS1", "anonymity": "elite"},
    ]}
    src = ProxyScrapeSource(client=_FakeClient(json.dumps(payload)))
    cands = asyncio.run(src.fetch())
    assert len(cands) == 1
    c = cands[0]
    assert c.protocol == "socks5"
    assert c.uptime == pytest.approx(0.985)  # 98.5% -> fraction
    assert c.reliability == 88


def test_iplocate_txt():
    # IPLocate ships plain "protocol://ip:port" lines.
    src = IPLocateSource(client=_FakeClient(
        "socks5://2.2.2.2:1080\nsocks4://3.3.3.3:4145\nhttp://4.4.4.4:8080\nbroken\n"
    ))
    cands = asyncio.run(src.fetch())
    assert len(cands) == 2  # socks4 and 'broken' are rejected
    assert cands[0].proxy_url == "socks5h://2.2.2.2:1080"


def test_proxio_json():
    import json
    # Real proxio shape: protocols is an array; latency in seconds; uptime 0..1.
    payload = {"proxies": [
        {"ip": "3.3.3.3", "port": 9999, "protocols": ["HTTP", "CONNECT80"],
         "anonymity": "Elite", "country": "Netherlands", "code": "NL",
         "latency_s": 0.41, "reliability": 72, "uptime": 0.95},
        {"ip": "4.4.4.4", "port": 1080, "protocols": ["SOCKS5"],
         "anonymity": "Anonymous", "country": "US", "code": "US"},
        {"ip": "5.5.5.5", "port": 25, "protocols": ["CONNECT25"], "country": "US"},
    ]}
    src = ProxioSource(client=_FakeClient(json.dumps(payload)))
    cands = asyncio.run(src.fetch())
    assert len(cands) == 2  # CONNECT25-only not a usable egress
    assert cands[0].reliability == 72
    assert cands[0].latency_ms == pytest.approx(410.0)
    assert cands[0].uptime == pytest.approx(0.95)
    assert cands[0].country == "NL"
    assert cands[1].protocol == "socks5"


def test_vpnbook_returns_empty_on_unparseable_page():
    # No credentials scraped -> [] rather than poisoned candidates.
    src = VPNBookSource(client=_FakeClient("<html>no creds</html>"))
    cands = asyncio.run(src.fetch())
    assert cands == []


# ---------------------------------------------------------------------------
# fetch_all: one dead source never stops the pool
# ---------------------------------------------------------------------------

class _BoomSource:
    name = "boom"
    async def fetch(self):
        raise RuntimeError("feed down")


class _GoodSource:
    name = "good"
    async def fetch(self):
        return [EgressCandidate(source="good", protocol="http", endpoint="1.1.1.1:80")]


def test_fetch_all_swallows_source_failure():
    out = asyncio.run(fetch_all([_BoomSource(), _GoodSource()]))
    assert len(out) == 1
    assert out[0].source == "good"


# ---------------------------------------------------------------------------
# metadata filter
# ---------------------------------------------------------------------------

def test_filter_metadata_drops_bad_proxy_and_keeps_openvpn():
    cands = [
        EgressCandidate(source="a", protocol="http", endpoint="1.1.1.1:80", latency_ms=4000.0),
        EgressCandidate(source="a", protocol="socks4x", endpoint="1.1.1.1:1080"),
        EgressCandidate(source="a", protocol="socks5", endpoint="2.2.2.2:1080",
                        uptime=0.9, reliability=80, anonymity="elite"),
        EgressCandidate(source="a", protocol="openvpn", endpoint="3.3.3.3:1194",
                        ovpn_config="client\n"),
        EgressCandidate(source="a", protocol="http", endpoint="4.4.4.4:80", anonymity="transparent"),
    ]
    kept = filter_metadata(cands)
    ips = {c.host for c in kept}
    assert "1.1.1.1" not in ips          # latency too high
    assert "1.1.1.1" not in ips          # never added (unknown proto)
    assert "2.2.2.2" in ips
    assert "3.3.3.3" in ips              # openvpn always kept
    assert "4.4.4.4" not in ips          # transparent not allowed


def test_filter_metadata_does_not_require_anon():
    c = EgressCandidate(source="a", protocol="http", endpoint="1.1.1.1:80", anonymity="transparent")
    kept = filter_metadata([c], require_anon=False)
    assert len(kept) == 1


# ---------------------------------------------------------------------------
# dedupe
# ---------------------------------------------------------------------------

def test_dedupe_by_endpoint_and_reported_exit():
    cands = [
        EgressCandidate(source="a", protocol="socks5", endpoint="1.1.1.1:1080"),
        EgressCandidate(source="b", protocol="socks5", endpoint="1.1.1.1:1080"),  # dup endpoint
        EgressCandidate(source="c", protocol="http", endpoint="7.7.7.7:80", reported_exit_ip="9.9.9.9"),
        EgressCandidate(source="d", protocol="socks5", endpoint="8.8.8.8:1080", reported_exit_ip="9.9.9.9"),  # dup exit
    ]
    out = dedupe(cands)
    assert len(out) == 2
    assert out[0].host == "1.1.1.1"
    assert out[1].host == "7.7.7.7"


def test_dedupe_does_not_reject_same_subnet_by_default():
    cands = [
        EgressCandidate(source="a", protocol="http", endpoint="10.0.0.1:80"),
        EgressCandidate(source="b", protocol="http", endpoint="10.0.0.99:80"),  # same /24
    ]
    out = dedupe(cands)
    # Subnet adjacency is a scoring preference, not a rejection filter by default:
    # distinct egress is keyed on the verified exit IP, which we only know after probing.
    assert len(out) == 2


def test_dedupe_subnet_still_available_when_requested():
    cands = [
        EgressCandidate(source="a", protocol="http", endpoint="10.0.0.1:80"),
        EgressCandidate(source="b", protocol="http", endpoint="10.0.0.99:80"),  # same /24
    ]
    out = dedupe(cands, dedupe_subnet=True)
    assert len(out) == 1


def test_dedupe_report_counts():
    sel = [
        _probed("10.1.0.1", source="a", country="US", asn="AS1"),
        _probed("10.2.0.1", source="b", country="DE", asn="AS2"),
        _probed("10.3.0.1", source="a", country="US", asn="AS1"),
    ]
    rep = dedupe_report(sel)
    assert rep["exits"] == 3
    assert rep["net24"] == 3
    assert rep["countries"] == 2
    assert rep["sources"] == {"a": 2, "b": 1}


def _probed(ip, *, source="a", country=None, asn=None):
    c = EgressCandidate(source=source, protocol="http", endpoint=f"{ip}:80",
                        country=country, asn=asn)
    from vpngate_egress.pool import ProbedCandidate
    return ProbedCandidate(candidate=c, exit_ip=ip, verified=True)


# ---------------------------------------------------------------------------
# probe / history / score / select
# ---------------------------------------------------------------------------

async def _fake_probe(proxy_url, timeout=None):
    # Deterministic guess: last octet tells us the exit and success.
    host = proxy_url.split("://")[1].split(":")[0]
    last = int(host.split(".")[-1])
    ok = last % 4 != 0  # some fail
    return {
        "exit_ip": host if ok else None,
        "verified": ok,
        "error": None if ok else "refused",
        "latency_ms": 150.0 if ok else None,
    }


def test_probe_candidates_verifies():
    cands = [
        EgressCandidate(source="a", protocol="http", endpoint="10.0.0.1:80"),
        EgressCandidate(source="a", protocol="http", endpoint="10.0.0.4:80"),  # last%4==0 -> fail
        EgressCandidate(source="a", protocol="openvpn", endpoint="10.0.0.9:1194",
                        ovpn_config="client\n"),  # skipped (no proxy)
    ]
    probed = asyncio.run(probe_candidates(cands, probe_fn=_fake_probe))
    assert len(probed) == 2  # openvpn dropped in probe
    verified = [p for p in probed if p.verified]
    assert len(verified) == 1
    assert verified[0].proxy_url == "http://10.0.0.1:80"


def test_candidate_history_ban_and_reputation(tmp_path):
    h = CandidateHistory(tmp_path / "hist.json")
    h.record_failure("a", "1.1.1.1:80")
    h.record_failure("a", "1.1.1.1:80")
    h.record_failure("a", "1.1.1.1:80")  # third failure -> ban
    assert h.is_banned("a", "1.1.1.1:80")
    assert h.reputation("a", "1.1.1.1:80") == 0.0

    h.record_success("b", "2.2.2.2:80", exit_ip="9.9.9.9")
    assert h.verified_exit_ip("b", "2.2.2.2:80") == "9.9.9.9"
    assert h.reputation("b", "2.2.2.2:80") == 1.0
    # Reload from disk persists.
    h2 = CandidateHistory(tmp_path / "hist.json")
    assert h2.verified_exit_ip("b", "2.2.2.2:80") == "9.9.9.9"


def test_probe_skips_banned_candidates(tmp_path):
    h = CandidateHistory(tmp_path / "hist.json", ban_after_failures=2)
    h.record_failure("a", "10.1.1.1:80")
    h.record_failure("a", "10.1.1.1:80")
    cands = [EgressCandidate(source="a", protocol="http", endpoint="10.1.1.1:80")]
    probed = asyncio.run(probe_candidates(cands, probe_fn=_fake_probe, history=h))
    assert len(probed) == 1
    assert probed[0].error == "banned-by-history"


def test_select_pool_respects_source_caps_and_diversity():
    from vpngate_egress.pool import ProbedCandidate

    cands = []
    # 24 from source a (different IPs / different last octets -> distinct /24 mostly)
    for i in range(1, 25):
        c = EgressCandidate(source="a", protocol="http", endpoint=f"10.{i}.0.1:80",
                            asn="AS_A")
        cands.append(ProbedCandidate(candidate=c, exit_ip=f"10.{i}.0.1", verified=True))
    # 24 from source b, though some overlap on ASN to test diversity bonus
    for i in range(1, 25):
        c = EgressCandidate(source="b", protocol="http", endpoint=f"10.{i}.0.2:80",
                            asn=f"AS_B{i}")
        cands.append(ProbedCandidate(candidate=c, exit_ip=f"10.{i}.0.2", verified=True))

    caps = {"a": 12, "b": 12}  # each source capped at 12 active
    sel = select_pool(cands, target_active=24, source_caps=caps)
    assert len(sel.active) == 24
    counts = {}
    for p in sel.active:
        counts[p.source] = counts.get(p.source, 0) + 1
    assert counts["a"] == 12
    assert counts["b"] == 12
    assert len({p.exit_ip for p in sel.active}) == 24


def test_select_pool_spares_are_verified_only():
    from vpngate_egress.pool import ProbedCandidate

    # Two verified, one unverified. Even with room for warm spares, the unverified
    # candidate must never enter active OR spares.
    cands = [
        ProbedCandidate(EgressCandidate(source="a", protocol="http", endpoint="1.1.1.1:80"),
                        exit_ip="1.1.1.1", verified=True),
        ProbedCandidate(EgressCandidate(source="b", protocol="http", endpoint="2.2.2.2:80"),
                        exit_ip="2.2.2.2", verified=True),
        ProbedCandidate(EgressCandidate(source="c", protocol="http", endpoint="3.3.3.3:80"),
                        exit_ip="3.3.3.3", verified=False),
    ]
    sel = select_pool(cands, target_active=10, target_healthy=10)
    all_chosen = [*sel.active, *sel.spares]
    assert all(p.verified for p in all_chosen)
    assert len(all_chosen) == 2
    assert "3.3.3.3" not in {p.exit_ip for p in all_chosen}


def test_select_pool_caps_are_soft():
    from vpngate_egress.pool import ProbedCandidate

    # 20 candidates all from the same source, capped at 5. Since target_active can't be
    # filled from diversity alone, the pool overfills that source instead of stalling.
    cands = [
        ProbedCandidate(EgressCandidate(source="a", protocol="http",
                                        endpoint=f"10.{i}.0.1:80", asn=f"AS{i}"),
                        exit_ip=f"10.{i}.0.1", verified=True)
        for i in range(1, 21)
    ]
    sel = select_pool(cands, target_active=10, target_healthy=10, source_caps={"a": 5})
    assert len(sel.active) == 10  # filled past the cap once diversity ran out
    counts = {}
    for p in sel.active:
        counts[p.source] = counts.get(p.source, 0) + 1
    assert counts["a"] == 10





def test_render_worker_env_only_raw_proxies():
    from vpngate_egress.pool import ProbedCandidate, PoolSelection
    actives = [
        ProbedCandidate(EgressCandidate(source="a", protocol="socks5", endpoint="1.1.1.1:1080"),
                        exit_ip="1.1.1.1", verified=True),
        ProbedCandidate(EgressCandidate(source="v", protocol="openvpn", endpoint="9.9.9.9:1194",
                                        ovpn_config="client\n"), exit_ip="9.9.9.9", verified=True),
    ]
    sel = PoolSelection(active=actives)
    env = render_worker_env(sel)
    assert env == "egress-01=socks5h://1.1.1.1:1080"  # openvpn omitted


def test_score_prefers_diverse_asn_and_low_latency():
    c1 = EgressCandidate(source="a", protocol="http", endpoint="1.1.1.1:80", asn="AS_A", latency_ms=100)
    c2 = EgressCandidate(source="b", protocol="http", endpoint="2.2.2.2:80", asn="AS_B", latency_ms=3000)
    s1 = score_candidate(c1, active_asns={"AS_B"}, active_subnets={""})
    s2 = score_candidate(c2, active_asns={"AS_B"}, active_subnets={""})
    assert s1 > s2


def test_pool_end_to_end_with_fake_probe(tmp_path, monkeypatch):
    # Full run_pool path with a cheap fake probe via monkeypatch.
    import vpngate_egress.pool as pool_mod

    async def fake_probe_all(cands, **kw):
        return await probe_candidates(cands, probe_fn=_fake_probe, **kw)

    # Provide canned candidates through a fake source.
    class _S:
        name = "test"
        async def fetch(self):
            return [EgressCandidate(source="test", protocol="http",
                                    endpoint=f"10.0.0.{i}:80") for i in range(1, 10)]

    monkeypatch.setattr(pool_mod, "probe_candidates", fake_probe_all)
    orig_fetch = pool_mod.fetch_all

    async def fake_fetch_all(sources=None, **kw):
        _ = sources
        return await _S().fetch()

    monkeypatch.setattr(pool_mod, "fetch_all", fake_fetch_all)

    history = CandidateHistory(tmp_path / "hist.json", ban_after_failures=2)
    monkeypatch.setenv("EGRESS_TARGET_UNIQUE_EXITS", "2")
    sel = asyncio.run(pool_mod.run_pool([_S()], history=history))
    assert len(sel.active) >= 1


# ---------------------------------------------------------------------------
# New multi-source adapter set (geonode / proxifly / relayglass / databay /
# jetkai / hproxy + plain GitHub lists). These cover the feed-shape variety:
# JSON with `data` array, JSON with `proxies` array, per-protocol JSON keys,
# per-protocol plain files, and plain ip:port lists.
# ---------------------------------------------------------------------------

def _protos(cands):
    out = {}
    for c in cands:
        out[c.protocol] = out.get(c.protocol, 0) + 1
    return out


class _FakeFeed:
    """Returns ``body`` for the first requested URL, then empty for the rest.

    The shared ``_FakeClient`` hands every URL the same body, which inflates counts for
    multi-URL sources (each protocol file re-parses the same feed). This mirrors a source
    where only the first protocol file yields entries, so exact counts hold.
    """

    def __init__(self, body: str) -> None:
        self._body = body
        self._served = False

    async def get(self, url, timeout=None, follow_redirects=True):
        if self._served:
            return _FakeResponse("")
        self._served = True
        return _FakeResponse(self._body)


def _run(fn):
    return asyncio.run(fn)


# --- geonode: JSON `data` array with `protocols` list ----------------------
def test_geonode_parses_data_array():
    payload = {
        "data": [
            {"ip": "1.1.1.1", "port": "8080", "protocols": ["http"]},
            {"ip": "2.2.2.2", "port": "1080", "protocols": ["socks5", "socks4"]},
            {"ip": "3.3.3.3", "port": "3128", "protocols": ["https"], "countryCode": "US"},
            {"ip": "no-port", "port": ""},
        ]
    }
    import json
    src = GeonodeSource(client=_FakeClient(json.dumps(payload)))
    cands = _run(src.fetch())
    assert len(cands) == 3  # socks4 dropped
    assert _protos(cands) == {"http": 1, "socks5": 1, "https": 1}


# --- relayglass: all.json with per-record protocol + metadata ---------------
def test_relayglass_json_with_uptime_and_country():
    import json
    payload = json.dumps([
        {"ip": "9.9.9.9", "port": 80, "protocol": "http",
         "country_code": "DE", "response_ms": 120, "uptime_pct": 98,
         "anonymity": "elite"},
        {"ip": "8.8.8.8", "port": 443, "protocol": "https", "anonymity": "anonymous"},
    ])
    src = RelayglassSource(client=_FakeClient(payload))
    cands = _run(src.fetch())
    assert len(cands) == 2
    de = [c for c in cands if c.endpoint == "9.9.9.9:80"][0]
    assert de.country == "DE"
    assert de.latency_ms == 120
    assert de.uptime == 0.98
    assert de.anonymity == "elite"


def test_relayglass_falls_back_to_txt():
    # JSON URL raises (client always returns the same body, but we force a non-JSON
    # body so json.loads fails and the plain-text fallback is exercised).
    src = RelayglassSource(client=_FakeClient("http://5.5.5.5:8080\n"))
    cands = _run(src.fetch())
    assert cands and _protos(cands).get("http") >= 1


# --- proxifly / databay / jetkai / hproxy: per-protocol plain files ----------
def test_proxifly_parses_typed_lines_and_consumable_only():
    src = ProxiflySource(client=_FakeFeed(
        "http://1.1.1.1:80\nhttps://2.2.2.2:443\nsocks5://3.3.3.3:1080\n"
        "socks4://4.4.4.4:1081\n"
    ))
    cands = _run(src.fetch())
    assert _protos(cands) == {"http": 1, "https": 1, "socks5": 1}


def test_proxifly_missing_gettext_regression():
    # Guards the import regression where fetch returned 0 because get_text wasn't
    # imported (would otherwise be a silent NameError swallowed per-URL).
    src = ProxiflySource(client=_FakeFeed("http://1.1.1.1:80\n"))
    cands = _run(src.fetch())
    assert len(cands) == 1


def test_plain_github_sources_parse_and_drop_socks4():
    for cls in (TheSpeedXSource, Zaeem20Source, ShiftyTRSource, DpangestuwSource):
        src = cls(client=_FakeFeed(
            "http://1.1.1.1:80\nsocks5://2.2.2.2:1080\nsocks4://3.3.3.3:1081\n"
        ))
        cands = _run(src.fetch())
        protos = _protos(cands)
        assert protos.get("socks5") == 1
        assert "socks4" not in protos
        assert all(c.source == src.name for c in cands)


def test_plain_list_source_default_proto_when_bare():
    src = TheSpeedXSource(client=_FakeFeed("4.4.4.4:3128\n"))
    cands = _run(src.fetch())
    assert any(c.protocol == "http" and c.endpoint == "4.4.4.4:3128" for c in cands)


def test_plain_list_source_skips_failed_urllines():
    # A subclass whose first URL raises (client raises) must not abort the whole fetch.
    class Boom:
        async def get(self, url, timeout=None, follow_redirects=True):
            if "http.txt" in url:
                raise RuntimeError("boom")
            return _FakeResponse("socks5://7.7.7.7:1080\n")

    src = TheSpeedXSource(client=Boom())
    cands = _run(src.fetch())
    assert any(c.protocol == "socks5" and c.endpoint == "7.7.7.7:1080" for c in cands)


# --- build_sources registers the full set with expected caps -----------------
def test_build_sources_includes_new_feeds():
    names = [s.name for s in build_sources()]
    for want in ("geonode", "proxifly", "relayglass", "databay", "jetkai",
                 "hproxy", "thespeedx", "zaeem20", "shiftytr", "dpangestuw"):
        assert want in names


# --- raw_proxy per-source contribution report --------------------------------
def test_per_source_report_counts_fetched_deduped_verified_new_exits():
    from vpngate_egress.controllers import _per_source_report
    from vpngate_egress.pool import ProbedCandidate, PoolSelection

    # raw candidates (post-fetch)
    raw = [
        EgressCandidate(source="geonode", protocol="http", endpoint="1.1.1.1:80"),
        EgressCandidate(source="geonode", protocol="http", endpoint="2.2.2.2:80"),
        EgressCandidate(source="relayglass", protocol="http", endpoint="3.3.3.3:80"),
    ]
    # dedupe removes the duplicate endpoint from geonode
    deduped = [raw[0], raw[2]]

    # probed results: two verified, one from each source
    p1 = ProbedCandidate(raw[0], exit_ip="9.9.9.9", verified=True)   # geonode
    p2 = ProbedCandidate(raw[2], exit_ip="8.8.8.8", verified=True)   # relayglass
    selection = PoolSelection(active=[p1], spares=[p2])

    # fake state: one existing raw_proxy worker already owns 9.9.9.9, so geonode's
    # exit is NOT new; relayglass's 8.8.8.8 IS new.
    class FakeWorker:
        def __init__(self, backend, exit_ip):
            self.backend = backend
            self.exit_ip = exit_ip

    class FakeState:
        def __init__(self):
            self._workers = [FakeWorker("raw_proxy", "9.9.9.9")]

        async def workers(self):
            return self._workers

    report = asyncio.run(
        _per_source_report(FakeState(), raw, deduped, [p1, p2], selection, prior_exits={"9.9.9.9"})
    )

    assert report["geonode"]["candidates_fetched"] == 2
    assert report["geonode"]["new_candidates_after_global_dedupe"] == 1
    assert report["geonode"]["verified"] == 1
    assert report["geonode"]["new_unique_exit_ips"] == 0  # 9.9.9.9 already present

    assert report["relayglass"]["candidates_fetched"] == 1
    assert report["relayglass"]["verified"] == 1
    assert report["relayglass"]["new_unique_exit_ips"] == 1  # 8.8.8.8 is new


# ---------------------------------------------------------------------------
# Validated / pre-filtered sources: worldpool, clearproxy, vpslab, vakhov,
# openproxyhub. These are the feeds that already liveness-check upstream.
# ---------------------------------------------------------------------------
def test_worldpool_json_host_key_parses():
    # worldpool record: `host` + `port` separate (id = "host:port").
    import json
    payload = json.dumps([
        {"id": "1.2.3.4:8443", "host": "1.2.3.4", "port": 8443, "protocol": "http",
         "anonymity": "elite", "latency_ms": 18, "hijacked": False,
         "reliability_pct": 0.95, "country": "US"},
        {"id": "5.6.7.8:1080", "host": "5.6.7.8", "port": 1080, "protocol": "socks5",
         "anonymity": "anonymous"},
    ])
    src = WorldpoolSource(client=_FakeFeed(payload))
    cands = _run(src.fetch())
    assert len(cands) == 2
    assert cands[0].protocol == "http" and cands[0].endpoint == "1.2.3.4:8443"
    assert cands[0].anonymity == "elite" and cands[0].country == "US"
    assert cands[1].protocol == "socks5" and cands[1].endpoint == "5.6.7.8:1080"


def test_clearproxy_json_all_parses_per_protocol():
    import json
    payload = json.dumps([
        {"ip": "9.9.9.9", "port": 80, "country": "DE", "asn": 2514,
         "protocol": "http", "speed_ms": "22.5", "anonymity": "anonymous"},
        {"ip": "8.8.8.8", "port": 4145, "country": "US", "asn": 22773,
         "protocol": "socks5", "anonymity": "elite"},
    ])
    # Same body is fed to both http/json and socks5/json URLs; verify the union holds.
    src = ClearProxySource(client=_FakeClient(payload))
    cands = _run(src.fetch())
    assert any(c.protocol == "http" and c.endpoint == "9.9.9.9:80" for c in cands)
    assert any(c.protocol == "socks5" and c.endpoint == "8.8.8.8:4145" for c in cands)


def test_vpslab_vakhov_skip_comment_headers():
    body = ("# Updated Proxies: 2026-09-01 06:40 UTC\n"
            "# Protocol: http | SSL: all | Anonymity: all\n"
            "164.92.182.55:8080\n"
            "9.9.9.9:3128\n")
    src = VPSLabSource(client=_FakeFeed(body))
    cands = _run(src.fetch())
    assert all(c.protocol == "http" for c in cands)
    assert len(cands) == 2

    src2 = VakhovSource(client=_FakeFeed(body))
    cands2 = _run(src2.fetch())
    assert len(cands2) == 2


def test_openproxyhub_tolerates_empty_feeds():
    # All OPH feeds can momentarily be [] mid-refresh; must yield 0, never raise.
    src = OpenProxyHubSource(client=_FakeClient("[]"))
    cands = _run(src.fetch())
    assert cands == []


def test_validate_sources_registered_and_capped():
    from vpngate_egress import pool as pool_mod
    names = [s.name for s in build_sources()]
    for want in ("worldpool", "openproxyhub", "clearproxy", "vpslab", "vakhov"):
        assert want in names
    for want in ("worldpool", "openproxyhub", "clearproxy", "vpslab", "vakhov"):
        assert pool_mod.DEFAULT_SOURCE_CAPS.get(want, 0) > 0
