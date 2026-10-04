"""Tests for the sing-box egress backend (Decision #63 singbox controller)."""
from __future__ import annotations

import json

import pytest

from vpngate_egress.singbox_controller import (
    _build_node_config,
    _is_ipv4,
    _load_cursor,
    _node_key,
    _owns,
    _rotate_probe,
    _select_candidates,
    _socks_port,
    _verify_v4_exit,
    _worker_id,
)
from vpngate_egress.sources.singbox import (
    SingboxAu1rxxSource,
    SingboxRadikalSource,
    _candidates_from_outbounds,
    _outbounds_from_singbox_json,
)


def _ob(t: str, server: str, port: int, **kw) -> dict:
    d = {"type": t, "server": server, "server_port": port, "tag": f"{t}-{server}-{port}"}
    d.update(kw)
    return d


def server(source: str, ob: dict) -> str:
    return ob["server"]


def _feed(*obs: dict) -> bytes:
    return json.dumps({"outbounds": list(obs) + [
        {"type": "direct", "tag": "direct"}, {"type": "selector", "tag": "sel"}
    ]}).encode()


# --------------------------------------------------------------------------
# source adapter parsing
# --------------------------------------------------------------------------

def test_parse_supported_outbounds():
    f = _feed(
        _ob("vless", "1.1.1.1", 443, uuid="u", tls={"enabled": True}),
        _ob("vmess", "2.2.2.2", 80),
        _ob("trojan", "3.3.3.3", 443, password="p"),
        _ob("shadowsocks", "4.4.4.4", 8388, method="chacha20-ietf-poly1305"),
        _ob("hysteria2", "5.5.5.5", 443, password="p"),
    )
    data = json.loads(f.decode())
    obs = _outbounds_from_singbox_json(f)
    assert len(obs) == 5
    types = {o["type"] for o in obs}
    assert types == {"vless", "vmess", "trojan", "shadowsocks", "hysteria2"}


def test_parse_skips_non_routeable_and_malformed():
    f = _feed(
        {"type": "selector", "tag": "s"},
        {"type": "direct", "tag": "d"},
        {"type": "vless"},  # no server
        _ob("vless", "9.9.9.9", 99999),  # bad port
        _ob("trojan", "6.6.6.6", 443, password="p"),
    )
    obs = _outbounds_from_singbox_json(f)
    assert len(obs) == 1
    assert obs[0]["type"] == "trojan"
    assert obs[0]["server"] == "6.6.6.6"


def test_candidates_do_not_assume_server_is_measured_exit():
    outbounds = _outbounds_from_singbox_json(_feed(_ob("vless", "8.8.8.8", 443, uuid="u")))
    cands = _candidates_from_outbounds("0xradikal-singbox", outbounds)
    assert len(cands) == 1
    c = cands[0]
    assert c.protocol == "singbox"
    assert c.endpoint == "8.8.8.8:443"
    assert c.reported_exit_ip is None
    assert c.extra["singbox_outbound"]["type"] == "vless"
    assert c.is_proxy is False  # a candidate, not a worker


def test_radikal_source_resolves_artifact_from_index(monkeypatch):
    captured = {}

    async def fake_get(url, client, timeout=None):
        if "index.json" in url:
            captured["index"] = True
            return json.dumps({
                "cascade_categories": {"verified": {"files": {
                    "singbox_json": "https://raw.githubusercontent.com/0xRadikal/Free-v2ray-Configs/main/verified/singbox.json"
                }}}
            }).encode()
        captured["artifact"] = url
        return _feed(_ob("vless", "7.7.7.7", 443, uuid="u"))

    monkeypatch.setattr("vpngate_egress.sources.singbox._get_bytes", fake_get)
    src = SingboxRadikalSource()
    import asyncio
    cands = asyncio.run(src.fetch())
    assert captured.get("index") is True
    assert "verified/singbox.json" in captured.get("artifact", "")
    assert len(cands) == 1
    assert cands[0].extra["singbox_outbound"]["server"] == "7.7.7.7"


def test_au1rxx_source_falls_back_to_mirror(monkeypatch):
    calls = []

    async def fake_get(url, client, timeout=None):
        calls.append(url)
        if "cdn.jsdelivr.net" in url:
            return _feed(_ob("vmess", "9.9.9.9", 80))
        raise RuntimeError("boom")

    monkeypatch.setattr("vpngate_egress.sources.singbox._get_bytes", fake_get)
    src = SingboxAu1rxxSource()
    import asyncio
    cands = asyncio.run(src.fetch())
    assert calls[0].startswith("https://raw.githubusercontent")
    assert calls[1].startswith("https://cdn.jsdelivr.net")
    assert len(cands) == 1


# --------------------------------------------------------------------------
# identity / port determinism
# --------------------------------------------------------------------------

def test_worker_id_deterministic_and_source_scoped():
    a = _worker_id("0xradikal", "1.1.1.1:443")
    b = _worker_id("0xradikal", "1.1.1.1:443")
    c = _worker_id("au1rxx", "1.1.1.1:443")
    assert a == b
    assert a != c
    assert a.startswith("singbox-0xradikal-")
    assert len(a) == len("singbox-0xradikal-") + 10


def test_socks_port_in_range_and_stable():
    for node in ("1.1.1.1:443", "2.2.2.2:8388", "3.3.3.3:2053"):
        for _ in range(3):
            p = _socks_port(node)
            assert 20000 <= p < 30000
        assert _socks_port(node) == _socks_port(node)


def test_worker_id_stable_for_same_node_across_calls():
    out = []
    for _ in range(5):
        w = _worker_id("0xradikal", _node_key(_ob("vless", "10.0.0.1", 443)))
        out.append(w)
    assert len(set(out)) == 1


# --------------------------------------------------------------------------
# node config materialization
# --------------------------------------------------------------------------

def test_build_node_config_socks_inbound_route_final():
    ob = _ob("vless", "10.0.0.1", 443, uuid="u", tls={"enabled": True})
    cfg = _build_node_config(ob, 21300)
    assert cfg["inbounds"][0]["type"] == "socks"
    assert cfg["inbounds"][0]["listen_port"] == 21300
    assert cfg["inbounds"][0]["listen"] == "0.0.0.0"
    # Only the node is imported; no direct escape hatch is installed.
    assert cfg["outbounds"][0]["type"] == "vless"
    assert len(cfg["outbounds"]) == 1
    assert cfg["route"]["final"] == "node"
    assert cfg["outbounds"][0]["domain_resolver"] == "bootstrap"
    assert cfg["dns"]["servers"] == [{"type": "local", "tag": "bootstrap"}]
    # the materialized node must embed the exact upstream fields
    assert cfg["outbounds"][0]["server"] == "10.0.0.1"
    assert cfg["outbounds"][0]["uuid"] == "u"


# --------------------------------------------------------------------------
# strict family-matched IPv4 verification
# --------------------------------------------------------------------------

def test_is_ipv4():
    assert _is_ipv4("1.2.3.4")
    assert _is_ipv4(" 203.0.113.5 ")
    assert not _is_ipv4(None)
    assert not _is_ipv4("")
    assert not _is_ipv4("2001:db8::1")  # IPv6 must be rejected in v4 mode
    assert not _is_ipv4("not-an-ip")


class _Resp:
    def __init__(self, text, status=200):
        self.text = text
        self.status_code = status

    def raise_for_status(self):
        if self.status_code != 200:
            import httpx
            raise httpx.HTTPStatusError("bad", request=None, response=self)


from contextlib import asynccontextmanager


class _ScriptedClient:
    """httpx.AsyncClient stand-in: async-context-manager returning canned responses."""

    def __init__(self, responses):
        self.responses = responses

    async def get(self, url, **k):
        if url not in self.responses:
            raise RuntimeError(f"unexpected url {url}")
        return self.responses[url]

    @asynccontextmanager
    async def stream(self, method, url):
        # Adapt the legacy response fixtures to real HTTPX streamed responses.
        import httpx
        response = await self.get(url)
        yield httpx.Response(response.status_code, text=response.text,
                             request=httpx.Request(method, url))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _run_v4_verify(responses, monkeypatch):
    import asyncio
    monkeypatch.setattr("httpx.AsyncClient", lambda *a, **k: _ScriptedClient(responses))
    return asyncio.run(_verify_v4_exit("socks5://host:20000", timeout=10))


def test_verify_v4_agrees(monkeypatch):
    res = _run_v4_verify({
        "https://api.ipify.org": _Resp("8.8.8.8\n"),
        "https://ipv4.icanhazip.com": _Resp("8.8.8.8\n"),
    }, monkeypatch)
    assert res["verified"] is True
    assert res["exit_ip"] == "8.8.8.8"


def test_verify_v4_mismatch_not_verified(monkeypatch):
    res = _run_v4_verify({
        "https://api.ipify.org": _Resp("1.2.3.4\n"),
        "https://ipv4.icanhazip.com": _Resp("5.6.7.8\n"),
    }, monkeypatch)
    assert res["verified"] is False
    assert res["exit_ip"] is None
    assert "mismatch" in (res["error"] or "")


def test_verify_v4_non_ipv4_response_not_verified(monkeypatch):
    res = _run_v4_verify({
        "https://api.ipify.org": _Resp("2001:db8::1\n"),
        "https://ipv4.icanhazip.com": _Resp("2001:db8::1\n"),
    }, monkeypatch)
    assert res["verified"] is False


def test_verify_v4_exception_not_verified(monkeypatch):
    class _Explodes(_ScriptedClient):
        async def get(self, url, **k):
            raise RuntimeError("boom")

    import asyncio
    monkeypatch.setattr("httpx.AsyncClient", lambda *a, **k: _Explodes({}))
    res = asyncio.run(_verify_v4_exit("socks5://host:20000", timeout=10))
    assert res["verified"] is False
    assert res["error"] == "reflector_quorum_not_reached"
    from vpngate_egress.verification import reflector_urls
    assert res["error_counts"]["RuntimeError"] == len(reflector_urls())
    assert "boom" not in json.dumps(res)


# --------------------------------------------------------------------------
# ownership / replenishment helper
# --------------------------------------------------------------------------

def test_owns():
    owned = {"singbox-0xradikal-aaa": "1.2.3.4"}
    assert _owns(owned, "singbox-0xradikal-aaa", "1.2.3.4") is True
    assert _owns(owned, "singbox-0xradikal-aaa", "9.9.9.9") is False
    assert _owns(owned, "singbox-0xradikal-bbb", "1.2.3.4") is False
    assert _owns({}, "x", "1.2.3.4") is False


# --------------------------------------------------------------------------
# candidate scheduling: rotated probe window + source interleave
# --------------------------------------------------------------------------

def _node(source, server, port):
    return (source, _ob("vless", server, port, uuid="u"))


def test_rotate_probe_advances_cursor_and_wraps(tmp_path, monkeypatch):
    import vpngate_egress.singbox_controller as sc

    monkeypatch.setattr(sc, "CURSOR_PATH", tmp_path / "cursor.json")
    items = [_node("0xradikal", f"10.0.0.{i}", 443) for i in range(5)]
    assert sc._load_cursor() == 0
    w1 = sc._rotate_probe(items, max_candidates=3)
    assert [server(s, ob) for s, ob in w1] == ["10.0.0.0", "10.0.0.1", "10.0.0.2"]
    assert sc._load_cursor() == 3
    w2 = sc._rotate_probe(items, max_candidates=3)
    assert [server(s, ob) for s, ob in w2] == ["10.0.0.3", "10.0.0.4", "10.0.0.0"]
    assert sc._load_cursor() == 6


def test_rotate_probe_empty_returns_empty(tmp_path, monkeypatch):
    import vpngate_egress.singbox_controller as sc

    monkeypatch.setattr(sc, "CURSOR_PATH", tmp_path / "cursor.json")
    assert sc._rotate_probe([], max_candidates=3) == []


def test_select_candidates_interleaves_both_sources(tmp_path, monkeypatch):
    import vpngate_egress.singbox_controller as sc
    from vpngate_egress.candidate_history import CandidateHistory

    monkeypatch.setattr(sc, "CURSOR_PATH", tmp_path / "cursor.json")
    history = CandidateHistory()
    per_source = {
        "0xradikal": [{"outbound": _ob("vless", f"10.0.0.{i}", 443)} for i in range(3)],
        "au1rxx": [{"outbound": _ob("vless", f"20.0.0.{i}", 443)} for i in range(3)],
    }
    re_verify, probe = sc._select_candidates(
        per_source, history,
        available_exits=set(), registered_ids=set(),
        max_candidates=6, target_healthy=10,
    )
    assert re_verify == []
    assert [server(s, ob) for s, ob in probe] == [
        "10.0.0.0", "20.0.0.0", "10.0.0.1", "20.0.0.1", "10.0.0.2", "20.0.0.2",
    ]


def test_select_candidates_reverify_and_skip_held_or_banned(tmp_path, monkeypatch):
    import vpngate_egress.singbox_controller as sc
    from vpngate_egress.candidate_history import CandidateHistory

    monkeypatch.setattr(sc, "CURSOR_PATH", tmp_path / "cursor.json")
    history = CandidateHistory()
    ob_reg = _ob("vless", "10.1.0.1", 443, uuid="u")
    ob_held = _ob("vless", "20.1.0.1", 443, uuid="u")
    ob_banned = _ob("vless", "30.1.0.1", 443, uuid="u")
    ob_fresh = _ob("vless", "40.1.0.1", 443, uuid="u")
    history.record_failure("0xradikal", sc._node_key(ob_banned), reason="boom")
    history.record_failure("0xradikal", sc._node_key(ob_banned), reason="boom")
    history.record_failure("0xradikal", sc._node_key(ob_banned), reason="boom")
    per_source = {"0xradikal": [
        {"outbound": ob_reg}, {"outbound": ob_held}, {"outbound": ob_banned}, {"outbound": ob_fresh},
    ]}
    reg_wid = sc._worker_id("0xradikal", sc._node_key(ob_reg))
    held_wid = sc._worker_id("0xradikal", sc._node_key(ob_held))
    # held host has already verified an exit that's in the pool
    history.record_success("0xradikal", sc._node_key(ob_held), exit_ip="88.88.88.88")
    re_verify, probe = sc._select_candidates(
        per_source, history,
        available_exits={"88.88.88.88"}, registered_ids={reg_wid, held_wid},
        max_candidates=10, target_healthy=10,
    )
    assert [server(s, ob) for s, ob in re_verify] == ["10.1.0.1", "20.1.0.1"]
    # held (exit already in pool) and banned are excluded from fresh probing
    assert [server(s, ob) for s, ob in probe] == ["40.1.0.1"]


def test_select_candidates_stops_probing_at_target(tmp_path, monkeypatch):
    import vpngate_egress.singbox_controller as sc
    from vpngate_egress.candidate_history import CandidateHistory

    monkeypatch.setattr(sc, "CURSOR_PATH", tmp_path / "cursor.json")
    history = CandidateHistory()
    per_source = {"0xradikal": [{"outbound": _ob("vless", f"10.0.0.{i}", 443)} for i in range(4)]}
    re_verify, probe = sc._select_candidates(
        per_source, history,
        available_exits={"1.1.1.1", "2.2.2.2", "3.3.3.3"}, registered_ids=set(),
        max_candidates=10, target_healthy=3,
    )
    assert re_verify == []
    assert probe == []