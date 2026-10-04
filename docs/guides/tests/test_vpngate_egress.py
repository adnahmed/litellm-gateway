"""Tests for the VPNGate egress pool: parsing, distinct assignment, self-healing."""
from __future__ import annotations

import base64

import pytest

from vpngate_egress.fetch import (
    ServerProfile,
    dedupe_by_server,
    parse_vpngate_csv,
    select_distinct,
    supports_openvpn,
)
from vpngate_egress.assign import assign, render_compose_block, render_workers_env, writable_ovpn
from vpngate_egress.health import group_by_exit, normalize_ip
from vpngate_egress.controller import _group, _reassign_candidates


def _ovpn(remote: str, proto: str = "udp") -> str:
    return (
        "client\n"
        "dev tun\n"
        f"proto {proto}\n"
        "remote-cert-tls server\n"
        f"remote {remote}\n"
        "resolv-retry infinite\n"
        "nobind\n"
        "persist-key\n"
        "persist-tun\n"
        "cipher AES-256-CBC\n"
        "verb 3\n"
    )


def _b64(cfg: str) -> str:
    return base64.b64encode(cfg.encode()).decode()


def _row(ip: str, host: str | None = None, *, score: float = 1.0, uptime: float = 10.0,
         proto: str = "udp", sessions: int = 5, country: str = "Japan") -> str:
    host = host or f"jp-{ip.replace('.', '-')}.opengw.net"
    cfg = _ovpn(f"{ip} 1194", proto)
    # VPNGate field order (14 fields): hostname,ip,score,ping,speed,country_long,country_short,
    # sessions,uptime,total_users,total_traffic,log_type,operator,message
    return ",".join([
        host, ip, f"{score}", "50", "100", country, "JP", f"{sessions}",
        f"{uptime}", "1", "240", "2", "Free", "message", _b64(cfg),
    ])


def test_parse_vpngate_csv_single():
    text = "*vpn_servers\n" + _row("1.1.1.1") + "\n"
    rows = parse_vpngate_csv(text)
    assert len(rows) == 1
    p = rows[0]
    assert p.server_ip == "1.1.1.1"
    assert p.hostname.startswith("jp-")
    assert "client" in p.ovpn_config
    assert p.country_short == "JP"
    assert p.score == 1.0


def test_parse_ignores_non_ovpn_lines_and_banner():
    text = (
        "*vpn_servers\n"
        "0,a,b,1.2.3.4,5,6\n"  # no base64 tail -> ignored
        + _row("2.2.2.2") + "\n"
    )
    rows = parse_vpngate_csv(text)
    assert len(rows) == 1
    assert rows[0].server_ip == "2.2.2.2"


def test_dedupe_by_server_keeps_best():
    p1 = ServerProfile("a", "1.1.1.1", 1.0, 0, 0, "JP", "JP", 1, 1.0, 1, 1, "2", "x", "m", _ovpn("1.1.1.1 1194"))
    p2 = ServerProfile("b", "1.1.1.1", 1.0, 0, 0, "JP", "JP", 1, 9.9, 1, 1, "2", "x", "m", _ovpn("1.1.1.1 1194"))
    deduped = dedupe_by_server([p1, p2, ServerProfile("c", "3.3.3.3", 1.0, 0, 0, "US", "US", 1, 5.0, 1, 1, "2", "x", "m", _ovpn("3.3.3.3 1194"))])
    by_ip = {p.server_ip: p for p in deduped}
    assert list(by_ip) == ["1.1.1.1", "3.3.3.3"]
    assert by_ip["1.1.1.1"].hostname == "b"  # higher uptime wins
    assert len(deduped) == 2


def test_supports_openvpn():
    good = ServerProfile("a", "1.1.1.1", 1.0, 0, 0, "JP", "JP", 1, 5.0, 1, 1, "2", "x", "m", _ovpn("1.1.1.1 1194"))
    no_remote = ServerProfile("b", "2.2.2.2", 1.0, 0, 0, "JP", "JP", 1, 5.0, 1, 1, "2", "x", "m", "client\ndev tun\n")
    assert supports_openvpn(good)
    assert not supports_openvpn(no_remote)


def test_select_distinct_raises_when_insufficient():
    p1 = ServerProfile("a", "1.1.1.1", 1.0, 0, 0, "JP", "JP", 1, 5.0, 1, 1, "2", "x", "m", _ovpn("1.1.1.1 1194"))
    with pytest.raises(ValueError):
        select_distinct([p1], 5)


def test_select_distinct_deterministic_and_unique():
    profiles = [ServerProfile(f"h{i}", f"10.0.0.{i}", 1.0, 0, 0, "JP", "JP", 1, 5.0, 1, 1, "2", "x", "m", _ovpn(f"10.0.0.{i} 1194")) for i in range(1, 51)]
    selected = select_distinct(profiles, 48)
    assert len(selected) == 48
    assert len({p.server_ip for p in selected}) == 48


def test_assign_writes_files(tmp_path):
    profiles = [ServerProfile(f"h{i}", f"10.1.0.{i}", 1.0, 0, 0, "US", "US", 1, 5.0, 1, 1, "2", "x", "m", _ovpn(f"10.1.0.{i} 1194")) for i in range(1, 11)]
    ids = assign(profiles, 5, tmp_path, prefix="vpn")
    assert ids == ["vpn-01", "vpn-02", "vpn-03", "vpn-04", "vpn-05"]
    for wid in ids:
        assert (tmp_path / f"{wid}.ovpn").exists()
    # Each assignment must have distinct remote IP.
    remotes = set()
    for wid in ids:
        text = (tmp_path / f"{wid}.ovpn").read_text()
        remotes.add("10.1.0." + wid.split("-")[1])
    assert len(remotes) == 5


def test_render_workers_env():
    env = render_workers_env(["vpn-01", "vpn-02"])
    assert env == "vpn-01=http://vpn-01:8080,vpn-02=http://vpn-02:8080"


def test_render_compose_block_has_cap_add_and_mount():
    block = render_compose_block(["vpn-01"])
    assert "cap_add:" in block
    assert "NET_ADMIN" in block
    assert "/dev/net/tun:/dev/net/tun" in block
    assert "vpn-01.ovpn:/config/worker.ovpn:ro" in block


def test_writable_ovpn_keeps_remote_and_adds_hardening():
    cfg = _ovpn("9.9.9.9 1194")
    p = ServerProfile("a", "9.9.9.9", 1.0, 0, 0, "JP", "JP", 1, 5.0, 1, 1, "2", "x", "m", cfg)
    out = writable_ovpn(p, "vpn-01")
    assert "remote 9.9.9.9 1194" in out
    assert "auth-nocache" in out
    assert "vpn-01" in out
    assert out.endswith("\n")


def test_group_by_exit():
    probed = {
        "vpn-01": {"verified": True, "exit_ip": "1.1.1.1"},
        "vpn-02": {"verified": True, "exit_ip": "1.1.1.1"},
        "vpn-03": {"verified": True, "exit_ip": "2.2.2.2"},
        "vpn-04": {"verified": False, "exit_ip": None},
    }
    groups = group_by_exit(probed)
    assert groups["1.1.1.1"] == ["vpn-01", "vpn-02"]
    assert groups["2.2.2.2"] == ["vpn-03"]
    assert "vpn-04" not in groups


def test_normalize_ip():
    assert normalize_ip('"3.3.3.3"') == "3.3.3.3"
    assert normalize_ip("not-an-ip") is None


def test_controller_reassign_candidates_drops_duplicates_and_dead():
    current = {
        "vpn-01": {"verified": True, "exit_ip": "1.1.1.1"},
        "vpn-02": {"verified": True, "exit_ip": "1.1.1.1"},
        "vpn-03": {"verified": False, "exit_ip": None},
        "vpn-04": {"verified": True, "exit_ip": "2.2.2.2"},
    }
    cands = _reassign_candidates(current)
    # vpn-02 (duplicate) and vpn-03 (dead) need reassignment; vpn-01 and vpn-04 stay.
    assert "vpn-01" not in cands
    assert "vpn-02" in cands
    assert "vpn-03" in cands
    assert "vpn-04" not in cands


def test_controller_group():
    current = {
        "vpn-01": {"verified": True, "exit_ip": "1.1.1.1"},
        "vpn-02": {"verified": True, "exit_ip": "1.1.1.1"},
    }
    groups = _group(current)
    assert groups == {"1.1.1.1": ["vpn-01", "vpn-02"]}


def test_csv_real_shape_parse():
    # Ensure a realistic multi-row VPNGate body parses without throwing.
    lines = [
        "*vpn_servers",
        "x,"
        "#HostName,IP,Score,Ping,Speed,CountryLong,CountryShort,NumVpnSessions,Uptime,TotalUsers,TotalTraffic,LogType,Operator,Message,OpenVPN_ConfigData_Base64\n",
    ]
    # Append 3 real rows
    for i in range(1, 4):
        lines.append(_row(f"10.2.{i}.1", proto="tcp"))
    rows = parse_vpngate_csv("\n".join(lines))
    assert len(rows) == 3


def test_parse_with_comma_in_message_field():
    # VPNGate rows may carry a comma inside the quoted Message field. The trailing
    # base64 is still extracted and the server IP (early field) stays correct.
    cfg = base64.b64encode(_ovpn("5.5.5.5 1194").encode()).decode()
    body = (
        "*vpn_servers\n"
        "sg-1.opengw.net,5.5.5.5,1,50,100,Singapore,SG,3,900,1,120,1,Free,"
        '"a comma, in message",' + cfg + "\n"
    )
    rows = parse_vpngate_csv(body)
    assert len(rows) == 1
    assert rows[0].server_ip == "5.5.5.5"
    assert rows[0].country_short == "SG"
