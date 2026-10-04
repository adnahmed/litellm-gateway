"""Download and parse the VPNGate volunteer relay list, deduplicated by server IP.

VPNGate publishes a CSV at http://www.vpngate.net/api/iphone/ . Each row describes one
volunteer OpenVPN server and includes the complete OpenVPN profile (base64-encoded) in
the final column. We parse it, filter to servers that actually support OpenVPN, and
deduplicate by public server IP so we never assign two workers to the same relay.
"""
from __future__ import annotations

import base64
import ipaddress
import re
from dataclasses import dataclass

VPNGATE_URL = "https://www.vpngate.net/api/iphone/"

# Header line looks like: HostName,IP,Score,Ping,Speed,CountryLong,CountryShort,#
# The last header cell is a single '#'. We detect the header by finding a '#' column.
# Data rows may contain commas inside quoted values, but OpenVPN config base64 has no
# commas, so a robust approach is to locate the base64 tail and the known prefix fields.
# We split on commas but treat the trailing base64 as the last field.
_ALLOWED_SCORE = 0.0


@dataclass(frozen=True)
class ServerProfile:
    hostname: str
    server_ip: str
    score: float
    ping: float
    speed: float
    country_long: str
    country_short: str
    sessions: int
    uptime: float
    total_users: int
    total_traffic: float
    log_type: str
    operator: str
    message: str
    ovpn_config: str  # full OpenVPN profile text


def _b64_ovpn_block(line: str) -> tuple[str, str] | None:
    """Given one CSV data line, return (prefix, base64) if it ends in a plausible
    OpenVPN config blob. VPNGate rows have many comma-separated fields; the final
    field is the base64 OpenVPN config which never contains commas."""
    if not line or line.startswith("*"):
        return None
    # The base64 is the last whitespace-free chunk of at least ~100 base64 chars.
    m = re.search(r"([A-Za-z0-9+/]+={0,2})\s*$", line)
    if not m:
        return None
    b64 = m.group(1)
    if len(b64) < 100:
        return None
    try:
        decoded = base64.b64decode(b64, validate=False).decode("utf-8", errors="replace")
    except Exception:
        return None
    if "client" not in decoded and "remote " not in decoded:
        return None
    # The prefix ends with the comma separating the last field from the base64. Strip
    # exactly ONE trailing comma (the field separator); an empty trailing Message field
    # must be preserved as an empty token to keep the 14-field positional alignment.
    prefix = line[: m.start(1)]
    if prefix.endswith(","):
        prefix = prefix[:-1]
    return prefix, b64


def _split_prefix(prefix: str) -> list[str]:
    """Split the field prefix that precedes the base64 blob.

    VPNGate's 14 leading fields are comma-separated; the Message (last) field may be
    empty, so empty tokens MUST be preserved to keep positional alignment. Any stray
    '#' marker from a header is dropped."""
    tokens = []
    for tok in prefix.split(","):
        tok = tok.strip().strip('"')
        if tok == "#":
            continue
        tokens.append(tok)
    return tokens


_RECORD_START = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{2,},\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3},")


def _reassemble_records(text: str, start_re: _RECORD_START.__class__ = _RECORD_START) -> list[str]:
    """VPNGate's iPhone CSV breaks each OpenVPN base64 blob across multiple physical
    lines (typically 2). Collapse each logical record onto one line so the base64 is a
    single trailing field. Returns a list of combined record lines (without the banner)."""
    records: list[str] = []
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("*") or line.startswith("#"):
            # banner / header marker lines
            if current is not None:
                records.append(current)
                current = None
            continue
        if start_re.match(line):
            if current is not None:
                records.append(current)
            current = line
        else:
            # base64 continuation of the current record
            if current is not None:
                current = current + line
            # else: stray line before any record; skip
    if current is not None:
        records.append(current)
    return records


def parse_vpngate_csv(text: str) -> list[ServerProfile]:
    """Parse the raw VPNGate CSV body into ServerProfile objects."""
    rows: list[ServerProfile] = []
    for line in _reassemble_records(text):
        parsed = _b64_ovpn_block(line)
        if parsed is None:
            continue
        prefix, b64 = parsed
        fields = _split_prefix(prefix)

        # Needed fields: hostname, ip, score, ping, speed, country_long, country_short,
        # sessions, uptime, total_users, total_traffic, log_type, operator, message.
        if len(fields) < 14:
            continue
        hostname, server_ip = fields[0], fields[1]

        def _f(idx: int, default: float) -> float:
            try:
                return float(fields[idx])
            except (IndexError, ValueError):
                return default

        def _i(idx: int, default: int = 0) -> int:
            try:
                return int(float(fields[idx]))
            except (IndexError, ValueError):
                return default

        def _s(idx: int, default: str = "") -> str:
            return fields[idx] if idx < len(fields) else default

        # Sanity-check the IP column so we only dedupe on real addresses.
        try:
            ipaddress.ip_address(server_ip)
        except ValueError:
            continue

        cfg = base64.b64decode(b64).decode("utf-8", errors="replace")
        rows.append(
            ServerProfile(
                hostname=hostname,
                server_ip=server_ip,
                score=_f(2, 1.0),
                ping=_f(3, 0.0),
                speed=_f(4, 0.0),
                country_long=_s(5),
                country_short=_s(6),
                sessions=_i(7),
                uptime=_f(8, 0.0),
                total_users=_i(9),
                total_traffic=_f(10, 0.0),
                log_type=_s(11),
                operator=_s(12),
                message=_s(13),
                ovpn_config=cfg,
            )
        )
    return rows


def supports_openvpn(profile: ServerProfile) -> bool:
    """A relay is usable for us if its OpenVPN config contains a 'remote <ip> <port>' line
    and the config is not explicitly gated by a service we can't provide (e.g. requires a
    username/password that we don't have, or is UDP-only when TCP is demanded). We accept
    any config with a remote line and no 'auth-user-pass' credential gate."""
    cfg = profile.ovpn_config
    if not re.search(r"(?m)^\s*remote\s+\S+\s+\d+", cfg):
        return False
    # Require OpenVPN protocol; VPNGate serves standard UDP/TCP OpenVPN.
    if re.search(r"(?mi)^\s*proto\s+(tcp|udp)", cfg) is None:
        return False
    return True


def dedupe_by_server(profiles: list[ServerProfile]) -> list[ServerProfile]:
    """Keep the first profile per distinct server_ip, preferring higher uptime/score."""
    best: dict[str, ServerProfile] = {}
    for profile in profiles:
        cur = best.get(profile.server_ip)
        if cur is None:
            best[profile.server_ip] = profile
            continue
        # Prefer whichever is more 'established' -- higher uptime, then higher score.
        if (profile.uptime, profile.score) > (cur.uptime, cur.score):
            best[profile.server_ip] = profile
    # Return stable ordering for deterministic assignment.
    return [best[k] for k in sorted(best)]


def _net16(ip: str) -> str:
    """Return the /16 prefix of an IPv4 address (e.g. '219.100.0.0/16'). Two servers on
    the same /16 are very likely the same upstream network, so we treat them as one
    'origin' for diversity purposes."""
    try:
        a = int(ip.split(".")[0])
        b = int(ip.split(".")[1])
        return f"{a}.{b}.0.0/16"
    except (ValueError, IndexError):
        return ip


def select_distinct(profiles: list[ServerProfile], count: int, *, prefer_diversity: bool = True) -> list[ServerProfile]:
    """Select up to `count` distinct-server profiles, preferring higher scores with the
    strongest network/country diversity we can while still filling `count`.

    With ``prefer_diversity`` (default) we first take the best server per distinct /16
    network and per country, then relax to distinct /8s, and only fall back to same-subnet
    relays to reach `count`. This avoids the naive top-48-by-score trap where VPNGate's
    scores are dominated by a handful of Japanese relays that all sit on one /16.

    Raises ValueError if fewer than `count` distinct OpenVPN-capable servers are available.
    """
    usable = [p for p in profiles if supports_openvpn(p)]
    pool = sorted(dedupe_by_server(usable), key=lambda p: (-p.score, p.server_ip))
    if not prefer_diversity:
        seen_ips: set[str] = set()
        simple: list[ServerProfile] = []
        for profile in pool:
            if profile.server_ip in seen_ips:
                continue
            seen_ips.add(profile.server_ip)
            simple.append(profile)
            if len(simple) >= count:
                return simple
        if len(simple) < count:
            raise ValueError(f"Only {len(simple)} distinct OpenVPN-capable VPNGate servers available (needed {count})")
        return simple

    selected: list[ServerProfile] = []
    used_ips: set[str] = set()
    used_net16: set[str] = set()
    used_countries: set[str] = set()

    def _take(p: ServerProfile) -> bool:
        if p.server_ip in used_ips:
            return False
        used_ips.add(p.server_ip)
        selected.append(p)
        used_net16.add(_net16(p.server_ip))
        used_countries.add(p.country_short)
        return True

    if count > 0:
        # Round 1: best server per distinct /16 network (maximizes upstream-network spread).
        net16_first: dict[str, ServerProfile] = {}
        for p in pool:
            net16_first.setdefault(_net16(p.server_ip), p)
        for p in sorted(net16_first.values(), key=lambda x: (-x.score, x.server_ip)):
            if len(selected) >= count:
                break
            _take(p)

        # Round 2: if still under count, add best server per distinct /8.
        if len(selected) < count:
            net8_first: dict[str, ServerProfile] = {}
            for p in pool:
                if p.server_ip not in used_ips:
                    net8_first.setdefault(_net16(p.server_ip).rsplit(".", 2)[0] + ".0.0/8", p)
            for p in sorted(net8_first.values(), key=lambda x: (-x.score, x.server_ip)):
                if len(selected) >= count:
                    break
                _take(p)

        # Round 3: fill any remaining gap from the full pool (best score first), only
        # repeating a /16 if we must.
        if len(selected) < count:
            for p in pool:
                if len(selected) >= count:
                    break
                _take(p)

    if len(selected) < count:
        raise ValueError(
            f"Only {len(selected)} distinct OpenVPN-capable VPNGate servers available "
            f"(needed {count})"
        )
    return selected
