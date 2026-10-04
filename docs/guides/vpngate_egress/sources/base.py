"""Generic egress candidate model and the Source adapter interface.

Every source adapter (VPNGate, ProxyScrape, IPLocate, monosans, Proxio, VPNBook, ...)
normalizes its feed into the same ``EgressCandidate`` object. The manager/pool code only
ever sees ``EgressCandidate``, so a new feed is one class, not a rewrite of the pool.

An ``EgressCandidate`` is either an OpenVPN route (carrying its full config) or a raw
HTTP/HTTPS/SOCKS5 proxy endpoint. Both produce a working http:// proxy URL (OpenVPN
routes become an ``http://`` tinyproxy CONNECT endpoint once a worker container is up;
raw proxies are consumed directly).
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field

PROXY_PROTOCOLS = {"http", "https", "socks5"}
OPENVPN_PROTOCOLS = {"openvpn", "openvpn_tcp", "openvpn_udp"}


@dataclass(frozen=True)
class EgressCandidate:
    """One normalized egress candidate from any source.

    Attributes:
        source:      source name, e.g. "vpngate" | "proxyscrape" | "monosans".
        protocol:    "openvpn" (plus tcp/udp variants) or a proxy protocol
                     ("http" | "https" | "socks5").
        endpoint:    For proxy candidates the ``host:port`` we connect to. For OpenVPN
                     candidates the relay's ``ip:port`` (informational; the real connect
                     comes from ``ovpn_config``).
        ovpn_config: Only for OpenVPN candidates -- the full config text.
        country:     ISO-3166 alpha-2 or a free-text country name, when known.
        asn:         AS number string (e.g. "AS12345"), when known.
        reported_exit_ip: The public exit IP the downstream consumer should see, when the
                     source publishes it (e.g. monosans). Lets us reject duplicate exits
                     before spending a worker slot.
        latency_ms:  Reported one-way/round-trip latency, when known.
        uptime:      Reported uptime fraction (0..1), when known.
        reliability: Reported reliability score (0..100), when known.
        anonymity:   "elite" | "anonymous" | "transparent" | None, when known.
        extra:       Source-specific metadata bag (kept for debugging).
    """

    source: str
    protocol: str
    endpoint: str
    ovpn_config: str | None = None
    country: str | None = None
    asn: str | None = None
    reported_exit_ip: str | None = None
    latency_ms: float | None = None
    uptime: float | None = None
    reliability: float | None = None
    anonymity: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def is_openvpn(self) -> bool:
        return self.protocol in OPENVPN_PROTOCOLS

    @property
    def is_proxy(self) -> bool:
        return self.protocol in PROXY_PROTOCOLS

    @property
    def proxy_url(self) -> str | None:
        """A directly-consumable proxy URL for raw proxy candidates.

        OpenVPN candidates have no standalone proxy URL until a worker container is up;
        they return None and the pool routes them through the Docker worker fleet.
        """
        if not self.is_proxy:
            return None
        scheme = self.protocol
        if scheme == "socks5":
            scheme = "socks5h"
        return f"{scheme}://{self.endpoint}"

    @property
    def dedup_endpoint_key(self) -> tuple[str, str, str]:
        """(protocol-family, ip, port) used to dedupe before probing."""
        host, port = _split_host_port(self.endpoint)
        family = "openvpn" if self.is_openvpn else "proxy"
        return family, host, port

    @property
    def host(self) -> str:
        host, _ = _split_host_port(self.endpoint)
        return host

    @property
    def port(self) -> int:
        _, port = _split_host_port(self.endpoint)
        return port


def _split_host_port(endpoint: str) -> tuple[str, str]:
    """Split a host:port endpoint into (host, port). Tolerates bare IPv6 brackets."""
    endpoint = endpoint.strip()
    if endpoint.startswith("["):
        # [::1]:8080
        if "]" in endpoint:
            host, _, rest = endpoint.partition("]")
            port = rest.lstrip(":")
            return host[1:], (port or "0")
        return endpoint, "0"
    if endpoint.count(":") == 1:
        host, port = endpoint.rsplit(":", 1)
        return host, port
    if endpoint.count(":") == 0:
        return endpoint, "0"
    # Bare IPv6 without port: treat whole as host.
    return endpoint, "0"


class Source(abc.ABC):
    """A named upstream feed. One ``fetch`` returns a snapshot of candidates."""

    #: Stable short identifier used to tag candidates, e.g. "monosans".
    name: str

    @abc.abstractmethod
    async def fetch(self) -> list[EgressCandidate]:
        """Return the current candidate list for this source. Never raise from the outer
        call: the pool catches exceptions per source."""

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"<{type(self).__name__} name={self.name!r}>"


def apply_anonymity_filter(candidate: EgressCandidate, allowed: set[str]) -> bool:
    """True when a candidate's anonymity (if reported by its source) is acceptable."""
    if candidate.anonymity is None:
        return True
    return candidate.anonymity.lower() in {a.lower() for a in allowed}
