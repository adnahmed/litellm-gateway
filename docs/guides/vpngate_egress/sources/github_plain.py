"""Plain-text GitHub proxy list adapters.

A cluster of popular, frequently-updated GitHub repos that publish simple
``protocol://ip:port`` / ``ip:port`` text lists (TheSpeedX, Zaeem20, ShiftyTR,
dpangestuw). Each is a thin subclass of the shared ``PlainListSource``.

These are raw candidate reservoirs -- none of them verify their own proxies as
rigorously as Relayglass/HProxy -- so the pool's own dual-reflector verification does
the heavy lifting. sock4-only feeds are dropped at parse time (the pool only consumes
http/https/socks5).
"""
from __future__ import annotations

from .common import PlainListSource

_RAW = "https://raw.githubusercontent.com"


class TheSpeedXSource(PlainListSource):
    name = "thespeedx"
    urls = [
        ("http", f"{_RAW}/TheSpeedX/PROXY-List/master/http.txt"),
        ("socks5", f"{_RAW}/TheSpeedX/PROXY-List/master/socks5.txt"),
    ]


class Zaeem20Source(PlainListSource):
    name = "zaeem20"
    urls = [
        ("http", f"{_RAW}/Zaeem20/FREE_PROXIES_LIST/master/http.txt"),
        ("socks5", f"{_RAW}/Zaeem20/FREE_PROXIES_LIST/master/socks5.txt"),
    ]


class ShiftyTRSource(PlainListSource):
    name = "shiftytr"
    urls = [
        ("http", f"{_RAW}/ShiftyTR/Proxy-List/master/http.txt"),
        ("http", f"{_RAW}/ShiftyTR/Proxy-List/master/https.txt"),
        ("socks5", f"{_RAW}/ShiftyTR/Proxy-List/master/socks5.txt"),
    ]


class DpangestuwSource(PlainListSource):
    name = "dpangestuw"
    urls = [
        ("http", f"{_RAW}/dpangestuw/Free-Proxy/refs/heads/main/http_proxies.txt"),
        ("socks5", f"{_RAW}/dpangestuw/Free-Proxy/refs/heads/main/socks5_proxies.txt"),
    ]


class OpenProxyListSource(PlainListSource):
    name = "roosterkid"
    # HTTPS_RAW describes CONNECT support, not TLS-to-proxy transport.
    urls = [
        ("http", f"{_RAW}/roosterkid/openproxylist/main/HTTPS_RAW.txt"),
        ("socks5", f"{_RAW}/roosterkid/openproxylist/main/SOCKS5_RAW.txt"),
    ]


class ProxyMasterSource(PlainListSource):
    name = "proxymaster"
    urls = [
        ("http", f"{_RAW}/MuRongPIG/Proxy-Master/main/http_checked.txt"),
        ("socks5", f"{_RAW}/MuRongPIG/Proxy-Master/main/socks5_checked.txt"),
    ]


class AliilaProSource(PlainListSource):
    name = "aliilapro"
    urls = [
        ("http", f"{_RAW}/ALIILAPRO/Proxy/main/http.txt"),
        ("socks5", f"{_RAW}/ALIILAPRO/Proxy/main/socks5.txt"),
    ]
