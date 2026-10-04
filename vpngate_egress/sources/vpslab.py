"""VPSLab free-proxy-list adapter.

Large validated feed refreshed every 15 minutes (~2,000 total, including ~722 SOCKS5 and
large elite/SSL subsets). Serves per-protocol / per-anonymity plain lists with ``#``
comment headers. We consume the ``all`` (http / socks5) files and let our own
dual-reflector verification remain the final authority.
"""
from __future__ import annotations

from .common import PlainListSource

_RAW = "https://raw.githubusercontent.com/VPSLabCloud/VPSLab-Free-Proxy-List/main"


class VPSLabSource(PlainListSource):
    name = "vpslab"
    urls = [
        ("http", f"{_RAW}/http_all.txt"),
        ("http", f"{_RAW}/http_ssl.txt"),
        ("socks5", f"{_RAW}/socks5_all.txt"),
    ]
