"""vakhov fresh-proxy-list adapter.

Continuously tested HTTP / HTTPS / SOCKS4 / SOCKS5 lists refreshed every 5-20 minutes.
Plain ``ip:port`` lists with no adornment. We consume the consumable protocols
(http / socks5; socks4 is dropped at parse time).
"""
from __future__ import annotations

from .common import PlainListSource

_RAW = "https://raw.githubusercontent.com/vakhov/fresh-proxy-list/master"


class VakhovSource(PlainListSource):
    name = "vakhov"
    urls = [
        ("http", f"{_RAW}/http.txt"),
        ("https", f"{_RAW}/https.txt"),
        ("socks5", f"{_RAW}/socks5.txt"),
    ]
