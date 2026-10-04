"""Geonode free proxy list adapter.

Geonode exposes its own live-checked proxy database as JSON. Each record lists one or
more protocols in a ``protocols`` array, so a single record can yield several candidates.
A single page of 500 keeps us comfortably under the public rate limit (~100 req/h) without
pagination.
"""
from __future__ import annotations

from typing import Any

from .base import EgressCandidate, Source
from .common import get_text, parse_json_rows

JSON_URL = ("https://proxylist.geonode.com/api/proxy-list"
            "?limit=500&page=1&sort_by=lastChecked&sort_type=desc")


class GeonodeSource(Source):
    name = "geonode"

    def __init__(self, url: str = JSON_URL, timeout: float = 45.0,
                 client: Any | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self._client = client

    async def fetch(self) -> list[EgressCandidate]:
        text = await get_text(self.url, client=self._client, timeout=self.timeout)
        return parse_json_rows(text, source=self.name, default_proto="http")
