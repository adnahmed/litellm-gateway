"""HTML text-extraction helpers.

``strip_tags``/``to_text`` consolidate the script/style/tag-stripping regex piles
that poolside, nvidia, opencode, siliconflow and others inlined. ``Tables`` is
the HTMLParser-based table extractor that zai and sensenova shared.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any


def to_text(html: str) -> str:
    """Strip <script>/<style> blocks then all tags, collapsing whitespace.

    Equivalent to the repeated:
        re.sub(r"<script\\b[^>]*>.*?</script>", " "),
        re.sub(r"<style\\b[^>]*>.*?</style>", " "),
        re.sub(r"<[^>]+>", " "),
        re.sub(r"\\s+", " ").
    """
    plain = re.sub(r"<script\b[^>]*>.*?</script>", " ", html, flags=re.I | re.S)
    plain = re.sub(r"<style\b[^>]*>.*?</style>", " ", plain, flags=re.I | re.S)
    plain = re.sub(r"<[^>]+>", " ", plain)
    return re.sub(r"\s+", " ", plain).strip()


class Tables(HTMLParser):
    """Parse <table> markup into ``self.tables: list[list[list[str]]]``.

    Extracted verbatim from zai's ``Tables`` (also used by sensenova); nested
    drills down one level per tag so a table becomes rows of stripped cells.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self.t: list[list[str]] | None = None
        self.r: list[str] | None = None
        self.c: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "table":
            self.t = []
        elif tag == "tr" and self.t is not None:
            self.r = []
        elif tag in ("th", "td") and self.r is not None:
            self.c = []

    def handle_data(self, data: str) -> None:
        if self.c is not None:
            self.c.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("th", "td") and self.c is not None:
            self.r.append(re.sub(r"\s+", " ", "".join(self.c)).strip())
            self.c = None
        elif tag == "tr" and self.r is not None:
            if self.r:
                self.t.append(self.r)
            self.r = None
        elif tag == "table" and self.t is not None:
            if self.t:
                self.tables.append(self.t)
            self.t = None
