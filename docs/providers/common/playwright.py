"""Playwright persistent-profile browsing helpers shared by the updaters.

Several updaters (poolside, orcarouter, zai, agnes, siliconflow, groq, nvidia,
vercel) each re-implemented the same pattern: launch a persistent context from a
saved profile directory, install a JSON-response watcher, navigate to a signed-in
console page, wait, and collect bodies + network payloads. This module provides
that scaffold; provider-specific parsing stays in each updater via the
``parse_response`` callback.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable


def require_playwright() -> None:
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError as exc:  # pragma: no cover - trivial
        raise RuntimeError(
            "Playwright required: pip install playwright && "
            "playwright install chromium"
        ) from exc


def captures_by_profile(
    profile_dir: Path,
    *,
    url: str,
    parse_response: Callable[[Any, str], list[dict[str, Any]]],
    headed: bool = False,
    timeout_ms: int = 90_000,
    idle_ms: int | None = 90_000,
) -> list[dict[str, Any]]:
    """Browse to ``url`` in a persistent profile and capture JSON responses.

    ``parse_response(payload, url)`` returns a list of "records" worth keeping
    (or [] to skip). Returns one ``{url, records, payload}`` dict per relevant
    JSON response, in order. This is the shared skeleton behind the various
    ``scrape_*`` functions.
    """
    from playwright.sync_api import sync_playwright

    require_playwright()
    profile_dir.mkdir(parents=True, exist_ok=True)
    captures: list[dict[str, Any]] = []

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=not headed,
            viewport={"width": 1440, "height": 1200},
        )
        page = context.pages[0] if context.pages else context.new_page()

        def on_response(resp: Any) -> None:
            try:
                ctype = (resp.headers.get("content-type") or "").lower()
                if "json" not in ctype:
                    return
                payload = resp.json()
                records = parse_response(payload, resp.url)
                if records:
                    captures.append(
                        {
                            "url": resp.url,
                            "records": records,
                            "payload": payload,
                        }
                    )
            except Exception:
                pass

        page.on("response", on_response)
        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

        if idle_ms is not None:
            try:
                page.wait_for_load_state("networkidle", timeout=idle_ms)
            except Exception:
                pass

        context.close()

    return captures
