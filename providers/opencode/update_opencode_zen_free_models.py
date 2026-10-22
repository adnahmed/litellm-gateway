#!/usr/bin/env python3
"""
Refresh an OpenCode Zen free-model inventory for LiteLLM routing.

Authoritative source order
--------------------------
1) OpenCode Zen live model inventory:
     https://opencode.ai/zen/v1/models

2) OpenCode Zen docs:
     https://opencode.ai/docs/zen/
   The docs publish:
     - exact Model ID -> API endpoint mapping
     - pricing per model
     - which models are explicitly Free

3) Models.dev provider-agnostic model metadata:
     https://models.dev/models.json
   OpenCode documents that it uses Models.dev for model metadata. This updater
   uses it only to enrich context/output limits and capabilities. It does NOT
   use Models.dev pricing to decide whether a Zen endpoint is free.

Free detection
--------------
A model is marked free only when OpenCode's own Zen pricing table says its
Input and Output prices are "Free". A "-free" suffix by itself is NOT enough.
This matters because /zen/v1/models can temporarily contain aliases that are
not currently listed as free in the pricing table.

Deprecated models
-----------------
The docs publish a "Deprecated models" table (Model | Deprecation date). Any
free model listed there is excluded from the inventory that run and reported in
diagnostics.deprecated_free_models_excluded, so deprecated routes are not kept.

Live presence
-------------
The free set from the pricing table is intersected with the live model metadata
when it is reachable: /zen/v1/models/current is preferred, falling back to
/zen/v1/models (recorded in diagnostics.live_metadata_source / each record's
live_metadata_source). When neither is reachable the docs remain authoritative
for free status and availability is left unconfirmed.

Rate limits
-----------
OpenCode Zen does not currently publish stable numeric RPM/TPM/RPD/TPD quotas
for the free models. Those fields remain null unless you add observed/account-
specific values to the JSON; this script preserves those concrete values.

LiteLLM
-------
The YAML fragment emits only live models whose documented route uses
/zen/v1/chat/completions. Other protocols remain inventory metadata and are
not silently treated as chat-completions routes.

Chat-completions routes use an OpenAI-compatible deployment via LiteLLM:
    model: openai/<zen-model-id>
    api_base: https://opencode.ai/zen/v1
    api_key: os.environ/OPENCODE_ZEN_API_KEY

Examples
--------
  export OPENCODE_ZEN_API_KEY="..."

  python update_opencode_zen_free_models.py

  python update_opencode_zen_free_models.py --print-litellm

  python update_opencode_zen_free_models.py \
      --write-litellm opencode_zen_free_models.yaml

  # Skip Models.dev enrichment:
  python update_opencode_zen_free_models.py --no-models-dev

  # Offline round-trip: no network, rebuild from the previous run's saved raw
  # pricing/docs and /models responses:
  python update_opencode_zen_free_models.py --offline
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import re
import sys
import urllib.parse
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse
from common.contracts import capability, route_contract
from common.yaml import yaml_quote

now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json
walk = parse.walk

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "opencode_zen_free_models.json"

ZEN_BASE = "https://opencode.ai/zen/v1"
ZEN_MODELS_URL = f"{ZEN_BASE}/models"
ZEN_CURRENT_MODELS_URL = f"{ZEN_BASE}/models/current"
ZEN_DOCS_URL = "https://opencode.ai/docs/zen/"
MODELS_DEV_URL = "https://models.dev/models.json"

# Zen IDs do not always equal the canonical Models.dev IDs.
# These aliases are enrichment hints only. They never determine free status.
MODELS_DEV_ALIASES = {
    "deepseek-v4-flash-free": "deepseek/deepseek-v4-flash-0731",
    "mimo-v2.5-free": "xiaomi/mimo-v2.5",
    "laguna-s-2.1-free": "poolside/laguna-s-2.1",
    "longcat-2.0-free": "meituan/longcat-2.0",
    "north-mini-code-free": "cohere/north-mini-code-1-0",
    "nemotron-3-ultra-free": "nvidia/nemotron-3-ultra-550b-a55b",
    # Big Pickle is intentionally absent: OpenCode describes it as a stealth model.
    # Ling 3.0 Tiny is left to name-based matching until a stable canonical ID is known.
}


class TableParser(HTMLParser):
    """Extract text rows from HTML tables using only stdlib."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._table: list[list[str]] = []
        self._row: list[str] = []
        self._cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            self._in_table = True
            self._table = []
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._row = []
        elif self._in_row and tag in ("th", "td"):
            self._in_cell = True
            self._cell = []
        elif self._in_cell and tag == "br":
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._in_cell and tag in ("th", "td"):
            text = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self._row.append(html.unescape(text))
            self._in_cell = False
            self._cell = []
        elif self._in_row and tag == "tr":
            if self._row:
                self._table.append(self._row)
            self._in_row = False
            self._row = []
        elif self._in_table and tag == "table":
            if self._table:
                self.tables.append(self._table)
            self._in_table = False
            self._table = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell.append(data)


def norm_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def parse_zen_docs(
    doc_html: str,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """
    Return:
      endpoint_by_normalized_name
      pricing_by_normalized_name
      deprecated_by_normalized_name

    Endpoint rows:
      Model | Model ID | Endpoint | AI SDK Package

    Pricing rows:
      Model | Input | Output | Cached Read | Cached Write

    Deprecated rows:
      Model | Deprecation date
    """
    parser = TableParser()
    parser.feed(doc_html)

    endpoints: dict[str, dict[str, str]] = {}
    pricing: dict[str, dict[str, str]] = {}
    deprecated: dict[str, dict[str, str]] = {}
    pricing_table_found = False

    for table in parser.tables:
        if not table:
            continue

        header = [c.lower() for c in table[0]]

        if "model id" in header and "endpoint" in header:
            for row in table[1:]:
                if len(row) < 3:
                    continue
                display, model_id, endpoint = row[0], row[1], row[2]
                endpoint = urllib.parse.urljoin(ZEN_DOCS_URL, endpoint.strip("` "))
                url = urllib.parse.urlsplit(endpoint)
                if (
                    not model_id.strip("` ")
                    or url.scheme != "https"
                    or url.hostname != "opencode.ai"
                    or url.username is not None
                    or url.password is not None
                    or url.port not in (None, 443)
                    or url.query
                    or url.fragment
                ):
                    continue
                sdk = row[3] if len(row) > 3 else ""
                endpoints[norm_name(display)] = {
                    "display_name": display,
                    "model_id": model_id.strip("` "),
                    "endpoint": endpoint.strip("` "),
                    "ai_sdk_package": sdk.strip("` "),
                }

        if "input" in header and "output" in header and "cached read" in header:
            pricing_table_found = True
            for row in table[1:]:
                if len(row) < 3:
                    raise RuntimeError("Malformed OpenCode pricing row: expected Model, Input and Output cells")
                display = row[0]
                pricing[norm_name(display)] = {
                    "display_name": display,
                    "input": row[1],
                    "output": row[2],
                    "cached_read": row[3] if len(row) > 3 else "",
                    "cached_write": row[4] if len(row) > 4 else "",
                }

        if "model" in header and "deprecation date" in header:
            for row in table[1:]:
                if len(row) < 2:
                    continue
                display = row[0]
                deprecated[norm_name(display)] = {
                    "display_name": display,
                    "deprecation_date": row[1],
                    "model_id": "",
                }

    # Validate source structure, never the identities or number of free models.
    # A recognized table with no free rows (including no model rows) is valid.
    if not pricing_table_found:
        raise RuntimeError("OpenCode pricing table not found; cannot verify current free pricing")

    unmatched_free = [
        price["display_name"]
        for name, price in pricing.items()
        if is_free_price(price["input"])
        and is_free_price(price["output"])
        and name not in endpoints
        and name not in deprecated
    ]
    if unmatched_free:
        raise RuntimeError(
            "OpenCode free pricing rows have no trusted endpoint mapping; "
            "retaining the previous inventory: " + ", ".join(unmatched_free)
        )

    return endpoints, pricing, deprecated


def parse_live_models_payload(payload: Any) -> dict[str, dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise RuntimeError("Unexpected OpenCode /zen/v1/models response: missing data[]")

    out: dict[str, dict[str, Any]] = {}
    for item in data:
        if isinstance(item, dict) and item.get("id"):
            out[str(item["id"])] = dict(item)
    return out


def fetch_live_models(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    payload = http.http_json(ZEN_MODELS_URL)
    raw["models"] = {"url": ZEN_MODELS_URL, "fetched_at": now_utc(), "body": payload}
    return parse_live_models_payload(payload)


def fetch_current_models(raw: dict[str, Any], offline: bool) -> dict[str, dict[str, Any]]:
    if offline:
        body = (raw.get("zen_models_current") or {}).get("body")
        if isinstance(body, dict):
            return parse_live_models_payload(body)
        return {}
    try:
        payload = http.http_json(ZEN_CURRENT_MODELS_URL)
        raw["zen_models_current"] = {
            "url": ZEN_CURRENT_MODELS_URL,
            "fetched_at": now_utc(),
            "body": payload,
        }
        return parse_live_models_payload(payload)
    except Exception as exc:
        print(
            f"Warning: /models/current unavailable, falling back to /models: {exc}",
            file=os.sys.stderr,
        )
        return {}


def is_free_price(value: str) -> bool:
    return value.strip().lower() == "free"


def recursive_find_by_key_or_id(obj: Any, target: str) -> dict[str, Any] | None:
    if isinstance(obj, dict):
        value = obj.get(target)
        if isinstance(value, dict):
            return value

        if obj.get("id") == target:
            return obj

        for child in obj.values():
            found = recursive_find_by_key_or_id(child, target)
            if found is not None:
                return found

    elif isinstance(obj, list):
        for child in obj:
            found = recursive_find_by_key_or_id(child, target)
            if found is not None:
                return found

    return None


def recursive_find_by_name(obj: Any, display_name: str) -> dict[str, Any] | None:
    wanted = norm_name(display_name.replace(" Free", "").replace(" free", ""))
    candidates: list[dict[str, Any]] = []

    for item in walk(obj):
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str):
            continue
        got = norm_name(name)
        if got == wanted:
            return item
        # Conservative partial fallback for uncommon aliases.
        if len(wanted) >= 10 and (wanted in got or got in wanted):
            candidates.append(item)

    return candidates[0] if len(candidates) == 1 else None


def normalize_models_dev_metadata(raw: dict[str, Any] | None, canonical_id: str | None) -> dict[str, Any] | None:
    if not raw:
        return None

    limit = raw.get("limit") if isinstance(raw.get("limit"), dict) else {}
    modalities = raw.get("modalities") if isinstance(raw.get("modalities"), dict) else {}
    cost = raw.get("cost") if isinstance(raw.get("cost"), dict) else None

    return {
        "canonical_id": canonical_id or raw.get("id"),
        "name": raw.get("name"),
        "description": raw.get("description"),
        "context_window_tokens": limit.get("context") or raw.get("context"),
        "max_input_tokens": limit.get("input"),
        "max_output_tokens": limit.get("output") or raw.get("output"),
        "modalities": {
            "input": list(modalities.get("input") or []),
            "output": list(modalities.get("output") or []),
        },
        "capabilities": {
            "reasoning": raw.get("reasoning"),
            "tool_calling": raw.get("tool_call"),
            "structured_output": raw.get("structured_output"),
            "temperature": raw.get("temperature"),
        },
        "reasoning_options": raw.get("reasoning_options") or [],
        "open_weights": raw.get("open_weights"),
        "release_date": raw.get("release_date"),
        "last_updated": raw.get("last_updated"),
        "models_dev_cost": cost,
        "source": MODELS_DEV_URL,
        "scope_note": (
            "Provider-agnostic Models.dev metadata; use as capability/context enrichment, "
            "not as proof of the exact OpenCode Zen hosted limit."
        ),
    }


def preserve_observed_limits(record: dict[str, Any], previous: dict[str, Any] | None) -> None:
    if not previous:
        return
    old = previous.get("rate_limits")
    if not isinstance(old, dict):
        return

    for field in ("rpm", "tpm", "rpd", "tpd"):
        if old.get(field) is not None:
            record["rate_limits"][field] = old[field]

    if any(old.get(k) is not None for k in ("rpm", "tpm", "rpd", "tpd")):
        record["rate_limits"]["status"] = old.get("status", "preserved_account_specific_observation")
        if old.get("source"):
            record["rate_limits"]["source"] = old["source"]
        if old.get("observed_at"):
            record["rate_limits"]["observed_at"] = old["observed_at"]


def build_inventory(
    previous: dict[str, Any], use_models_dev: bool, raw: dict[str, Any], offline: bool
) -> dict[str, Any]:
    if offline:
        live = parse_live_models_payload((raw.get("models") or {}).get("body"))
        docs_html = (raw.get("zen_docs_page") or {}).get("body", "")
        models_dev = None
        if use_models_dev:
            models_dev = (raw.get("models_dev") or {}).get("body")
    else:
        live = fetch_live_models(raw)
        docs_html = http.http_text(ZEN_DOCS_URL)
        raw["zen_docs_page"] = {"url": ZEN_DOCS_URL, "fetched_at": now_utc(), "body": docs_html}
        models_dev = None
        if use_models_dev:
            try:
                models_dev = http.http_json(MODELS_DEV_URL)
                raw["models_dev"] = {
                    "url": MODELS_DEV_URL,
                    "fetched_at": now_utc(),
                    "body": models_dev,
                }
            except Exception as exc:
                print(f"Warning: Models.dev enrichment failed: {exc}", file=os.sys.stderr)

    endpoints, pricing, deprecated = parse_zen_docs(docs_html)
    current = fetch_current_models(raw, offline=offline)
    if current:
        live_metadata_source = "zen_models_current"
    else:
        live_metadata_source = "zen_models"

    old_by_id = {
        x.get("model_id"): x for x in previous.get("free_models", []) if isinstance(x, dict) and x.get("model_id")
    }

    records: list[dict[str, Any]] = []
    pricing_names_without_endpoint: list[str] = []
    deprecated_excluded: list[dict[str, str]] = []

    for normalized_name, price in pricing.items():
        if not (is_free_price(price["input"]) and is_free_price(price["output"])):
            continue

        endpoint = endpoints.get(normalized_name)
        if not endpoint:
            pricing_names_without_endpoint.append(price["display_name"])
            continue

        model_id = endpoint["model_id"]

        dep = deprecated.get(normalized_name)
        if dep is not None:
            deprecated_excluded.append(
                {
                    "model_id": model_id,
                    "display_name": price["display_name"],
                    "deprecation_date": dep["deprecation_date"],
                }
            )
            continue

        live_item = (current or live).get(model_id)

        # The docs are authoritative for free pricing, but a missing live /models
        # item is important enough to record as unavailable rather than silently use.
        available = live_item is not None

        path = urllib.parse.urlparse(endpoint["endpoint"]).path.rstrip("/")
        if path.endswith("/chat/completions"):
            protocol = "openai_chat_completions"
        elif path.endswith("/responses"):
            protocol = "openai_responses"
        elif path.endswith("/messages"):
            protocol = "anthropic_messages"
        elif "/models/" in path:
            protocol = "google_generative_language"
        else:
            protocol = "unknown"

        canonical_id = MODELS_DEV_ALIASES.get(model_id)
        md_raw = None
        if isinstance(models_dev, dict):
            zen = models_dev.get("opencode") or {}
            md_raw = (zen.get("models") or {}).get(model_id)
            if md_raw is not None:
                canonical_id = model_id
            elif canonical_id:
                md_raw = recursive_find_by_key_or_id(models_dev, canonical_id)
            if md_raw is None:
                md_raw = recursive_find_by_key_or_id(models_dev, model_id)
            if md_raw is None:
                md_raw = recursive_find_by_name(models_dev, price["display_name"])
            if md_raw and isinstance(md_raw.get("id"), str):
                canonical_id = md_raw["id"]

        md = normalize_models_dev_metadata(md_raw, canonical_id)
        if md is None and use_models_dev:
            md = (old_by_id.get(model_id) or {}).get("models_dev")

        md_caps = (md or {}).get("capabilities") or {}
        md_params = md_caps.get("supported_parameters") or []
        rc = route_contract(
            protocol="openai_chat",
            json_object=capability(
                "reported", wire="response_format.json_object", enforcement="unknown", source="https://models.dev/"
            ),
            json_schema=capability(
                "reported"
                if any(x in md_params for x in ("structured_outputs", "response_format", "json_schema"))
                else "unsupported",
                wire="response_format.json_schema",
                enforcement="unknown",
                source="https://models.dev/",
            ),
            tools=capability("reported", source="https://models.dev/"),
        )
        record: dict[str, Any] = {
            "model_id": model_id,
            "display_name": endpoint["display_name"],
            "available_in_live_models": available,
            "live_metadata_source": live_metadata_source,
            "live_model_metadata": live_item,
            "free": True,
            "free_status": "authoritative_opencode_zen_pricing_table",
            "route_contract": rc,
            "pricing_per_1m_tokens": {
                "input": 0,
                "output": 0,
                "cached_read": 0 if is_free_price(price["cached_read"]) else price["cached_read"],
                "cached_write": None if price["cached_write"] in ("", "-") else price["cached_write"],
                "source_display": price,
            },
            "endpoint": endpoint["endpoint"],
            "protocol": protocol,
            "ai_sdk_package": endpoint["ai_sdk_package"],
            "opencode_config_model": f"opencode/{model_id}",
            "rate_limits": {
                "rpm": None,
                "tpm": None,
                "rpd": None,
                "tpd": None,
                "status": "not_publicly_documented",
            },
            "models_dev": md,
            "litellm": {
                "recommended_route": (
                    "openai_compatible_chat"
                    if protocol == "openai_chat_completions"
                    else "protocol_specific_manual_configuration"
                ),
                "model": f"openai/{model_id}" if protocol == "openai_chat_completions" else None,
                "api_base": endpoint["endpoint"].rstrip("/").removesuffix("/chat/completions")
                if protocol == "openai_chat_completions"
                else None,
                "api_key_env": "OPENCODE_ZEN_API_KEY",
            },
            "sources": {
                "live_models": ZEN_MODELS_URL,
                "zen_docs": ZEN_DOCS_URL,
                "models_dev": MODELS_DEV_URL if use_models_dev else None,
            },
        }

        preserve_observed_limits(record, old_by_id.get(model_id))
        records.append(record)

    records.sort(key=lambda x: x["model_id"])

    current_ids = {x["model_id"] for x in records}
    previous_ids = {
        x.get("model_id") for x in previous.get("free_models", []) if isinstance(x, dict) and x.get("model_id")
    }

    # Interesting discrepancy detector: these look free-ish in /models but are
    # not in the authoritative free pricing table.
    live_freeish_not_priced_free = sorted(
        mid for mid in live if ("free" in mid.lower() or mid == "big-pickle") and mid not in current_ids
    )

    return {
        "schema_version": "1.0",
        "verified_on": dt.date.today().isoformat(),
        "last_refresh_utc": now_utc(),
        "purpose": "OpenCode Zen temporary free-model inventory for LiteLLM routing",
        "provider": {
            "name": "OpenCode Zen",
            "api_base": ZEN_BASE,
            "models_url": ZEN_MODELS_URL,
            "current_models_url": ZEN_CURRENT_MODELS_URL,
            "docs_url": ZEN_DOCS_URL,
            "api_key_env": "OPENCODE_ZEN_API_KEY",
            "free_policy": (
                "Free models are temporary/limited-time offerings. "
                "The updater trusts the OpenCode Zen pricing table, not filename suffixes."
            ),
            "rate_limits": {
                "rpm": None,
                "tpm": None,
                "rpd": None,
                "tpd": None,
                "status": "no_stable_numeric_free_model_limits_published_in_zen_docs",
            },
        },
        "limit_semantics": {
            "throughput": {"rpm": None, "rps": None, "tpm": None},
            "hard_usage_windows": {
                "rpd": None,
                "requests_per_month": None,
                "reset": {
                    "type": None,
                    "timezone": None,
                    "next_reset_at": None,
                    "rule": "No stable numeric free-model limits or reset windows published in Zen docs.",
                },
            },
            "credit_allowance": {
                "usd": None,
                "window": None,
                "reset_policy": "Pay-as-you-go per-model pricing; no monthly included credit documented.",
            },
            "capacity_estimates": None,
            "notes": [
                "The Zen pricing table is the free-status authority; free models are temporary/limited-time.",
                "Zen does not publish RPD/reset windows; leave null rather than inventing them.",
            ],
        },
        "counts": {
            "live_models_total": len(live),
            "free_models": len(records),
            "deprecated_free_models_excluded": len(deprecated_excluded),
        },
        "diagnostics": {
            "free_pricing_rows_without_endpoint_mapping": pricing_names_without_endpoint,
            "live_freeish_ids_not_currently_free_in_pricing_table": live_freeish_not_priced_free,
            "deprecated_free_models_excluded": deprecated_excluded,
            "live_metadata_source": live_metadata_source,
            "removed_since_previous_refresh": sorted(x for x in previous_ids if x and x not in current_ids),
        },
        "free_models": records,
    }


def litellm_yaml(data: dict[str, Any]) -> str:
    lines = ["model_list:"]
    for item in data.get("free_models", []):
        if item.get("protocol") != "openai_chat_completions":
            continue
        if not item.get("available_in_live_models"):
            continue

        model_id = item["model_id"]
        lines.extend(
            [
                f"  - model_name: {yaml_quote(model_id)}",
                "    litellm_params:",
                f"      model: {yaml_quote('openai/' + model_id)}",
                f"      api_base: {yaml_quote(item['litellm']['api_base'])}",
                "      api_key: os.environ/OPENCODE_ZEN_API_KEY",
            ]
        )

        limits = item.get("rate_limits") or {}
        if limits.get("rpm") is not None:
            lines.append(f"      rpm: {int(limits['rpm'])}")
        if limits.get("tpm") is not None:
            lines.append(f"      tpm: {int(limits['tpm'])}")

        md = item.get("models_dev") or {}
        if md.get("context_window_tokens") is not None:
            lines.append(f"    # Models.dev canonical context: {int(md['context_window_tokens'])}")
        if md.get("max_output_tokens") is not None:
            lines.append(f"    # Models.dev canonical max output: {int(md['max_output_tokens'])}")
        lines.append("")

    if len(lines) == 1:
        return "model_list: []\n"
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument(
        "--no-models-dev",
        action="store_true",
        help="Skip Models.dev capability/context enrichment",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="No network: rebuild from previously saved raw_source_responses",
    )
    parser.add_argument("--print-litellm", action="store_true")
    parser.add_argument("--write-litellm", type=Path)
    args = parser.parse_args()

    previous = load_json(args.json)
    raw_source_responses = dict(previous.get("raw_source_responses") or {})
    data = build_inventory(
        previous,
        use_models_dev=not args.no_models_dev,
        raw=raw_source_responses,
        offline=args.offline,
    )
    data["raw_source_responses"] = raw_source_responses
    save_json(args.json, data)

    print(f"Updated: {args.json}")
    print(f"Free models: {data['counts']['free_models']}")
    print(f"Live Zen models: {data['counts']['live_models_total']}")

    suspicious = data["diagnostics"]["live_freeish_ids_not_currently_free_in_pricing_table"]
    if suspicious:
        print("Free-looking /models IDs not marked Free in Zen pricing: " + ", ".join(suspicious))

    removed = data["diagnostics"]["removed_since_previous_refresh"]
    if removed:
        print("Removed from the current free pool: " + ", ".join(removed))

    yaml = litellm_yaml(data)
    if args.write_litellm:
        args.write_litellm.write_text(yaml, encoding="utf-8")
        print(f"Wrote LiteLLM YAML: {args.write_litellm}")

    if args.print_litellm:
        print()
        print(yaml, end="")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
