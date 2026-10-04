#!/usr/bin/env python3
"""
Refresh Agnes AI free/default-key model inventory + quota metadata for LiteLLM.

Source hierarchy
================
1) Best-effort authenticated live model inventory:
     GET https://apihub.agnes-ai.com/v1/models

   The current official public docs focus on the model catalog rather than formally
   documenting GET /v1/models, but the Agnes gateway is OpenAI-compatible and this
   endpoint is useful when available. Failure is non-fatal.

2) Official AgnesAI-Labs model catalog:
     https://github.com/AgnesAI-Labs/AgnesAI-Models
     MODEL_CATALOG.md
   This is the public reference for model IDs, endpoints, context/output limits,
   and current RPM tables.

3) Official Token Plan FAQ:
     docs/TOKEN_PLAN_FAQ.md
   This is the public reference for:
     - free/default vs enterprise vs Token Plan access types
     - API-key limit-pool sharing
     - free/default text/image/video RPM
     - paid Token Plan 5-hour/weekly/daily quotas

4) Optional Agnes Platform browser/network capture:
     https://platform.agnes-ai.com/
   Public docs say the platform console is the final source of truth for
   production-critical limits. --scrape-platform captures structured JSON network
   responses containing model/rate/quota fields, then stores them separately as
   account-specific observations. No undocumented internal endpoint is hard-coded.

Free/default semantics
======================
Current public reference values:
  Text models:
      public request RPM: 30
      actual executable RPM: 20

  Image models, actual executable RPM:
      1K: 20
      2K: 10
      3K: 1
      4K: 1

  Video models:
      public request RPM: 2
      actual executable RPM: 1

Free/default public docs do NOT publish an RPD/weekly/monthly request quota.
Therefore:
  - rpd = null
  - derived requests/day from RPM are mathematical throughput capacity only
  - they are NOT daily reset quotas

API-key pool semantics:
  Multiple keys of the SAME key type share one limit pool.
  Two free keys do not multiply the free/default RPM.
  Free, Enterprise and Token Plan key types use separate pools.

Paid Token Plan quotas are recorded for comparison but never applied to a free
key automatically.

LiteLLM
=======
Agnes chat is OpenAI-compatible:
    model: openai/<agnes-model-id>
    api_base: https://apihub.agnes-ai.com/v1
    api_key: os.environ/AGNES_API_KEY

Examples
========
export AGNES_API_KEY="..."

python update_agnes_free_models.py
python update_agnes_free_models.py --print-litellm
python update_agnes_free_models.py --write-litellm agnes_free_models.yaml

# Optional platform-account observation:
pip install playwright
playwright install chromium
python update_agnes_free_models.py --scrape-platform --headed
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse, yaml  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "agnes_free_models.json"

BASE_URL = os.getenv("AGNES_BASE_URL", "https://apihub.agnes-ai.com/v1").rstrip("/")
MODELS_URL = BASE_URL + "/models"
PLATFORM_URL = "https://platform.agnes-ai.com/"

OFFICIAL_REPO = "https://github.com/AgnesAI-Labs/AgnesAI-Models"
CATALOG_URL = OFFICIAL_REPO + "/blob/main/MODEL_CATALOG.md"
TOKEN_FAQ_URL = OFFICIAL_REPO + "/blob/main/docs/TOKEN_PLAN_FAQ.md"
CHANGELOG_URL = OFFICIAL_REPO + "/blob/main/CHANGELOG.md"

RAW_CATALOG = (
    "https://raw.githubusercontent.com/AgnesAI-Labs/"
    "AgnesAI-Models/main/MODEL_CATALOG.md"
)
RAW_TOKEN_FAQ = (
    "https://raw.githubusercontent.com/AgnesAI-Labs/"
    "AgnesAI-Models/main/docs/TOKEN_PLAN_FAQ.md"
)

DEFAULT_PROFILE = HERE / ".agnes-platform-playwright-profile"

FREE_REFERENCE = {
    "text": {
        "public_request_rpm": 30,
        "actual_executable_rpm": 20,
    },
    "image": {
        "by_resolution": {
            "1K": {"public_request_rpm": 30, "actual_executable_rpm": 20},
            "2K": {"public_request_rpm": 20, "actual_executable_rpm": 10},
            "3K": {"public_request_rpm": 2, "actual_executable_rpm": 1},
            "4K": {"public_request_rpm": 1, "actual_executable_rpm": 1},
        }
    },
    "video": {
        "public_request_rpm": 2,
        "actual_executable_rpm": 1,
    },
}

TOKEN_PLANS_FALLBACK = {
    "starter": {
        "price_usd": 4,
        "text_requests_per_5h": 1500,
        "text_requests_per_week": 15000,
        "images_per_day": 4000,
        "video_seconds_per_day": 500,
    },
    "plus": {
        "price_usd": 10,
        "text_requests_per_5h": 7500,
        "text_requests_per_week": 75000,
        "images_per_day": 4000,
        "video_seconds_per_day": 500,
    },
    "pro": {
        "price_usd": 50,
        "text_requests_per_5h": 30000,
        "text_requests_per_week": 300000,
        "images_per_day": 4000,
        "video_seconds_per_day": 500,
    },
}

KNOWN_MODELS = {
    "agnes-1.5-flash": {
        "route_kind": "chat",
        "context_window_tokens": 256000,
        "max_output_tokens": 64000,
        "capabilities": {
            "chat": True,
            "streaming": True,
            "tool_calling": None,
            "reasoning": None,
            "vision_input": True,
        },
    },
    "agnes-2.0-flash": {
        "route_kind": "chat",
        "context_window_tokens": 256000,
        "max_output_tokens": 64000,
        "capabilities": {
            "chat": True,
            "streaming": True,
            "tool_calling": True,
            "reasoning": True,
            "vision_input": True,
        },
    },
    "agnes-2.5-flash": {
        "route_kind": "chat",
        "context_window_tokens": 512000,
        "max_output_tokens": 65500,
        "capabilities": {
            "chat": True,
            "streaming": True,
            "tool_calling": True,
            "reasoning": True,
            "vision_input": True,
        },
    },
    "agnes-image-2.0-flash": {
        "route_kind": "image",
        "context_window_tokens": None,
        "max_output_tokens": None,
        "capabilities": {
            "image_generation": True,
            "image_editing": True,
        },
    },
    "agnes-image-2.1-flash": {
        "route_kind": "image",
        "context_window_tokens": None,
        "max_output_tokens": None,
        "capabilities": {
            "image_generation": True,
            "image_editing": True,
        },
    },
    "agnes-video-v2.0": {
        "route_kind": "video",
        "context_window_tokens": None,
        "max_output_tokens": None,
        "capabilities": {
            "text_to_video": True,
            "image_to_video": True,
            "async_generation": True,
        },
    },
}


now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json
walk = parse.walk
parse_num = parse.parse_num
yaml_quote = yaml.yaml_quote


def extract_live_models(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return [
            x for x in payload["data"]
            if isinstance(x, dict) and x.get("id")
        ]
    if isinstance(payload, list):
        return [
            x for x in payload
            if isinstance(x, dict) and x.get("id")
        ]
    raise RuntimeError("Unexpected Agnes /v1/models response.")


def try_live_models(api_key: str | None, raw: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not api_key:
        return [], {
            "status": "not_attempted_no_api_key",
            "url": MODELS_URL,
        }

    try:
        payload = http.http_json(MODELS_URL, api_key=api_key)
        raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": payload}
        rows = extract_live_models(payload)
        return rows, {
            "status": "success",
            "url": MODELS_URL,
            "count": len(rows),
            "note": (
                "Useful live gateway inventory. The current official public docs "
                "do not formally specify GET /v1/models, so the official catalog "
                "remains the documentation fallback."
            ),
        }
    except Exception as exc:
        return [], {
            "status": "unavailable_or_unsupported",
            "url": MODELS_URL,
            "error": str(exc),
        }


def parse_catalog_models(markdown: str) -> dict[str, dict[str, Any]]:
    """
    Parse model IDs from the official markdown and enrich known context limits.
    Unknown/new model IDs are retained conservatively.
    """
    ids = sorted(set(re.findall(r"`(agnes-[a-z0-9.-]+)`", markdown, flags=re.I)))
    out: dict[str, dict[str, Any]] = {}

    for model_id in ids:
        mid = model_id.lower()
        if not (
            mid.startswith("agnes-")
            or mid.startswith("agnes-image-")
            or mid.startswith("agnes-video-")
        ):
            continue

        known = KNOWN_MODELS.get(mid, {})
        if mid.startswith("agnes-image-"):
            route = "image"
        elif mid.startswith("agnes-video-"):
            route = "video"
        else:
            route = known.get("route_kind", "chat")

        out[mid] = {
            "id": mid,
            "route_kind": route,
            "context_window_tokens": known.get("context_window_tokens"),
            "max_output_tokens": known.get("max_output_tokens"),
            "capabilities": known.get("capabilities") or {},
            "documented_in_official_catalog": True,
            "known_free_default_reference": mid in KNOWN_MODELS,
        }

    # Ensure current known public records survive minor markdown formatting changes.
    for mid, known in KNOWN_MODELS.items():
        out.setdefault(
            mid,
            {
                "id": mid,
                "route_kind": known["route_kind"],
                "context_window_tokens": known["context_window_tokens"],
                "max_output_tokens": known["max_output_tokens"],
                "capabilities": known["capabilities"],
                "documented_in_official_catalog": True,
                "known_free_default_reference": True,
            },
        )

    return out


def parse_token_plans(markdown: str) -> dict[str, Any]:
    plans = json.loads(json.dumps(TOKEN_PLANS_FALLBACK))

    for name in ("starter", "plus", "pro"):
        title = name.capitalize()
        # Matches row structure like:
        # Starter | 1,500 requests per 5 hours; 15,000 requests per week | ...
        line_match = re.search(
            rf"(?mi)^\|\s*{title}\s*\|(.+)$",
            markdown,
        )
        if not line_match:
            continue
        line = line_match.group(1)

        nums5 = re.search(r"([\d,]+)\s+requests per 5 hours", line, re.I)
        nums_week = re.search(r"([\d,]+)\s+requests per week", line, re.I)
        images = re.search(r"([\d,]+)\s+images per day", line, re.I)
        seconds = re.search(r"([\d,]+)\s+seconds per day", line, re.I)

        if nums5:
            plans[name]["text_requests_per_5h"] = int(nums5.group(1).replace(",", ""))
        if nums_week:
            plans[name]["text_requests_per_week"] = int(
                nums_week.group(1).replace(",", "")
            )
        if images:
            plans[name]["images_per_day"] = int(images.group(1).replace(",", ""))
        if seconds:
            plans[name]["video_seconds_per_day"] = int(
                seconds.group(1).replace(",", "")
            )

    return plans


def free_limits_for_route(route_kind: str) -> dict[str, Any]:
    if route_kind == "chat":
        actual = FREE_REFERENCE["text"]["actual_executable_rpm"]
        return {
            "public_request_rpm": FREE_REFERENCE["text"]["public_request_rpm"],
            "actual_executable_rpm": actual,
            "rpd": None,
            "tpm": None,
            "tpd": None,
            "scope": "shared_free_default_key_type_pool",
            "derived_capacity": {
                "requests_per_hour_if_sustained": actual * 60,
                "requests_per_day_if_sustained": actual * 60 * 24,
                "requests_per_30d_if_sustained": actual * 60 * 24 * 30,
                "is_hard_rpd": False,
                "note": (
                    "Throughput-derived only. Agnes public free/default docs "
                    "do not publish a hard daily/weekly request quota."
                ),
            },
        }

    if route_kind == "video":
        actual = FREE_REFERENCE["video"]["actual_executable_rpm"]
        return {
            "public_request_rpm": FREE_REFERENCE["video"]["public_request_rpm"],
            "actual_executable_rpm": actual,
            "rpd": None,
            "scope": "shared_free_default_key_type_pool",
            "derived_capacity": {
                "requests_per_hour_if_sustained": actual * 60,
                "requests_per_day_if_sustained": actual * 60 * 24,
                "requests_per_30d_if_sustained": actual * 60 * 24 * 30,
                "is_hard_rpd": False,
            },
        }

    if route_kind == "image":
        per_resolution = {}
        for resolution, values in FREE_REFERENCE["image"]["by_resolution"].items():
            actual = values["actual_executable_rpm"]
            per_resolution[resolution] = {
                **values,
                "derived_requests_per_day_if_sustained": actual * 60 * 24,
                "is_hard_ipd": False,
            }
        return {
            "resolution_specific": True,
            "by_resolution": per_resolution,
            "ipd": None,
            "scope": "shared_free_default_key_type_pool",
        }

    return {}


def merge_live(
    documented: dict[str, dict[str, Any]],
    live_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    records = {mid: dict(rec) for mid, rec in documented.items()}

    for row in live_rows:
        mid = str(row["id"]).lower()
        rec = records.setdefault(
            mid,
            {
                "id": mid,
                "route_kind": (
                    "image" if "image" in mid
                    else "video" if "video" in mid
                    else "chat"
                ),
                "context_window_tokens": None,
                "max_output_tokens": None,
                "capabilities": {},
                "documented_in_official_catalog": False,
                "known_free_default_reference": False,
            },
        )
        rec["available_to_current_key"] = True

    for rec in records.values():
        rec.setdefault("available_to_current_key", None)

    return records


def normalize_records(
    records: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    for mid, rec in records.items():
        route = rec.get("route_kind") or "chat"

        # Official catalog / explicit free-default documentation is the sole
        # authoritative free signal. Live /v1/models availability only records
        # what the current key can see, never a free-tier membership. Signed-in
        # console scraping is optional enrichment (exact account limits), never
        # a gate on whether free access is trusted.
        verified_free = bool(
            rec.get("known_free_default_reference")
            or rec.get("documented_in_official_catalog")
        )

        if rec.get("known_free_default_reference"):
            status = "public_reference_free_default_tier"
        elif rec.get("documented_in_official_catalog"):
            status = "official_catalog_free_default_tier"
        else:
            status = "no_trusted_free_signal_not_router_eligible"

        rc = route_contract(protocol="openai_chat", json_object=capability("unknown"), json_schema=capability("unknown"), tools=capability("unknown"))
        rec["route_contract"] = rc
        rec["free_router_eligible"] = verified_free
        rec["free_default_access"] = {
            "status": status,
            "zero_dollar_inference_price_explicitly_documented": None,
            "note": (
                "Free access is trusted from the official catalog / explicit "
                "free-default documentation (curated public reference). Live "
                "/v1/models inventory records availability for the local key "
                "only and is never a free-tier signal; browser-console scraping "
                "only adds exact account-level limits when available."
            ),
        }

        if verified_free:
            rec["rate_limits"] = free_limits_for_route(route)
            rec["reset_semantics"] = {
                "rpm_window": "minute",
                "rpd": None,
                "daily_reset_clock": None,
                "daily_reset_timezone": None,
                "note": (
                    "Free/default public docs publish RPM but no hard daily request quota."
                ),
            }
        else:
            rec["rate_limits"] = None
            rec["reset_semantics"] = {
                "rpm_window": None,
                "rpd": None,
                "daily_reset_clock": None,
                "daily_reset_timezone": None,
                "note": (
                    "Not applied: this model has no official catalog / "
                    "free-default documentation signal."
                ),
            }

        if route == "chat":
            rec["endpoint"] = BASE_URL + "/chat/completions"
            rec["litellm"] = (
                {
                    "provider": "openai_compatible",
                    "model": f"openai/{mid}",
                    "api_base": BASE_URL,
                    "api_key_env": "AGNES_API_KEY",
                }
                if verified_free
                else None
            )
        elif route == "image":
            rec["endpoint"] = BASE_URL + "/images/generations"
            rec["litellm"] = None
        elif route == "video":
            rec["endpoint"] = BASE_URL + "/videos"
            rec["litellm"] = None

    return records


def extract_platform_limits(payload: Any) -> list[dict[str, Any]]:
    model_keys = ("model", "model_id", "modelId", "name", "id")
    aliases = {
        "rpm": ("rpm", "requests_per_minute", "requestsPerMinute"),
        "rpd": ("rpd", "requests_per_day", "requestsPerDay"),
        "tpm": ("tpm", "tokens_per_minute", "tokensPerMinute"),
        "tpd": ("tpd", "tokens_per_day", "tokensPerDay"),
        "requests_per_5h": ("requests_per_5h", "requestsPer5Hours"),
        "requests_per_week": ("requests_per_week", "requestsPerWeek"),
    }
    found = {}

    for node in walk(payload):
        if not isinstance(node, dict):
            continue
        model = None
        for key in model_keys:
            if isinstance(node.get(key), str) and "agnes" in node[key].lower():
                model = node[key].lower()
                break
        if not model:
            continue

        rec = {"model_id": model}
        hit = False
        for field, keys in aliases.items():
            for key in keys:
                if key in node:
                    parsed = parse_num(node[key])
                    if parsed is not None:
                        rec[field] = parsed
                        hit = True
                        break
        if hit:
            found[model] = rec

    return list(found.values())


def scrape_platform(
    *,
    profile_dir: Path,
    headed: bool,
    dump_network: Path | None,
    dump_text: Path | None,
) -> dict[str, Any]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright required: pip install playwright && playwright install chromium"
        ) from exc

    profile_dir.mkdir(parents=True, exist_ok=True)
    captures = []

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=not headed,
            viewport={"width":1440, "height":1200},
        )
        page = context.pages[0] if context.pages else context.new_page()

        def on_response(resp: Any) -> None:
            try:
                ctype = (resp.headers.get("content-type") or "").lower()
                if "json" not in ctype:
                    return
                payload = resp.json()
                limits = extract_platform_limits(payload)
                if limits:
                    captures.append({
                        "url": resp.url,
                        "limits": limits,
                        "payload": payload if dump_network else None,
                    })
            except Exception:
                pass

        page.on("response", on_response)
        page.goto(PLATFORM_URL, wait_until="domcontentloaded", timeout=90_000)

        if headed:
            # If the platform redirects to login, the user can authenticate.
            try:
                page.wait_for_load_state("networkidle", timeout=60_000)
            except Exception:
                pass
            page.wait_for_timeout(3000)
        else:
            try:
                page.wait_for_load_state("networkidle", timeout=60_000)
            except Exception:
                pass

        body = page.locator("body").inner_text(timeout=30_000)
        if dump_text:
            dump_text.write_text(body, encoding="utf-8")
        if dump_network:
            dump_network.write_text(
                json.dumps(captures, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        context.close()

    merged = {}
    for cap in captures:
        for item in cap["limits"]:
            merged[item["model_id"]] = item

    return {
        "source": PLATFORM_URL,
        "scraped_at": now_utc(),
        "network_responses_with_limits": len(captures),
        "model_limit_records": list(merged.values()),
        "note": (
            "Account-specific observation only. Public Agnes docs remain the "
            "reference for documented free/default limits."
        ),
    }


def preserve_user_fields(
    records: dict[str, dict[str, Any]],
    previous: dict[str, Any],
) -> None:
    old = {
        x.get("id"): x
        for x in previous.get("models", [])
        if isinstance(x, dict) and x.get("id")
    }
    for mid, rec in records.items():
        prior = old.get(mid)
        if not prior:
            continue
        for field in ("user_notes", "observed_account_limits", "observed_runtime_headers"):
            if prior.get(field) is not None:
                rec[field] = prior[field]


def litellm_yaml(data: dict[str, Any]) -> str:
    lines = ["model_list:"]
    for rec in data.get("models", []):
        if rec.get("route_kind") != "chat" or rec.get("free_router_eligible") is not True:
            continue

        mid = rec["id"]
        rpm = (rec.get("rate_limits") or {}).get("actual_executable_rpm")

        lines.extend([
            f"  - model_name: {yaml_quote(mid)}",
            "    litellm_params:",
            f"      model: {yaml_quote('openai/' + mid)}",
            f"      api_base: {yaml_quote(BASE_URL)}",
            "      api_key: os.environ/AGNES_API_KEY",
        ])
        if rpm is not None:
            lines.append(f"      rpm: {int(rpm)}")

        if rec.get("context_window_tokens") is not None:
            lines.append(
                f"    # Context: {int(rec['context_window_tokens'])}"
            )
        if rec.get("max_output_tokens") is not None:
            lines.append(
                f"    # Max output: {int(rec['max_output_tokens'])}"
            )
        lines.append(
            "    # Free/default RPM pool is shared by all free keys of the same key type."
        )
        lines.append(
            "    # No public hard RPD is documented for the free/default tier."
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=Path, default=DEFAULT_JSON)
    p.add_argument("--no-live-models", action="store_true")
    p.add_argument("--no-doc-refresh", action="store_true")

    p.add_argument("--scrape-platform", action="store_true")
    p.add_argument("--headed", action="store_true")
    p.add_argument("--profile-dir", type=Path, default=DEFAULT_PROFILE)
    p.add_argument("--dump-platform-network", type=Path)
    p.add_argument("--dump-platform-text", type=Path)

    p.add_argument("--print-litellm", action="store_true")
    p.add_argument("--write-litellm", type=Path)
    args = p.parse_args()

    previous = load_json(args.json)
    raw_source_responses = dict(previous.get("raw_source_responses") or {})

    if args.no_doc_refresh:
        documented = {
            x["id"]: {
                "id": x["id"],
                "route_kind": x.get("route_kind"),
                "context_window_tokens": x.get("context_window_tokens"),
                "max_output_tokens": x.get("max_output_tokens"),
                "capabilities": x.get("capabilities") or {},
                "documented_in_official_catalog": x.get(
                    "documented_in_official_catalog", True
                ),
                "available_to_current_key": x.get("available_to_current_key"),
                "known_free_default_reference": x.get(
                    "known_free_default_reference",
                    ((x.get("free_default_access") or {}).get("status")
                     in (
                        "public_reference_free_default_tier",
                        "official_catalog_free_default_tier",
                    ))
                    or x.get("free_router_eligible") is True,
                ),
            }
            for x in previous.get("models", [])
            if isinstance(x, dict) and x.get("id")
        }
        token_plans = previous.get("paid_token_plans") or TOKEN_PLANS_FALLBACK
        doc_snapshot = previous.get("documentation_snapshot") or {}
    else:
        catalog_md = http.http_text(RAW_CATALOG)
        faq_md = http.http_text(RAW_TOKEN_FAQ)
        raw_source_responses["catalog_md"] = {"url": RAW_CATALOG, "fetched_at": now_utc(), "body": catalog_md}
        raw_source_responses["token_plan_faq_md"] = {"url": RAW_TOKEN_FAQ, "fetched_at": now_utc(), "body": faq_md}
        documented = parse_catalog_models(catalog_md)
        token_plans = parse_token_plans(faq_md)
        doc_snapshot = {
            "catalog_url": CATALOG_URL,
            "token_plan_faq_url": TOKEN_FAQ_URL,
            "refreshed_at": now_utc(),
        }

    api_key = os.getenv("AGNES_API_KEY")
    if args.no_live_models:
        live_rows = []
        live_snapshot = {"status": "disabled"}
    else:
        live_rows, live_snapshot = try_live_models(api_key, raw_source_responses)

    records = normalize_records(
        merge_live(documented, live_rows)
    )
    preserve_user_fields(records, previous)

    platform_snapshot = None
    if args.scrape_platform:
        platform_snapshot = scrape_platform(
            profile_dir=args.profile_dir,
            headed=args.headed,
            dump_network=args.dump_platform_network,
            dump_text=args.dump_platform_text,
        )

        for item in platform_snapshot.get("model_limit_records", []):
            mid = item.get("model_id")
            if mid in records:
                records[mid]["observed_account_limits"] = {
                    **item,
                    "observed_at": now_utc(),
                    "source": "agnes_platform_network",
                }

    previous_ids = {
        x.get("id")
        for x in previous.get("models", [])
        if isinstance(x, dict) and x.get("id")
    }
    current_ids = set(records)

    data = {
        "schema_version": "1.0",
        "verified_on": dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "last_refresh_utc": now_utc(),
        "purpose": (
            "Agnes AI free/default-key model inventory, shared RPM pool semantics, "
            "paid Token Plan reference quotas, and LiteLLM routing metadata"
        ),
        "provider": {
            "name": "Agnes AI",
            "api_base": BASE_URL,
            "models_url": MODELS_URL,
            "platform_url": PLATFORM_URL,
            "api_key_env": "AGNES_API_KEY",
            "openai_compatible_chat": True,
            "official_repository": OFFICIAL_REPO,
        },
        "free_default": {
            "access_type": "Free / default user",
            "monthly_price_usd": 0,
            "rate_limits": FREE_REFERENCE,
            "hard_rpd": None,
            "hard_weekly_requests": None,
            "hard_monthly_requests": None,
            "key_pool_semantics": {
                "same_key_type_shares_one_pool": True,
                "multiple_free_keys_increase_quota": False,
                "free_enterprise_token_plan_pools_are_separate": True,
            },
            "derived_capacity": {
                "text_requests_per_day_if_20_actual_rpm_sustained": 28800,
                "text_requests_per_30d_if_20_actual_rpm_sustained": 864000,
                "video_requests_per_day_if_1_actual_rpm_sustained": 1440,
                "note": (
                    "These are throughput calculations, not RPD/monthly quotas. "
                    "Agnes does not publish a hard free/default daily request count."
                ),
            },
        },
        "paid_token_plans": token_plans,
        "quota_semantics": {
            "free_default_primary_limit": "RPM",
            "free_default_rpd": None,
            "free_default_reset_window": "minute for RPM",
            "paid_text_5h_and_weekly_quotas_apply_only_to_token_plan_keys": True,
            "paid_image_daily_quota_applies_only_to_token_plan_keys": True,
            "paid_video_daily_seconds_quota_applies_only_to_token_plan_keys": True,
        },
        "documentation_snapshot": doc_snapshot,
        "live_models_snapshot": live_snapshot,
        "platform_account_snapshot": platform_snapshot,
        "raw_source_responses": raw_source_responses,
        "source_priority": [
            "Agnes Platform console/account observations for account-specific limits",
            "Official AgnesAI-Labs MODEL_CATALOG.md for models/specs/RPM",
            "Official AgnesAI-Labs TOKEN_PLAN_FAQ.md for access/key-pool/quota semantics",
            "Best-effort authenticated /v1/models for live availability",
        ],
        "diagnostics": {
            "removed_since_previous_refresh": sorted(
                x for x in previous_ids if x and x not in current_ids
            ),
            "models_needing_billing_verification": sorted(
                mid
                for mid, rec in records.items()
                if rec.get("free_router_eligible") is not True
            ),
        },
        "counts": {
            "model_records": len(records),
            "chat_models": sum(
                1 for x in records.values()
                if x.get("route_kind") == "chat"
            ),
            "image_models": sum(
                1 for x in records.values()
                if x.get("route_kind") == "image"
            ),
            "video_models": sum(
                1 for x in records.values()
                if x.get("route_kind") == "video"
            ),
            "free_router_chat_models": sum(
                1 for x in records.values()
                if x.get("route_kind") == "chat"
                and x.get("free_router_eligible") is True
            ),
            "billing_unverified_models": sum(
                1 for x in records.values()
                if x.get("free_router_eligible") is not True
            ),
        },
        "models": [records[mid] for mid in sorted(records)],
    }

    data["limit_semantics"] = {
        "throughput": {
            "rpm": 20,
            "rps": None,
            "tpm": None,
        },
        "hard_usage_windows": {
            "rpd": None,
            "requests_per_month": None,
            "reset": {
                "type": "minute_rpm_window",
                "timezone": None,
                "next_reset_at": None,
                "rule": (
                    "Free/default tier publishes RPM only: text 30 public / 20 "
                    "actual executable; image resolution-dependent (1K:20, 2K:10, "
                    "3K:1, 4K:1 actual); video 1 actual. No public hard RPD/weekly/"
                    "monthly request quota. 28,800/day and 864,000/30d are "
                    "throughput-derived capacity (is_hard_rpd false), NOT reset quotas. "
                    "RPM resets on a minute window."
                ),
            },
        },
        "credit_allowance": {
            "usd": 0,
            "window": None,
            "reset_policy": (
                "Free/default access tier is $0/month. Agnes does not publish "
                "explicit per-token $0/M inference pricing the way Z.AI/Vercel do, "
                "so zero_dollar_inference_price_explicitly_documented stays null; "
                "billing/availability can depend on account/API-key permissions "
                "per the official catalog."
            ),
        },
        "capacity_estimates": {
            "note": (
                "Throughput-derived only: text 1,200/hr / 28,800/day / 864,000/30d at "
                "20 actual RPM; video 1,440/day at 1 actual RPM; image per-resolution "
                "(1K 28,800/day, 2K 14,400/day, 3K/4K 1,440/day). None are quota."
            )
        },
        "notes": [
            "Key pool semantics: same key type shares ONE pool — multiple free keys do NOT multiply quota; Free/Enterprise/Token Plan pools are separate.",
            "Token Plan 5h/weekly/daily quotas and 1,000 actual RPM apply ONLY to paid Token Plan keys (Starter $4: 1,500/5h + 15,000/week; Plus $10: 7,500/5h + 75,000/week; Pro $50: 30,000/5h + 300,000/week) — recorded for comparison, never auto-applied to a free key.",
            "/v1/models is best-effort live inventory; official catalog presence is the authoritative free-eligibility signal, while live-key availability only records visibility and signed-in console scraping only adds exact account limits.",
            "agnes-2.5-flash (512K ctx, ~65.5K output) is the recommended entry for the free-model coding/reasoning/tools/agent router.",
        ],
    }

    save_json(args.json, data)

    print(f"Updated: {args.json}")
    print(f"Models: {len(records)}")
    print(
        "Free/default text limit: 20 actual executable RPM "
        "(30 public request RPM)"
    )
    print(
        "Free/default hard RPD: not publicly documented"
    )
    print(
        "Same-type free API keys share one free/default limit pool"
    )

    yml = litellm_yaml(data)
    if args.write_litellm:
        args.write_litellm.write_text(yml, encoding="utf-8")
        print(f"Wrote LiteLLM YAML: {args.write_litellm}")
    if args.print_litellm:
        print()
        print(yml, end="")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())