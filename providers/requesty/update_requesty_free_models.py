#!/usr/bin/env python3
"""
Refresh Requesty's zero-cost model inventory + Free-plan quota metadata.

Authoritative source order
==========================
1) Authenticated live model catalog:
     GET https://router.requesty.ai/v1/models
   Requesty's API reference documents fields including:
     id, input_price, output_price, caching/cached prices,
     context_window, max_output_tokens, and capability flags.

   With Authorization, Requesty returns only models approved for the calling
   organization/key, so this is the best runtime inventory source.

2) Official Free Models page:
     https://www.requesty.ai/models/free
   Current public plan/catalog wording:
     - zero-cost/free model tier
     - 200 requests/day free
     - current free-model count/catalog

3) Official pricing:
     https://www.requesty.ai/pricing
   Current Free plan:
     $0
     access to all free models
     200 requests per day
     no credit card required

4) Official API-limits docs:
     https://docs.requesty.ai/features/api-limits
   Requesty explicitly says it does NOT impose its own general request rate
   limits; upstream provider rate limits may still return HTTP 429.

Important semantics
===================
The 200/day Free-plan allowance is a PLAN USAGE WINDOW, not RPM/TPM.

Therefore this updater records:
    free_plan_rpd = 200
    reset_frequency = daily
    reset_clock = null
    reset_timezone = null

The public pages do not specify the exact daily reset clock/timezone, so this
script does not invent midnight UTC/local time.

The plan wording also does not precisely document whether the 200/day counter
is keyed per API key, user, or organization. It is therefore recorded as a
plan-level shared allowance with exact sharing scope left "not_publicly_specified".

Separate upstream provider limits remain:
    rpm = null
    tpm = null
    provider_rpd = null
unless observed elsewhere. This prevents mixing the Requesty plan's 200 RPD
with provider-specific throttling.

Free detection
==============
A live /v1/models record is considered zero-cost only when BOTH fields are
present and numerically zero:
    input_price == 0
    output_price == 0

Missing prices are NOT interpreted as free.

Requesty's model library distinguishes:
  - managed model IDs, e.g. "muse-glimmer-30b"
  - pinned provider deployment IDs, e.g. "nvidia/muse-glimmer-30b"

Both can be returned/stored if the live catalog exposes them. Provider-pinned
zero-price routes are preferable when you need deterministic provider/data-policy
selection; managed IDs are useful for Requesty's routing/failover.

The official Free Models page is parsed on every live refresh and treated as the
authoritative cross-check for the current logical free-model set/count. Its
"Copy the endpoint id" rows also expose the provider-pinned route IDs, so each
refresh maps those logical models to the matching zero-price routes from
/v1/models. When the public logical set and the live zero-price route mapping
cannot be reconciled exactly, a WARNING is emitted and the mismatch is recorded
under diagnostics.reconciliation. Pass --strict-reconcile to turn that into a
non-zero exit.

Usage observation
=================
Optional:
    --fetch-org-usage
calls Requesty's documented Management API for today's organization usage:
    GET https://api-v2.requesty.ai/v1/manage/org/usage

This is stored as an observation only. Requesty's usage response is primarily
spend/token analytics and does not guarantee a direct "free requests remaining"
counter. Because the Free-plan reset clock is not public, this updater does NOT
subtract that usage from 200 and claim an exact remaining quota.

Optional:
    --probe-headers MODEL
consumes one tiny chat request and captures any rate/quota/reset/retry headers
verbatim. Requesty does not document a stable free-quota response-header schema,
so undocumented headers are not over-interpreted.

LiteLLM
=======
Requesty is OpenAI-compatible:

    model: openai/<requesty-model-id>
    api_base: https://router.requesty.ai/v1
    api_key: os.environ/REQUESTY_API_KEY

The generated LiteLLM YAML does NOT set rpm=200. 200 is RPD, not RPM.

Examples
========
export REQUESTY_API_KEY="..."

python update_requesty_free_models.py

python update_requesty_free_models.py \
  --fetch-org-usage

python update_requesty_free_models.py \
  --probe-headers nvidia/nemotron-3.5-lightning-30b-a3b

python update_requesty_free_models.py --print-litellm
python update_requesty_free_models.py \
  --write-litellm requesty_free_models.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse, yaml  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402
from common.probe import probe_headers  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "requesty_free_models.json"

API_BASE = "https://router.requesty.ai/v1"
MODELS_URL = API_BASE + "/models"
CHAT_URL = API_BASE + "/chat/completions"

FREE_MODELS_URL = "https://www.requesty.ai/models/free"
PRICING_URL = "https://www.requesty.ai/pricing"
API_LIMITS_URL = "https://docs.requesty.ai/features/api-limits"
MODELS_DOC_URL = (
    "https://docs.requesty.ai/api-reference/endpoint/models-list"
)
QUICKSTART_URL = "https://docs.requesty.ai/quickstart"

MANAGEMENT_BASE = "https://api-v2.requesty.ai/v1/manage"
ORG_USAGE_URL = MANAGEMENT_BASE + "/org/usage"

FREE_RPD_FALLBACK = 200

# Current direct/pinned zero-price endpoint snapshot, verified 2026-08-30.
# Live /v1/models replaces this when REQUESTY_API_KEY is available.
SEED_PINNED_FREE = {
    "nvidia/nemotron-3.5-lightning-30b-a3b": {
        "context_window": 1_000_000,
        "max_output_tokens": 66_000,
    },
    "nvidia/muse-glimmer-30b": {
        "context_window": 131_072,
        "max_output_tokens": 20_000,
    },
    "novita/inclusionai/ling-3.0-tiny": {
        "context_window": 262_144,
        "max_output_tokens": 33_000,
    },
    "nvidia/nemotron-3.5-content-safety": {
        "context_window": 131_072,
        "max_output_tokens": 8_000,
    },
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": {
        "context_window": 131_072,
        "max_output_tokens": 20_000,
    },
    "poolside/laguna-m.1": {
        "context_window": 33_000,
        "max_output_tokens": None,
    },
    "poolside/laguna-xs.2": {
        "context_window": 33_000,
        "max_output_tokens": None,
    },
    "nvidia/nemotron-3-ultra-550b-a55b": {
        "context_window": 1_000_000,
        "max_output_tokens": 66_000,
    },
    "mistral/leanstral-1-5": {
        "context_window": 262_144,
        "max_output_tokens": 33_000,
    },
    "google/gemma-4-31b-it": {
        "context_window": 262_144,
        "max_output_tokens": 8_000,
    },
    "nvidia/nemotron-3-super-120b-a12b": {
        "context_window": 1_000_000,
        "max_output_tokens": 66_000,
    },
    "nvidia/nemotron-3-nano-30b-a3b": {
        "context_window": 262_144,
        "max_output_tokens": None,
    },
}

# The public Free Models page's model rows expose the provider-pinned route ID
# in a per-row copy button: title="Copy the endpoint id: <route-id>".
FREE_PAGE_ROUTE_RE = re.compile(
    r'title="Copy\s+the\s+endpoint\s+id:\s*'
    r"([a-z0-9][a-z0-9._/-]*)"
    r'"'
)


def parse_free_page_routes(html: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for pinned in FREE_PAGE_ROUTE_RE.findall(html or ""):
        if "/" not in pinned:
            continue
        logical = pinned.rsplit("/", 1)[-1]
        mapping.setdefault(logical, pinned)
    return mapping


now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json
numeric = parse.number


def extract_models(payload: Any) -> list[dict[str, Any]]:
    if (
        isinstance(payload, dict)
        and isinstance(payload.get("data"), list)
    ):
        return [
            row
            for row in payload["data"]
            if isinstance(row, dict) and row.get("id")
        ]
    if isinstance(payload, list):
        return [
            row
            for row in payload
            if isinstance(row, dict) and row.get("id")
        ]
    raise RuntimeError(
        "Unexpected Requesty /v1/models response."
    )


def fetch_models(api_key: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    payload = http.http_json(MODELS_URL, api_key=api_key)
    raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": payload}
    return extract_models(payload)


def is_zero_price_model(
    model: dict[str, Any],
) -> bool:
    # Fields are explicitly documented by Requesty's List Models API.
    if (
        "input_price" not in model
        or "output_price" not in model
    ):
        return False

    inp = numeric(model.get("input_price"))
    out = numeric(model.get("output_price"))
    return inp == 0.0 and out == 0.0


def route_style(model_id: str) -> str:
    if "/" not in model_id:
        return "managed_model"
    first = model_id.split("/", 1)[0].lower()
    if first in {
        "nvidia",
        "novita",
        "poolside",
        "mistral",
        "google",
        "vertex",
        "fireworks",
        "deepinfra",
        "nebius",
        "openai",
        "anthropic",
        "azure",
        "bedrock",
    }:
        return "provider_pinned_endpoint"
    return "provider_or_managed_prefixed"


def upstream_limits() -> dict[str, Any]:
    return {
        "rpm": None,
        "rpd": None,
        "tpm": None,
        "tpd": None,
        "source": None,
        "note": (
            "Requesty says it does not impose a general gateway rate "
            "limit; upstream provider HTTP 429 limits may still apply."
        ),
    }


def normalize_model(
    model: dict[str, Any],
) -> dict[str, Any]:
    mid = str(model["id"])
    # Requesty JSON Schema support depends on upstream provider prefix.
    upstream_prefix = mid.split("/")[0].lower() if "/" in mid else ""
    has_json_schema = upstream_prefix in {"openai", "anthropic", "google"}
    rc = route_contract(
        protocol="openai_chat",
        json_object=capability("documented", wire="response_format.json_object", enforcement="json_syntax",
                               source="https://docs.requesty.ai/"),
        json_schema=capability("documented" if has_json_schema else "unsupported",
                               wire="response_format.json_schema",
                               enforcement="gateway_validated" if has_json_schema else "unknown",
                               source="https://docs.requesty.ai/",
                               note=f"upstream={upstream_prefix}" if has_json_schema else f"upstream={upstream_prefix} does not support json_schema through Requesty"),
        tools=capability("reported", source="https://docs.requesty.ai/"),
    )

    return {
        "id": mid,
        "object": model.get("object"),
        "created": model.get("created"),
        "owned_by": model.get("owned_by"),
        "route_style": route_style(mid),
        "available_to_current_key": True,
        "free": True,
        "free_detection": {
            "rule": (
                "input_price present == 0 AND "
                "output_price present == 0"
            ),
            "source": MODELS_URL,
        },
        "pricing": {
            "input_price": model.get("input_price"),
            "output_price": model.get("output_price"),
            "caching_price": model.get("caching_price"),
            "cached_price": model.get("cached_price"),
            "raw_units": (
                "as_returned_by_Requesty_models_API"
            ),
        },
        "context_window_tokens": model.get(
            "context_window"
        ),
        "max_output_tokens": model.get(
            "max_output_tokens"
        ),
        "capabilities": {
            "caching": model.get("supports_caching"),
            "vision": model.get("supports_vision"),
            "computer_use": model.get(
                "supports_computer_use"
            ),
            "reasoning": model.get(
                "supports_reasoning"
            ),
            "tool_calling": model.get(
                "supports_tool_calling"
            ),
            "image_generation": model.get(
                "supports_image_generation"
            ),
            "role_developer": model.get(
                "supports_role_developer"
            ),
            "web_search": model.get(
                "supports_web_search"
            ),
            "output_json_object": model.get(
                "supports_output_json_object"
            ),
            "output_json_schema": model.get(
                "supports_output_json_schema"
            ),
        },
        "data_policy": {
            "retention": model.get("data_retention"),
            "retention_days": model.get(
                "data_retention_days"
            ),
            "used_for_training": model.get(
                "data_used_for_training"
            ),
            "comments": model.get(
                "privacy_comments"
            ),
        },
        "identity": {
            "model_lab": model.get("model_lab"),
            "canonical_name": model.get(
                "model_canonical_name"
            ),
            "quantization": model.get("quantization"),
            "open_weights": model.get("open_weights"),
        },
        "lifecycle": {
            "updated_at": model.get("updated"),
            "retires_at": model.get("retires"),
        },
        "protocols": {
            "api": model.get("api"),
        },
        "route_contract": rc,
        "geolocation": model.get("geolocation"),
        "description": model.get("description"),
        "free_plan_usage_window": {
            "requests_per_day": None,
            "shared_plan_allowance_reference": True,
        },
        "upstream_provider_limits": upstream_limits(),
        "observed_runtime_headers": None,
        "litellm": {
            "provider": "openai_compatible",
            "model": f"openai/{mid}",
            "api_base": API_BASE,
            "api_key_env": "REQUESTY_API_KEY",
        },
    }


def parse_free_plan_pages(raw: dict[str, Any]) -> dict[str, Any]:
    errors = []
    texts = []

    for url in (FREE_MODELS_URL, PRICING_URL):
        try:
            text = http.http_text(url)
            texts.append((url, text))
            if url == FREE_MODELS_URL:
                raw["free_plan_page"] = {
                    "url": url,
                    "fetched_at": now_utc(),
                    "body": text,
                }
            else:
                raw["pricing_page"] = {
                    "url": url,
                    "fetched_at": now_utc(),
                    "body": text,
                }
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    rpd = None
    free_count = None
    free_page_html = ""

    for url, text in texts:
        plain = re.sub(
            r"<script\b[^>]*>.*?</script>",
            " ",
            text,
            flags=re.I | re.S,
        )
        plain = re.sub(
            r"<style\b[^>]*>.*?</style>",
            " ",
            plain,
            flags=re.I | re.S,
        )
        plain = re.sub(r"<[^>]+>", " ", plain)
        plain = re.sub(r"\s+", " ", plain)

        if url == FREE_MODELS_URL:
            free_page_html = text

        m = re.search(
            r"([\d,]+)\s+requests?\s*(?:/|per)\s*day",
            plain,
            flags=re.I,
        )
        if m:
            rpd = int(m.group(1).replace(",", ""))

        c = re.search(
            r"([\d,]+)\s+free AI models?",
            plain,
            flags=re.I,
        )
        if c:
            free_count = int(
                c.group(1).replace(",", "")
            )

    if rpd is None:
        rpd = FREE_RPD_FALLBACK

    logical_to_pinned = parse_free_page_routes(free_page_html)
    logical_ids = list(logical_to_pinned)
    if free_count is None and logical_ids:
        free_count = len(logical_ids)

    return {
        "requests_per_day": rpd,
        "current_public_free_model_count": free_count,
        "logical_free_model_ids": logical_ids,
        "logical_to_provider_pinned_route": logical_to_pinned,
        "source": [
            FREE_MODELS_URL,
            PRICING_URL,
        ],
        "confidence": (
            "authoritative_public_pages"
            if not errors
            else "verified_fallback_with_refresh_error"
        ),
        "refresh_errors": errors,
        "refreshed_at": now_utc(),
    }


def build_free_plan_limit(
    public: dict[str, Any],
) -> dict[str, Any]:
    rpd = int(
        public.get(
            "requests_per_day",
            FREE_RPD_FALLBACK,
        )
    )
    return {
        "hard_requests_per_day": rpd,
        "window": "day",
        "scope": (
            "free_plan_level; exact API-key/user/"
            "organization sharing scope not publicly specified"
        ),
        "shared_across_free_model_usage": (
            "plan wording implies one Free-plan allowance; "
            "exact counter scope is not explicitly documented"
        ),
        "reset": {
            "frequency": "daily",
            "clock": None,
            "timezone": None,
            "next_reset_at": None,
            "status": (
                "fixed reset clock/timezone not found "
                "in public documentation"
            ),
        },
        "derived_capacity": {
            "requests_per_7d_if_each_daily_allowance_used": (
                rpd * 7
            ),
            "requests_per_30d_if_each_daily_allowance_used": (
                rpd * 30
            ),
            "is_monthly_quota": False,
        },
        "source": public.get("source"),
    }


def reconcile_public_vs_live(
    public: dict[str, Any],
    records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    logical_to_pinned = public.get(
        "logical_to_provider_pinned_route"
    )
    mapping_available = isinstance(logical_to_pinned, dict)
    # An explicitly empty current catalogue is valid. Missing source data is
    # unresolved, not permission to invent a required set from bootstrap names.
    if not mapping_available:
        logical_to_pinned = {}
    # A separate quota-page fetch error does not invalidate routes actually
    # parsed from the current free-model page. An unverified empty page does.
    if public.get("refresh_errors") and not logical_to_pinned:
        mapping_available = False
    if not logical_to_pinned and public.get("current_public_free_model_count") != 0:
        mapping_available = False

    public_pinned = set(logical_to_pinned.values())
    live_ids = set(records)

    unmapped = sorted(
        pinned
        for pinned in public_pinned
        if pinned not in live_ids
    )
    extra = sorted(
        mid
        for mid in live_ids
        if mid not in public_pinned
    )
    status = ("ok" if not unmapped and not extra else "warn") if mapping_available else "unresolved"

    return {
        "status": status,
        "public_logical_count": len(logical_to_pinned) if mapping_available else None,
        "public_mapping_available": mapping_available,
        "live_zero_price_route_count": len(records),
        "logical_to_route": {
            logical: (pinned if pinned in live_ids else None)
            for logical, pinned in logical_to_pinned.items()
        },
        "unmapped_public_models": unmapped,
        "live_routes_without_public_mapping": extra,
        "note": (
            "The public free page names the current logical free models "
            "and their provider-pinned route IDs; the live /v1/models "
            "zero-price route set (input_price == 0 AND output_price == 0) "
            "must match it. 'warn' means either side has models the other "
            "does not."
        ),
    }


def seed_records() -> dict[str, dict[str, Any]]:
    records = {}
    for mid, meta in SEED_PINNED_FREE.items():
        fake = {
            "id": mid,
            "object": "model",
            "created": None,
            "owned_by": "system",
            "input_price": 0,
            "output_price": 0,
            "caching_price": None,
            "cached_price": None,
            "max_output_tokens": meta[
                "max_output_tokens"
            ],
            "context_window": meta[
                "context_window"
            ],
            "supports_caching": None,
            "supports_vision": None,
            "supports_computer_use": None,
            "supports_reasoning": None,
            "description": None,
        }
        rec = normalize_model(fake)
        rec["available_to_current_key"] = None
        rec["free_detection"] = {
            "rule": (
                "current official Requesty free catalog/"
                "provider endpoint snapshot"
            ),
            "source": FREE_MODELS_URL,
            "bootstrap_only": True,
        }
        records[mid] = rec
    return records


def preserve_observations(
    records: dict[str, dict[str, Any]],
    previous: dict[str, Any],
) -> None:
    old = {
        row.get("id"): row
        for row in previous.get("free_models", [])
        if isinstance(row, dict) and row.get("id")
    }
    for mid, rec in records.items():
        prior = old.get(mid)
        if not prior:
            continue
        for field in (
            "observed_runtime_headers",
            "user_notes",
        ):
            if prior.get(field) is not None:
                rec[field] = prior[field]


def fetch_org_usage(
    api_key: str,
    raw: dict[str, Any],
) -> dict[str, Any]:
    # Use a UTC calendar day only as an analytics observation.
    # This is NOT assumed to match the undocumented Free-plan
    # reset clock.
    today = dt.datetime.now(dt.timezone.utc).date()
    start = dt.datetime.combine(
        today,
        dt.time.min,
        tzinfo=dt.timezone.utc,
    )
    end = min(
        dt.datetime.now(dt.timezone.utc),
        start + dt.timedelta(days=1)
        - dt.timedelta(seconds=1),
    )

    query = urllib.parse.urlencode(
        {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "resolution": "day",
            "group_by": "model_used",
        }
    )
    url = ORG_USAGE_URL + "?" + query

    payload = http.http_json(url, api_key=api_key)
    raw["org_usage"] = {"url": url, "fetched_at": now_utc(), "body": payload}
    return {
        "status": "success",
        "source": url,
        "retrieved_at": now_utc(),
        "utc_observation_window": {
            "start": start.isoformat(),
            "end": end.isoformat(),
        },
        "usage": (
            payload.get("usage")
            if isinstance(payload, dict)
            else payload
        ),
        "important_note": (
            "Analytics observation only. Do not subtract this "
            "from the Free-plan 200/day and claim exact remaining "
            "quota because Requesty's Free-plan reset clock/scope "
            "is not publicly specified."
        ),
    }


yaml_quote = yaml.yaml_quote


def litellm_yaml(
    data: dict[str, Any],
    *,
    pinned_only: bool,
) -> str:
    lines = ["model_list:"]

    for rec in data.get("free_models", []):
        if (
            pinned_only
            and rec.get("route_style")
            != "provider_pinned_endpoint"
        ):
            continue

        mid = rec["id"]
        lines.extend(
            [
                f"  - model_name: {yaml_quote(mid)}",
                "    litellm_params:",
                f"      model: {yaml_quote('openai/' + mid)}",
                f"      api_base: {yaml_quote(API_BASE)}",
                "      api_key: os.environ/REQUESTY_API_KEY",
            ]
        )

        if rec.get("context_window_tokens") is not None:
            lines.append(
                "    # Context: "
                f"{int(rec['context_window_tokens'])}"
            )
        if rec.get("max_output_tokens") is not None:
            lines.append(
                "    # Max output: "
                f"{int(rec['max_output_tokens'])}"
            )

        lines.append(
            "    # Requesty Free plan: 200 requests/day "
            "plan allowance (not RPM)."
        )
        lines.append(
            "    # Daily reset clock/timezone is not "
            "publicly documented."
        )
        lines.append(
            "    # Upstream provider rate limits may "
            "still return HTTP 429."
        )
        lines.append("")

    if len(lines) == 1:
        return "model_list: []\n"
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--json",
        type=Path,
        default=DEFAULT_JSON,
    )
    p.add_argument(
        "--no-model-refresh",
        action="store_true",
    )
    p.add_argument(
        "--no-plan-refresh",
        action="store_true",
    )
    p.add_argument(
        "--fetch-org-usage",
        action="store_true",
        help=(
            "Best-effort documented Management API usage "
            "observation; may require permissions."
        ),
    )
    p.add_argument(
        "--probe-headers",
        metavar="MODEL_ID",
        help=(
            "OPTIONAL: consumes one tiny request and "
            "captures quota/rate headers."
        ),
    )
    p.add_argument(
        "--strict-reconcile",
        action="store_true",
        help=(
            "Fail (non-zero exit) when the public free-page logical "
            "set and live /v1/models zero-price route mapping cannot "
            "be reconciled."
        ),
    )
    p.add_argument(
        "--litellm-pinned-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Emit only provider-pinned free routes by default "
            "for deterministic upstream selection."
        ),
    )
    p.add_argument(
        "--print-litellm",
        action="store_true",
    )
    p.add_argument(
        "--write-litellm",
        type=Path,
    )
    args = p.parse_args()

    previous = load_json(args.json)
    raw_source_responses = dict(previous.get("raw_source_responses") or {})
    api_key = os.getenv("REQUESTY_API_KEY")

    if args.no_plan_refresh:
        public_plan = (
            previous.get("public_plan_snapshot")
            or {
                "requests_per_day": FREE_RPD_FALLBACK,
                "source": [
                    FREE_MODELS_URL,
                    PRICING_URL,
                ],
                "confidence": "preserved_or_fallback",
            }
        )
    else:
        public_plan = parse_free_plan_pages(raw_source_responses)

    plan_limit = build_free_plan_limit(
        public_plan
    )

    records: dict[str, dict[str, Any]]
    live_snapshot: dict[str, Any]

    if args.no_model_refresh:
        records = {
            row["id"]: row
            for row in previous.get(
                "free_models", []
            )
            if (
                isinstance(row, dict)
                and row.get("id")
            )
        }
        # An intentionally empty previous inventory must remain empty offline.
        live_snapshot = {
            "status": "preserved_previous",
        }
    elif not api_key:
        records = seed_records()
        live_snapshot = {
            "status": "bootstrap_no_api_key",
            "source": FREE_MODELS_URL,
            "note": (
                "Set REQUESTY_API_KEY so authenticated "
                "/v1/models can replace the bootstrap."
            ),
        }
    else:
        live = fetch_models(api_key, raw_source_responses)
        records = {}
        for model in live:
            if is_zero_price_model(model):
                rec = normalize_model(model)
                records[rec["id"]] = rec

        live_snapshot = {
            "status": "success",
            "models_returned_to_key": len(live),
            "zero_price_models_detected": len(records),
            "source": MODELS_URL,
            "authenticated_catalog_is_approved_model_scoped": True,
        }

        preserve_observations(
            records, previous
        )

    # Attach the shared Free-plan reference to each model
    # without pretending it is model-specific RPD.
    for rec in records.values():
        rec["free_plan_usage_window"] = {
            "requests_per_day": plan_limit[
                "hard_requests_per_day"
            ],
            "scope": "shared_plan_reference",
            "is_model_specific": False,
        }

    org_usage = None
    if args.fetch_org_usage:
        if not api_key:
            org_usage = {
                "status": "not_attempted_no_api_key",
            }
        else:
            try:
                org_usage = fetch_org_usage(
                    api_key,
                    raw_source_responses,
                )
            except Exception as exc:
                org_usage = {
                    "status": (
                        "unavailable_or_unauthorized"
                    ),
                    "error": str(exc),
                    "note": (
                        "Management API access can depend on "
                        "account/key permissions."
                    ),
                }

    probe = None
    if args.probe_headers:
        if not api_key:
            raise SystemExit(
                "--probe-headers requires "
                "REQUESTY_API_KEY."
            )
        if args.probe_headers not in records:
            raise SystemExit(
                f"{args.probe_headers!r} is not "
                "in the current zero-price inventory."
            )
        probe = probe_headers(
            CHAT_URL,
            args.probe_headers,
            api_key,
            note=(
                "Captured verbatim. Requesty does not document "
                "a stable Free-plan quota-header schema."
            ),
        )
        records[
            args.probe_headers
        ]["observed_runtime_headers"] = probe

    previous_ids = {
        row.get("id")
        for row in previous.get(
            "free_models", []
        )
        if (
            isinstance(row, dict)
            and row.get("id")
        )
    }
    current_ids = set(records)

    reconciliation = reconcile_public_vs_live(
        public_plan, records
    )

    for rec in records.values():
        rec.pop("raw_models_api", None)

    pinned = [
        rec
        for rec in records.values()
        if rec.get("route_style")
        == "provider_pinned_endpoint"
    ]
    managed = [
        rec
        for rec in records.values()
        if rec.get("route_style")
        == "managed_model"
    ]

    data = {
        "schema_version": "1.0",
        "verified_on": (
            dt.datetime.now(dt.timezone.utc)
            .date()
            .isoformat()
        ),
        "last_refresh_utc": now_utc(),
        "purpose": (
            "Requesty zero-cost model inventory, "
            "Free-plan 200-RPD semantics, upstream "
            "rate-limit separation, and LiteLLM routing"
        ),
        "provider": {
            "name": "Requesty",
            "api_base": API_BASE,
            "models_url": MODELS_URL,
            "chat_url": CHAT_URL,
            "api_key_env": "REQUESTY_API_KEY",
            "openai_compatible": True,
            "eu_api_base": (
                "https://router.eu.requesty.ai/v1"
            ),
        },
        "free_plan": {
            "monthly_price_usd": 0,
            "access_to_free_models": True,
            "no_credit_card_required": True,
            "usage_limit": plan_limit,
            "general_gateway_rate_limit": {
                "requesty_imposed_rpm": None,
                "requesty_imposed_tpm": None,
                "status": (
                    "Requesty docs state no general "
                    "Requesty rate limits; upstream "
                    "provider rate limits apply."
                ),
                "source": API_LIMITS_URL,
            },
        },
        "public_plan_snapshot": public_plan,
        "zero_price_semantics": {
            "live_detection_rule": (
                "input_price == 0 AND "
                "output_price == 0"
            ),
            "managed_vs_pinned": {
                "managed": (
                    "Requesty can route/fail over "
                    "across providers."
                ),
                "provider_pinned": (
                    "Exact provider deployment; "
                    "preferred for deterministic "
                    "provider/data-policy selection."
                ),
            },
            "free_model_membership_is_dynamic": True,
        },
        "organization_usage_snapshot": org_usage,
        "probe_snapshot": probe,
        "live_models_snapshot": live_snapshot,
        "source_priority": [
            "Authenticated Requesty /v1/models for current key-approved zero-price routes",
            "Official Requesty Free Models page for current logical free-model set/count, provider-pinned route IDs, and 200/day",
            "Official Requesty pricing page for Free-plan 200/day semantics",
            "Official Requesty API Limits docs for upstream-vs-gateway rate-limit semantics",
            "Optional Requesty Management API organization usage observation",
            "Optional inference response headers",
        ],
        "diagnostics": {
            "public_free_model_count": (
                public_plan.get(
                    "current_public_free_model_count"
                )
            ),
            "live_zero_price_record_count": (
                len(records)
            ),
            "public_logical_free_model_ids": (
                public_plan.get(
                    "logical_free_model_ids"
                ) or []
            ),
            "reconciliation": reconciliation,
            "removed_since_previous_refresh": sorted(
                mid
                for mid in previous_ids
                if mid and mid not in current_ids
            ),
        },
        "counts": {
            "zero_price_records": len(records),
            "provider_pinned_zero_price_records": (
                len(pinned)
            ),
            "managed_zero_price_records": (
                len(managed)
            ),
        },
        "free_models": [
            records[mid]
            for mid in sorted(records)
        ],
        "raw_source_responses": raw_source_responses,
    }

    data["limit_semantics"] = {
        "throughput": {
            "rpm": None,
            "rps": None,
            "tpm": None,
        },
        "hard_usage_windows": {
            "rpd": 200,
            "requests_per_month": None,
            "reset": {
                "type": "daily",
                "timezone": None,
                "next_reset_at": None,
                "rule": (
                    "Free-plan allowance is a hard 200 requests/day "
                    "usage window (plan-level, shared across free-model "
                    "usage). The exact reset clock/timezone is not "
                    "publicly documented, so no fixed clock is assumed. "
                    "200 is RPD, not RPM — Requesty does not impose a "
                    "general gateway RPM/TPM."
                ),
            },
        },
        "credit_allowance": {
            "usd": 0,
            "window": None,
            "reset_policy": (
                "$0/month Free plan, no credit card required. The "
                "allowance is 200 requests/day — a request quota, not "
                "a dollar credit."
            ),
        },
        "capacity_estimates": None,
        "notes": [
            "Hard daily plan allowance (200 RPD, resets daily, clock unknown) — distinct from Kilo's hourly per-IP pool, Cloudflare's Neurons/day, or Mistral's monthly dollar credit.",
            "Derived figures 1,400 requests/7d and 6,000 requests/30d (in free_plan.usage_limit.derived_capacity) are throughput math IF each daily allowance is fully used — is_monthly_quota: false, never a monthly cap.",
            "Requesty imposes no general gateway rate limit (rpm/tpm null); upstream provider HTTP 429 limits may still apply and are tracked separately per model (upstream_provider_limits).",
            "Free detection requires BOTH input_price present == 0 AND output_price present == 0; missing pricing does not count as free.",
            "Managed model IDs (e.g. muse-glimmer-30b) vs provider-pinned endpoints (nvidia/muse-glimmer-30b): LiteLLM defaults to provider-pinned zero-price routes for deterministic provider/data-policy selection (--no-litellm-pinned-only includes managed IDs).",
            "Free-model membership is dynamic; authenticated /v1/models is authoritative for what the key can access (approval-scoped catalog).",
        ],
    }

    if (
        args.strict_reconcile
        and reconciliation["status"] != "ok"
    ):
        raise SystemExit(
            "--strict-reconcile: public free-page logical set and "
            "live zero-price route mapping did not reconcile."
        )

    save_json(args.json, data)

    print(f"Updated: {args.json}")
    print(
        "Free-plan hard usage allowance: "
        f"{plan_limit['hard_requests_per_day']} "
        "requests/day"
    )
    print(
        "Reset clock/timezone: not publicly documented"
    )
    print(
        "Zero-price records: "
        f"{len(records)} "
        f"(pinned={len(pinned)}, managed={len(managed)})"
    )
    if reconciliation["status"] == "ok":
        print(
            "Reconciled: public free-page logical set == "
            "live zero-price routes "
            f"({reconciliation['public_logical_count']} models)"
        )
    else:
        print(
            "WARNING: public free-page logical set and live "
            "zero-price routes did not reconcile "
            f"(logical={reconciliation['public_logical_count']}, "
            f"routes={reconciliation['live_zero_price_route_count']})"
        )
        if reconciliation["unmapped_public_models"]:
            print(
                "  free-page models without a live zero-price route: "
                + ", ".join(
                    reconciliation["unmapped_public_models"]
                )
            )
        if reconciliation["live_routes_without_public_mapping"]:
            print(
                "  live zero-price routes not listed on the free "
                "page: "
                + ", ".join(
                    reconciliation["live_routes_without_public_mapping"]
                )
            )
    print(
        "General Requesty RPM/TPM: none imposed "
        "per docs; upstream provider limits may apply"
    )

    yml = litellm_yaml(
        data,
        pinned_only=args.litellm_pinned_only,
    )
    if args.write_litellm:
        args.write_litellm.write_text(
            yml, encoding="utf-8"
        )
        print(
            f"Wrote LiteLLM YAML: "
            f"{args.write_litellm}"
        )
    if args.print_litellm:
        print()
        print(yml, end="")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())