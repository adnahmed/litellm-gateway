#!/usr/bin/env python3
"""
Refresh Poolside-hosted free-preview models + quota metadata for LiteLLM.

Official source priority
========================
1) Authenticated live model inventory:
     GET https://inference.poolside.ai/v1/models

   Poolside officially documents this endpoint for Poolside-hosted inference.
   It is the source of truth for model IDs actually available to your API key.

2) Current Poolside model page:
     https://poolside.ai/models

   Current public wording says:
     "Get started with Laguna. Free to use for a limited time."

   This is treated as a TEMPORARY ZERO-COST PREVIEW, not a permanent free tier.

3) Poolside supported-model/API docs:
     https://docs.poolside.ai/get-started/supported-models
     https://docs.poolside.ai/api/overview
     https://docs.poolside.ai/api/openai-api-examples

4) Optional signed-in Poolside Platform observation:
     https://platform.poolside.ai/

   --scrape-platform uses Playwright with a persistent profile and watches JSON
   responses for account/model rate-limit, quota, plan, usage, or pricing fields.
   No undocumented internal API endpoint is hard-coded.

5) Optional one-request response-header probe:
     --probe-headers MODEL_ID

   Sends one tiny chat request and records any returned rate/quota/reset/retry
   headers verbatim. Poolside does not publicly document a stable rate-limit
   response-header schema, so unknown headers are not over-interpreted.

Free-preview semantics
======================
Current publicly advertised Poolside-hosted preview models:
  - poolside/laguna-s-2.1
  - poolside/laguna-xs-2.1

The PRIMARY machine-readable free signal for a model is is_free == true in
the authenticated GET /v1/models response (with explicit zero pricing as a
secondary live-API signal). The public model page is a CROSS-CHECK on top of
that. A model is only kept in free_models while BOTH the live /v1/models
response AND the current public models page confirm it as free — if either
stops offering the free route, the model is removed on the next refresh.

The public model page currently describes Laguna API use as free for a limited
time. It does NOT publish:
  - hard RPD
  - hard monthly requests
  - TPM/TPD
  - a monthly dollar credit
  - a universal default RPM/RPH
  - a fixed daily reset clock/timezone

Therefore these values remain null unless account/platform/runtime evidence
provides them.

Laguna M.1
==========
Poolside's May 2026 posts said Laguna M.1 and XS.2 were free via the API, but
the current public models page has moved to S 2.1 + XS 2.1. This updater does
NOT automatically carry the older M.1 free status forward. Models that no
longer appear in the live /v1/models response are dropped from free_models
regardless of older announcements. M.1 appears in free_models only if it is
both returned by /v1/models with is_free == true (or explicit zero pricing)
AND confirmed by the current public preview page.

LiteLLM
=======
Poolside-hosted inference is OpenAI-compatible:

    model: openai/<poolside-model-id>
    api_base: https://inference.poolside.ai/v1
    api_key: os.environ/POOLSIDE_API_KEY

Examples
========
export POOLSIDE_API_KEY="..."

python update_poolside_free_models.py

# Account-specific metadata / rate limits:
pip install playwright
playwright install chromium
python update_poolside_free_models.py --scrape-platform --headed

# Inspect discovered JSON:
python update_poolside_free_models.py \
  --scrape-platform \
  --dump-platform-network poolside_platform_network.json \
  --dump-platform-text poolside_platform.txt

# OPTIONAL: consumes one tiny request:
python update_poolside_free_models.py \
  --probe-headers poolside/laguna-s-2.1

# LiteLLM:
python update_poolside_free_models.py --print-litellm
python update_poolside_free_models.py \
  --write-litellm poolside_free_models.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse, yaml  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402
from common.probe import probe_headers  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "poolside_free_models.json"

API_BASE = "https://inference.poolside.ai/v1"
MODELS_URL = API_BASE + "/models"
CHAT_URL = API_BASE + "/chat/completions"

MODELS_PAGE = "https://poolside.ai/models"
DOCS_OVERVIEW = "https://docs.poolside.ai/api/overview"
DOCS_EXAMPLES = "https://docs.poolside.ai/api/openai-api-examples"
SUPPORTED_MODELS_DOC = "https://docs.poolside.ai/get-started/supported-models"
PLATFORM_URL = "https://platform.poolside.ai/"

DEFAULT_PROFILE = HERE / ".poolside-platform-playwright-profile"

CURRENT_PUBLIC_PREVIEW_IDS = {
    "poolside/laguna-s-2.1",
    "poolside/laguna-xs-2.1",
}

CURRENT_PUBLIC_METADATA = {
    "poolside/laguna-s-2.1": {
        "display_name": "Laguna S 2.1",
        "parameters_total": "118B",
        "parameters_active": "8B",
        "context_window_tokens": 1_000_000,
        "max_output_tokens": None,
        "reasoning": True,
        "thinking_toggle": True,
        "tools": True,
        "structured_output": True,
        "source": MODELS_PAGE,
    },
    "poolside/laguna-xs-2.1": {
        "display_name": "Laguna XS 2.1",
        "parameters_total": "33B",
        "parameters_active": "3B",
        "context_window_tokens": 256_000,
        "max_output_tokens": None,
        "reasoning": True,
        "thinking_toggle": True,
        "tools": True,
        "structured_output": True,
        "source": MODELS_PAGE,
    },
}

RATE_FIELDS = (
    "rpm",
    "rph",
    "rpd",
    "tpm",
    "tpd",
    "requests_per_second",
    "concurrency",
)


now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json
http_json = http.http_json
http_text = http.http_text
number = parse.number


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
        "Unexpected Poolside /v1/models response."
    )


def fetch_models(api_key: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    payload = http_json(MODELS_URL, api_key=api_key)
    raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": payload}
    return extract_models(payload)


def recursive_zero_price_signal(obj: Any) -> bool:
    """
    Detect an explicit zero/free price only in price/cost-related fields.
    Missing pricing never counts as free.
    """
    if not isinstance(obj, dict):
        return False

    values = []
    for key, value in obj.items():
        low = str(key).lower()
        if not any(
            token in low
            for token in (
                "price",
                "pricing",
                "cost",
                "input_price",
                "output_price",
                "prompt_price",
                "completion_price",
            )
        ):
            continue

        if isinstance(value, dict):
            if recursive_zero_price_signal(value):
                return True
        else:
            parsed = number(value)
            if parsed is not None:
                values.append(parsed)

    return bool(values) and all(v == 0 for v in values)


def public_preview_snapshot(raw: dict[str, Any]) -> dict[str, Any]:
    try:
        html = http_text(MODELS_PAGE)
        raw["models_page"] = {"url": MODELS_PAGE, "fetched_at": now_utc(), "body": html}
        plain = re.sub(
            r"<script\b[^>]*>.*?</script>",
            " ",
            html,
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

        active = bool(
            re.search(
                r"Free to use for a limited time",
                plain,
                flags=re.I,
            )
        )

        return {
            "active": active,
            "billing_model": (
                "temporary_zero_cost_preview"
                if active
                else "not_confirmed_currently_free"
            ),
            "current_public_preview_ids": (
                sorted(CURRENT_PUBLIC_PREVIEW_IDS)
                if active
                else []
            ),
            "source": MODELS_PAGE,
            "refreshed_at": now_utc(),
        }
    except Exception as exc:
        return {
            "active": None,
            "billing_model": "refresh_failed",
            "current_public_preview_ids": [],
            "source": MODELS_PAGE,
            "refresh_error": str(exc),
            "refreshed_at": now_utc(),
        }


def blank_rate_limits() -> dict[str, Any]:
    return {
        "rpm": None,
        "rph": None,
        "rpd": None,
        "tpm": None,
        "tpd": None,
        "requests_per_second": None,
        "concurrency": None,
        "scope": None,
        "source": None,
    }


def derive_capacity(rate: dict[str, Any]) -> dict[str, Any]:
    if rate.get("rpd") is not None:
        rpd = float(rate["rpd"])
        return {
            "hard_requests_per_day": int(rpd),
            "requests_per_30d_if_each_daily_window_used": int(
                rpd * 30
            ),
            "derived_from": "hard_rpd",
        }

    if rate.get("rph") is not None:
        rph = float(rate["rph"])
        return {
            "requests_per_hour_if_sustained": int(rph),
            "requests_per_day_if_sustained": int(rph * 24),
            "requests_per_30d_if_sustained": int(
                rph * 24 * 30
            ),
            "is_hard_rpd": False,
            "derived_from": "rph",
        }

    if rate.get("rpm") is not None:
        rpm = float(rate["rpm"])
        return {
            "requests_per_hour_if_sustained": int(rpm * 60),
            "requests_per_day_if_sustained": int(
                rpm * 60 * 24
            ),
            "requests_per_30d_if_sustained": int(
                rpm * 60 * 24 * 30
            ),
            "is_hard_rpd": False,
            "derived_from": "rpm",
        }

    return {
        "requests_per_day": None,
        "requests_per_30d": None,
        "status": "no_public_or_observed_numeric_quota",
    }


def normalize_model(
    model: dict[str, Any],
    preview: dict[str, Any],
) -> dict[str, Any]:
    mid = str(model["id"])
    meta = CURRENT_PUBLIC_METADATA.get(mid, {})

    live_is_free = model.get("is_free") is True
    explicit_zero = recursive_zero_price_signal(model)
    current_preview = (
        preview.get("active") is True
        and mid in CURRENT_PUBLIC_PREVIEW_IDS
    )

    live_confirms_free = live_is_free or explicit_zero

    free = bool(live_confirms_free and current_preview)

    context = (
        model.get("context_length")
        or model.get("context_window")
        or model.get("max_context_length")
        or meta.get("context_window_tokens")
    )
    max_output = (
        model.get("max_output_tokens")
        or model.get("max_completion_tokens")
        or model.get("max_tokens")
        or meta.get("max_output_tokens")
    )

    rate = blank_rate_limits()

    free_status = "not_confirmed_free"
    if live_is_free:
        free_status = "live_metadata_is_free"
    elif explicit_zero:
        free_status = "explicit_zero_price_live_metadata"
    if current_preview and live_confirms_free:
        free_status = "temporary_public_preview"

    rc = route_contract(protocol="openai_chat", json_object=capability("reported", wire="response_format.json_object", enforcement="unknown", source="https://poolside.ai/"), json_schema=capability("reported" if any(x in (model.get("supported_parameters") or []) for x in ("structured_outputs", "response_format", "json_schema")) else "unsupported", wire="response_format.json_schema", enforcement="unknown", source="https://poolside.ai/"), tools=capability("reported", source="https://poolside.ai/"))
    return {
        "id": mid,
        "object": model.get("object"),
        "created": model.get("created"),
        "owned_by": model.get("owned_by"),
        "available_to_current_key": True,
        "free": free,
        "free_status": free_status,
        "route_contract": rc,
        "free_evidence": {
            "live_metadata_is_free": live_is_free,
            "explicit_zero_price_in_live_metadata": explicit_zero,
            "current_public_preview": current_preview,
            "source": (
                MODELS_URL
                if live_confirms_free
                else MODELS_PAGE
                if current_preview
                else None
            ),
        },
        "billing": {
            "temporary_preview": current_preview,
            "monthly_credit_usd": None,
            "consumable_call_allowance": None,
            "per_token_price_usd": (
                0
                if free
                else None
            ),
            "preview_can_end": current_preview,
        },
        "context_window_tokens": context,
        "max_output_tokens": max_output,
        "capabilities": {
            "reasoning": meta.get("reasoning"),
            "thinking_toggle": meta.get(
                "thinking_toggle"
            ),
            "tools": meta.get("tools"),
            "structured_output": meta.get(
                "structured_output"
            ),
            "streaming": True,
            "text_to_text": True,
        },
        "rate_limits": rate,
        "reset_semantics": {
            "rpd_window": (
                "day"
                if rate.get("rpd") is not None
                else None
            ),
            "fixed_daily_reset_clock": None,
            "fixed_daily_reset_timezone": None,
            "note": (
                "Poolside does not publicly document a universal "
                "numeric hosted-inference rate limit or reset clock."
            ),
        },
        "capacity": derive_capacity(rate),
        "observed_runtime_headers": None,
        "observed_platform_metadata": None,
        "litellm": {
            "provider": "openai_compatible",
            "model": f"openai/{mid}",
            "api_base": API_BASE,
            "api_key_env": "POOLSIDE_API_KEY",
        },
    }


def bootstrap_records(
    preview: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    records = {}
    if preview.get("active") is False:
        return records

    for mid in sorted(CURRENT_PUBLIC_PREVIEW_IDS):
        meta = CURRENT_PUBLIC_METADATA[mid]
        fake = {
            "id": mid,
            "object": "model",
            "created": None,
            "owned_by": "poolside",
            "is_free": True,
            "pricing": {
                "prompt": "0",
                "completion": "0",
            },
            "context_length": meta[
                "context_window_tokens"
            ],
        }
        rec = normalize_model(fake, {
            **preview,
            "active": True,
        })
        rec["available_to_current_key"] = None
        rec["bootstrap_only"] = True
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
            "observed_platform_metadata",
            "user_notes",
        ):
            if prior.get(field) is not None:
                rec[field] = prior[field]

        old_rate = prior.get("rate_limits")
        new_rate = rec.get("rate_limits")
        if (
            isinstance(old_rate, dict)
            and isinstance(new_rate, dict)
        ):
            for field in RATE_FIELDS:
                if (
                    new_rate.get(field) is None
                    and old_rate.get(field) is not None
                ):
                    new_rate[field] = old_rate[field]

            if (
                not new_rate.get("source")
                and old_rate.get("source")
            ):
                new_rate["source"] = old_rate["source"]
                new_rate["scope"] = old_rate.get("scope")
                rec["capacity"] = derive_capacity(
                    new_rate
                )


walk = parse.walk
parse_num = parse.parse_num
first = parse.first


def extract_platform_records(
    payload: Any,
) -> list[dict[str, Any]]:
    model_keys = (
        "model",
        "model_id",
        "modelId",
        "model_name",
        "modelName",
        "id",
    )
    aliases = {
        "rpm": (
            "rpm",
            "requests_per_minute",
            "requestsPerMinute",
        ),
        "rph": (
            "rph",
            "requests_per_hour",
            "requestsPerHour",
        ),
        "rpd": (
            "rpd",
            "requests_per_day",
            "requestsPerDay",
        ),
        "tpm": (
            "tpm",
            "tokens_per_minute",
            "tokensPerMinute",
        ),
        "tpd": (
            "tpd",
            "tokens_per_day",
            "tokensPerDay",
        ),
        "requests_per_second": (
            "rps",
            "requests_per_second",
            "requestsPerSecond",
        ),
        "concurrency": (
            "concurrency",
            "concurrent_requests",
            "concurrentRequests",
        ),
    }

    found: list[dict[str, Any]] = []

    for node in walk(payload):
        if not isinstance(node, dict):
            continue

        model = first(node, model_keys)
        if not (
            isinstance(model, str)
            and (
                model.startswith("poolside/")
                or "laguna" in model.lower()
            )
        ):
            continue

        rec = {
            "model_id": model,
        }
        hit = False

        for field, names in aliases.items():
            raw = first(node, names)
            parsed = parse_num(raw)
            if parsed is not None:
                rec[field] = parsed
                hit = True

        # Pricing/free/plan hints are useful even without numeric limits.
        for key in (
            "free",
            "is_free",
            "isFree",
            "price",
            "pricing",
            "plan",
            "tier",
            "usage",
            "remaining",
            "reset_at",
            "resetAt",
        ):
            if key in node:
                rec[key] = node[key]
                hit = True

        if hit:
            found.append(rec)

    return found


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
            "Playwright required: pip install playwright && "
            "playwright install chromium"
        ) from exc

    profile_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    captures: list[dict[str, Any]] = []

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=not headed,
            viewport={
                "width": 1440,
                "height": 1200,
            },
        )
        page = (
            context.pages[0]
            if context.pages
            else context.new_page()
        )

        def on_response(resp: Any) -> None:
            try:
                ctype = (
                    resp.headers.get("content-type")
                    or ""
                ).lower()
                if "json" not in ctype:
                    return
                payload = resp.json()
                records = extract_platform_records(
                    payload
                )
                if records:
                    captures.append(
                        {
                            "url": resp.url,
                            "records": records,
                            "payload": (
                                payload
                                if dump_network
                                else None
                            ),
                        }
                    )
            except Exception:
                pass

        page.on("response", on_response)
        page.goto(
            PLATFORM_URL,
            wait_until="domcontentloaded",
            timeout=90_000,
        )

        if headed:
            try:
                page.wait_for_load_state(
                    "networkidle",
                    timeout=90_000,
                )
            except Exception:
                pass
            page.wait_for_timeout(3000)
        else:
            try:
                page.wait_for_load_state(
                    "networkidle",
                    timeout=60_000,
                )
            except Exception:
                pass

        body = page.locator("body").inner_text(
            timeout=30_000
        )

        if dump_text:
            dump_text.write_text(
                body,
                encoding="utf-8",
            )

        if dump_network:
            dump_network.write_text(
                json.dumps(
                    captures,
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        context.close()

    merged: dict[str, dict[str, Any]] = {}
    for capture in captures:
        for rec in capture["records"]:
            mid = rec["model_id"]
            item = dict(rec)
            item["source_url"] = capture["url"]
            merged[mid] = item

    return {
        "source": PLATFORM_URL,
        "observed_at": now_utc(),
        "responses_with_relevant_json": len(
            captures
        ),
        "model_records": list(
            merged.values()
        ),
        "note": (
            "Signed-in account observation. Values are "
            "not promoted to universal public defaults."
        ),
    }


def apply_platform_snapshot(
    records: dict[str, dict[str, Any]],
    snapshot: dict[str, Any],
) -> list[dict[str, Any]]:
    unmatched = []

    for obs in snapshot.get(
        "model_records", []
    ):
        mid = obs.get("model_id")
        if mid not in records:
            unmatched.append(obs)
            continue

        rec = records[mid]
        rec["observed_platform_metadata"] = obs

        rate = rec["rate_limits"]
        for field in RATE_FIELDS:
            if obs.get(field) is not None:
                rate[field] = obs[field]
                rate["source"] = (
                    "signed_in_poolside_platform"
                )
                rate["scope"] = (
                    "account_or_key_observed"
                )

        # If the platform explicitly says this model is free, keep it
        # even if the public preview page has changed.
        if (
            obs.get("free") is True
            or obs.get("is_free") is True
            or obs.get("isFree") is True
        ):
            rec["free"] = True
            rec["free_status"] = (
                "signed_in_platform_explicit_free"
            )

        rec["capacity"] = derive_capacity(
            rate
        )

    return unmatched


yaml_quote = yaml.yaml_quote


def litellm_yaml(
    data: dict[str, Any],
) -> str:
    lines = ["model_list:"]

    for rec in data.get(
        "free_models", []
    ):
        mid = rec["id"]
        rate = rec.get("rate_limits") or {}

        lines.extend(
            [
                f"  - model_name: {yaml_quote(mid)}",
                "    litellm_params:",
                f"      model: {yaml_quote('openai/' + mid)}",
                f"      api_base: {yaml_quote(API_BASE)}",
                "      api_key: os.environ/POOLSIDE_API_KEY",
            ]
        )

        if rate.get("rpm") is not None:
            lines.append(
                f"      rpm: {int(rate['rpm'])}"
            )
        if rate.get("tpm") is not None:
            lines.append(
                f"      tpm: {int(rate['tpm'])}"
            )

        if rate.get("rpd") is not None:
            lines.append(
                f"    # Observed Poolside RPD: "
                f"{int(rate['rpd'])}; reset clock "
                "not publicly documented."
            )

        if (
            rec.get(
                "context_window_tokens"
            )
            is not None
        ):
            lines.append(
                "    # Context: "
                f"{int(rec['context_window_tokens'])}"
            )

        lines.append(
            "    # Poolside-hosted API is currently a "
            "temporary free preview; revalidate regularly."
        )
        lines.append(
            "    # No universal public RPM/RPD/TPM "
            "is documented."
        )
        lines.append("")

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
        "--no-preview-refresh",
        action="store_true",
    )

    p.add_argument(
        "--scrape-platform",
        action="store_true",
    )
    p.add_argument(
        "--headed",
        action="store_true",
    )
    p.add_argument(
        "--profile-dir",
        type=Path,
        default=DEFAULT_PROFILE,
    )
    p.add_argument(
        "--dump-platform-network",
        type=Path,
    )
    p.add_argument(
        "--dump-platform-text",
        type=Path,
    )

    p.add_argument(
        "--probe-headers",
        metavar="MODEL_ID",
        help=(
            "OPTIONAL: consumes one tiny request "
            "to capture runtime headers"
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
    api_key = os.getenv("POOLSIDE_API_KEY")

    if args.no_preview_refresh:
        preview = (
            previous.get(
                "public_preview_snapshot"
            )
            or {
                "active": True,
                "billing_model": (
                    "temporary_zero_cost_preview"
                ),
                "current_public_preview_ids": (
                    sorted(
                        CURRENT_PUBLIC_PREVIEW_IDS
                    )
                ),
                "source": MODELS_PAGE,
                "confidence": (
                    "preserved_or_bootstrap"
                ),
            }
        )
    else:
        preview = public_preview_snapshot(raw_source_responses)

    live_catalog = []
    live_snapshot = {}

    if args.no_model_refresh:
        live_snapshot = {
            "status": "disabled",
        }
        records = {}
        for row in previous.get(
            "free_models", []
        ):
            if not (
                isinstance(row, dict)
                and row.get("id")
            ):
                continue
            row.pop("raw_models_api", None)
            records[row["id"]] = row
        if not records:
            records = bootstrap_records(
                preview
            )
    elif not api_key:
        records = bootstrap_records(
            preview
        )
        live_snapshot = {
            "status": "bootstrap_no_api_key",
            "source": MODELS_URL,
            "note": (
                "Set POOLSIDE_API_KEY so "
                "GET /v1/models can verify "
                "availability to your key."
            ),
        }
    else:
        live_catalog = fetch_models(
            api_key,
            raw_source_responses,
        )
        records = {}

        all_live_records = []
        for model in live_catalog:
            rec = normalize_model(
                model,
                preview,
            )
            all_live_records.append(rec)
            if rec["free"]:
                records[rec["id"]] = rec

        live_snapshot = {
            "status": "success",
            "source": MODELS_URL,
            "models_returned_to_key": len(
                live_catalog
            ),
            "current_free_records": len(
                records
            ),
            "all_live_records": (
                all_live_records
            ),
        }

        preserve_observations(
            records,
            previous,
        )

    platform_snapshot = None
    unmatched_platform_records = []

    if args.scrape_platform:
        platform_snapshot = scrape_platform(
            profile_dir=args.profile_dir,
            headed=args.headed,
            dump_network=(
                args.dump_platform_network
            ),
            dump_text=args.dump_platform_text,
        )

        unmatched_platform_records = (
            apply_platform_snapshot(
                records,
                platform_snapshot,
            )
        )

        # If the platform explicitly marks a live-but-not-public-preview
        # model free, promote it from the live catalog.
        if live_catalog:
            live_by_id = {
                str(x["id"]): x
                for x in live_catalog
                if x.get("id")
            }
            for obs in unmatched_platform_records[:]:
                mid = obs.get("model_id")
                if (
                    mid in live_by_id
                    and (
                        obs.get("free") is True
                        or obs.get("is_free") is True
                        or obs.get("isFree") is True
                    )
                ):
                    rec = normalize_model(
                        live_by_id[mid],
                        preview,
                    )
                    rec["free"] = True
                    rec["free_status"] = (
                        "signed_in_platform_explicit_free"
                    )
                    records[mid] = rec
                    apply_platform_snapshot(
                        records,
                        {
                            "model_records": [
                                obs
                            ]
                        },
                    )
                    unmatched_platform_records.remove(
                        obs
                    )

    probe = None

    if args.probe_headers:
        if not api_key:
            raise SystemExit(
                "--probe-headers requires "
                "POOLSIDE_API_KEY."
            )
        if args.probe_headers not in records:
            raise SystemExit(
                f"{args.probe_headers!r} "
                "is not in the current free inventory."
            )

        probe = probe_headers(
            CHAT_URL,
            args.probe_headers,
            api_key,
            note=(
                "Captured verbatim. Poolside does not publicly "
                "document stable rate-limit response-header semantics."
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

    data = {
        "schema_version": "1.0",
        "verified_on": (
            dt.datetime.now(
                dt.timezone.utc
            ).date().isoformat()
        ),
        "last_refresh_utc": now_utc(),
        "purpose": (
            "Poolside-hosted temporary free-preview model "
            "inventory, quota observations, and LiteLLM routing"
        ),
        "provider": {
            "name": "Poolside",
            "api_base": API_BASE,
            "models_url": MODELS_URL,
            "chat_url": CHAT_URL,
            "platform_url": PLATFORM_URL,
            "api_key_env": "POOLSIDE_API_KEY",
            "openai_compatible": True,
        },
        "public_preview": {
            "billing_model": (
                "temporary_zero_cost_preview"
            ),
            "permanent_free_tier": False,
            "monthly_credit_usd": None,
            "hard_rpd": None,
            "hard_monthly_requests": None,
            "public_default_rpm": None,
            "public_default_tpm": None,
            "preview_can_end_without_quota_reset": True,
        },
        "quota_semantics": {
            "numeric_public_default": None,
            "rpd": None,
            "tpm": None,
            "tpd": None,
            "daily_reset_clock": None,
            "daily_reset_timezone": None,
            "account_or_key_scope": (
                "not publicly specified"
            ),
            "higher_limits_available_on_request": True,
            "derived_daily_monthly_capacity_requires_numeric_observation": True,
        },
        "public_preview_snapshot": preview,
        "live_models_snapshot": live_snapshot,
        "platform_account_snapshot": (
            platform_snapshot
        ),
        "probe_snapshot": probe,
        "source_priority": [
            "Signed-in Poolside Platform observations for account-specific quota/pricing",
            "Authenticated Poolside-hosted GET /v1/models for key-visible model IDs",
            "Current Poolside models page for temporary-free-preview status",
            "Official Poolside API/docs for endpoint/protocol/context/capabilities",
            "Optional inference response headers",
        ],
        "diagnostics": {
            "unmatched_platform_records": (
                unmatched_platform_records
            ),
            "removed_since_previous_refresh": sorted(
                mid
                for mid in previous_ids
                if mid and mid not in current_ids
            ),
            "historical_free_model_not_auto_carried_forward": (
                "poolside/laguna-m.1"
            ),
        },
        "counts": {
            "free_preview_models": len(
                records
            ),
            "models_with_numeric_observed_rate_limit": sum(
                1
                for rec in records.values()
                if any(
                    (rec.get("rate_limits") or {}).get(
                        field
                    ) is not None
                    for field in RATE_FIELDS
                )
            ),
        },
        "free_models": [
            records[mid]
            for mid in sorted(records)
        ],
    }

    data["limit_semantics"] = {
        "throughput": {
            "rpm": None,
            "rps": None,
            "tpm": None,
        },
        "hard_usage_windows": {
            "rpd": None,
            "requests_per_month": None,
            "reset": {
                "type": None,
                "timezone": None,
                "next_reset_at": None,
                "rule": (
                    "Poolside does not publicly publish a hard RPD, "
                    "monthly-call quota, monthly dollar credit, TPM/TPD, "
                    "universal default RPM/RPH, or a fixed reset "
                    "clock/timezone for hosted inference. Public access is "
                    "a TIME-LIMITED zero-cost preview (Laguna S 2.1 / XS "
                    "2.1), not a permanent free tier — the preview can end "
                    "independently of any quota window. Numeric limits "
                    "enter only from signed-in platform observation or "
                    "runtime probes, and are account-scoped, not universal."
                ),
            },
        },
        "credit_allowance": {
            "usd": 0,
            "window": None,
            "reset_policy": (
                "No monthly dollar credit is published. Preview inference "
                "is $0 for a limited time; per-token price is treated as "
                "$0 only while current_public_preview or live metadata "
                "confirms it. Poolside can raise API rate limits on "
                "request, implying account-specific limits."
            ),
        },
        "capacity_estimates": None,
        "notes": [
            "temporary_zero_cost_preview, permanent_free_tier: false — unlike Gemini/Requesty, Poolside's free access itself can expire without any quota window resetting.",
            "Universal public RPM/RPD/TPM/TPD/monthly-quota/reset-clock: none verified → all null; nothing is promoted from a stale historical promotion.",
            "poolside/laguna-m.1 is NOT auto-carried forward as free; it is retained in the live catalog only if /v1/models returns it, and only enters free_models with live or platform evidence of $0.",
            "Current public lineup: poolside/laguna-s-2.1 and poolside/laguna-xs-2.1 (context/max-output taken from live /v1/models metadata, which is authoritative over launch-page specs).",
            "Poolside can raise API rate limits on request — suggests account-specific rather than universal public numbers.",
            "LiteLLM uses openai/<id> @ https://inference.poolside.ai/v1 with POOLSIDE_API_KEY; no rpm/tpm/rpd emitted until observed.",
        ],
    }

    data["raw_source_responses"] = raw_source_responses

    save_json(
        args.json,
        data,
    )

    print(
        f"Updated: {args.json}"
    )
    print(
        "Public preview active: "
        f"{preview.get('active')}"
    )
    print(
        "Free-preview records: "
        f"{len(records)}"
    )
    print(
        "Universal public RPM/RPD/TPM: "
        "not documented"
    )

    yml = litellm_yaml(
        data
    )

    if args.write_litellm:
        args.write_litellm.write_text(
            yml,
            encoding="utf-8",
        )
        print(
            "Wrote LiteLLM YAML: "
            f"{args.write_litellm}"
        )

    if args.print_litellm:
        print()
        print(
            yml,
            end="",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())