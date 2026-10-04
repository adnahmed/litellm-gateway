#!/usr/bin/env python3
"""
Refresh a JSON inventory of Vercel AI Gateway free models.

Primary sources:
  1) GET https://ai-gateway.vercel.sh/v1/models
  2) GET https://ai-gateway.vercel.sh/v1/models/{creator}/{model}/endpoints
  3) Optional rendered catalog verification:
     https://vercel.com/ai-gateway/models?freeTier=true&features=free

Free detection is deliberately conservative:
  - tag "free"
  - model id/name explicitly says "free"
  - ALL pricing fields are zero/absent (input, output, cache, tiers, fast, ...)
  - optional exact-id match on the rendered filtered free catalog

Pool model (2026-08-28 user-confirmed, upgraded 2026-08-30):
  - zero_cost_models: EVERY billing dimension in the published pricing is zero or
    absent (tokens AND non-token charges such as cost_per_second / image / audio /
    video / request). Using them does NOT consume the monthly AI Gateway credit;
    constraint = per-model unpublished rate limits.
  - credit_covered_models: free-listed models that publish at least one concrete
    non-zero price field (token or non-token). Billed from the ONE shared $5/30-day
    Gateway credit pool (account/team-wide, refreshed 30 days after the first
    Gateway request in a window). E.g. the paid-priced `minimax/minimax-m2.7` that
    Vercel still tags free.
  - usable_without_payment: union of the two pools above.
  - ``budget.consumes_vercel_5usd_credit`` is false ONLY for zero_cost_models and
    true for credit_covered_models. ``capacity`` re-estimates sustainable
    $5/30-day request volumes from the current pricing on every refresh (credit
    pool is shared, so estimates are relative shares, not additive budgets).

Pricing parsing rules:
  - Only actual price fields are parsed; tier-boundary keys (min, max, context
    thresholds) and booleans are ignored.
  - Zero-cost classification NEVER relies on prompt/completion alone: ALL billing
    dimensions (token and non-token) must be zero/absent.

The script does NOT invent RPM/TPM/RPD. Vercel acknowledges free-tier
per-model rate limits but does not publish stable numeric values publicly.

LiteLLM:
  model: vercel_ai_gateway/<creator>/<model>
  key:   VERCEL_AI_GATEWAY_API_KEY
  Two pools are emitted: ``model_list`` (zero-cost routes, no credit burned) and
  ``model_list_credit_covered`` (budget-aware routes sharing the $5/30d credit).

Offline round-trip: ``--offline`` rebuilds the inventory from the input JSON's
stored ``raw_source_responses.models.body`` with no network or API key.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, yaml  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "vercel_ai_gateway_free_models.json"

API_BASE = "https://ai-gateway.vercel.sh/v1"
MODELS_URL = f"{API_BASE}/models"
FREE_CATALOG_URL = "https://vercel.com/ai-gateway/models?freeTier=true&features=free"

KEY_ENVS = ("AI_GATEWAY_API_KEY", "VERCEL_AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN")

PRICING_BOUNDARY_KEYS = frozenset(
    {"min", "max", "context", "context_length", "context_threshold", "min_tokens", "max_tokens"}
)

TOKEN_PRICES_PER_1M = ("input", "output", "input_cache_read", "input_cache_write", "fast")

NON_TOKEN_UNIT_LABELS = {
    "request": "cost_per_request_usd",
    "per_request": "cost_per_request_usd",
    "cost_per_second": "cost_per_second_usd",
    "per_second": "cost_per_second_usd",
    "image": "cost_per_image_usd",
    "images": "cost_per_image_usd",
    "audio": "cost_per_audio_usd",
    "video": "cost_per_video_usd",
}


now_utc = fs.now_utc


load_json = fs.load_json
save_json = fs.save_json


def get_optional_key() -> str | None:
    for name in KEY_ENVS:
        value = os.getenv(name)
        if value:
            return value
    return None


def fetch_models(*, bearer: str | None = None, raw: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    payload = http.http_json(MODELS_URL, api_key=bearer)
    if raw is not None:
        raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": payload}
    models = payload.get("data")
    if not isinstance(models, list):
        raise RuntimeError("Unexpected /v1/models response: missing data[]")
    return [m for m in models if isinstance(m, dict) and m.get("id")]


def _iter_numeric_pricing_values(node: Any) -> Iterable[float]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in PRICING_BOUNDARY_KEYS:
                continue
            yield from _iter_numeric_pricing_values(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_numeric_pricing_values(value)
    else:
        if isinstance(node, bool):
            return
        try:
            yield float(node)
        except (TypeError, ValueError):
            return


def pricing_kind(pricing: Any) -> str:
    """\"zero\" / \"nonzero\" / \"unpublished\" from ALL pricing fields.

    Walks the entire pricing dict (input, output, cache, tiers, fast, request,
    audio, image, video, ...) so a model is only \"zero\" (free) when every
    published price is zero or absent. A single non-zero cache/web/tier price
    makes it \"nonzero\". Tier-boundary fields (min, max, context thresholds)
    and booleans are ignored.
    """
    if not isinstance(pricing, dict) or not pricing:
        return "unpublished"
    vals = list(_iter_numeric_pricing_values(pricing))
    if any(v != 0.0 for v in vals):
        return "nonzero"
    return "zero"


def _scalar_price(pricing: Any, key: str) -> float | None:
    """Scalar price for a dimension, falling back to the first tier cost.

    Only actual price fields are read: the scalar ``key`` value, or the first
    entry of ``key_tiers`` (its ``cost``; tier min/max boundaries are ignored).
    """
    if not isinstance(pricing, dict):
        return None
    raw = pricing.get(key)
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None
    tiers = pricing.get(f"{key}_tiers")
    if isinstance(tiers, list) and tiers and isinstance(tiers[0], dict):
        try:
            return float(tiers[0].get("cost"))
        except (TypeError, ValueError):
            return None
    return None


def extract_pricing_units(pricing: Any) -> dict[str, Any]:
    """Normalize every billing dimension to a per-unit-USD map.

    Token dimensions (input/output/cache/fast) are scaled to per-1m-tokens;
    non-token dimensions (request, cost_per_second, image, audio, video) are
    kept as their native per-unit price. Stacked token blocks (e.g. a nested
    ``fast`` dict with its own input/output) are flattened under the same
    per-1m scale. Absent dimensions are omitted.
    """
    units: dict[str, Any] = {}
    for key in TOKEN_PRICES_PER_1M:
        value = _scalar_price(pricing, key)
        if value is not None:
            units[f"token_{key}_per_1m"] = round(value * 1e6, 6)
            continue
        nested = pricing.get(key)
        if isinstance(nested, dict):
            for sub, sub_value in nested.items():
                if isinstance(sub_value, bool):
                    continue
                try:
                    units[f"token_{key}_{sub}_per_1m"] = round(float(sub_value) * 1e6, 6)
                except (TypeError, ValueError):
                    continue
    for source, label in NON_TOKEN_UNIT_LABELS.items():
        value = _scalar_price(pricing, source)
        if value is None:
            continue
        units[label] = round(value, 6)
    return units


def official_free_signals(model: dict[str, Any]) -> list[str]:
    """Signals that qualify a model as free-listed (inclusion criteria)."""
    signals: list[str] = []
    model_id = str(model.get("id") or "")
    name = str(model.get("name") or "")
    tags = [str(x).lower() for x in (model.get("tags") or [])]

    if "free" in tags:
        signals.append("models_api_tag_free")

    lower_id = model_id.lower()
    lower_name = name.lower()
    if lower_id.endswith("-free") or "/free-" in lower_id or lower_id.endswith("/free"):
        signals.append("model_id_explicit_free")
    if "(free)" in lower_name or lower_name.endswith(" free"):
        signals.append("model_name_explicit_free")

    if pricing_kind(model.get("pricing")) == "zero":
        signals.append("models_api_all_pricing_fields_zero")

    return signals


def flag_nonzero_pricing(live: dict[str, Any], signals: list[str]) -> list[str]:
    """Append a warning flag when a free-listed candidate carries real prices.

    Those models are still free-listed (kept in the inventory) but must be
    classified as credit-consuming under the two-resource model.
    """
    if pricing_kind(live.get("pricing")) == "nonzero" and "models_api_nonzero_pricing_free_listed" not in signals:
        signals = list(signals) + ["models_api_nonzero_pricing_free_listed"]
    return signals


def capacity_for_credit(
    in_per_m: float | None,
    out_per_m: float | None,
    monthly_usd: float = 5.0,
    days: float = 30.0,
    per_request_usd: float | None = None,
) -> dict[str, Any]:
    """$5/monthly-credit capacity estimate for credit-burning models.

    Mirrors the Mistral budget-capacity convention (light/normal/agentic chat
    token profiles). requests_per_day is a sustainable AVERAGE over the credit
    window, not a hard daily quota. The credit pool is ONE shared account/team
    allocation, so estimates are relative shares, not additive budgets. A
    per-request fee (if published) is added to every estimated request cost.
    """
    profiles: dict[str, tuple[int, int]] = {
        "light_chat": (1000, 500),
        "normal_chat": (4000, 1000),
        "agentic_coding": (16000, 4000),
    }
    if in_per_m is None or out_per_m is None:
        return {
            "status": "pricing_incomplete_cannot_estimate",
            "monthly_gateway_credit_usd": monthly_usd,
            "window_days": days,
            "profiles": {},
        }
    out: dict[str, Any] = {}
    for name, (in_tok, out_tok) in profiles.items():
        cost = (in_tok * in_per_m + out_tok * out_per_m) / 1e6
        if per_request_usd is not None:
            cost += per_request_usd
        if cost <= 0:
            continue
        monthly = int(monthly_usd // cost)
        out[name] = {
            "estimated_cost_usd_per_request": round(cost, 6),
            "estimated_requests_per_month_from_5usd": monthly,
            "sustainable_requests_per_day_average": round(monthly / days, 2),
            "note": "sustainable average over the shared 30-day credit window, not a hard daily quota",
        }
    return {
        "status": "estimated",
        "monthly_gateway_credit_usd": monthly_usd,
        "window_days": days,
        "profiles": out,
    }


def normalize_model(model: dict[str, Any], signals: list[str]) -> dict[str, Any]:
    model_id = str(model["id"])
    tags = [str(x) for x in (model.get("tags") or [])]
    supported_parameters = [str(x) for x in (model.get("supported_parameters") or [])]
    modalities = model.get("modalities") if isinstance(model.get("modalities"), dict) else {}
    input_modalities = list(modalities.get("input") or [])
    output_modalities = list(modalities.get("output") or [])

    slug = model_id.split("/", 1)[1] if "/" in model_id else model_id

    raw_pricing = model.get("pricing") or {}
    kind = pricing_kind(raw_pricing)
    consumes_credit = kind == "nonzero"
    cost_class = (
        "credit_covered"
        if consumes_credit
        else "unpublished_cost"
        if kind == "unpublished"
        else "zero_cost"
    )
    units = extract_pricing_units(raw_pricing)
    nonzero_dims = sorted(label for label, value in units.items() if value and value != 0.0)

    price = raw_pricing if isinstance(raw_pricing, dict) else {}
    try:
        in_per_m = float(price.get("input")) * 1e6 if price.get("input") is not None else None
    except (TypeError, ValueError):
        in_per_m = None
    try:
        out_per_m = float(price.get("output")) * 1e6 if price.get("output") is not None else None
    except (TypeError, ValueError):
        out_per_m = None

    budget = {
        "pool": cost_class,
        "consumes_vercel_5usd_credit": consumes_credit,
        "free_resource": (
            "zero_price_model"
            if kind == "zero"
            else "unpublished_pricing"
            if kind == "unpublished"
            else "monthly_gateway_credit"
        ),
        "note": (
            "All billing dimensions (tokens; request/audio/image/video/"
            "cost_per_second) are zero or absent; usage does NOT burn the shared "
            "$5/30d Gateway credit; limit is the model's own (unpublished) rate "
            "limits."
            if not consumes_credit
            else "Concrete non-zero price fields: usage is billed from the ONE "
            "shared account/team $5/30d AI Gateway credit pool."
        ),
    }
    if consumes_credit:
        capacity = capacity_for_credit(
            in_per_m,
            out_per_m,
            per_request_usd=units.get("cost_per_request_usd"),
        )
        capacity["budget_limited"] = True
        capacity["limiting_factor"] = "vercel_shared_5usd_30d_credit"
        capacity["credit_pool_shared_account_team"] = True
    else:
        capacity = {
            "budget_limited": False,
            "requests_per_month_from_5usd": None,
            "rate_limit_numbers": "not_publicly_documented",
            "limiting_factor": "vercel_free_model_rate_limit",
        }

    rc = route_contract(protocol="openai_chat", json_object=capability("reported", wire="response_format.json_object", enforcement="unknown", source="https://vercel.com/ai-gateway"), json_schema=capability("reported" if any(x in (supported_parameters or []) for x in ("structured_outputs", "response_format", "json_schema")) else "unsupported", wire="response_format.json_schema", enforcement="unknown", source="https://vercel.com/ai-gateway"), tools=capability("reported", source="https://vercel.com/ai-gateway"))
    return {
        "id": model_id,
        "name": model.get("name"),
        "owned_by": model.get("owned_by"),
        "type": model.get("type"),
        "created": model.get("created"),
        "released": model.get("released"),
        "description": model.get("description") or "",
        "context_window_tokens": model.get("context_window"),
        "max_output_tokens": model.get("max_tokens"),
        "knowledge": model.get("knowledge"),
        "route_contract": rc,
        "regions": model.get("regions") or [],
        "tags": tags,
        "modalities": {
            "input": input_modalities,
            "output": output_modalities,
        },
        "supported_specifications": model.get("supported_specifications") or [],
        "supported_parameters": supported_parameters,
        "reasoning_options": model.get("reasoning_options") or [],
        "temperature_supported": model.get("temperature"),
        "capabilities": {
            "reasoning": ("reasoning" in tags) or ("reasoning" in supported_parameters),
            "tool_use": ("tool-use" in tags) or ("tools" in supported_parameters),
            "vision": ("vision" in tags) or ("image" in input_modalities),
            "file_input": ("file-input" in tags) or ("pdf" in input_modalities),
            "implicit_caching": "implicit-caching" in tags,
            "explicit_caching": "explicit-caching" in tags,
            "web_search": "web-search" in tags,
        },
        "pricing": raw_pricing,
        "pricing_kind": kind,
        "pricing_per_1m_tokens": {"input": in_per_m, "output": out_per_m},
        "pricing_units": units,
        "cost_class": cost_class,
        "cost_classification": {
            "basis": (
                "all_billing_dimensions_zero_or_absent"
                if not consumes_credit
                else "nonzero_price_fields_present"
            ),
            "prompt_completion_only": False,
            "nonzero_billing_dimensions": nonzero_dims if consumes_credit else [],
        },
        "free": True,
        "free_detection_signals": signals,
        "budget": budget,
        "capacity": capacity,
        "rate_limits": {
            "rpm": None,
            "tpm": None,
            "rpd": None,
            "tpd": None,
            "status": "not_publicly_documented_use_account_or_observed_429",
        },
        "vercel": {
            "model_page": f"https://vercel.com/ai-gateway/models/{slug}",
            "models_api": MODELS_URL,
            "endpoints_api": f"{MODELS_URL}/{model_id}/endpoints",
        },
        "litellm": {
            "provider": "vercel_ai_gateway",
            "model": f"vercel_ai_gateway/{model_id}",
            "api_key_env": "VERCEL_AI_GATEWAY_API_KEY",
            "pool": cost_class,
        },
    }


def fetch_endpoint_details(model_id: str, *, bearer: str | None = None) -> dict[str, Any]:
    return http.http_json(f"{MODELS_URL}/{model_id}/endpoints", api_key=bearer)


def scrape_free_catalog(live_model_ids: set[str]) -> set[str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise RuntimeError(
            "Playwright is required for --scrape-free-catalog. "
            "Install with: pip install playwright && playwright install chromium"
        ) from e

    found: set[str] = set()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(FREE_CATALOG_URL, wait_until="networkidle", timeout=90_000)
        body = page.locator("body").inner_text(timeout=30_000)

        # Only accept ids already returned by the official models API.
        for model_id in live_model_ids:
            if model_id in body:
                found.add(model_id)

        browser.close()

    return found


def merge_previous_observed_limits(
    new_records: dict[str, dict[str, Any]],
    old_data: dict[str, Any],
) -> None:
    old_by_id = {
        m.get("id"): m
        for m in _record_pools(old_data)["usable"]
        if isinstance(m, dict) and m.get("id")
    }
    for model_id, record in new_records.items():
        old = old_by_id.get(model_id)
        if not old:
            continue
        old_limits = old.get("rate_limits")
        if not isinstance(old_limits, dict):
            continue

        for key in ("rpm", "tpm", "rpd", "tpd"):
            if old_limits.get(key) is not None:
                record["rate_limits"][key] = old_limits[key]

        if any(old_limits.get(k) is not None for k in ("rpm", "tpm", "rpd", "tpd")):
            record["rate_limits"]["status"] = old_limits.get(
                "status", "preserved_account_specific_observation"
            )
            if old_limits.get("source"):
                record["rate_limits"]["source"] = old_limits["source"]


yaml_scalar = yaml.yaml_quote


def _record_pools(data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split records by cost class, tolerating the pre-2.0 free_models schema."""
    if any(
        key in data
        for key in (
            "usable_without_payment",
            "zero_cost_models",
            "credit_covered_models",
        )
    ):
        zero = [m for m in data.get("zero_cost_models") or [] if isinstance(m, dict)]
        cred = [
            m for m in data.get("credit_covered_models") or [] if isinstance(m, dict)
        ]
        usable = data.get("usable_without_payment")
        if usable is None:
            usable = zero + cred
        else:
            usable = [m for m in usable if isinstance(m, dict)]
        return {"zero_cost": zero, "credit_covered": cred, "usable": usable}
    usable = [m for m in data.get("free_models") or [] if isinstance(m, dict)]
    zero = [
        m
        for m in usable
        if not (m.get("budget") or {}).get("consumes_vercel_5usd_credit")
    ]
    cred = [
        m
        for m in usable
        if (m.get("budget") or {}).get("consumes_vercel_5usd_credit")
    ]
    return {"zero_cost": zero, "credit_covered": cred, "usable": usable}


def _render_pool(models: list[dict[str, Any]], list_key: str) -> str:
    language = [m for m in models if m.get("type") == "language"]
    if not language:
        return ""
    lines = [f"{list_key}:"]
    for model in language:
        model_id = model["id"]
        lines.extend([
            f"  - model_name: {yaml_scalar(model_id)}",
            "    litellm_params:",
            f"      model: {yaml_scalar('vercel_ai_gateway/' + model_id)}",
            "      api_key: os.environ/VERCEL_AI_GATEWAY_API_KEY",
        ])

        rpm = (model.get("rate_limits") or {}).get("rpm")
        tpm = (model.get("rate_limits") or {}).get("tpm")
        if rpm is not None:
            lines.append(f"      rpm: {int(rpm)}")
        if tpm is not None:
            lines.append(f"      tpm: {int(tpm)}")

        context = model.get("context_window_tokens")
        max_tokens = model.get("max_output_tokens")
        if context is not None:
            lines.append(f"    # Vercel context window: {int(context)}")
        if max_tokens is not None:
            lines.append(f"    # Vercel max output: {int(max_tokens)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def litellm_yaml(data: dict[str, Any]) -> str:
    pools = _record_pools(data)
    sections = []
    zero = _render_pool(pools["zero_cost"], "model_list")
    if zero:
        sections.append(
            "# zero-cost pool: permanent-zero routes (all billing dimensions "
            "zero/absent; no Gateway credit burned)\n" + zero
        )
    credit = _render_pool(pools["credit_covered"], "model_list_credit_covered")
    if credit:
        sections.append(
            "# credit-covered pool: billed from the ONE shared account/team "
            "$5 per 30-day Gateway credit\n" + credit
        )
    if not sections:
        return "# model_list:\n"
    return "\n".join(sections).rstrip() + "\n"


def build_inventory(
    *,
    old_data: dict[str, Any],
    bearer: str | None,
    refresh_endpoints: bool,
    scrape_catalog: bool,
    raw_source_responses: dict[str, Any],
    offline: bool = False,
) -> dict[str, Any]:
    if offline:
        body = (raw_source_responses.get("models") or {}).get("body") or {}
        models = [
            m
            for m in (body.get("data") or [])
            if isinstance(m, dict) and m.get("id")
        ]
        if not models:
            raise RuntimeError(
                "Offline round-trip requires prior raw_source_responses.models.body "
                "in the input JSON (no network or key needed)."
            )
    else:
        models = fetch_models(bearer=bearer, raw=raw_source_responses)
    live_by_id = {str(m["id"]): m for m in models}
    live_ids = set(live_by_id)

    api_signals: dict[str, list[str]] = {}
    for model_id, model in live_by_id.items():
        signals = official_free_signals(model)
        if signals:
            api_signals[model_id] = signals

    ui_ids: set[str] = set()
    if scrape_catalog:
        ui_ids = scrape_free_catalog(live_ids)

    final_free_ids = set(api_signals) | ui_ids
    records: dict[str, dict[str, Any]] = {}

    for model_id in sorted(final_free_ids):
        signals = flag_nonzero_pricing(live_by_id[model_id], list(api_signals.get(model_id, [])))
        if model_id in ui_ids:
            signals.append("vercel_filtered_free_catalog_ui")

        record = normalize_model(live_by_id[model_id], sorted(set(signals)))

        if refresh_endpoints:
            try:
                record["provider_endpoints"] = fetch_endpoint_details(
                    model_id, bearer=bearer
                )
                record["provider_endpoints_status"] = "refreshed"
            except Exception as e:
                record["provider_endpoints_status"] = f"error: {e}"

        records[model_id] = record

    merge_previous_observed_limits(records, old_data)

    credit_ids = sorted(
        mid
        for mid, record in records.items()
        if record.get("budget", {}).get("consumes_vercel_5usd_credit")
    )
    zero_cost_ids = sorted(set(records) - set(credit_ids))

    previous_ids = {
        m.get("id")
        for m in _record_pools(old_data)["usable"]
        if isinstance(m, dict) and m.get("id")
    }
    removed = sorted(x for x in previous_ids if x and x not in final_free_ids)

    refresh_mode = (
        "offline_round_trip"
        if offline
        else ("live_authenticated" if bearer else "live_unauthenticated")
    )

    return {
        "schema_version": "2.0",
        "verified_on": dt.date.today().isoformat(),
        "last_refresh_utc": now_utc(),
        "refresh_mode": refresh_mode,
        "purpose": (
            "Vercel AI Gateway free inventory for LiteLLM routing: zero-cost models "
            "vs. models covered by the ONE shared $5/30-day Gateway credit."
        ),
        "credit_pool": {
            "usd": 5,
            "window_days": 30,
            "scope": "ONE shared account/team pool covering all credit_covered_models together",
            "reset_policy": (
                "refreshes 30 days after the first AI Gateway request in a window "
                "(Vercel billing; user-confirmed 2026-08-28)"
            ),
        },
        "provider": {
            "name": "Vercel AI Gateway",
            "api_base": API_BASE,
            "models_url": MODELS_URL,
            "free_catalog_url": FREE_CATALOG_URL,
            "authentication": {
                "vercel_sdk_env": "AI_GATEWAY_API_KEY",
                "litellm_env": "VERCEL_AI_GATEWAY_API_KEY",
                "oidc_env": "VERCEL_OIDC_TOKEN",
                "models_endpoint_requires_auth": False,
            },
            "litellm_provider_prefix": "vercel_ai_gateway/",
            "free_resources": {
                "zero_price_models": {
                    "count": len(zero_cost_ids),
                    "concept": (
                        "Models whose EVERY billing dimension in the published "
                        "pricing (input/output/cache/fast tiers; request/audio/"
                        "image/video/cost_per_second) is zero or absent. Using them "
                        "does NOT consume the monthly AI Gateway credit; the binding "
                        "constraint is the model's own unpublished rate limits."
                    ),
                    "limiting_factor": "per_model_unpublished_rate_limits",
                },
                "monthly_gateway_credit": {
                    "usd": 5,
                    "window": "rolling_30_days",
                    "shared_account_team_pool": True,
                    "reset_policy": (
                        "Refreshes 30 days after the first AI Gateway request in a "
                        "window (Vercel billing; user-confirmed 2026-08-28)."
                    ),
                    "pays_for": [
                        "any non-zero-priced gateway usage",
                        "credit_covered_models with concrete nonzero prices (e.g. minimax/minimax-m2.7)",
                    ],
                    "note": "ONE shared $5 pool across the whole account/team; route zero-cost models first.",
                },
                "credit_covered_models": {
                    "count": len(credit_ids),
                    "concept": (
                        "Free-listed models with at least one concrete non-zero price "
                        "field (token or non-token); billed from the single shared "
                        "$5/30-day account/team Gateway credit."
                    ),
                    "limiting_factor": "vercel_shared_5usd_30d_credit",
                },
                "usable_without_payment_count": len(final_free_ids),
            },
            "rate_limits": {
                "rpm": None,
                "tpm": None,
                "rpd": None,
                "status": (
                    "Vercel acknowledges per-model free-tier rate limits, but stable "
                    "numeric limits are not publicly documented."
                ),
            },
        },
        "limit_semantics": {
            "throughput": {"rpm": "per_model_unpublished", "rps": None, "tpm": "per_model_unpublished"},
            "hard_usage_windows": {
                "rpd": None,
                "requests_per_month": None,
                "reset": {
                    "type": "rolling_credit_window",
                    "timezone": None,
                    "next_reset_at": None,
                    "rule": "AI Gateway credit refreshes 30 days after the first Gateway request in a window; no hard daily reset for free models.",
                },
            },
            "credit_allowance": {
                "usd": 5,
                "window": "rolling_30_days",
                "scope": "one shared account/team pool across ALL credit-covered models",
                "reset_policy": "refreshes after the first Gateway request in each 30-day window",
            },
            "capacity_estimates": (
                "per-model capacity.block recomputed from current pricing on every "
                "refresh (budget_limited for credit_covered_models; rate-limit-bound "
                "placeholder for zero-cost models)"
            ),
            "notes": [
                "usable_without_payment = union(zero_cost_models, credit_covered_models); every record in it is usable within the free allowance.",
                "budget.consumes_vercel_5usd_credit is false ONLY for zero_cost_models.",
                "The $5/30d credit is ONE shared pool (account/team-wide), not per-model; capacity estimates are relative shares, not additive budgets.",
                "Zero-cost classification checks ALL billing dimensions (tokens; request/audio/image/video/cost_per_second), never prompt/completion alone.",
            ],
        },
        "usage_pools": {
            "zero_cost_models": {
                "count": len(zero_cost_ids),
                "condition": (
                    "every billing dimension in the published pricing is zero or absent"
                ),
                "consumes_vercel_5usd_credit": False,
                "limiting_factor": "per_model_unpublished_rate_limits",
            },
            "credit_covered_models": {
                "count": len(credit_ids),
                "condition": (
                    "free-listed but publish at least one non-zero price field "
                    "(token or non-token: request/audio/image/video/cost_per_second)"
                ),
                "consumes_vercel_5usd_credit": True,
                "credit_pool": "single_shared_account_team_5usd_every_30_days",
            },
            "usable_without_payment": {
                "count": len(final_free_ids),
                "composition": "union of zero_cost_models and credit_covered_models",
                "note": (
                    "both pools are usable within the free allowance; per-model "
                    "budget.consumes_vercel_5usd_credit distinguishes the two"
                ),
            },
        },
        "detection": {
            "models_api_total": len(models),
            "api_detected_free_count": len(api_signals),
            "catalog_scrape_enabled": scrape_catalog,
            "catalog_ui_confirmed_count": len(ui_ids),
            "final_free_count": len(final_free_ids),
            "zero_cost_count": len(zero_cost_ids),
            "credit_covered_count": len(credit_ids),
            "free_listed_with_nonzero_pricing_count": len(credit_ids),
            "free_listed_with_nonzero_pricing": credit_ids,
            "rules": [
                "tag == free",
                "model id/name explicitly contains free",
                "ALL billing dimensions (input/output/cache/fast tiers; request/audio/image/video/cost_per_second) are zero or absent",
                "tier-boundary fields (min/max/context thresholds) and booleans are ignored",
                "paid-priced free-listed models are flagged via models_api_nonzero_pricing_free_listed",
                "optional exact-id match on rendered Vercel filtered free catalog",
            ],
        },
        "removed_since_previous_refresh": removed,
        "raw_source_responses": raw_source_responses,
        "zero_cost_models": [records[mid] for mid in zero_cost_ids],
        "credit_covered_models": [records[mid] for mid in credit_ids],
        "usable_without_payment": [records[mid] for mid in sorted(records)],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument(
        "--refresh-endpoints",
        action="store_true",
        help="Fetch /v1/models/{creator}/{model}/endpoints for each free model",
    )
    parser.add_argument(
        "--scrape-free-catalog",
        action="store_true",
        help="Verify exact ids against Vercel's rendered filtered free catalog",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Do not send an optional bearer token to public discovery endpoints",
    )
    parser.add_argument("--print-litellm", action="store_true")
    parser.add_argument("--write-litellm", type=Path)
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Round-trip rebuild from the input JSON's stored raw_source_responses "
            "(no network or API key needed)"
        ),
    )
    args = parser.parse_args()

    old = load_json(args.json)
    bearer = None if args.no_auth else get_optional_key()
    raw_source_responses = dict(old.get("raw_source_responses") or {})

    data = build_inventory(
        old_data=old,
        bearer=bearer,
        refresh_endpoints=False if args.offline else args.refresh_endpoints,
        scrape_catalog=False if args.offline else args.scrape_free_catalog,
        raw_source_responses=raw_source_responses,
        offline=args.offline,
    )
    save_json(args.json, data)

    print(f"Updated: {args.json}")
    print(f"Refresh mode: {data['refresh_mode']}")
    print(f"Zero-cost models: {len(data['zero_cost_models'])}")
    print(f"Credit-covered models: {len(data['credit_covered_models'])}")
    print(f"Usable without payment: {len(data['usable_without_payment'])}")
    print(f"Source: {MODELS_URL}")

    if args.scrape_free_catalog:
        print(f"UI-confirmed: {data['detection']['catalog_ui_confirmed_count']}")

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