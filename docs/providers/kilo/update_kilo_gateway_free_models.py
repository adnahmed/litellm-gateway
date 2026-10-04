#!/usr/bin/env python3
"""
Refresh Kilo Code AI Gateway free models for LiteLLM.

Official source priority
========================
1) Live Kilo Gateway catalog:
     GET https://api.kilo.ai/api/gateway/models
   No authentication is required. Kilo documents this endpoint as returning
   model ID, pricing, context window, and supported features.

2) Kilo free-model policy:
     https://kilo.ai/docs/gateway/usage-and-billing
   Kilo documents that ALL free-model requests, authenticated or anonymous,
   share a gateway limit of:
       200 requests per hour per IP address

3) Kilo free-model landing catalog:
     https://kilo.ai/landing/free-models
   Kilo states that this page is derived from the live Kilo model pricing and
   revalidates every 60 seconds. It is useful as a human-facing cross-check,
   but the /models API remains the updater's primary model source.

4) Kilo virtual free router:
     kilo-auto/free
   Kilo documents this separately. It dynamically selects from available free
   models and may not always appear in /models, so the updater injects it as a
   documented virtual model when --include-auto-free is enabled (default).

Free detection
==============
A concrete hosted model is admitted ONLY when the live /models response
explicitly marks it free (isFree: true). isFree is authoritative: a model with
isFree: false is never admitted, even when its token price fields are zero
(e.g. Kilo's per-generation/per-media payment models — such as Google Lyria
music generation — expose prompt/completion == 0 while still charging for each
generated output).

When /models omits isFree, a model is accepted only if its ID carries the
explicit ':free' suffix OR it is listed as free by Kilo's documented catalog
(see DOCUMENTED_FREE_MODEL_IDS). Pricing alone is never used to infer freedom:
    pricing.prompt == 0 AND pricing.completion == 0
is recorded as supporting evidence only and is NOT a sufficient test by itself.

Rate-limit semantics
====================
Kilo's gateway-level free limit is:
    200 requests / hour / IP

This is NOT the same thing as:
    RPM = 200
or:
    RPD = 4800

For convenience the JSON derives:
    average sustainable RPM = 200 / 60 ~= 3.333
    theoretical requests/day = 200 * 24 = 4,800
    theoretical requests/30d = 144,000

Those are derived capacity numbers, NOT independent reset quotas. Kilo does not
publish a fixed reset clock/timezone for the hourly free-model window, and
upstream free providers can impose additional limits.

Free models have zero Kilo-side inference cost and do not consume Kilo balance.
Some free providers can require data collection to be allowed.

LiteLLM
=======
Kilo Gateway is OpenAI-compatible. Use the generic OpenAI provider:

    model: openai/<kilo-model-id>
    api_base: https://api.kilo.ai/api/gateway
    api_key: os.environ/KILO_API_KEY

Examples
========
export KILO_API_KEY="..."

# Normal refresh: no inference request consumed.
python update_kilo_gateway_free_models.py

# Include provider inventory too:
python update_kilo_gateway_free_models.py --refresh-providers

# OPTIONAL: consume one tiny request and capture any runtime limit headers:
python update_kilo_gateway_free_models.py \
    --probe-headers inclusionai/ling-3.0-flash:free

# LiteLLM:
python update_kilo_gateway_free_models.py --print-litellm
python update_kilo_gateway_free_models.py \
    --write-litellm kilo_free_models.yaml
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
from common import fs, http, yaml  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "kilo_gateway_free_models.json"

API_BASE = "https://api.kilo.ai/api/gateway"
MODELS_URL = f"{API_BASE}/models"
PROVIDERS_URL = f"{API_BASE}/providers"
CHAT_URL = f"{API_BASE}/chat/completions"

FREE_MODELS_PAGE = "https://kilo.ai/landing/free-models"
MODELS_DOCS_URL = "https://kilo.ai/docs/gateway/models-and-providers"
USAGE_DOCS_URL = "https://kilo.ai/docs/gateway/usage-and-billing"
AUTH_DOCS_URL = "https://kilo.ai/docs/gateway/authentication"
API_DOCS_URL = "https://kilo.ai/docs/gateway/api-reference"

DOCUMENTED_FREE_REQUESTS_PER_HOUR = 200
AUTO_FREE_ID = "kilo-auto/free"

# Per-generation/per-media pricing keys. A nonzero value here means the model
# is billed per generated output/request rather than per token, so it must
# never be admitted through a zero token-price test.
PER_GENERATION_MEDIA_PRICE_KEYS = (
    "request",
    "image",
    "video",
    "audio",
    "input_audio",
    "output_audio",
    "output_audio_reasoning",
)

# Fallback catalog used ONLY when a /models entry omits isFree. Cross-checked
# against Kilo's documented free-model catalog/landing page and mirrors the
# free models verified in the last /models snapshot, so nothing currently free
# regresses if a future /models response drops the isFree field. kilo-auto/free
# is intentionally excluded: it is injected separately as a virtual route.
DOCUMENTED_FREE_MODEL_IDS = frozenset(
    {
        "stepfun/step-3.7-flash:free",
        "tencent/hy3:free",
        "poolside/laguna-s-2.1:free",
        "meituan/longcat-2.0-free",
        "inclusionai/ling-3.0-flash-fin:free",
        "dots-studio/dots-3-note-preview:free",
        "liquid/lfm-2.5-2.6b:free",
        "nvidia/nemotron-3.5-lightning:free",
        "thinkingmachines/inkling-small:free",
        "thinkingmachines/inkling:free",
        "poolside/laguna-xs-2.1:free",
        "cohere/north-mini-code:free",
        "nvidia/nemotron-3.5-content-safety:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "nvidia/nemotron-3-super-120b-a12b:free",
        "openrouter/free",
        "minimax/minimax-m3:free",
        "minimax/minimax-m2.7:free",
    }
)


now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json


def get_data_array(payload: Any, source_name: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]

    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]

    raise RuntimeError(
        f"Unexpected {source_name} response: expected list or data[]"
    )


def fetch_models(raw: dict[str, Any]) -> list[dict[str, Any]]:
    payload = http.http_json(MODELS_URL)
    raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": payload}
    models = get_data_array(payload, "/models")
    return [
        model
        for model in models
        if model.get("id")
    ]


def fetch_providers(raw: dict[str, Any]) -> Any:
    payload = http.http_json(PROVIDERS_URL)
    raw["providers"] = {"url": PROVIDERS_URL, "fetched_at": now_utc(), "body": payload}
    return payload


def number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def zero_price(value: Any) -> bool:
    parsed = number(value)
    return parsed is not None and parsed == 0.0


def concrete_free_signals(model: dict[str, Any]) -> list[str]:
    signals: list[str] = []
    model_id = str(model.get("id") or "")
    name = str(model.get("name") or "")
    pricing = model.get("pricing")

    if "isFree" in model:
        signals.append(
            "live_models_api_is_free_true"
            if model["isFree"] is True
            else "live_models_api_is_free_false"
        )

    if model_id.endswith(":free"):
        signals.append("model_id_free_suffix")
    if "(free)" in name.lower():
        signals.append("model_name_free_marker")
    if (
        model_id in DOCUMENTED_FREE_MODEL_IDS
        and not model_id.endswith(":free")
    ):
        signals.append("documented_kilo_free_catalog")

    if isinstance(pricing, dict):
        if (
            "prompt" in pricing
            and "completion" in pricing
            and zero_price(pricing.get("prompt"))
            and zero_price(pricing.get("completion"))
        ):
            signals.append(
                "live_models_api_zero_prompt_and_completion"
            )

    return signals


def nonzero_gateway_media_fee(model: dict[str, Any]) -> list[str]:
    pricing = model.get("pricing")
    if not isinstance(pricing, dict):
        return []
    return [
        key
        for key in PER_GENERATION_MEDIA_PRICE_KEYS
        if key in pricing and not zero_price(pricing.get(key))
    ]


def is_concrete_free_model(model: dict[str, Any]) -> bool:
    if "isFree" in model:
        return model["isFree"] is True

    if nonzero_gateway_media_fee(model):
        return False

    model_id = str(model.get("id") or "")
    return (
        model_id.endswith(":free")
        or model_id in DOCUMENTED_FREE_MODEL_IDS
    )


def normalize_features(model: dict[str, Any]) -> dict[str, Any]:
    """
    Preserve Kilo's raw feature data and derive only obvious booleans.

    The /models schema can evolve, so this supports common names without
    discarding unfamiliar fields.
    """
    raw = (
        model.get("supported_features")
        or model.get("supportedFeatures")
        or model.get("features")
        or {}
    )

    if isinstance(raw, list):
        feature_names = {str(x).lower() for x in raw}
        raw_copy: Any = list(raw)
    elif isinstance(raw, dict):
        feature_names = {
            str(k).lower()
            for k, v in raw.items()
            if v is True
        }
        raw_copy = dict(raw)
    else:
        feature_names = set()
        raw_copy = raw

    supported_parameters = (
        model.get("supported_parameters")
        or model.get("supportedParameters")
        or []
    )
    parameter_names = {
        str(x).lower()
        for x in supported_parameters
        if isinstance(x, (str, int, float))
    }

    def any_name(*names: str) -> bool | None:
        if not feature_names and not parameter_names:
            return None
        wanted = {x.lower() for x in names}
        return bool(
            wanted.intersection(feature_names)
            or wanted.intersection(parameter_names)
        )

    return {
        "function_calling": any_name(
            "function_calling",
            "function-calling",
            "tools",
            "tool_use",
        ),
        "tool_choice": any_name("tool_choice"),
        "structured_outputs": any_name(
            "structured_outputs",
            "response_format",
            "json_schema",
        ),
        "reasoning": any_name(
            "reasoning",
            "reasoning_tokens",
            "include_reasoning",
        ),
        "vision": any_name("vision", "image"),
        "raw_features": raw_copy,
        "supported_parameters": list(supported_parameters)
        if isinstance(supported_parameters, list)
        else supported_parameters,
    }


def normalize_model(model: dict[str, Any]) -> dict[str, Any]:
    model_id = str(model["id"])
    pricing = model.get("pricing")
    if not isinstance(pricing, dict):
        pricing = {}

    modalities = model.get("modalities")
    if not isinstance(modalities, dict):
        modalities = {}

    supported_parameters = (
        model.get("supported_parameters")
        or model.get("supportedParameters")
        or []
    )
    rc = route_contract(protocol="openai_chat", json_object=capability("reported", wire="response_format.json_object", enforcement="unknown", source="https://kilocode.ai/", note="gateway-reported; enforcement depends on upstream"), json_schema=capability("reported" if any(x in (supported_parameters or []) for x in ("structured_outputs", "response_format", "json_schema")) else "unsupported", wire="response_format.json_schema", enforcement="unknown", source="https://kilocode.ai/"), tools=capability("reported", source="https://kilocode.ai/"))
    architecture = model.get("architecture")
    if not isinstance(architecture, dict):
        architecture = {}
    top_provider = model.get("top_provider")
    if not isinstance(top_provider, dict):
        top_provider = {}
    opencode = model.get("opencode")
    if not isinstance(opencode, dict):
        opencode = {}
    variants = opencode.get("variants")
    if not isinstance(variants, list):
        variants = None
    return {
        "id": model_id,
        "name": model.get("name"),
        "object": model.get("object"),
        "created": model.get("created"),
        "owned_by": model.get("owned_by"),
        "active": (
            model.get("active")
            if "active" in model
            else True
        ),
        "description": model.get("description"),
        "context_window_tokens": (
            model.get("context_length")
            or model.get("context_window")
            or top_provider.get("context_length")
        ),
        "max_completion_tokens": (
            model.get("max_completion_tokens")
            or model.get("max_tokens")
            or top_provider.get("max_completion_tokens")
        ),
        "modalities": modalities,
        "architecture": {
            "input_modalities": architecture.get(
                "input_modalities"
            ),
            "output_modalities": architecture.get(
                "output_modalities"
            ),
            "tokenizer": architecture.get("tokenizer"),
        },
        "top_provider": {
            "is_moderated": top_provider.get(
                "is_moderated"
            ),
            "context_length": top_provider.get(
                "context_length"
            ),
            "max_completion_tokens": top_provider.get(
                "max_completion_tokens"
            ),
        },
        "expiration_date": model.get("expiration_date"),
        "may_train_on_prompts": model.get(
            "mayTrainOnYourPrompts"
        ),
        "auto_routing": model.get("autoRouting"),
        "opencode": {
            "ai_sdk_provider": opencode.get(
                "ai_sdk_provider"
            ),
            "family": opencode.get("family"),
            "prompt": opencode.get("prompt"),
            "variants": variants,
        },
        "pricing": pricing,
        "free": True,
        "route_contract": rc,
        "is_free_from_api": model.get("isFree"),
        "free_detection_signals": concrete_free_signals(model),
        "consumes_kilo_balance": False,
        "gateway_free_quota": gateway_free_quota(),
        "upstream_rate_limits": {
            "rpm": None,
            "rpd": None,
            "tpm": None,
            "tpd": None,
            "status": (
                "Kilo warns that upstream free providers may impose "
                "additional model-specific limits; no stable per-model "
                "numbers are exposed by the Kilo models API."
            ),
        },
        "capabilities": normalize_features(model),
        "observed_runtime_headers": None,
        "litellm": {
            "provider": "openai_compatible",
            "model": f"openai/{model_id}",
            "api_base": API_BASE,
            "api_key_env": "KILO_API_KEY",
        },
        "raw_models_api": model,
    }


def gateway_free_quota(
    requests_per_hour: int = DOCUMENTED_FREE_REQUESTS_PER_HOUR,
) -> dict[str, Any]:
    return {
        "requests_per_hour": requests_per_hour,
        "scope": "shared_across_all_kilo_free_model_requests_per_ip",
        "applies_to_authenticated": True,
        "applies_to_anonymous": True,
        "rpm": None,
        "rpd": None,
        "tpm": None,
        "tpd": None,
        "window": {
            "unit": "hour",
            "size": 1,
            "fixed_reset_clock": None,
            "fixed_reset_timezone": None,
            "window_type": "not_publicly_specified_fixed_or_rolling",
        },
        "derived_capacity": {
            "sustainable_average_rpm": round(
                requests_per_hour / 60.0,
                6,
            ),
            "requests_per_day_if_every_hour_is_fully_used": (
                requests_per_hour * 24
            ),
            "requests_per_30d_if_every_hour_is_fully_used": (
                requests_per_hour * 24 * 30
            ),
            "note": (
                "These are mathematical capacity estimates, not independent "
                "RPM/RPD quotas. Upstream provider limits can reduce them."
            ),
        },
        "source": USAGE_DOCS_URL,
    }


def fetch_documented_hourly_limit(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Refresh the 200/hour value from Kilo's official usage docs.

    Falls back to the last verified value if wording/markup changes.
    """
    try:
        text = http.http_text(USAGE_DOCS_URL)
        raw["usage_docs_page"] = {"url": USAGE_DOCS_URL, "fetched_at": now_utc(), "body": text}
        compact = re.sub(r"\s+", " ", text)
        patterns = [
            r"Free models per IP\s*(\d[\d,]*)\s*requests per hour",
            r"free model requests.*?(\d[\d,]*)\s*requests per hour",
        ]
        for pattern in patterns:
            match = re.search(
                pattern,
                compact,
                flags=re.I,
            )
            if match:
                value = int(match.group(1).replace(",", ""))
                return {
                    "requests_per_hour": value,
                    "source": USAGE_DOCS_URL,
                    "confidence": "authoritative_kilo_docs",
                    "refreshed_at": now_utc(),
                }

        raise RuntimeError(
            "Could not parse requests/hour from Kilo usage docs."
        )
    except Exception as exc:
        return {
            "requests_per_hour": DOCUMENTED_FREE_REQUESTS_PER_HOUR,
            "source": USAGE_DOCS_URL,
            "confidence": "verified_fallback",
            "refreshed_at": now_utc(),
            "refresh_error": str(exc),
        }


def auto_free_record(hourly_limit: int) -> dict[str, Any]:
    return {
        "id": AUTO_FREE_ID,
        "name": "Kilo Auto Free",
        "virtual_model": True,
        "active": True,
        "free": True,
        "free_detection_signals": [
            "documented_kilo_auto_free_virtual_router"
        ],
        "consumes_kilo_balance": False,
        "context_window_tokens": None,
        "max_completion_tokens": None,
        "pricing": {
            "prompt": "0",
            "completion": "0",
        },
        "routing": {
            "dynamic": True,
            "selection": (
                "deterministic session affinity across a curated set "
                "of currently available free models"
            ),
            "underlying_model_can_change_server_side": True,
        },
        "data_handling_warning": (
            "Auto Free may route to providers that log prompts/outputs "
            "and use them to improve services; Kilo specifically warns "
            "that NVIDIA free endpoints may be included."
        ),
        "gateway_free_quota": gateway_free_quota(hourly_limit),
        "upstream_rate_limits": {
            "status": (
                "depends on dynamically selected upstream free model"
            ),
        },
        "capabilities": {
            "status": (
                "limited/dynamic; depends on resolved free model"
            ),
        },
        "observed_runtime_headers": None,
        "litellm": {
            "provider": "openai_compatible",
            "model": f"openai/{AUTO_FREE_ID}",
            "api_base": API_BASE,
            "api_key_env": "KILO_API_KEY",
        },
        "sources": {
            "models_and_providers": MODELS_DOCS_URL,
            "using_kilo_for_free": (
                "https://kilo.ai/docs/getting-started/using-kilo-for-free"
            ),
        },
    }


def preserve_observed_fields(
    records: dict[str, dict[str, Any]],
    previous: dict[str, Any],
) -> None:
    old = {
        item.get("id"): item
        for item in previous.get("free_models", [])
        if isinstance(item, dict) and item.get("id")
    }

    for model_id, record in records.items():
        prior = old.get(model_id)
        if not prior:
            continue

        for field in (
            "observed_runtime_headers",
            "user_notes",
        ):
            if (
                record.get(field) is None
                and prior.get(field) is not None
            ):
                record[field] = prior[field]


def probe_headers(model_id: str, api_key: str) -> dict[str, Any]:
    """
    OPTIONAL: consumes one tiny inference request.

    Kilo's public docs do not promise specific rate-limit response headers.
    We therefore capture only quota/rate-limit/retry headers actually returned,
    without interpreting undocumented names as authoritative quotas.
    """
    body = json.dumps(
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "Hi",
                }
            ],
            "max_tokens": 1,
            "temperature": 0,
        }
    ).encode("utf-8")

    raw, headers = http.http_request(
        CHAT_URL,
        api_key=api_key,
        method="POST",
        body=body,
    )

    # Validate success but do not persist completion content.
    json.loads(raw.decode("utf-8"))

    selected = {}
    for key, value in headers.items():
        low = key.lower()
        if (
            "ratelimit" in low
            or "rate-limit" in low
            or "quota" in low
            or low == "retry-after"
        ):
            selected[low] = value

    return {
        "model_id": model_id,
        "observed_at": now_utc(),
        "consumed_one_inference_request": True,
        "headers": selected,
        "note": (
            "Captured verbatim. Kilo does not publicly document "
            "rate-limit response header semantics, so no undocumented "
            "interpretation is applied."
        ),
    }


yaml_quote = yaml.yaml_quote


def litellm_yaml(
    data: dict[str, Any],
    *,
    emit_conservative_rpm: bool,
) -> str:
    quota = data["gateway_free_quota"]
    hourly = quota["requests_per_hour"]

    lines = ["model_list:"]
    for record in data.get("free_models", []):
        model_id = record["id"]

        lines.extend(
            [
                f"  - model_name: {yaml_quote(model_id)}",
                "    litellm_params:",
                f"      model: {yaml_quote('openai/' + model_id)}",
                f"      api_base: {yaml_quote(API_BASE)}",
                "      api_key: os.environ/KILO_API_KEY",
            ]
        )

        # 200/hour is shared by IP across ALL Kilo free models.
        # Do not put 200 as RPM on each deployment.
        if emit_conservative_rpm:
            conservative = max(
                1,
                math.floor(hourly / 60),
            )
            lines.append(f"      rpm: {conservative}")
            lines.append(
                "    # Conservative approximation only; native Kilo "
                f"quota is {hourly}/hour/IP shared across all free models."
            )
        else:
            lines.append(
                "    # Kilo shared free quota: "
                f"{hourly} requests/hour/IP across ALL free models."
            )

        if record.get("context_window_tokens") is not None:
            lines.append(
                "    # Kilo context: "
                f"{int(record['context_window_tokens'])}"
            )
        if record.get("max_completion_tokens") is not None:
            lines.append(
                "    # Kilo max completion: "
                f"{int(record['max_completion_tokens'])}"
            )
        if record.get("virtual_model"):
            lines.append(
                "    # Dynamic virtual free router; underlying model can change."
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json",
        type=Path,
        default=DEFAULT_JSON,
    )
    parser.add_argument(
        "--no-model-refresh",
        action="store_true",
        help="Use existing JSON records instead of GET /models",
    )
    parser.add_argument(
        "--no-policy-refresh",
        action="store_true",
        help="Do not refresh the documented 200/hour/IP value",
    )
    parser.add_argument(
        "--refresh-providers",
        action="store_true",
        help="Also store GET /providers response",
    )
    parser.add_argument(
        "--include-auto-free",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Inject documented kilo-auto/free virtual router",
    )
    parser.add_argument(
        "--probe-headers",
        metavar="MODEL_ID",
        help="OPTIONAL: consumes one real request to capture runtime rate/quota headers",
    )
    parser.add_argument(
        "--emit-conservative-rpm",
        action="store_true",
        help=(
            "Emit floor(requests_per_hour/60) as LiteLLM rpm. "
            "This is intentionally stricter than Kilo's native hourly limit."
        ),
    )
    parser.add_argument(
        "--print-litellm",
        action="store_true",
    )
    parser.add_argument(
        "--write-litellm",
        type=Path,
    )
    args = parser.parse_args()

    previous = load_json(args.json)
    raw_source_responses = dict(previous.get("raw_source_responses") or {})

    if args.no_policy_refresh:
        policy_refresh = (
            previous.get("gateway_free_quota_source")
            or {
                "requests_per_hour": (
                    previous.get("gateway_free_quota", {})
                    .get(
                        "requests_per_hour",
                        DOCUMENTED_FREE_REQUESTS_PER_HOUR,
                    )
                ),
                "source": USAGE_DOCS_URL,
                "confidence": "preserved_previous",
            }
        )
    else:
        policy_refresh = fetch_documented_hourly_limit(raw_source_responses)

    hourly_limit = int(
        policy_refresh.get(
            "requests_per_hour",
            DOCUMENTED_FREE_REQUESTS_PER_HOUR,
        )
    )

    records: dict[str, dict[str, Any]] = {}

    if args.no_model_refresh:
        for item in previous.get("free_models", []):
            if (
                isinstance(item, dict)
                and item.get("id")
                and not item.get("virtual_model")
                and is_concrete_free_model(
                    item.get("raw_models_api") or {}
                )
            ):
                raw = item.get("raw_models_api")
                item["is_free_from_api"] = (
                    raw.get("isFree")
                    if isinstance(raw, dict)
                    else None
                )
                if isinstance(raw, dict):
                    item["free_detection_signals"] = (
                        concrete_free_signals(raw)
                    )
                records[str(item["id"])] = item
    else:
        models = fetch_models(raw_source_responses)
        for model in models:
            if str(model.get("id") or "") == AUTO_FREE_ID:
                continue
            if is_concrete_free_model(model):
                rec = normalize_model(model)
                # Rebind shared policy to the freshly parsed value.
                rec["gateway_free_quota"] = gateway_free_quota(
                    hourly_limit
                )
                records[rec["id"]] = rec

    if args.include_auto_free:
        records[AUTO_FREE_ID] = auto_free_record(
            hourly_limit
        )

    preserve_observed_fields(records, previous)

    providers_snapshot = (
        fetch_providers(raw_source_responses)
        if args.refresh_providers
        else previous.get("providers_snapshot")
    )

    probe_snapshot = None
    if args.probe_headers:
        api_key = os.getenv("KILO_API_KEY")
        if not api_key:
            raise SystemExit(
                "--probe-headers requires KILO_API_KEY."
            )

        if args.probe_headers not in records:
            raise SystemExit(
                f"{args.probe_headers!r} is not in the current free-model inventory."
            )

        probe_snapshot = probe_headers(
            args.probe_headers,
            api_key,
        )
        records[
            args.probe_headers
        ]["observed_runtime_headers"] = probe_snapshot

    previous_ids = {
        item.get("id")
        for item in previous.get("free_models", [])
        if isinstance(item, dict) and item.get("id")
    }
    current_ids = set(records)

    quota = gateway_free_quota(hourly_limit)

    data = {
        "schema_version": "1.0",
        "verified_on": (
            dt.datetime.now(dt.timezone.utc)
            .date()
            .isoformat()
        ),
        "last_refresh_utc": now_utc(),
        "purpose": (
            "Kilo Code AI Gateway zero-cost/free model inventory "
            "and shared hourly quota metadata for LiteLLM routing"
        ),
        "provider": {
            "name": "Kilo Code AI Gateway",
            "api_base": API_BASE,
            "models_url": MODELS_URL,
            "providers_url": PROVIDERS_URL,
            "free_models_page": FREE_MODELS_PAGE,
            "usage_docs_url": USAGE_DOCS_URL,
            "api_key_env": "KILO_API_KEY",
            "openai_compatible": True,
            "litellm_route": (
                "openai/<model_id> with Kilo api_base"
            ),
        },
        "free_semantics": {
            "concrete_model_rule": (
                "live /models isFree is authoritative; when isFree is "
                "absent, accept only explicit ':free' model IDs or models "
                "listed in DOCUMENTED_FREE_MODEL_IDS (never "
                "pricing.prompt == 0 AND pricing.completion == 0 alone)"
            ),
            "zero_price_models_consume_kilo_balance": False,
            "free_models_can_change_over_time": True,
            "landing_catalog_refresh_interval_seconds": 60,
            "upstream_provider_limits_can_also_apply": True,
            "some_free_models_may_require_data_collection": True,
        },
        "gateway_free_quota": quota,
        "gateway_free_quota_source": policy_refresh,
        "quota_reset_semantics": {
            "hard_window": "200/hour/IP (or freshly parsed replacement)",
            "rpd": None,
            "fixed_hourly_reset_clock": None,
            "fixed_hourly_reset_timezone": None,
            "window_type": "not_publicly_specified_fixed_or_rolling",
            "daily_capacity_is_derived_not_reset_quota": True,
        },
        "source_priority": [
            "GET /api/gateway/models for current model pricing/context/features",
            "Kilo Usage & Billing docs for shared free-model hourly/IP limit",
            "Kilo free-model landing page as a human-facing live pricing cross-check",
            "Kilo Models & Providers docs for kilo-auto/free virtual router",
            "Optional observed response headers from one real request",
        ],
        "providers_snapshot": providers_snapshot,
        "probe_snapshot": probe_snapshot,
        "raw_source_responses": raw_source_responses,
        "diagnostics": {
            "removed_since_previous_refresh": sorted(
                x
                for x in previous_ids
                if x and x not in current_ids
            ),
        },
        "counts": {
            "free_records": len(records),
            "concrete_free_models": sum(
                1
                for item in records.values()
                if not item.get("virtual_model")
            ),
            "virtual_free_models": sum(
                1
                for item in records.values()
                if item.get("virtual_model")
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
                "type": "hourly",
                "timezone": None,
                "next_reset_at": None,
                "rule": (
                    "200 requests/hour per IP shared across all Kilo "
                    "free-model requests (authenticated and anonymous); "
                    "no fixed reset clock/timezone published — see "
                    "gateway_free_quota.window."
                ),
            },
        },
        "credit_allowance": {
            "usd": None,
            "window": None,
            "reset_policy": (
                "None: concrete free models are zero-cost in the Kilo "
                "gateway (admitted only when /models isFree is true, or via "
                "an explicit ':free'/documented-free ID when isFree is "
                "absent), usage is tracked but not billed, and they do not "
                "consume Kilo balance (consumes_kilo_balance=false)."
            ),
        },
        "capacity_estimates": {
            "note": (
                "Quota-based, not dollar-based: see gateway_free_quota."
                "derived_capacity (average sustainable RPM, requests/day "
                "and /30d if every hourly window is fully used). 200/hour "
                "is NOT an RPM of 200 and 4800/day is NOT an RPD quota."
            ),
        },
        "notes": [
            "No stable per-model RPM/RPD/TPM/TPD is published at the Kilo "
            "gateway level; upstream free providers can impose tighter "
            "model-specific limits.",
            "Do not emit rpm:200 per deployment in litellm-multi.yaml; "
            "the 200/hour quota is shared per IP across all free models.",
        ],
    }

    save_json(args.json, data)

    print(f"Updated: {args.json}")
    print(
        "Concrete free models: "
        f"{data['counts']['concrete_free_models']}"
    )
    print(
        "Virtual free models: "
        f"{data['counts']['virtual_free_models']}"
    )
    print(
        "Kilo gateway free quota: "
        f"{hourly_limit} requests/hour/IP shared across all free models"
    )
    print(
        "Derived theoretical daily capacity: "
        f"{quota['derived_capacity']['requests_per_day_if_every_hour_is_fully_used']}"
    )

    yaml = litellm_yaml(
        data,
        emit_conservative_rpm=args.emit_conservative_rpm,
    )

    if args.write_litellm:
        args.write_litellm.write_text(
            yaml,
            encoding="utf-8",
        )
        print(
            f"Wrote LiteLLM YAML: {args.write_litellm}"
        )

    if args.print_litellm:
        print()
        print(yaml, end="")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())