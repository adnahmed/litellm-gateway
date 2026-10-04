#!/usr/bin/env python3
"""
Refresh an OpenRouter free-model inventory for LiteLLM.

Source priority
---------------
1) Authenticated OpenRouter Models API:
     GET https://openrouter.ai/api/v1/models?output_modalities=all

   This is the primary source of truth for:
     - exact model ID / :free variant
     - pricing
     - context length
     - top-provider context / max completion tokens
     - architecture / modalities
     - supported parameters
     - per_request_limits
     - expiration date

2) Authenticated current-key API:
     GET https://openrouter.ai/api/v1/key

   Safe account fields are stored (is_free_tier, usage, configured budget).
   The response's rate_limit field is deliberately ignored because OpenRouter
   documents it as deprecated.

3) Optional provider endpoint inventory:
     GET https://openrouter.ai/api/v1/models/{author}/{slug}/endpoints

4) Optional management-key credits API:
     GET https://openrouter.ai/api/v1/credits

   If OPENROUTER_MANAGEMENT_API_KEY is available, this is used to establish
   whether >= $10 of credits have been purchased, which changes the documented
   free-model daily request cap.

5) Official OpenRouter free-tier policy documentation.
   Current documented policy (August 2026):
     - 20 requests/minute for free models
     - 50 free-model requests/day without >= $10 purchased credits
     - 1000 free-model requests/day after >= $10 purchased credits
   TPM is not published as a stable account quota.

Free-model detection
--------------------
Candidates are drawn from ALL of: the official Free Models collection,
the openrouter/free router, explicit :free / "(free)" variants, and the current
zero-price /models records. A model is included when it is authoritatively on
the official Free Models collection (so a model that became free without the
expected :free suffix - including non-text image/video/audio models - is not
missed), OR it is an explicit free variant whose EVERY recognized billable
dimension (prompt, completion, request, image, audio, web_search,
internal_reasoning, cache) is zero.

Non-listed image/video/audio models must carry an explicit free marker AND pass
the full billable-dimension check, so a media model with zero prompt/completion
but a paid modality SKU is never called free.

The openrouter/free router is stored separately as a virtual router. Free
image/video/audio models are KEPT in the inventory (free_models[]); a separate
chat_text_output_free_models[] subset (text-output chat only) is maintained for
LiteLLM routing.

LiteLLM
-------
LiteLLM's OpenRouter provider format is:
    model: openrouter/<openrouter-model-id>
    api_key: os.environ/OPENROUTER_API_KEY

Multiple OpenRouter API-key slots (lane rotation)
-------------------------------------------------
The updater supports one primary API key plus up to 16 lane keys, each with an
optional management key. IMPORTANT: an API key is NOT assumed to be a distinct
OpenRouter account/workspace. Multiple keys may share the same account quota:

  export OPENROUTER_API_KEY="sk-or-v1-..."          # primary account (number 0)
  export OPENROUTER_MANAGEMENT_API_KEY="..."        # optional: primary's mgmt key

  export OPENROUTER_KEY_1="sk-or-v1-..."            # lane account 1
  export OPENROUTER_MANAGEMENT_KEY_1="..."          # optional: lane 1 mgmt key
  # ... repeat KEY_2..7 with optional MANAGEMENT_KEY_2..7

Credentials are used for API calls only and are NEVER written to the output
JSON. The JSON records key_accounts[] for backward compatibility, but each entry is
an observed API-key slot, NOT a verified distinct account. It carries key_number,
key_env, management_key_present, safe key_state, credits totals,
free_model_limits (incl. tier_source), and checked_at — no secrets.

The only "confirmed" $10+ source is the /credits management API. When a lane's
management key is absent on a later run but a previous run confirmed its tier,
that earlier result is preserved as last_confirmed_free_model_limits so the
fleet's per-key $10+ status survives management-key removal. To raise a key to
the $10+ tier: add its management key, re-run, and the change sticks.

Examples
--------
  python update_openrouter_free_models.py

  # Include provider-specific endpoints for each free model:
  python update_openrouter_free_models.py --refresh-endpoints

  # Raise only lane account 1 to the $10+ tier:
  export OPENROUTER_KEY_1="sk-or-v1-..."
  export OPENROUTER_MANAGEMENT_KEY_1="..."
  python update_openrouter_free_models.py

  # Explicitly select the documented account tier for every account when the
  # /credits API cannot be reached:
  python update_openrouter_free_models.py --credit-tier under10
  python update_openrouter_free_models.py --credit-tier 10plus

  # LiteLLM YAML:
  python update_openrouter_free_models.py --print-litellm
  python update_openrouter_free_models.py --write-litellm openrouter_free.yaml

  # Offline / round-trip (no network, no API keys): rebuild the JSON from the
  # previous run's preserved /models payload and free-collection page:
  python update_openrouter_free_models.py --offline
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
from common import fs, http, yaml  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "openrouter_free_models.json"

API_BASE = "https://openrouter.ai/api/v1"
MODELS_URL = f"{API_BASE}/models"
KEY_URL = f"{API_BASE}/key"
CREDITS_URL = f"{API_BASE}/credits"
FREE_COLLECTION_URL = "https://openrouter.ai/collections/free-models"
FREE_ROUTER_DOCS_URL = "https://openrouter.ai/docs/guides/routing/routers/free-router"
FAQ_URL = "https://openrouter.ai/docs/faq"
RATE_POLICY_URL = (
    "https://openrouter.ai/blog/tutorials/"
    "how-to-get-the-lowest-cost-llm-inference-on-openrouter/"
)

# OpenRouter's current documented free-model policy.
# These are account-wide free-model request limits, not provider-specific
# guarantees. Upstream providers can still be more restrictive.
DOCUMENTED_FREE_RPM = 20
DOCUMENTED_FREE_RPD_UNDER_10 = 50
DOCUMENTED_FREE_RPD_10_PLUS = 1000

# Lane API-key scanning. OPENROUTER_KEY_N values are key slots only.
# Multiple API keys may belong to the same OpenRouter account/workspace.
# We never multiply quota by the number of keys unless distinct accounts are
# independently verified outside this updater.
MAX_LANE_KEYS = 16

# A tier_source is only "confirmed $10+" when it came from the /credits
# management API. Fallback / CLI estimates never carry across runs.
CONFIRMED_TIER_SOURCES = ("management_credits_api_total_credits",)

PRICE_FIELDS = (
    "prompt",
    "completion",
    "request",
    "image",
    "audio",
    "web_search",
    "internal_reasoning",
    "input_cache_read",
    "input_cache_write",
)

# Matches per-model links on the official Free Models collection page. Slugs
# there may omit the :free variant suffix and may carry the dated canonical
# slug, so membership is decided by identity-set intersection (see
# in_free_collection), not by exact ID match.
FREE_COLLECTION_MODEL_RE = re.compile(
    r"openrouter\.ai/api/v1/models/([^/\"'\s?#]+)/([^/\"'\s?#]+)"
)


now_utc = fs.now_utc


def parse_iso_date(value: Any) -> dt.date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return dt.date.fromisoformat(text[:10])
        except ValueError:
            return None


def parse_free_collection_ids(html: str) -> set[str]:
    """Extract model IDs referenced by the official Free Models collection page."""
    ids: set[str] = set()
    for m in FREE_COLLECTION_MODEL_RE.finditer(html):
        author, slug = m.group(1), m.group(2)
        if author and slug:
            ids.add(f"{author}/{slug}")
    return ids


def fetch_free_collection(api_key: str | None, raw: dict[str, Any]) -> set[str]:
    # The collection page is public; a key is passed only when one exists.
    html = http.http_text(FREE_COLLECTION_URL, api_key=api_key)
    raw["free_collection_page"] = {
        "url": FREE_COLLECTION_URL,
        "fetched_at": now_utc(),
        "body": html,
    }
    return parse_free_collection_ids(html)


def strip_free_suffix(model_id: str) -> str:
    return model_id[:-5] if model_id.endswith(":free") else model_id


def model_identities(model: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    mid = str(model.get("id") or "")
    if mid:
        ids.add(mid)
        ids.add(strip_free_suffix(mid))
    cs = model.get("canonical_slug")
    if isinstance(cs, str) and cs:
        ids.add(cs)
        ids.add(strip_free_suffix(cs))
    return ids


def in_free_collection(model: dict[str, Any], free_collection_ids: set[str]) -> bool:
    """Authoritative free-list membership.

    True when any of the model's identity forms (id, id minus the :free suffix,
    canonical_slug, canonical_slug minus the :free suffix) appears in the
    official Free Models collection. This makes collection membership robust to
    OpenRouter dropping the :free suffix and swapping to dated canonical slugs.
    """
    if not free_collection_ids:
        return False
    norm: set[str] = set()
    for mid in free_collection_ids:
        norm.add(mid)
        norm.add(strip_free_suffix(mid))
    return bool(model_identities(model) & norm)


load_json = fs.load_json
save_json = fs.save_json


def number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def zero_priced(model: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    """
    Return (is_zero_cost, zero_fields, nonzero_or_unknown_fields).

    A free model must have at least one recognized numeric pricing field and
    every recognized numeric field present must be zero. Unknown non-numeric
    values make the test fail conservatively.
    """
    pricing = model.get("pricing")
    if not isinstance(pricing, dict):
        return False, [], []

    zero_fields: list[str] = []
    bad_fields: list[str] = []
    saw_numeric = False

    for field in PRICE_FIELDS:
        if field not in pricing or pricing[field] is None:
            continue

        raw = pricing[field]
        val = number(raw)
        if val is None:
            # Empty strings are treated as absent, other strings are suspicious.
            if isinstance(raw, str) and not raw.strip():
                continue
            bad_fields.append(field)
            continue

        saw_numeric = True
        if val == 0:
            zero_fields.append(field)
        else:
            bad_fields.append(field)

    return saw_numeric and not bad_fields, zero_fields, bad_fields


def free_signals(model: dict[str, Any], free_collection_ids: set[str]) -> list[str]:
    signals: list[str] = []
    model_id = str(model.get("id") or "")
    name = str(model.get("name") or "")

    if model_id == "openrouter/free":
        signals.append("official_free_models_router")

    if in_free_collection(model, free_collection_ids):
        signals.append("official_free_models_collection")

    if model_id.endswith(":free"):
        signals.append("static_free_variant_suffix")

    if "(free)" in name.lower():
        signals.append("model_name_marks_free")

    is_zero, zero_fields, _ = zero_priced(model)
    if is_zero:
        signals.append("all_present_openrouter_prices_zero")
        signals.append("zero_price_fields:" + ",".join(zero_fields))

    return signals


def is_free_model(model: dict[str, Any], free_collection_ids: set[str]) -> bool:
    """
    Free detection for the inventory.

    A model is free when it is authoritatively on OpenRouter's official Free
    Models collection - which is the free-list signal, so a model that became
    free without the :free suffix (including non-text image/video/audio models)
    is not missed - OR it is an explicit free variant (:free / "(free)") whose
    EVERY recognized billable dimension (prompt, completion, request, image,
    audio, web_search, internal_reasoning, cache) is zero.

    Non-listed image/video/audio models are NOT free on zero prompt/completion
    alone: their billing may live in another modality SKU, so an explicit free
    marker plus full billable-dimension validation is required.
    """
    model_id = str(model.get("id") or "")
    if model_id == "openrouter/free":
        # Stored separately as the virtual router; not a concrete free model.
        return False

    if in_free_collection(model, free_collection_ids):
        # Authoritative free-list membership (signals for image/video/audio too).
        return True

    name = str(model.get("name") or "")
    explicit_free_variant = model_id.endswith(":free") or "(free)" in name.lower()
    if not explicit_free_variant:
        return False

    is_zero, _, _ = zero_priced(model)
    return is_zero


def fetch_models(api_key: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    # Fetch all output types; filtering locally is safer because max_price=0
    # only filters prompt price and could include models with other paid units.
    url = MODELS_URL + "?" + urllib.parse.urlencode({"output_modalities": "all"})
    payload = http.http_json(url, api_key=api_key)
    raw["models"] = {"url": url, "fetched_at": now_utc(), "body": payload}
    data = payload.get("data")
    if not isinstance(data, list):
        raise RuntimeError("Unexpected OpenRouter /models response: missing data[]")
    return [m for m in data if isinstance(m, dict) and m.get("id")]


def fetch_current_key(api_key: str, raw: dict[str, Any], key_label: str) -> dict[str, Any]:
    payload = http.http_json(KEY_URL, api_key=api_key)
    raw[key_label] = {"url": KEY_URL, "fetched_at": now_utc(), "body": payload}
    data = payload.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected OpenRouter /key response: missing data{}")

    # Deliberately omit creator_user_id, label, and other identifiers.
    # Deliberately ignore rate_limit because OpenRouter marks it deprecated.
    keep = (
        "is_free_tier",
        "is_management_key",
        "is_provisioning_key",
        "limit",
        "limit_remaining",
        "limit_reset",
        "usage",
        "usage_daily",
        "usage_weekly",
        "usage_monthly",
        "byok_usage",
        "byok_usage_daily",
        "byok_usage_weekly",
        "byok_usage_monthly",
        "include_byok_in_limit",
        "expires_at",
    )
    return {k: data.get(k) for k in keep if k in data}


def fetch_credits(management_key: str, raw: dict[str, Any], key_label: str) -> dict[str, Any]:
    payload = http.http_json(CREDITS_URL, api_key=management_key)
    raw[f"credits_{key_label}"] = {"url": CREDITS_URL, "fetched_at": now_utc(), "body": payload}
    data = payload.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected OpenRouter /credits response: missing data{}")
    return {
        "total_credits": data.get("total_credits"),
        "total_usage": data.get("total_usage"),
    }


def _first_env(*names: str) -> str | None:
    for name in names:
        if os.getenv(name):
            return name
    return None


def collect_account_envs() -> list[dict[str, Any]]:
    """
    Detect the primary key plus OPENROUTER_KEY_1..N key slots.

    API keys are NOT treated as verified distinct accounts. Identical key values
    are de-duplicated in-memory so refresh_all cannot accidentally probe the same
    credential multiple times under different env names. Secrets are never
    serialized.
    """
    slots: list[dict[str, Any]] = []
    by_secret: dict[str, dict[str, Any]] = {}

    def add_slot(
        key_number: int,
        key_env: str,
        key_value: str,
        management_env_names: tuple[str, ...],
    ) -> None:
        mgmt_env = _first_env(*management_env_names)
        mgmt_value = os.getenv(mgmt_env) if mgmt_env else None

        existing = by_secret.get(key_value)
        if existing is not None:
            existing.setdefault("key_env_aliases", []).append(key_env)
            if not existing.get("management_key_value") and mgmt_value:
                existing["management_key_env"] = mgmt_env
                existing["management_key_value"] = mgmt_value
            print(
                f"Warning: {key_env} duplicates {existing['key_env']}; "
                "treating them as one API-key slot.",
                file=sys.stderr,
            )
            return

        rec = {
            "key_number": key_number,
            "key_env": key_env,
            "key_env_aliases": [],
            "key_value": key_value,
            "management_key_env": mgmt_env,
            "management_key_value": mgmt_value,
        }
        by_secret[key_value] = rec
        slots.append(rec)

    primary = os.getenv("OPENROUTER_API_KEY")
    if primary:
        add_slot(
            0,
            "OPENROUTER_API_KEY",
            primary,
            ("OPENROUTER_MANAGEMENT_API_KEY", "OPENROUTER_MANAGEMENT_KEY"),
        )

    for n in range(1, MAX_LANE_KEYS + 1):
        key_env = f"OPENROUTER_KEY_{n}"
        key_value = os.getenv(key_env)
        if not key_value:
            continue
        add_slot(
            n,
            key_env,
            key_value,
            (
                f"OPENROUTER_MANAGEMENT_KEY_{n}",
                f"OPENROUTER_MANAGEMENT_API_KEY_{n}",
            ),
        )

    return slots


def build_key_account_record(
    acc: dict[str, Any],
    key_info: dict[str, Any] | None,
    credits_info: dict[str, Any] | None,
    limits: dict[str, Any],
) -> dict[str, Any]:
    """
    Serialize one account's observable state for the JSON.

    Secrets are deliberately dropped here: key_value / management_key_value
    never survive into this record. Only env names (not secrets) and observable
    account state are stored, plus last_confirmed_free_model_limits added later
    by merge_tier_history().
    """
    return {
        "key_number": acc["key_number"],
        "key_env": acc["key_env"],
        "key_env_aliases": acc.get("key_env_aliases") or [],
        "account_identity_verified": False,
        "management_key_env": acc["management_key_env"],
        "management_key_present": acc["management_key_env"] is not None,
        "key_state": key_info,
        "credits": credits_info,
        "free_model_limits": limits,
        "checked_at": now_utc(),
    }


def endpoint_url_for(model: dict[str, Any]) -> str | None:
    links = model.get("links")
    if isinstance(links, dict):
        details = links.get("details")
        if isinstance(details, str) and details:
            if details.startswith("http"):
                return details
            return "https://openrouter.ai" + details

    model_id = str(model.get("id") or "")
    if "/" not in model_id:
        return None
    author, slug = model_id.split("/", 1)
    return f"{MODELS_URL}/{urllib.parse.quote(author)}/{urllib.parse.quote(slug, safe=':')}/endpoints"


def fetch_endpoints(model: dict[str, Any], api_key: str) -> dict[str, Any] | None:
    url = endpoint_url_for(model)
    if not url:
        return None
    return http.http_json(url, api_key=api_key)


def normalize_model(
    model: dict[str, Any],
    account_limits: dict[str, Any],
    free_collection_ids: set[str],
    *,
    virtual: bool = False,
) -> dict[str, Any]:
    architecture = model.get("architecture")
    if not isinstance(architecture, dict):
        architecture = {}

    top_provider = model.get("top_provider")
    if not isinstance(top_provider, dict):
        top_provider = {}

    supported = list(model.get("supported_parameters") or [])
    input_modalities = list(architecture.get("input_modalities") or [])
    output_modalities = list(architecture.get("output_modalities") or [])

    pricing = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
    zero, zero_fields, bad_fields = zero_priced(model)

    model_id = str(model["id"])

    record = {
        "id": model_id,
        "name": model.get("name"),
        "canonical_slug": model.get("canonical_slug"),
        "description": model.get("description") or "",
        "created": model.get("created"),
        "expiration_date": model.get("expiration_date"),
        "knowledge_cutoff": model.get("knowledge_cutoff"),
        "free": True,
        "free_detection_signals": free_signals(model, free_collection_ids),
        "pricing": pricing,
        "pricing_validation": {
            "all_present_numeric_prices_zero": zero,
            "zero_price_fields": zero_fields,
            "nonzero_or_unknown_price_fields": bad_fields,
        },
        "context_length_tokens": model.get("context_length"),
        "top_provider": {
            "context_length_tokens": top_provider.get("context_length"),
            "max_completion_tokens": top_provider.get("max_completion_tokens"),
            "is_moderated": top_provider.get("is_moderated"),
        },
        "architecture": {
            "modality": architecture.get("modality"),
            "input_modalities": input_modalities,
            "output_modalities": output_modalities,
            "tokenizer": architecture.get("tokenizer"),
            "instruct_type": architecture.get("instruct_type"),
        },
        "supported_parameters": supported,
        "capabilities": {
            "chat_text_output": "text" in output_modalities,
            "vision": "image" in input_modalities,
            "file_input": "file" in input_modalities,
            "audio_input": "audio" in input_modalities,
            "video_input": "video" in input_modalities,
            "image_generation": "image" in output_modalities,
            "audio_output": "audio" in output_modalities,
            "embeddings": "embeddings" in output_modalities,
            "tools": "tools" in supported,
            "tool_choice": "tool_choice" in supported,
            "reasoning": "reasoning" in supported or "include_reasoning" in supported,
            "structured_outputs": (
                "structured_outputs" in supported or "response_format" in supported
            ),
            "streaming": True,
        },
        "route_contract": route_contract(
            protocol="openai_chat",
            json_object=capability("reported", wire="response_format.json_object", enforcement="unknown",
                                   source="https://openrouter.ai/docs/features/structured-output"),
            json_schema=capability("reported" if ("structured_outputs" in supported or "response_format" in supported) else "unsupported",
                                   wire="response_format.json_schema", enforcement="unknown",
                                   source="https://openrouter.ai/docs/features/structured-output",
                                   note="OpenRouter is a gateway; enforcement depends on upstream provider"),
            tools=capability("reported", source="https://openrouter.ai/docs/features/tool-use"),
            reasoning={
                "supported": "reasoning" in supported or "include_reasoning" in supported,
                "default": "unknown",
                "minimum": "unknown",
                "can_disable": None,
                "disable_wire": None,
                "response_fields": ["reasoning_content"] if ("reasoning" in supported or "include_reasoning" in supported) else [],
                "shares_completion_budget": None,
            },
        ),
        "default_parameters": model.get("default_parameters"),
        "per_request_limits": model.get("per_request_limits"),
        "account_free_model_limits": dict(account_limits),
        "links": model.get("links") or {},
        "litellm": {
            "provider": "openrouter",
            "model": f"openrouter/{model_id}",
            "api_key_env": "OPENROUTER_API_KEY",
        },
    }

    if virtual:
        record["virtual"] = True
        record["virtual_router"] = True
        record["virtual_router_id"] = model_id

    return record


def determine_account_limits(
    *,
    key_info: dict[str, Any] | None,
    credits_info: dict[str, Any] | None,
    credit_tier: str,
) -> dict[str, Any]:
    tier_source = "unknown"
    purchased_10_plus: bool | None = None

    if credit_tier == "10plus":
        purchased_10_plus = True
        tier_source = "cli_override_10plus"
    elif credit_tier == "under10":
        purchased_10_plus = False
        tier_source = "cli_override_under10"
    elif credits_info is not None:
        total = number(credits_info.get("total_credits"))
        if total is not None:
            purchased_10_plus = total >= 10.0
            tier_source = "management_credits_api_total_credits"
    elif key_info and key_info.get("is_free_tier") is True:
        # This is sufficient to select the conservative documented 50/day tier.
        purchased_10_plus = False
        tier_source = "current_key_is_free_tier"

    if purchased_10_plus is True:
        rpd = DOCUMENTED_FREE_RPD_10_PLUS
        account_tier = "10_plus_credits"
    elif purchased_10_plus is False:
        rpd = DOCUMENTED_FREE_RPD_UNDER_10
        account_tier = "under_10_credits"
    else:
        # Unknown account purchase state: keep the safer cap rather than assuming
        # the user qualifies for 1000/day.
        rpd = DOCUMENTED_FREE_RPD_UNDER_10
        account_tier = "unknown_conservative_under_10"

    return {
        "rpm": DOCUMENTED_FREE_RPM,
        "tpm": None,
        "rpd": rpd,
        "tpd": None,
        "scope": "account_wide_free_model_requests",
        "account_tier": account_tier,
        "tier_source": tier_source,
        "policy": {
            "under_10_credits_rpd": DOCUMENTED_FREE_RPD_UNDER_10,
            "10_plus_credits_rpd": DOCUMENTED_FREE_RPD_10_PLUS,
            "rpm": DOCUMENTED_FREE_RPM,
            "note": (
                "These are OpenRouter account-level free-model request limits. "
                "Individual upstream free endpoints can still have lower or temporary limits."
            ),
        },
    }


def summarize_free_model_limits(
    checked_accounts: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Conservative fleet summary across observed API-key slots.

    Multiple keys may share one account/workspace, so key count is NEVER used to
    multiply capacity. The returned RPD/RPM is simply the safest per-account cap
    consistent with all observed key slots.
    """
    tiers = [
        a.get("free_model_limits", {}).get("account_tier")
        for a in checked_accounts
    ]
    plus = sum(1 for t in tiers if t == "10_plus_credits")
    under_or_unknown = len(tiers) - plus

    if plus and under_or_unknown == 0:
        rpd = DOCUMENTED_FREE_RPD_10_PLUS
        account_tier = "10_plus_credits_on_all_observed_keys"
    elif plus:
        rpd = DOCUMENTED_FREE_RPD_UNDER_10
        account_tier = "mixed_or_unknown_conservative"
    else:
        rpd = DOCUMENTED_FREE_RPD_UNDER_10
        account_tier = "under_10_or_unknown"

    return {
        "rpm": DOCUMENTED_FREE_RPM,
        "tpm": None,
        "rpd": rpd,
        "tpd": None,
        "scope": (
            "account_wide_free_model_requests; multiple_api_keys_may_share_one_account"
        ),
        "account_tier": account_tier,
        "observed_key_slot_tiers": {
            "10_plus_credits": plus,
            "under_10_or_unknown": under_or_unknown,
        },
        "api_keys_detected": len(checked_accounts),
        "distinct_accounts_verified": None,
        "note": (
            "API-key count is NOT account count. Multiple OpenRouter keys may "
            "share one account/workspace and therefore one free-model quota. "
            "This updater never multiplies capacity by the number of keys."
        ),
    }


def merge_tier_history(
    checked_accounts: list[dict[str, Any]],
    previous: dict[str, Any],
) -> None:
    """
    Carry forward a previously management-confirmed $10+ tier for key slots whose
    management key is not present on this run, so per-key status survives
    management-key removal. Only /credits-confirmed tiers carry over — a CLI
    override or free-tier fallback never does.
    """
    old_by_env = {
        a.get("key_env"): a
        for a in (previous.get("key_accounts") or previous.get("key_slots") or [])
        if isinstance(a, dict) and a.get("key_env")
    }
    for acc in checked_accounts:
        old = old_by_env.get(acc["key_env"])
        if not old:
            continue
        old_limits = old.get("free_model_limits")
        if not isinstance(old_limits, dict):
            continue
        if old_limits.get("tier_source") in CONFIRMED_TIER_SOURCES:
            acc["last_confirmed_free_model_limits"] = {
                "rpm": old_limits.get("rpm"),
                "rpd": old_limits.get("rpd"),
                "account_tier": old_limits.get("account_tier"),
                "tier_source": old_limits.get("tier_source"),
                "confirmed_at": old.get("checked_at"),
            }


def preserve_user_fields(
    new_records: dict[str, dict[str, Any]],
    previous: dict[str, Any],
) -> None:
    """
    Preserve only explicit user/observed overrides, not stale catalog metadata.
    """
    old_by_id = {
        x.get("id"): x
        for x in previous.get("free_models", [])
        if isinstance(x, dict) and x.get("id")
    }

    for model_id, record in new_records.items():
        old = old_by_id.get(model_id)
        if not old:
            continue

        if isinstance(old.get("observed_limits"), dict):
            record["observed_limits"] = old["observed_limits"]

        if isinstance(old.get("user_notes"), list):
            record["user_notes"] = old["user_notes"]


yaml_quote = yaml.yaml_quote


def is_standard_text_chat(record: dict[str, Any]) -> bool:
    outputs = ((record.get("architecture") or {}).get("output_modalities") or [])
    return "text" in outputs and "embeddings" not in outputs


def litellm_yaml(data: dict[str, Any]) -> str:
    account_limits = data.get("account_free_model_limits") or {}
    rpm = account_limits.get("rpm")
    # IMPORTANT: RPD is intentionally not emitted as a deployment field because
    # LiteLLM's normal deployment config uses rpm/tpm, while this daily cap is
    # account-wide across all OpenRouter free models.
    lines = ["model_list:"]

    # LiteLLM consumes the text-output chat subset only. The virtual
    # openrouter/free router is a valid text-chat route and is added too.
    chat_models = list(data.get("chat_text_output_free_models") or [])
    virtual = data.get("virtual_free_router")
    if isinstance(virtual, dict) and is_standard_text_chat(virtual):
        chat_models.append(virtual)

    for model in chat_models:
        model_id = model["id"]
        lines.extend(
            [
                f"  - model_name: {yaml_quote(model_id)}",
                "    litellm_params:",
                f"      model: {yaml_quote('openrouter/' + model_id)}",
                "      api_key: os.environ/OPENROUTER_API_KEY",
            ]
        )

        # Do NOT put account-level 20 RPM on every deployment: doing so would
        # incorrectly allow N models * 20 RPM. We print it as a comment instead.
        if rpm is not None:
            lines.append(
                f"    # OpenRouter free-model account-wide RPM: {int(rpm)} "
                "(shared across free models)"
            )

        ctx = model.get("context_length_tokens")
        top = model.get("top_provider") or {}
        max_out = top.get("max_completion_tokens")
        if ctx is not None:
            lines.append(f"    # OpenRouter variant context: {int(ctx)}")
        if max_out is not None:
            lines.append(f"    # Top-provider max completion: {int(max_out)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument(
        "--refresh-endpoints",
        action="store_true",
        help="Fetch provider-specific /models/{author}/{slug}/endpoints for every free model",
    )
    parser.add_argument(
        "--include-expired",
        action="store_true",
        help="Keep free models whose expiration_date is already in the past",
    )
    parser.add_argument(
        "--credit-tier",
        choices=("auto", "under10", "10plus"),
        default="auto",
        help="Override automatic daily-limit tier detection for every detected account",
    )
    parser.add_argument("--print-litellm", action="store_true")
    parser.add_argument("--write-litellm", type=Path)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Round-trip refresh: rebuild the JSON from the previous run's preserved "
        "/models payload and free-collection page. No network, no API keys.",
    )
    parser.add_argument(
        "--no-model-refresh",
        action="store_true",
        help="Reuse the previous run's /models payload instead of refetching",
    )
    parser.add_argument(
        "--no-collection-refresh",
        action="store_true",
        help="Reuse the previous run's free-collection page instead of refetching",
    )
    parser.add_argument(
        "--no-key-refresh",
        action="store_true",
        help="Do not refresh /key or /credits; reuse previous account data",
    )
    args = parser.parse_args()

    previous = load_json(args.json)
    raw_source_responses = dict(previous.get("raw_source_responses") or {})

    _prev_raw = previous.get("raw_source_responses") or {}
    _prev_models = _prev_raw.get("models") or {}
    prev_models_body = _prev_models.get("body") if isinstance(_prev_models, dict) else None
    _prev_collection = _prev_raw.get("free_collection_page") or {}
    prev_collection_body = (
        _prev_collection.get("body") if isinstance(_prev_collection, dict) else None
    )

    def _prev_models_payload() -> list[dict[str, Any]]:
        if isinstance(prev_models_body, dict):
            data = prev_models_body.get("data")
            if isinstance(data, list):
                return [m for m in data if isinstance(m, dict) and m.get("id")]
        return []

    def _prev_collection_ids() -> set[str]:
        if isinstance(prev_collection_body, str):
            return parse_free_collection_ids(prev_collection_body)
        return set()

    models: list[dict[str, Any]] = []
    free_collection_ids: set[str] = set()
    checked_accounts: list[dict[str, Any]] = []
    account_limits: dict[str, Any] = {}

    if args.offline:
        # Round-trip: no network, no API keys. Re-run detection/normalization over
        # the preserved /models payload and free-collection page when both exist,
        # otherwise carry forward the previous records and accounts verbatim.
        models = _prev_models_payload()
        free_collection_ids = _prev_collection_ids()
        checked_accounts = [
            a for a in (previous.get("key_accounts") or []) if isinstance(a, dict)
        ]
        account_limits = dict(previous.get("account_free_model_limits") or {})

    else:
        accounts = collect_account_envs()
        if not accounts:
            raise SystemExit(
                "No OpenRouter key found. Set OPENROUTER_API_KEY or at least one "
                "OPENROUTER_KEY_N (with optional OPENROUTER_MANAGEMENT_KEY_N)."
            )

        # Key values are used transiently for API calls only; nothing here writes
        # them to disk. The output JSON (key_accounts[]) never includes secrets.
        if args.no_model_refresh:
            models = _prev_models_payload()
        else:
            models = fetch_models(accounts[0]["key_value"], raw_source_responses)

        if args.no_collection_refresh:
            free_collection_ids = _prev_collection_ids()
        else:
            try:
                free_collection_ids = fetch_free_collection(
                    accounts[0]["key_value"], raw_source_responses
                )
            except Exception as exc:
                print(
                    f"Warning: free-collection refresh failed: {exc}",
                    file=sys.stderr,
                )

        for acc in accounts:
            key_label = f"key_{acc['key_number']}"
            key_info: dict[str, Any] | None = None
            credits_info: dict[str, Any] | None = None
            if not args.no_key_refresh:
                try:
                    key_info = fetch_current_key(
                        acc["key_value"], raw_source_responses, key_label
                    )
                except Exception as exc:
                    print(
                        f"Warning: /api/v1/key refresh failed for {acc['key_env']}: {exc}",
                        file=sys.stderr,
                    )

                if acc["management_key_value"]:
                    try:
                        credits_info = fetch_credits(
                            acc["management_key_value"], raw_source_responses, key_label
                        )
                    except Exception as exc:
                        print(
                            f"Warning: /api/v1/credits refresh failed for "
                            f"{acc['management_key_env']}: {exc}",
                            file=sys.stderr,
                        )

            limits = determine_account_limits(
                key_info=key_info,
                credits_info=credits_info,
                credit_tier=args.credit_tier,
            )
            checked_accounts.append(
                build_key_account_record(acc, key_info, credits_info, limits)
            )

        merge_tier_history(checked_accounts, previous)
        account_limits = summarize_free_model_limits(checked_accounts)

    today = dt.datetime.now(dt.timezone.utc).date()
    records: dict[str, dict[str, Any]] = {}
    expired_free_ids: list[str] = []
    virtual_router: dict[str, Any] | None = None

    if args.offline and not models:
        # No preserved /models payload: carry forward previous records verbatim.
        for old in previous.get("free_models", []):
            if isinstance(old, dict) and old.get("id"):
                records[old["id"]] = old
        _vr = previous.get("virtual_free_router")
        if isinstance(_vr, dict):
            virtual_router = _vr

    for model in models:
        model_id = str(model.get("id") or "")
        if model_id == "openrouter/free":
            virtual_router = normalize_model(
                model, account_limits, free_collection_ids, virtual=True
            )
            continue

        if not is_free_model(model, free_collection_ids):
            continue

        expiry = parse_iso_date(model.get("expiration_date"))
        if expiry is not None and expiry < today and not args.include_expired:
            expired_free_ids.append(model_id)
            continue

        record = normalize_model(model, account_limits, free_collection_ids)

        if args.refresh_endpoints and models:
            try:
                details = fetch_endpoints(model, accounts[0]["key_value"])
                record["provider_endpoints"] = details
                record["provider_endpoints_status"] = "refreshed"
            except Exception as exc:
                record["provider_endpoints_status"] = f"error: {exc}"

        records[record["id"]] = record

    preserve_user_fields(records, previous)

    chat_subset: dict[str, dict[str, Any]] = {}
    for mid, rec in records.items():
        if is_standard_text_chat(rec):
            chat_subset[mid] = rec

    previous_ids = {
        x.get("id")
        for x in previous.get("free_models", [])
        if isinstance(x, dict) and x.get("id")
    }
    current_ids = set(records)

    data = {
        "schema_version": "1.2",
        "verified_on": today.isoformat(),
        "last_refresh_utc": now_utc(),
        "purpose": "OpenRouter free-model inventory for LiteLLM routing",
        "provider": {
            "name": "OpenRouter",
            "api_base": API_BASE,
            "models_url": MODELS_URL,
            "current_key_url": KEY_URL,
            "credits_url": CREDITS_URL,
            "free_collection_url": FREE_COLLECTION_URL,
            "free_router_docs_url": FREE_ROUTER_DOCS_URL,
            "api_key_env": "OPENROUTER_API_KEY",
            "management_key_env": "OPENROUTER_MANAGEMENT_API_KEY",
            "lane_key_env_prefix": "OPENROUTER_KEY_",
            "lane_management_key_env_prefix": "OPENROUTER_MANAGEMENT_KEY_",
            "litellm_provider_prefix": "openrouter/",
        },
        "source_priority": [
            "Official OpenRouter Free Models collection (authoritative free-list signal)",
            "OpenRouter /api/v1/models model + pricing metadata (all billable dimensions)",
            "OpenRouter /api/v1/key current API-key metadata (per detected key slot)",
            "OpenRouter per-model /endpoints when --refresh-endpoints is enabled",
            "OpenRouter /api/v1/credits with each account's optional management key",
            "Official OpenRouter free-tier policy documentation",
        ],
        # Backward-compatible field name: these are observed API-key slots,
        # not verified distinct accounts.
        "key_accounts": checked_accounts,
        "current_key": (
            checked_accounts[0].get("key_state") if checked_accounts else None
        ),
        "credits": (
            checked_accounts[0].get("credits") if checked_accounts else None
        ),
        "account_free_model_limits": account_limits,
        "rate_limit_notes": [
            "20 RPM and RPD are account-wide free-model limits; OPENROUTER_KEY_N entries are API-key slots and may share one account/workspace.",
            "TPM/TPD are left null because OpenRouter does not publish stable free-model token quotas.",
            "An upstream provider can impose a lower temporary/model-specific rate limit.",
            "OpenRouter documents /api/v1/key.rate_limit as deprecated; this updater ignores it.",
        ],
        "limit_semantics": {
            "throughput": {"rpm": "20_account_wide", "rps": None, "tpm": None},
            "hard_usage_windows": {
                "rpd": "per_account_50_or_1000_by_tier",
                "requests_per_month": None,
                "reset": {
                    "type": "daily",
                    "timezone": None,
                    "next_reset_at": None,
                    "rule": "Free-model daily quota reset clock is UNKNOWN — do NOT assume midnight UTC; verified tier (RPD 1000) comes only from the management /credits API.",
                },
            },
            "credit_allowance": {
                "usd": None,
                "window": None,
                "reset_policy": "No included monthly credit; the $10+ top-up raises the free-model RPD to 1000 per account (see key_accounts.tier).",
            },
            "capacity_estimates": None,
            "notes": [
                "RPD is never multiplied by API-key count. 1000 is used only when every observed key slot is independently consistent with the $10+ tier.",
                "20 RPM is account-wide on OpenRouter, NOT a per-deployment setting in litellm-multi.yaml.",
            ],
        },
        "counts": {
            "all_models_from_api": len(models),
            "current_free_models": len(records),
            "expired_free_models_excluded": len(expired_free_ids),
            "text_output_free_models": len(chat_subset),
            "chat_text_output_free_models": len(chat_subset),
            "virtual_free_router_present": virtual_router is not None,
            "openrouter_api_keys_detected": len(checked_accounts),
            "openrouter_distinct_accounts_verified": None,
        },
        "diagnostics": {
            "expired_free_model_ids_excluded": sorted(expired_free_ids),
            "removed_since_previous_refresh": sorted(
                x for x in previous_ids if x and x not in current_ids
            ),
        },
        "chat_text_output_free_models": [
            chat_subset[mid] for mid in sorted(chat_subset)
        ],
        "virtual_free_router": virtual_router,
        "free_models": [records[mid] for mid in sorted(records)],
        "raw_source_responses": raw_source_responses,
    }

    save_json(args.json, data)

    print(f"Updated: {args.json}")
    print(f"OpenRouter models returned: {len(models)}")
    print(f"Free models detected: {len(records)}")
    if account_limits:
        print(
            "Conservative account-wide free-model limits: "
            f"{account_limits.get('rpm')} RPM / {account_limits.get('rpd')} RPD "
            f"({account_limits.get('account_tier')})"
        )
    for rec in checked_accounts:
        fl = rec.get("free_model_limits") or {}
        print(
            f"  {rec.get('key_env')}: {fl.get('rpm')} RPM / {fl.get('rpd')} RPD "
            f"({fl.get('account_tier')} via {fl.get('tier_source')})"
        )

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