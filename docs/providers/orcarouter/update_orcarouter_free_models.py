#!/usr/bin/env python3
"""
Refresh OrcaRouter's zero-cost/free model inventory and free-router metadata.

Official/current source order
=============================
1) Authenticated OpenAI-compatible catalog:
     GET https://api.orcarouter.ai/v1/models
   OrcaRouter's pricing page says the live pricing catalog is the same catalog
   that /models reads.

2) OrcaRouter Free router page:
     https://www.orcarouter.ai/models/orcarouter/free
   Documents the virtual `orcarouter/free` model, its current routed targets,
   billing semantics, and free-limit behavior.

3) Public per-model machine-readable cards:
     GET https://www.orcarouter.ai/api/public/models/{model_id}
   Used as optional enrichment for context, capabilities and current pricing.

4) OrcaRouter pricing/support pages:
   Hacker plan is free and currently includes 3 API keys. Free-model usage itself
   is rate-limited rather than depleted from a call/credit allowance.

5) Optional account observation:
   --scrape-workspace
   Uses a persistent browser session and watches JSON responses while loading the
   signed-in OrcaRouter site. This is designed to discover account-specific free
   rate limits without hard-coding an undocumented internal endpoint.

6) Optional one-request runtime probe:
   --probe-headers MODEL
   Captures any returned rate-limit/quota headers from one tiny inference call.

Important quota semantics
=========================
OrcaRouter publicly documents:

- Free-model inference is $0 and does NOT touch wallet balance.
- There is NO fixed consumable request allowance such as RPD/monthly calls.
- Each workspace has an account/workspace request-rate allowance.
- That allowance increases with lifetime amount paid/top-ups.
- Each individual free model may have a stricter per-model rate limit.
- When a limit is reached, HTTP 429 is returned with Retry-After.
- Access restores itself after the rate window; there is no exhausted monthly
  free balance to wait for.

Therefore this updater intentionally leaves public numeric RPM/RPH/RPD values
NULL until account-specific evidence exposes them.

Theoretical requests/day/month are also NULL without a real numeric rate limit.
We do NOT invent an RPM from Retry-After alone.

Virtual router vs direct free aliases
=====================================
`orcarouter/free` is a difficulty-routed virtual model. It can change the
underlying free model based on prompt difficulty and workspace availability.

Concrete aliases such as:
  deepseek/deepseek-v4-flash-free
  qwen/qwen3.8-27b-free
are tracked separately. The live /models catalog remains authoritative for which
ones your API key can actually access.

LiteLLM
=======
OrcaRouter is OpenAI-compatible:

    model: openai/<orcarouter-model-id>
    api_base: https://api.orcarouter.ai/v1
    api_key: os.environ/ORCAROUTER_API_KEY

Examples
========
export ORCAROUTER_API_KEY="..."

python update_orcarouter_free_models.py

# Account/browser observations:
pip install playwright
playwright install chromium
python update_orcarouter_free_models.py --scrape-workspace --headed

# Later:
python update_orcarouter_free_models.py --scrape-workspace

# One tiny real request:
python update_orcarouter_free_models.py \
  --probe-headers deepseek/deepseek-v4-flash-free

# LiteLLM:
python update_orcarouter_free_models.py --print-litellm
python update_orcarouter_free_models.py \
  --write-litellm orcarouter_free.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, parse, yaml  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "orcarouter_free_models.json"

API_BASE = "https://api.orcarouter.ai/v1"
MODELS_URL = API_BASE + "/models"
CHAT_URL = API_BASE + "/chat/completions"

SITE_BASE = "https://www.orcarouter.ai"
FREE_ROUTER_ID = "orcarouter/free"
FREE_ROUTER_URL = SITE_BASE + "/models/orcarouter/free"
PRICING_URL = SITE_BASE + "/pricing"
SUPPORT_URL = SITE_BASE + "/support"
LOGIN_URL = SITE_BASE + "/login"
PUBLIC_MODEL_PREFIX = SITE_BASE + "/api/public/models/"

DEFAULT_PROFILE = HERE / ".orcarouter-playwright-profile"

RATE_FIELDS = (
    "rpm", "rph", "rpd", "tpm", "tpd",
    "requests_per_second", "concurrency",
)

# Current verified bootstrap models, 2026-08-30.
SEED_MODELS = {
    "deepseek/deepseek-v4-flash-free": {
        "context_window_tokens": 1_000_000,
        "max_output_tokens": 384_000,
        "endpoints": ["/v1/chat/completions"],
        "capabilities": {
            "tools": True,
            "reasoning": True,
            "structured_outputs": True,
            "streaming": True,
        },
        "source": SITE_BASE + "/models/deepseek/deepseek-v4-flash-free",
    },
    "qwen/qwen3.8-27b-free": {
        "context_window_tokens": 65_536,
        "max_output_tokens": None,
        "endpoints": ["/v1/chat/completions", "/v1/responses"],
        "capabilities": {
            "tools": True,
            "reasoning": True,
            "structured_outputs": True,
            "streaming": None,
        },
        "source": SITE_BASE + "/models/qwen/qwen3.8-27b-free",
    },
}


now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json


def http_request(
    url: str,
    *,
    api_key: str | None = None,
    method: str = "GET",
    body: bytes | None = None,
    accept: str = "application/json",
    timeout: int = 45,
) -> tuple[bytes, dict[str, str]]:
    headers = {
        "Accept": accept,
        "User-Agent": "orcarouter-free-refresh/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if body is not None:
        headers["Content-Type"] = "application/json"

    attempts = 0
    while True:
        attempts += 1
        req = urllib.request.Request(
            url, headers=headers, method=method, data=body
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return (
                    resp.read(),
                    {k.lower(): v for k, v in resp.headers.items()},
                )
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            text = raw.decode("utf-8", errors="replace")
            err_headers = {k.lower(): v for k, v in exc.headers.items()}
            if exc.code == 429 and attempts < 3:
                retry = err_headers.get("retry-after")
                wait = int(retry) if retry and retry.strip().isdigit() else None
                if wait is not None and wait <= 600:
                    time.sleep(wait)
                    continue
            raise RuntimeError(
                f"HTTP {exc.code} from {url}: {text[:1600]}; headers={err_headers}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Unable to fetch {url}: {exc}") from exc


def http_json(url: str, *, api_key: str | None = None) -> Any:
    raw, _ = http_request(url, api_key=api_key)
    return json.loads(raw.decode("utf-8"))


def http_text(url: str) -> str:
    raw, _ = http_request(
        url, accept="text/html,text/plain,*/*"
    )
    return raw.decode("utf-8", errors="replace")


def extract_models(payload: Any) -> list[dict[str, Any]]:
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
    raise RuntimeError("Unexpected OrcaRouter /v1/models response.")


def fetch_models(api_key: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    payload = http_json(MODELS_URL, api_key=api_key)
    raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": payload}
    return extract_models(payload)


def as_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {
        "free", "-", "—", "n/a", "none", "null"
    }:
        return 0.0 if text.lower() == "free" else None
    text = text.replace("$", "").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def collect_numeric_prices(obj: Any) -> list[float]:
    """
    Recursively inspect price-looking fields only, avoiding unrelated numerics
    such as context length or timestamps.
    """
    out: list[float] = []

    if not isinstance(obj, dict):
        return out

    pricing_keys = (
        "pricing", "price", "prices", "cost",
        "prompt", "completion", "input", "output",
        "input_price", "output_price",
        "prompt_price", "completion_price",
        "per_request", "request",
    )

    for key, value in obj.items():
        low = str(key).lower()
        if not any(token in low for token in pricing_keys):
            continue

        if isinstance(value, dict):
            out.extend(collect_numeric_prices(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    out.extend(collect_numeric_prices(item))
                else:
                    num = as_number(item)
                    if num is not None:
                        out.append(num)
        else:
            num = as_number(value)
            if num is not None:
                out.append(num)

    return out


def free_detection(model: dict[str, Any]) -> dict[str, Any]:
    mid = str(model.get("id") or "")
    prices = collect_numeric_prices(model)

    positive = [x for x in prices if x > 0]
    zeros = [x for x in prices if x == 0]

    if positive:
        return {
            "free": False,
            "confidence": "explicit_positive_price_present",
            "price_values_seen": prices,
        }

    if zeros:
        return {
            "free": True,
            "confidence": "explicit_zero_pricing",
            "price_values_seen": prices,
        }

    if mid.endswith("-free"):
        return {
            "free": True,
            "confidence": "official_free_alias_suffix_no_positive_price_seen",
            "price_values_seen": [],
        }

    return {
        "free": False,
        "confidence": "not_confirmed_free",
        "price_values_seen": prices,
    }


def find_int(obj: Any, names: tuple[str, ...]) -> int | None:
    if not isinstance(obj, dict):
        return None
    for key, value in obj.items():
        if str(key).lower() in {x.lower() for x in names}:
            num = as_number(value)
            if num is not None:
                return int(num)
    return None


def normalize_live_model(model: dict[str, Any]) -> dict[str, Any]:
    mid = str(model["id"])
    detection = free_detection(model)
    seed = SEED_MODELS.get(mid, {})

    context = (
        find_int(
            model,
            (
                "context_length",
                "context_window",
                "max_context_length",
            ),
        )
        or seed.get("context_window_tokens")
    )
    max_output = (
        find_int(
            model,
            (
                "max_completion_tokens",
                "max_output_tokens",
                "max_tokens",
            ),
        )
        or seed.get("max_output_tokens")
    )

    supported = (
        model.get("supported_parameters")
        or model.get("supportedParameters")
        or []
    )
    if not isinstance(supported, list):
        supported = []

    rc = route_contract(protocol="openai_chat", json_object=capability("reported", wire="response_format.json_object", enforcement="unknown", source="https://orcarouter.com/"), json_schema=capability("reported" if any(x in (supported or []) for x in ("structured_outputs", "response_format", "json_schema")) else "unsupported", wire="response_format.json_schema", enforcement="unknown", source="https://orcarouter.com/"), tools=capability("reported", source="https://orcarouter.com/"))
    return {
        "id": mid,
        "virtual_router": False,
        "available_to_current_key": True,
        "free": detection["free"],
        "free_detection": detection,
        "context_window_tokens": context,
        "max_output_tokens": max_output,
        "supported_parameters": supported,
        "route_contract": rc,
        "capabilities": {
            "tools": (
                "tools" in supported
                or seed.get("capabilities", {}).get("tools")
            ),
            "reasoning": (
                "reasoning" in supported
                or "include_reasoning" in supported
                or seed.get("capabilities", {}).get("reasoning")
            ),
            "structured_outputs": (
                "structured_outputs" in supported
                or "response_format" in supported
                or seed.get("capabilities", {}).get("structured_outputs")
            ),
            "streaming": seed.get("capabilities", {}).get("streaming"),
        },
        "pricing": model.get("pricing"),
        "rate_limits": blank_rate_limits(),
        "observed_runtime_headers": None,
        "litellm": {
            "provider": "openai_compatible",
            "model": f"openai/{mid}",
            "api_base": API_BASE,
            "api_key_env": "ORCAROUTER_API_KEY",
        },
    }


def blank_rate_limits() -> dict[str, Any]:
    return {
        "workspace": {
            "rpm": None,
            "rph": None,
            "rpd": None,
            "requests_per_second": None,
            "concurrency": None,
            "scope": "workspace_free_tier",
            "scales_with_lifetime_amount_paid": True,
            "source": None,
        },
        "per_model": {
            "rpm": None,
            "rph": None,
            "rpd": None,
            "requests_per_second": None,
            "concurrency": None,
            "can_be_stricter_than_workspace": True,
            "source": None,
        },
        "tpm": None,
        "tpd": None,
    }


def derived_capacity_from_limits(rate: dict[str, Any]) -> dict[str, Any]:
    """
    Only derive capacity from an observed numeric limit.
    Prefer a known RPH; otherwise RPM. Never derive RPD from unknown windows.
    """
    workspace = rate.get("workspace") or {}
    model = rate.get("per_model") or {}

    candidates = []
    for scope_name, scope in (("workspace", workspace), ("per_model", model)):
        if scope.get("rph") is not None:
            rph = float(scope["rph"])
            candidates.append((scope_name, "rph", rph))
        elif scope.get("rpm") is not None:
            rph = float(scope["rpm"]) * 60
            candidates.append((scope_name, "rpm", rph))

    if not candidates:
        return {
            "requests_per_hour": None,
            "requests_per_day": None,
            "requests_per_30d": None,
            "status": "no_numeric_public_or_observed_rate_limit",
        }

    limiting = min(candidates, key=lambda x: x[2])
    rph = limiting[2]
    return {
        "requests_per_hour_if_continuously_utilized": int(rph),
        "requests_per_day_if_continuously_utilized": int(rph * 24),
        "requests_per_30d_if_continuously_utilized": int(rph * 24 * 30),
        "is_hard_rpd": False,
        "limiting_observed_scope": limiting[0],
        "derived_from": limiting[1],
        "note": (
            "Mathematical throughput capacity only. OrcaRouter free usage has "
            "no fixed consumable daily/monthly call allowance."
        ),
    }


def parse_free_router_page(html: str) -> dict[str, Any]:
    text = re.sub(r"<script\b[^>]*>.*?</script>", " ", html, flags=re.I | re.S)
    text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    targets = sorted(set(
        re.findall(
            r"\b[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*-free\b",
            text,
            flags=re.I,
        )
    ))

    return {
        "id": FREE_ROUTER_ID,
        "virtual_router": True,
        "free": True,
        "billing": {
            "model_usage_cost_usd": 0,
            "touches_wallet_balance": False,
        },
        "routing": {
            "difficulty_based": True,
            "signals": [
                "prompt_length",
                "code_density",
                "tools",
                "reasoning_cues",
            ],
            "current_public_targets": targets,
            "underlying_target_can_change": True,
            "workspace_specific_free_pool": True,
        },
        "rate_limits": blank_rate_limits(),
        "reset_semantics": {
            "fixed_reset_clock": None,
            "fixed_reset_timezone": None,
            "quota_type": "request_rate_not_consumable_call_allowance",
            "on_limit": "HTTP 429 + Retry-After; access restores automatically",
        },
        "derived_capacity": {
            "requests_per_hour": None,
            "requests_per_day": None,
            "requests_per_30d": None,
            "status": "requires_numeric_workspace_rate_limit",
        },
        "litellm": {
            "provider": "openai_compatible",
            "model": "openai/orcarouter/free",
            "api_base": API_BASE,
            "api_key_env": "ORCAROUTER_API_KEY",
        },
        "source": FREE_ROUTER_URL,
    }


def public_model_url(mid: str) -> str:
    return PUBLIC_MODEL_PREFIX + urllib.parse.quote(mid, safe="/")


def enrich_from_public_card(
    rec: dict[str, Any],
) -> None:
    """
    Best-effort JSON enrichment; failure must not break the refresh.
    """
    mid = rec["id"]
    try:
        payload = http_json(public_model_url(mid))
    except Exception as exc:
        rec["public_card_refresh"] = {
            "status": "unavailable",
            "error": str(exc),
        }
        return

    rec["public_model_card"] = payload
    rec["public_card_refresh"] = {
        "status": "success",
        "source": public_model_url(mid),
    }

    # Conservative free confirmation from the public card.
    detection = free_detection(
        payload if isinstance(payload, dict) else {}
    )
    if detection["free"]:
        rec["free"] = True
        rec["free_detection"] = detection


def preserve_observations(
    records: dict[str, dict[str, Any]],
    previous: dict[str, Any],
) -> None:
    old = {
        x.get("id"): x
        for x in previous.get("free_models", [])
        if isinstance(x, dict) and x.get("id")
    }

    for mid, rec in records.items():
        prior = old.get(mid)
        if not prior:
            continue

        for field in (
            "observed_runtime_headers",
            "observed_workspace_limits",
            "user_notes",
        ):
            if prior.get(field) is not None:
                rec[field] = prior[field]

        old_rates = prior.get("rate_limits")
        new_rates = rec.get("rate_limits")
        if isinstance(old_rates, dict) and isinstance(new_rates, dict):
            for scope_name in ("workspace", "per_model"):
                old_scope = old_rates.get(scope_name) or {}
                new_scope = new_rates.get(scope_name) or {}
                for field in (
                    "rpm", "rph", "rpd",
                    "requests_per_second", "concurrency",
                ):
                    if (
                        new_scope.get(field) is None
                        and old_scope.get(field) is not None
                    ):
                        new_scope[field] = old_scope[field]
                if not new_scope.get("source") and old_scope.get("source"):
                    new_scope["source"] = old_scope["source"]


walk = parse.walk
parse_num = parse.parse_num
first = parse.first


def extract_workspace_rate_objects(payload: Any) -> list[dict[str, Any]]:
    """
    Heuristic extractor for signed-in OrcaRouter JSON responses.
    """
    aliases = {
        "rpm": ("rpm", "requests_per_minute", "requestsPerMinute"),
        "rph": ("rph", "requests_per_hour", "requestsPerHour"),
        "rpd": ("rpd", "requests_per_day", "requestsPerDay"),
        "requests_per_second": (
            "rps", "requests_per_second", "requestsPerSecond",
        ),
        "concurrency": (
            "concurrency", "concurrent_requests", "concurrentRequests",
        ),
        "lifetime_paid_usd": (
            "lifetime_paid",
            "lifetimePaid",
            "lifetime_spend",
            "lifetimeSpend",
            "lifetime_amount_paid",
            "lifetimeAmountPaid",
        ),
    }
    model_names = (
        "model", "model_id", "modelId", "model_name", "modelName"
    )

    found = []
    for node in walk(payload):
        if not isinstance(node, dict):
            continue

        rec: dict[str, Any] = {}
        hit = False

        model = first(node, model_names)
        if isinstance(model, str):
            rec["model_id"] = model

        for field, names in aliases.items():
            raw = first(node, names)
            parsed = parse_num(raw)
            if parsed is not None:
                rec[field] = parsed
                hit = True

        # Also retain obvious free-tier labels for context.
        tier = first(
            node,
            (
                "tier", "plan", "rate_limit_tier",
                "free_tier", "freeTier",
            ),
        )
        if tier is not None:
            rec["tier_or_plan"] = tier

        if hit:
            found.append(rec)

    return found


def scrape_workspace(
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
                rates = extract_workspace_rate_objects(payload)
                if rates:
                    captures.append({
                        "url": resp.url,
                        "rate_objects": rates,
                        "payload": payload if dump_network else None,
                    })
            except Exception:
                pass

        page.on("response", on_response)

        # Start on login so a headed first run can authenticate.
        page.goto(LOGIN_URL, wait_until="domcontentloaded", timeout=90_000)
        if headed and (
            "login" in page.url.lower()
            or "signin" in page.url.lower()
        ):
            # Wait for the user to complete login and leave the login route.
            try:
                page.wait_for_url(
                    re.compile(r"https://www\.orcarouter\.ai/(?!login).*"),
                    timeout=300_000,
                )
            except Exception:
                pass

        # Load pages known to trigger workspace/model/billing metadata.
        for target in (
            FREE_ROUTER_URL,
            PRICING_URL,
            SUPPORT_URL,
        ):
            try:
                page.goto(
                    target,
                    wait_until="domcontentloaded",
                    timeout=90_000,
                )
                try:
                    page.wait_for_load_state("networkidle", timeout=45_000)
                except Exception:
                    pass
                page.wait_for_timeout(1800)
            except Exception:
                continue

        body = page.locator("body").inner_text(timeout=30_000)
        if dump_text:
            dump_text.write_text(body, encoding="utf-8")

        if dump_network:
            dump_network.write_text(
                json.dumps(captures, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        context.close()

    all_objects = []
    for capture in captures:
        for obj in capture["rate_objects"]:
            obj = dict(obj)
            obj["source_url"] = capture["url"]
            all_objects.append(obj)

    return {
        "source": "signed_in_orcarouter_browser_network",
        "observed_at": now_utc(),
        "responses_with_rate_objects": len(captures),
        "rate_objects": all_objects,
        "note": (
            "Account observation only. Values are not promoted to universal "
            "public defaults."
        ),
    }


def apply_workspace_observations(
    records: dict[str, dict[str, Any]],
    virtual: dict[str, Any],
    snapshot: dict[str, Any],
) -> None:
    objects = snapshot.get("rate_objects") or []

    # Workspace-wide candidate values.
    workspace_values: dict[str, list[float]] = {
        "rpm": [], "rph": [], "rpd": [],
        "requests_per_second": [], "concurrency": [],
    }

    for obj in objects:
        mid = obj.get("model_id")
        target = records.get(mid) if isinstance(mid, str) else None

        if target is not None:
            scope = target["rate_limits"]["per_model"]
            for field in workspace_values:
                if obj.get(field) is not None:
                    scope[field] = obj[field]
                    scope["source"] = obj.get("source_url")
        else:
            for field in workspace_values:
                if obj.get(field) is not None:
                    workspace_values[field].append(float(obj[field]))

    # Use the most conservative numeric workspace value if multiple unlabeled
    # candidates appear. Preserve as an observation, not a public default.
    for rec in list(records.values()) + [virtual]:
        workspace = rec["rate_limits"]["workspace"]
        for field, values in workspace_values.items():
            if values:
                value = min(values)
                workspace[field] = int(value) if value.is_integer() else value
                workspace["source"] = "signed_in_orcarouter_browser_network"

        rec["observed_workspace_limits"] = snapshot
        rec["derived_capacity"] = derived_capacity_from_limits(
            rec["rate_limits"]
        )


def probe_headers(
    model_id: str,
    api_key: str,
) -> dict[str, Any]:
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 1,
        "temperature": 0,
    }).encode("utf-8")

    raw, headers = http_request(
        CHAT_URL,
        api_key=api_key,
        method="POST",
        body=body,
    )
    json.loads(raw.decode("utf-8"))

    selected = {}
    for key, value in headers.items():
        low = key.lower()
        if (
            "rate" in low
            or "limit" in low
            or "quota" in low
            or "remaining" in low
            or "reset" in low
            or low == "retry-after"
        ):
            selected[low] = value

    return {
        "model_id": model_id,
        "observed_at": now_utc(),
        "consumed_one_inference_request": True,
        "headers": selected,
        "retry_after_seconds_if_numeric": (
            parse_num(selected.get("retry-after"))
            if selected.get("retry-after") is not None
            else None
        ),
        "note": (
            "Captured verbatim. Retry-After is authoritative for how long "
            "to wait after a throttled response; a successful call may not "
            "include it."
        ),
    }


yaml_quote = yaml.yaml_quote


def effective_rpm(rec: dict[str, Any]) -> int | None:
    rates = rec.get("rate_limits") or {}
    candidates = []
    for scope_name in ("workspace", "per_model"):
        scope = rates.get(scope_name) or {}
        if scope.get("rpm") is not None:
            candidates.append(int(scope["rpm"]))
    return min(candidates) if candidates else None


def litellm_yaml(data: dict[str, Any]) -> str:
    lines = ["model_list:"]

    router = data.get("virtual_free_router")
    records = []
    if isinstance(router, dict):
        records.append(router)
    records.extend(data.get("free_models") or [])

    for rec in records:
        mid = rec["id"]
        lines.extend([
            f"  - model_name: {yaml_quote(mid)}",
            "    litellm_params:",
            f"      model: {yaml_quote('openai/' + mid)}",
            f"      api_base: {yaml_quote(API_BASE)}",
            "      api_key: os.environ/ORCAROUTER_API_KEY",
        ])

        rpm = effective_rpm(rec)
        if rpm is not None:
            lines.append(f"      rpm: {rpm}")

        if rec.get("virtual_router"):
            lines.append(
                "    # Difficulty-routed $0 virtual model; underlying free target may change."
            )
        else:
            lines.append(
                "    # Concrete $0 OrcaRouter free alias."
            )

        lines.append(
            "    # Public docs do not publish a universal numeric Hacker free-rate cap."
        )
        lines.append(
            "    # Workspace allowance scales with lifetime paid; per-model cap may be stricter."
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=Path, default=DEFAULT_JSON)
    p.add_argument("--no-model-refresh", action="store_true")
    p.add_argument("--no-router-page-refresh", action="store_true")
    p.add_argument("--refresh-public-cards", action="store_true")

    p.add_argument("--scrape-workspace", action="store_true")
    p.add_argument("--headed", action="store_true")
    p.add_argument("--profile-dir", type=Path, default=DEFAULT_PROFILE)
    p.add_argument("--dump-workspace-network", type=Path)
    p.add_argument("--dump-workspace-text", type=Path)

    p.add_argument(
        "--probe-headers",
        metavar="MODEL_ID",
        help="OPTIONAL: consumes one tiny real inference request",
    )

    p.add_argument("--print-litellm", action="store_true")
    p.add_argument("--write-litellm", type=Path)
    args = p.parse_args()

    previous = load_json(args.json)
    raw_source_responses = dict(previous.get("raw_source_responses") or {})
    api_key = os.getenv("ORCAROUTER_API_KEY")

    records: dict[str, dict[str, Any]] = {}
    live_snapshot: dict[str, Any] = {}

    if args.no_model_refresh:
        for old in previous.get("free_models", []):
            if isinstance(old, dict) and old.get("id"):
                rec = dict(old)
                rec.pop("raw_models_api", None)
                records[old["id"]] = rec
        live_snapshot = {"status": "preserved_previous"}
    else:
        if not api_key:
            # Bootstrap conservatively from verified public free cards.
            for mid, seed in SEED_MODELS.items():
                fake = {
                    "id": mid,
                    "pricing": {"request": 0},
                    "supported_parameters": [],
                }
                rec = normalize_live_model(fake)
                rec["available_to_current_key"] = None
                rec["bootstrap_source"] = seed["source"]
                records[mid] = rec
            live_snapshot = {
                "status": "bootstrap_no_api_key",
                "note": "Set ORCAROUTER_API_KEY to refresh /v1/models.",
            }
        else:
            live = fetch_models(api_key, raw_source_responses)
            for model in live:
                rec = normalize_live_model(model)
                if rec["free"] and rec["id"] != FREE_ROUTER_ID:
                    records[rec["id"]] = rec
            live_snapshot = {
                "status": "success",
                "models_returned": len(live),
                "free_concrete_models_detected": len(records),
                "source": MODELS_URL,
            }

    if args.refresh_public_cards:
        for rec in records.values():
            enrich_from_public_card(rec)

    if args.no_router_page_refresh:
        virtual = previous.get("virtual_free_router")
        if not isinstance(virtual, dict):
            virtual = parse_free_router_page("")
    else:
        try:
            router_html = http_text(FREE_ROUTER_URL)
            raw_source_responses["free_router_page"] = {
                "url": FREE_ROUTER_URL,
                "fetched_at": now_utc(),
                "body": router_html,
            }
            virtual = parse_free_router_page(router_html)
        except Exception as exc:
            virtual = previous.get("virtual_free_router")
            if not isinstance(virtual, dict):
                virtual = parse_free_router_page("")
            virtual["router_page_refresh_error"] = str(exc)

    preserve_observations(records, previous)

    # Preserve router observations too.
    old_router = previous.get("virtual_free_router")
    if isinstance(old_router, dict):
        for field in (
            "observed_runtime_headers",
            "observed_workspace_limits",
            "user_notes",
        ):
            if old_router.get(field) is not None:
                virtual[field] = old_router[field]

    workspace_snapshot = None
    if args.scrape_workspace:
        workspace_snapshot = scrape_workspace(
            profile_dir=args.profile_dir,
            headed=args.headed,
            dump_network=args.dump_workspace_network,
            dump_text=args.dump_workspace_text,
        )
        apply_workspace_observations(
            records, virtual, workspace_snapshot
        )

    probe = None
    if args.probe_headers:
        if not api_key:
            raise SystemExit(
                "--probe-headers requires ORCAROUTER_API_KEY."
            )
        probe = probe_headers(args.probe_headers, api_key)
        if args.probe_headers == FREE_ROUTER_ID:
            virtual["observed_runtime_headers"] = probe
        elif args.probe_headers in records:
            records[args.probe_headers]["observed_runtime_headers"] = probe
        else:
            raise SystemExit(
                f"{args.probe_headers!r} is not in the current free inventory."
            )

    # The whole /v1/models payload is stored once under raw_source_responses;
    # drop per-model duplicates so the JSON does not carry the catalog twice.
    for rec in records.values():
        rec.pop("raw_models_api", None)

    # Calculate derived capacity where exact limits have been observed.
    virtual["derived_capacity"] = derived_capacity_from_limits(
        virtual["rate_limits"]
    )
    for rec in records.values():
        rec["derived_capacity"] = derived_capacity_from_limits(
            rec["rate_limits"]
        )

    previous_ids = {
        x.get("id")
        for x in previous.get("free_models", [])
        if isinstance(x, dict) and x.get("id")
    }
    current_ids = set(records)

    # Verify every virtual-router target exists in the concrete free set
    # (requirement: only keep targets we can actually enumerate as free).
    parsed_targets = list(
        virtual.get("routing", {}).get("current_public_targets", [])
    )
    verified_router_targets = sorted(t for t in parsed_targets if t in records)
    excluded_router_targets = sorted(t for t in parsed_targets if t not in records)
    virtual["routing"]["verified_targets"] = verified_router_targets
    virtual["routing"]["unverified_targets"] = excluded_router_targets

    data = {
        "schema_version": "1.0",
        "verified_on": (
            dt.datetime.now(dt.timezone.utc).date().isoformat()
        ),
        "last_refresh_utc": now_utc(),
        "purpose": (
            "OrcaRouter zero-cost model inventory, difficulty-routed free alias, "
            "workspace/per-model rate-limit semantics, and LiteLLM routing"
        ),
        "provider": {
            "name": "OrcaRouter",
            "api_base": API_BASE,
            "models_url": MODELS_URL,
            "chat_url": CHAT_URL,
            "api_key_env": "ORCAROUTER_API_KEY",
            "openai_compatible": True,
            "plan": {
                "name": "Hacker",
                "monthly_price_usd": 0,
                "gateway_markup_usd": 0,
                "free_plan_equals_free_inference": False,
                "covers_all_catalog_models_at_upstream_cost": True,
                "free_inference_only_for_verified_free_aliases": True,
                "api_keys": 3,
                "source": PRICING_URL,
            },
        },
        "free_semantics": {
            "model_usage_cost_usd": 0,
            "free_usage_consumes_wallet_balance": False,
            "fixed_consumable_request_allowance": None,
            "hard_rpd_publicly_documented": None,
            "hard_monthly_requests_publicly_documented": None,
            "primary_constraint": "request_rate",
            "workspace_rate_increases_with_lifetime_amount_paid": True,
            "per_model_free_rate_can_be_stricter": True,
            "on_limit": {
                "http_status": 429,
                "retry_header": "Retry-After",
                "automatic_recovery": True,
            },
        },
        "quota_semantics": {
            "workspace_pool": True,
            "per_model_secondary_caps": True,
            "public_numeric_default": None,
            "rpd": None,
            "monthly_call_quota": None,
            "reset_clock": None,
            "reset_timezone": None,
            "daily_monthly_capacity_requires_numeric_rate_observation": True,
        },
        "source_priority": [
            "Signed-in account/browser observations for workspace-specific free rate limits",
            "Authenticated /v1/models for current accessible concrete free aliases",
            "OrcaRouter Free model page for virtual-router semantics and current public targets",
            "Public per-model model-card JSON for context/capabilities/pricing enrichment",
            "Pricing/support pages for Hacker-plan and workspace semantics",
            "Optional inference response headers",
        ],
        "live_models_snapshot": live_snapshot,
        "workspace_snapshot": workspace_snapshot,
        "probe_snapshot": probe,
        "virtual_free_router": virtual,
        "diagnostics": {
            "router_targets_not_in_current_concrete_inventory":
                excluded_router_targets,
            "removed_since_previous_refresh": sorted(
                mid
                for mid in previous_ids
                if mid and mid not in current_ids
            ),
        },
        "counts": {
            "concrete_free_models": len(records),
            "virtual_free_routers": 1,
            "models_with_observed_numeric_rate_limits": sum(
                1
                for rec in records.values()
                if effective_rpm(rec) is not None
                or (rec.get("rate_limits", {}).get("workspace", {}).get("rph") is not None)
            ),
        },
        "free_models": [
            records[mid] for mid in sorted(records)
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
                    "No fixed consumable request allowance — no public RPD or "
                    "monthly free-call quota. Free usage is constrained by request "
                    "rate; on throttling the API returns HTTP 429 with Retry-After "
                    "and access restores automatically (renewing rate-limited free "
                    "pool, NOT a finite daily call balance)."
                ),
            },
        },
        "credit_allowance": {
            "usd": 0,
            "window": None,
            "reset_policy": (
                "$0 for designated free aliases; free usage never touches wallet "
                "balance. Workspace free-rate allowance grows with lifetime "
                "paid/top-ups; individual free models may have stricter per-model "
                "caps."
            ),
        },
        "capacity_estimates": None,
        "notes": [
            "orcarouter/free is a difficulty-routed VIRTUAL model — the underlying free target can change and may differ per workspace; it is tracked separately from concrete free aliases.",
            "The free Hacker gateway plan ($0 OrcaRouter markup) is NOT free inference: it simply passes all 200+ catalog models through at their upstream token cost. Only explicitly verified free aliases (zero-priced or *-free IDs) are free; the Hacker catalog is never attached to the free-model pool.",
            "No numeric RPM/RPD is emitted until an exact limit is observed (--scrape-workspace or --probe-headers); Retry-After alone is never used to invent an RPM. On HTTP 429 the Retry-After header is consumed (bounded wait) before retrying.",
            "Hacker plan includes 3 API keys, but keys share the workspace pool — more keys do not multiply free-model quota.",
            "OrcaRouter behaves like a renewing rate-limited free compute pool, unlike OpenRouter's finite daily free-call allowance.",
            "DeepSeek V4 Flash Free (1M ctx / 384K out) and Qwen3.8-27B Free (~65K ctx) are the current seeded public free aliases; /v1/models is authoritative for what your key can access.",
        ],
    }

    data["raw_source_responses"] = raw_source_responses

    save_json(args.json, data)

    print(f"Updated: {args.json}")
    print(f"Concrete free models: {len(records)}")
    print(
        "Virtual router: orcarouter/free "
        f"({len(virtual.get('routing', {}).get('current_public_targets', []))} "
        "public target(s) parsed)"
    )
    print(
        "Public universal numeric free-rate cap: not published; "
        "workspace rate scales with lifetime paid."
    )

    yml = litellm_yaml(data)
    if args.write_litellm:
        args.write_litellm.write_text(
            yml, encoding="utf-8"
        )
        print(f"Wrote LiteLLM YAML: {args.write_litellm}")
    if args.print_litellm:
        print()
        print(yml, end="")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())