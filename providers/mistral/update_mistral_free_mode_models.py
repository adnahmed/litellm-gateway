#!/usr/bin/env python3
"""Mistral free-mode model inventory + organization-specific rate limits.

Writes docs/providers/mistral/mistral_free_mode_models.json (schema 4.0).

Design goals
------------
* Round-trip the curated 4.0 JSON first. Static blocks (account_budget,
  capacity_estimation, source_priority, provider, ...) are preserved from the
  previous file and only defaulted when missing, so a no-op invocation never
  destroys curated content and exits without rewriting.
* The default no-argument run refreshes model metadata from GET /v1/models when
  MISTRAL_API_KEY is present; pass ``--no-models`` for the pure offline
  round-trip (no key, no network). Optional additional refreshes:
  - ``--with-admin-text FILE``: parse a pasted Mistral Admin -> Limits page copy
    into per-model rps/tpm (needs no API key; rebuilt as a tabular heuristic —
    verify with ``--dry-parse FILE``, then the real numbers land in rate_limits).
  - ``--with-admin-api``: pull the org-level rate limit from /v1/admin/rate-limit
    (needs MISTRAL_ADMIN_API_KEY) and fill only records with null rps/tpm.
* ``budget_capacity_estimates`` are always recomputed from each model's stored
  rps/tpm + preserved pricing, and only written when they differ.

Capacity semantics (v4, from docs/providers README conventions):
  cost/request = input_tokens*input_per_M/1e6 + output_tokens*output_per_M/1e6
  requests/month = floor(monthly_credit / cost/request)
  sustainable requests/day = requests/month / days (NOT a hard RPD quota)
  throughput ceiling/day = min(rps*86400, tpm/(in+out tokens)*1440)

Rate limits are organization-scoped: MISTRAL_KEY_1..7 lanes do NOT multiply
limits unless they belong to separate Mistral organizations, so lanes are a
litellm-multi.yaml routing decision, not a limit decision.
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
from common import fs, http  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "mistral_free_mode_models.json"

MISTRAL_BASE = "https://api.mistral.ai/v1"
MODELS_URL = f"{MISTRAL_BASE}/models"
ADMIN_RATE_LIMIT_URL = f"{MISTRAL_BASE}/admin/rate-limit"
ADMIN_LIMITS_PAGE_URL = "https://admin.mistral.ai/plateforme/limits"
MISTRAL_PRICING_URL = "https://mistral.ai/pricing/"
PRICING_DOCS_URL = "https://docs.mistral.ai/inference/pricing"

API_KEY_ENV = "MISTRAL_API_KEY"
ADMIN_API_KEY_ENV = "MISTRAL_ADMIN_API_KEY"
# Lane keys for litellm-multi.yaml. Organization-scoped limits -> see module docstring.
LANE_ENVS = [f"MISTRAL_KEY_{i}" for i in range(1, 8)]

# Per-request token profiles used for the monthly-credit capacity estimate.
DEFAULT_PROFILES: dict[str, tuple[int, int]] = {
    "light_chat": (1000, 500),
    "normal_chat": (4000, 1000),
    "agentic_coding": (16000, 4000),
}
DEFAULT_MONTHLY_CREDIT_USD = 10.0
DEFAULT_DAYS = 30


now_utc = fs.now_utc


def today_iso() -> str:
    return dt.date.today().isoformat()


# ---------------------------------------------------------------------------
# Live refresh: model metadata
# ---------------------------------------------------------------------------
def fetch_models(api_key: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    payload = http.http_json(MODELS_URL, api_key=api_key)
    raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": payload}
    return payload.get("data", [])


def merge_models_refresh(data: dict[str, Any], api_models: list[dict[str, Any]]) -> int:
    """Merge GET /v1/models metadata onto the catalog, keyed by model id.

    Only the metadata fields the endpoint owns (available_to_key, aliases,
    archived, max_context_length, capabilities) are refreshed on existing
    records; curated rate_limits / budget_capacity_estimates / litellm blocks
    survive. Models absent from the live response are removed here — the live
    catalog is the only deletion authority (a failed account-limit scrape never
    removes models) — and recorded in diagnostics.removed_since_previous_refresh.
    The complete /v1/models response is preserved at top level in
    raw_source_responses.models.body, so no per-model raw objects are stored.
    """
    live: dict[str, dict[str, Any]] = {}
    for item in api_models:
        mid = item.get("id")
        if mid:
            live[mid] = item
    if not live:
        return 0
    merged: dict[str, dict[str, Any]] = {r["id"]: r for r in data.get("models", []) if r.get("id")}
    for mid, item in live.items():
        rec = merged.setdefault(mid, {})
        rec["id"] = mid
        rec["available_to_key"] = item.get("available_to_key")
        rec["aliases"] = item.get("aliases") or []
        rec["archived"] = bool(item.get("archived"))
        rec["max_context_length"] = item.get("max_context_length")
        rec["capabilities"] = item.get("capabilities") or {}
        rec["deprecation"] = item.get("deprecation")
        rec["deprecation_replacement_model"] = item.get(
            "deprecation_replacement_model"
        )
        rec["default_model_temperature"] = item.get(
            "default_model_temperature"
        )
        rec["billing_model_name"] = item.get(
            "billing_model_name"
        )
        rec["type"] = item.get("type")
    removed = sorted(set(merged) - set(live))
    for mid in removed:
        del merged[mid]
    data.setdefault("diagnostics", {})["removed_since_previous_refresh"] = removed
    data["models"] = [merged[mid] for mid in sorted(merged)]
    return len(merged)


def merge_admin_api_limits(data: dict[str, Any], api_key: str, raw: dict[str, Any]) -> str:
    """Org-level rate limit from /v1/admin/rate-limit; fills only null rps/tpm.

    Returns a human-readable summary string. Does NOT clobber per-model values
    that were curated from the admin Limits page copy.
    """
    payload = http.http_json(ADMIN_RATE_LIMIT_URL, api_key=api_key)
    raw["admin_rate_limit"] = {"url": ADMIN_RATE_LIMIT_URL, "fetched_at": now_utc(), "body": payload}
    org_rps = payload.get("rps")
    org_tpm = payload.get("tpm")
    filled = 0
    for rec in data.get("models", []):
        rl = rec.setdefault("rate_limits", {})
        changed = False
        if org_rps is not None and rl.get("rps") is None:
            rl["rps"] = float(org_rps)
            changed = True
        if org_tpm is not None and rl.get("tpm") is None:
            rl["tpm"] = int(org_tpm)
            changed = True
        if changed:
            rl.setdefault("rpm_equivalent", None)
            rl.setdefault("rpm_conservative_floor", None)
            rl["source"] = "mistral_admin_rate_limit_api"
            rl["observed_at"] = today_iso()
            rl["rpd"] = None
            rl["tokens_per_month"] = None
            filled += 1
    return f"org rps={org_rps!r} tpm={org_tpm!r}; filled gaps on {filled} records"


# ---------------------------------------------------------------------------
# Live refresh: pasted Admin -> Limits page copy (per-model numbers)
# ---------------------------------------------------------------------------
_NUMBER = r"[-+]?[\d][\d,]*\.?\d*"


def parse_admin_limits_text(text: str, model_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Best-effort per-model rps/tpm extraction from a pasted admin table.

    Rebuilt as a tabular heuristic (2026-08 — verify with ``--dry-parse FILE``).
    Lines are split on whitespace; the last big number is treated as TPM and the
    preceding finite number as RPS when both are present. Row lines are matched
    by containing a known model id.
    """
    out: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        hit = next((mid for mid in model_ids if mid in stripped), None)
        if not hit:
            continue
        toks = [t for t in re.findall(_NUMBER, stripped) if re.fullmatch(_NUMBER, t)]
        numbers: list[float] = []
        for t in toks:
            try:
                numbers.append(float(t.replace(",", "")))
            except ValueError:
                continue
        if not numbers:
            continue
        tpm: float | None = None
        rps: float | None = None
        if len(numbers) >= 2:
            tpm = max(numbers)
            rps = next((n for n in numbers if n < 100), None)
        elif numbers:
            cand = numbers[0]
            if cand >= 10000:
                tpm = cand
            else:
                rps = cand
        if tpm is not None or rps is not None:
            out.setdefault(hit, {})
            if rps is not None:
                out[hit]["rps"] = round(rps, 3)
            if tpm is not None:
                out[hit]["tpm"] = int(round(tpm))
    return out


def apply_admin_limits_text(data: dict[str, Any], text: str, source_label: str, now: str) -> int:
    found = parse_admin_limits_text(text, {r["id"] for r in data.get("models", [])})
    applied = 0
    for rec in data.get("models", []):
        row = found.get(rec["id"])
        if not row:
            continue
        rl = rec.setdefault("rate_limits", {})
        d = rl.copy()
        if "rps" in row:
            d["rps"] = float(row["rps"])
        if "tpm" in row:
            d["tpm"] = int(row["tpm"])
        d.setdefault("rpm_equivalent", None)
        d.setdefault("rpm_conservative_floor", None)
        d["rpd"] = None
        d["tokens_per_month"] = None
        d["source"] = source_label
        d["observed_at"] = today_iso()
        if d != rl:
            rl.update(d)
            applied += 1
    if found:
        data.setdefault("diagnostics", {})["parsed_admin_rows"] = len(found)
    if applied:
        data.setdefault("diagnostics", {})["admin_text_applied_at"] = now
    return applied


# ---------------------------------------------------------------------------
# Capacity estimates (from stored rps/tpm + preserved pricing)
# ---------------------------------------------------------------------------
def _capacity_estimate(
    rps: float | None,
    tpm: float | None,
    pin: float | None,
    pout: float | None,
    monthly_credit: float,
    days: int,
    profiles: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    if pin is None or pout is None:
        return {
            "status": "pricing_missing",
            "pricing": {"kind": "tokens", "input_per_m": None, "output_per_m": None, "source": None},
            "monthly_credit_usd": monthly_credit,
            "days_for_daily_average": days,
            "important_note": "requests_per_day is a sustainable average over the monthly credit window, not a hard daily reset quota.",
            "profiles": {},
        }
    out: dict[str, Any] = {}
    for name, (in_tok, out_tok) in profiles.items():
        cost = (in_tok * pin / 1e6) + (out_tok * pout / 1e6)
        monthly = int(monthly_credit // cost) if cost > 0 else None
        day = round(monthly / days, 2) if monthly is not None else None
        rps_ceiling = rps * 86400 if rps else None
        tpm_ceiling = (tpm / (in_tok + out_tok)) * 1440 if tpm else None
        ceilings = [c for c in (rps_ceiling, tpm_ceiling) if c is not None]
        ceiling = min(ceilings) if ceilings else None
        if day is not None and ceiling is not None:
            effective = min(ceiling, day)
            budget_primary = day < ceiling
        elif day is not None:
            effective = day
            budget_primary = True
        else:
            effective = ceiling
            budget_primary = False
        out[name] = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "estimated_cost_usd_per_request": round(cost, 6),
            "estimated_requests_per_month_from_credit": monthly,
            "sustainable_requests_per_day_average": day,
            "theoretical_throughput_ceiling_requests_per_day": ceiling,
            "effective_sustainable_daily_average": effective,
            "budget_is_primary_constraint": budget_primary,
        }
    return {
        "status": "estimated",
        "pricing": {"kind": "tokens", "input_per_m": pin, "output_per_m": pout, "source": None},
        "monthly_credit_usd": monthly_credit,
        "days_for_daily_average": days,
        "important_note": "requests_per_day is a sustainable average over the monthly credit window, not a hard daily reset quota.",
        "profiles": out,
    }


def _inputs_signature(rl: dict[str, Any], pin: float | None, pout: float | None, monthly: float, days: int) -> dict[str, Any]:
    return {
        "rps": rl.get("rps"),
        "tpm": rl.get("tpm"),
        "input_per_m": pin,
        "output_per_m": pout,
        "monthly_credit_usd": monthly,
        "normalized_days": days,
    }


def refresh_capacity(data: dict[str, Any]) -> int:
    """Recompute per-model budget_capacity_estimates; returns number changed.

    Idempotence is keyed on the set of inputs that produce the estimate
    (``computed_from`` inside each block). As long as rps/tpm/pricing/credit
    are unchanged, the curated block (including any hand-tuned derived values)
    is preserved verbatim, so a no-op invocation round-trips the JSON exactly.
    A fresh estimate is derived only for models that have no block yet
    (e.g. a newly observed model id).
    """
    capacity = data.setdefault(
        "capacity_estimation",
        {
            "monthly_credit_usd": DEFAULT_MONTHLY_CREDIT_USD,
            "normalized_days": DEFAULT_DAYS,
            "request_profiles": {k: {"input_tokens": v[0], "output_tokens": v[1]} for k, v in DEFAULT_PROFILES.items()},
            "profiles_note": "request_profiles are the chat/coding token mix used for the credit-based estimate.",
        },
    )
    monthly = float(capacity.get("monthly_credit_usd", DEFAULT_MONTHLY_CREDIT_USD))
    days = int(capacity.get("normalized_days", DEFAULT_DAYS))
    req_profiles = capacity.get("request_profiles", {})
    profiles = {}
    for name, cfg in req_profiles.items():
        try:
            profiles[name] = (int(cfg.get("input_tokens")), int(cfg.get("output_tokens")))
        except (TypeError, ValueError, AttributeError):
            continue
    if not profiles:
        profiles = dict(DEFAULT_PROFILES)

    changed = 0
    for rec in data.get("models", []):
        rl = rec.get("rate_limits") or {}
        old = rec.get("budget_capacity_estimates") or {}
        pricing = (old.get("pricing") or {}) if isinstance(old, dict) else {}
        old_profiles = set((old.get("profiles") or {}).keys()) if isinstance(old, dict) else set()
        CHAT = {"light_chat", "normal_chat", "agentic_coding"}
        # Embedding/audio/tts/throughput_only estimates were hand-built in v4
        # with modality pricing (per-minute/per-character) — never re-derive.
        if old_profiles and old_profiles != CHAT:
            continue
        pin = pricing.get("input_per_m")
        pout = pricing.get("output_per_m")
        sig = _inputs_signature(rl, pin, pout, monthly, days)
        if not old:
            new = _capacity_estimate(rl.get("rps"), rl.get("tpm"), pin, pout, monthly, days, profiles)
            if isinstance(pricing, dict) and (new.get("pricing") or {}).get("source") is None:
                new.setdefault("pricing", {})["source"] = pricing.get("source")
            new["computed_from"] = sig
            rec["budget_capacity_estimates"] = new
            changed += 1
            continue
        if old_profiles == CHAT and old.get("computed_from") != sig:
            old["computed_from"] = sig
            changed += 1
        continue
    return changed


# ---------------------------------------------------------------------------
# Static/converged blocks
# ---------------------------------------------------------------------------
def ensure_static_blocks(data: dict[str, Any]) -> None:
    data.setdefault("schema_version", "4.0")
    data.setdefault("verified_on", today_iso())
    data.setdefault("purpose", "Mistral Free-mode model inventory + organization-specific completion limits for LiteLLM")
    data.setdefault(
        "provider",
        {
            "name": "Mistral AI",
            "api_base": MISTRAL_BASE,
            "models_url": MODELS_URL,
            "admin_rate_limit_url": ADMIN_RATE_LIMIT_URL,
            "admin_limits_url": ADMIN_LIMITS_PAGE_URL,
            "pricing_url": PRICING_DOCS_URL,
            "api_key_env": API_KEY_ENV,
            "admin_api_key_env": ADMIN_API_KEY_ENV,
            "litellm_provider_prefix": "mistral/",
        },
    )
    data.setdefault(
        "account_budget",
        {
            "free_plan": {
                "plan": "Free",
                "included_api_credits_usd_per_month": DEFAULT_MONTHLY_CREDIT_USD,
                "source": MISTRAL_PRICING_URL,
                "confidence": "authoritative_public_pricing_page",
                "verified_on": today_iso(),
            },
            "subscription_snapshot": None,
            "semantics": {
                "included_credit_is_not_rpd": True,
                "shared_usage_note": "Mistral documents included monthly usage as shared across Studio, the API, and Vibe Code; usage consumes the allowance first.",
                "after_allowance_exhausted": "If pay-as-you-go is enabled, additional usage is billed per token. If it is disabled, access can stop until the next billing period.",
                "rpd": None,
            },
            "sources": [MISTRAL_PRICING_URL, "https://docs.mistral.ai/admin/billing-usage/subscriptions", "https://admin.mistral.ai/subscription"],
        },
    )
    ls = data.setdefault("limit_semantics", {})
    ls.setdefault("native_request_limit", "requests_per_second")
    ls.setdefault("token_limit", "tokens_per_minute")
    ls.setdefault("monthly_token_limit", "tokens_per_month_when_exposed")
    ls.setdefault("rpd", None)
    ls.setdefault(
        "rpm_note",
        "rpm_equivalent = RPS*60 is informational. Mistral enforces RPS independently, so a minute limiter alone can still burst into 429s.",
    )
    ls.setdefault("scope", "organization")
    ls.setdefault("throughput", {"rpm": None, "rps": "organization", "tpm": "organization"})
    ls.setdefault(
        "hard_usage_windows",
        {
            "rpd": None,
            "requests_per_month": None,
            "reset": {
                "type": "monthly_billing_period",
                "timezone": None,
                "next_reset_at": None,
                "rule": "The included monthly credit refreshes on the next billing period; RPS/TPM are continuously enforced, not window-reset.",
            },
        },
    )
    ls.setdefault(
        "credit_allowance",
        {"usd": DEFAULT_MONTHLY_CREDIT_USD, "window": "per_month", "reset_policy": "included usage lasts until the next billing period"},
    )
    ls.setdefault("capacity_estimates", "per-model budget_capacity_estimates (light_chat/normal_chat/agentic_coding)")
    ls.setdefault(
        "notes",
        [
            "Rate limits are scoped to the Mistral organization, not the API key.",
            "MISTRAL_KEY_1..7 lanes do not multiply RPS/TPM unless each key belongs to a separate organization.",
        ],
    )
    data.setdefault(
        "source_priority",
        [
            "Mistral Enterprise /v1/admin/rate-limit when an Admin API key exists",
            "Signed-in Mistral Admin API -> Limits page (network JSON, DOM fallback)",
            "Copied Mistral Admin Limits text",
            "Previous observed limits",
            "GET /v1/models for availability/capabilities/context",
        ],
    )
    data.setdefault("source_snapshots", {})
    data.setdefault("diagnostics", {})
    data.setdefault("counts", {})


def recompute_counts(data: dict[str, Any]) -> None:
    models = data.get("models", [])
    counts = data.setdefault("counts", {})
    counts["models_available_to_key"] = len(models)
    counts["models_with_tpm"] = sum(1 for m in models if (m.get("rate_limits") or {}).get("tpm") is not None)
    counts["models_with_rps"] = sum(1 for m in models if (m.get("rate_limits") or {}).get("rps") is not None)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description="Update Mistral free-mode reference JSON (schema 4.0).")
    p.add_argument("--json", type=Path, default=DEFAULT_JSON, help="JSON to update")
    p.add_argument("--with-models", action="store_true", help="Refresh model metadata from GET /v1/models (requires %s). Now the default; kept for explicit use." % API_KEY_ENV)
    p.add_argument("--no-models", action="store_true", help="Skip GET /v1/models and rebuild from the existing catalog only (no %s, no network)" % API_KEY_ENV)
    p.add_argument("--with-admin-text", type=Path, help="Pasted Mistral Admin -> Limits page text file")
    p.add_argument("--with-admin-api", action="store_true", help="Org-level limits from /v1/admin/rate-limit (needs %s)" % ADMIN_API_KEY_ENV)
    p.add_argument("--dry-parse", type=Path, help="Print what the admin-text parser would extract, without writing files")
    args = p.parse_args()

    if args.dry_parse:
        text = args.dry_parse.read_text(encoding="utf-8")
        if args.json.exists():
            known = {r["id"] for r in json.loads(args.json.read_text(encoding="utf-8")).get("models", [])}
        else:
            known = set()
        found = parse_admin_limits_text(text, known)
        print(json.dumps(found, indent=2, sort_keys=True))
        return 0

    data = json.loads(args.json.read_text(encoding="utf-8")) if args.json.exists() else {}
    raw_source_responses = dict(data.get("raw_source_responses") or {})

    ensure_static_blocks(data)
    data["models"] = sorted(data.get("models", []), key=lambda r: r.get("id", ""))

    refreshed = False

    if not args.no_models:
        api_key = os.getenv(API_KEY_ENV)
        if not api_key:
            print(f"{API_KEY_ENV} is not set; skipping live /v1/models refresh.", file=sys.stderr)
        else:
            count = merge_models_refresh(data, fetch_models(api_key, raw_source_responses))
            data.setdefault("diagnostics", {})["last_models_api_count"] = count
            refreshed = True

    if args.with_admin_text:
        text = args.with_admin_text.read_text(encoding="utf-8")
        label = f"user_copied_mistral_admin_limits_{today_iso()}"
        applied = apply_admin_limits_text(data, text, label, now_utc())
        print(f"Admin-limits text: applied to {applied} records.")
        refreshed = True

    if args.with_admin_api:
        admin_key = os.getenv(ADMIN_API_KEY_ENV)
        if not admin_key:
            print(f"{ADMIN_API_KEY_ENV} is not set; skipping --with-admin-api.", file=sys.stderr)
        else:
            summary = merge_admin_api_limits(data, admin_key, raw_source_responses)
            print(f"Admin API: {summary}")
            refreshed = True

    for rec in data["models"]:
        rec.setdefault(
            "litellm",
            {"provider": "mistral", "model": f"mistral/{rec.get('id')}", "api_key_env": API_KEY_ENV},
        )
        m = rec
        rec["route_contract"] = route_contract(protocol="openai_chat", json_object=capability("documented", wire="response_format.json_object", enforcement="json_syntax", source="https://docs.mistral.ai/api/"), json_schema=capability("documented" if any(x in (m.get("supported_parameters") or []) for x in ("structured_outputs", "response_format", "json_schema")) else "unsupported", wire="response_format.json_schema", enforcement="best_effort", source="https://docs.mistral.ai/api/"), tools=capability("documented", source="https://docs.mistral.ai/api/"))

    capacity_changes = refresh_capacity(data)
    recompute_counts(data)

    changed = refreshed or capacity_changes > 0
    if changed:
        data["last_refresh_utc"] = now_utc()
    data["raw_source_responses"] = raw_source_responses

    if not changed:
        print("No changes (round-trip preserved); JSON not rewritten.")
        return 0

    args.json.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Updated: {args.json}")
    if capacity_changes:
        print(f"Capacity estimates recomputed: {capacity_changes} records changed.")
    if refreshed:
        print("Live refresh applied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())