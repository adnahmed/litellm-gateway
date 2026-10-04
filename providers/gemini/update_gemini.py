#!/usr/bin/env python3
"""
Refresh Gemini model metadata and project-specific rate limits.

VERSION: 3.0-cloudquotas

Sources used:
  * Gemini Models API (API key):
      GET https://generativelanguage.googleapis.com/v1beta/models
  * Google Cloud Quotas API (OAuth/IAM):
      GET https://cloudquotas.googleapis.com/v1/projects/{PROJECT_NUMBER}/locations/global/services/generativelanguage.googleapis.com/quotaInfos
  * Optional captured Gemini 429 QuotaFailure JSON payloads.

Authentication:
  GEMINI_API_KEY / GOOGLE_API_KEY
      Used only for the Gemini Models API.

  Cloud Quotas API
      Requires an OAuth2 access token with Cloud Platform access and permission
      to view quotas. The script looks for a token in this order:
        1. --access-token
        2. GOOGLE_OAUTH_ACCESS_TOKEN / GOOGLE_ACCESS_TOKEN
        3. `gcloud auth application-default print-access-token`
        4. `gcloud auth print-access-token`

Typical usage:
  export GEMINI_API_KEY='...'
  gcloud auth application-default login

  python update_gemini.py --project my-gcp-project

  # Or provide the project number directly:
  python update_gemini.py --project-number 123456789012

  # Force Cloud Quotas refresh (fails instead of silently skipping if auth/project
  # information is missing):
  python update_gemini.py --cloud-quotas --project my-gcp-project

  # Print LiteLLM model_list after refreshing:
  python update_gemini.py --project my-gcp-project --print-litellm

  # Resolve Free-tier usability from a captured official classification when no
  # OAuth project is used (per-model rpm/rpd/tpm/tpd or free_tier: false):
  python update_gemini.py --official-classification official_free_tier.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, parse  # noqa: E402

now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json
walk = parse.walk

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "gemini_free_tier_limits.json"
DEFAULT_OFFICIAL_CLASSIFICATION = HERE / "gemini_official_classification.json"
MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
CLOUD_QUOTAS_SERVICE = "generativelanguage.googleapis.com"
CLOUD_QUOTAS_URL_TEMPLATE = (
    "https://cloudquotas.googleapis.com/v1/projects/{project_number}/locations/global/"
    "services/generativelanguage.googleapis.com/quotaInfos"
)

# Gemini quota IDs currently seen in Google quota errors / quota metadata.
# The suffix determines the tier. The updater defaults to FreeTier only.
QUOTA_ID_BASE_TO_FIELD = {
    "GenerateRequestsPerMinutePerProjectPerModel": "rpm",
    "GenerateRequestsPerDayPerProjectPerModel": "rpd",
    "GenerateContentInputTokensPerModelPerMinute": "tpm",
    "GenerateContentInputTokensPerModelPerDay": "tpd",
}

# Kept for direct 429 parsing where the exact complete IDs are useful.
QUOTA_ID_TO_FIELD = {
    "GenerateRequestsPerMinutePerProjectPerModel-FreeTier": "rpm",
    "GenerateRequestsPerDayPerProjectPerModel-FreeTier": "rpd",
    "GenerateContentInputTokensPerModelPerMinute-FreeTier": "tpm",
    "GenerateContentInputTokensPerModelPerDay-FreeTier": "tpd",
}

OFFICIAL_CLASSIFICATION_FIELDS = ("rpm", "rpd", "tpm", "tpd")


def http_json(
    url: str,
    *,
    api_key: str | None = None,
    bearer_token: str | None = None,
    quota_project: str | None = None,
) -> dict[str, Any]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "gemini-limit-refresh/3.0-cloudquotas",
    }
    if api_key:
        headers["x-goog-api-key"] = api_key
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    if quota_project:
        # Helpful when user credentials need an explicit quota/billing project.
        headers["x-goog-user-project"] = quota_project

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        hint = ""
        if "cloudquotas.googleapis.com" in url and e.code in (401, 403):
            hint = (
                "\nCloud Quotas requires OAuth/IAM (an API key is not sufficient). "
                "Ensure cloudquotas.googleapis.com is enabled and the authenticated "
                "principal has cloudquotas.quotas.get on the project."
            )
        raise RuntimeError(f"HTTP {e.code} from {url}: {body[:2000]}{hint}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Network error requesting {url}: {e}") from e


def run_text(cmd: list[str]) -> str | None:
    try:
        cp = subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = cp.stdout.strip()
    return value or None


def get_access_token(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit.strip()

    for env_name in ("GOOGLE_OAUTH_ACCESS_TOKEN", "GOOGLE_ACCESS_TOKEN"):
        value = os.getenv(env_name)
        if value:
            return value.strip()

    if shutil.which("gcloud"):
        for cmd in (
            ["gcloud", "auth", "application-default", "print-access-token"],
            ["gcloud", "auth", "print-access-token"],
        ):
            value = run_text(cmd)
            if value:
                return value

    return None


def gcloud_default_project() -> str | None:
    """Read the gcloud default project so Cloud Quotas runs whenever a project is
    discoverable, not only when one is passed explicitly."""
    if not shutil.which("gcloud"):
        return None
    value = run_text(["gcloud", "config", "get-value", "project"])
    if value and value != "(unset)":
        return value
    return None


def resolve_project_number(project: str | None, project_number: str | None) -> str | None:
    """Resolve a Google Cloud project ID to its numeric project number."""
    if project_number:
        value = str(project_number).strip()
        if not value.isdigit():
            raise ValueError("--project-number must be numeric")
        return value

    if not project:
        project = (
            os.getenv("GOOGLE_CLOUD_PROJECT")
            or os.getenv("GCLOUD_PROJECT")
            or os.getenv("GCP_PROJECT")
        )

    if not project:
        return None

    project = project.strip()
    if project.isdigit():
        return project

    if not shutil.which("gcloud"):
        raise RuntimeError(
            f"Project {project!r} is an ID, but gcloud is unavailable to resolve its "
            "project number. Pass --project-number directly."
        )

    value = run_text(
        ["gcloud", "projects", "describe", project, "--format=value(projectNumber)"]
    )
    if not value or not value.isdigit():
        raise RuntimeError(
            f"Could not resolve project ID {project!r} to a project number. "
            "Pass --project-number explicitly."
        )
    return value


def fetch_all_models(api_key: str, raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return {model_id: selected official metadata} from Gemini /v1beta/models."""
    out: dict[str, dict[str, Any]] = {}
    page_token: str | None = None
    raw_pages: list[dict[str, Any]] = []

    while True:
        params = {"pageSize": "1000"}
        if page_token:
            params["pageToken"] = page_token
        payload = http_json(MODELS_URL + "?" + urllib.parse.urlencode(params), api_key=api_key)
        raw_pages.append(payload)

        for model in payload.get("models", []):
            name = model.get("name", "")
            model_id = name.removeprefix("models/")
            if not model_id:
                continue

            methods = model.get("supportedGenerationMethods") or model.get("supportedActions") or []
            out[model_id] = {
                "name": name,
                "base_model_id": model.get("baseModelId"),
                "version": model.get("version"),
                "display_name": model.get("displayName"),
                "description": model.get("description"),
                "input_token_limit": model.get("inputTokenLimit"),
                "output_token_limit": model.get("outputTokenLimit"),
                "supported_generation_methods": methods,
                "temperature": model.get("temperature"),
                "max_temperature": model.get("maxTemperature"),
                "top_p": model.get("topP"),
                "top_k": model.get("topK"),
                "stop_sequences": model.get("stopSequences"),
                "thinking": model.get("thinking"),
                "thinking_config": model.get("thinkingConfig"),
                "supported_generation_method_details": [
                    m for m in methods if isinstance(m, dict)
                ],
            }

        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    raw["models"] = {"url": MODELS_URL, "fetched_at": now_utc(), "body": raw_pages}
    return dict(sorted(out.items()))


def fetch_cloud_quota_infos(
    project_number: str,
    access_token: str,
    *,
    quota_project: str | None = None,
    raw: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fetch every QuotaInfo from the exact Google Cloud Quotas endpoint."""
    base_url = CLOUD_QUOTAS_URL_TEMPLATE.format(project_number=project_number)
    all_infos: list[dict[str, Any]] = []
    page_token: str | None = None
    raw_pages: list[dict[str, Any]] = []

    while True:
        params = {"pageSize": "1000"}
        if page_token:
            params["pageToken"] = page_token
        url = base_url + "?" + urllib.parse.urlencode(params)
        payload = http_json(
            url,
            bearer_token=access_token,
            quota_project=quota_project,
        )
        raw_pages.append(payload)
        infos = payload.get("quotaInfos", []) or []
        all_infos.extend(i for i in infos if isinstance(i, dict))
        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    if raw is not None:
        raw["cloud_quotas"] = {"url": base_url, "fetched_at": now_utc(), "body": raw_pages}
    return all_infos


def normalize_tier_name(value: str) -> str:
    v = value.strip().lower().replace("_", "-")
    aliases = {
        "free": "FreeTier",
        "free-tier": "FreeTier",
        "freetier": "FreeTier",
        "tier1": "Tier1",
        "tier-1": "Tier1",
        "1": "Tier1",
        "all": "all",
    }
    return aliases.get(v, value)


def quota_field_for_id(quota_id: str, wanted_tier: str = "FreeTier") -> str | None:
    """Map a Gemini QuotaInfo quotaId to rpm/tpm/rpd/tpd."""
    if wanted_tier != "all" and not quota_id.endswith("-" + wanted_tier):
        return None

    base = quota_id
    if "-" in quota_id:
        base = quota_id.rsplit("-", 1)[0]

    if base in QUOTA_ID_BASE_TO_FIELD:
        return QUOTA_ID_BASE_TO_FIELD[base]

    # Forward-compatible fallbacks for small quota-ID naming changes.
    q = quota_id.lower()
    if "request" in q and "perminute" in q and "permodel" in q:
        return "rpm"
    if "request" in q and "perday" in q and "permodel" in q:
        return "rpd"
    if "token" in q and "perminute" in q and "permodel" in q:
        return "tpm"
    if "token" in q and "perday" in q and "permodel" in q:
        return "tpd"
    return None


def coerce_quota_value(details: Any) -> int | float | None:
    """Accept both details.quotaValue and older/display details.value shapes."""
    if not isinstance(details, dict):
        return None
    raw = details.get("quotaValue", details.get("value"))
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return raw
    if isinstance(raw, str):
        try:
            f = float(raw)
            return int(f) if f.is_integer() else f
        except ValueError:
            return None
    return None


def coerce_scalar_number(value: Any) -> int | float | None:
    """Accept a raw numeric (or numeric string) quota value."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def iter_quota_dimension_values(info: dict[str, Any]) -> Iterable[tuple[dict[str, str], int | float]]:
    """Yield (dimensions, effective quota value) from a QuotaInfo resource."""
    dimensions_info = info.get("dimensionsInfos") or info.get("dimensionsInfo") or []
    if isinstance(dimensions_info, list) and dimensions_info:
        for item in dimensions_info:
            if not isinstance(item, dict):
                continue
            dims = item.get("dimensions") or {}
            if not isinstance(dims, dict):
                dims = {}
            value = coerce_quota_value(item.get("details"))
            if value is not None:
                yield ({str(k): str(v) for k, v in dims.items()}, value)
        return

    # Defensive fallback in case Google returns a scalar/default detail without
    # dimensionsInfo for a quota.
    value = coerce_quota_value(info.get("details"))
    if value is not None:
        yield ({}, value)


def iter_quota_dimensions(info: dict[str, Any]) -> Iterable[dict[str, str]]:
    """Yield the dimension maps of a QuotaInfo resource, independent of values."""
    dimensions_info = info.get("dimensionsInfos") or info.get("dimensionsInfo") or []
    if not isinstance(dimensions_info, list):
        return
    for item in dimensions_info:
        if not isinstance(item, dict):
            continue
        dims = item.get("dimensions")
        if isinstance(dims, dict):
            yield {str(k): str(v) for k, v in dims.items()}


def quota_tier_suffix(quota_id: str) -> str:
    """Return the trailing tier segment of a quotaId (FreeTier/Tier1/...) or 'default'."""
    if quota_id.endswith("-FreeTier"):
        return "FreeTier"
    if "-" in quota_id:
        return quota_id.rsplit("-", 1)[-1]
    return "default"


def collect_model_tiers(infos: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Map every quota `model` dimension back to a model ID and the quota tiers it
    appears under, scanning the COMPLETE quotaInfos payload (all tiers)."""
    footprint: dict[str, set[str]] = {}
    for info in infos:
        quota_id = str(info.get("quotaId") or "")
        tier = quota_tier_suffix(quota_id)
        for dims in iter_quota_dimensions(info):
            model = dims.get("model")
            if model:
                footprint.setdefault(model, set()).add(tier)
    return footprint


def merge_cloud_quota_infos(
    data: dict[str, Any],
    infos: list[dict[str, Any]],
    *,
    project_number: str,
    tier: str = "FreeTier",
) -> tuple[int, list[dict[str, Any]]]:
    """Merge per-model Gemini rate limits from Cloud Quotas into the JSON."""
    updated = 0
    raw_relevant: list[dict[str, Any]] = []

    for info in infos:
        quota_id = str(info.get("quotaId") or "")
        field = quota_field_for_id(quota_id, tier)
        if not field:
            continue

        raw_relevant.append(info)
        for dims, value in iter_quota_dimension_values(info):
            # Gemini's per-model quotas expose model as a quota dimension.
            model = dims.get("model")
            if not model:
                continue

            # Keep global entries; ignore any future non-global location-specific
            # value here rather than accidentally treating it as the global limit.
            location = dims.get("location")
            if location and location != "global":
                continue

            entry = data.setdefault("limits", {}).setdefault(model, {})
            entry[field] = value
            entry["provenance"] = "google_cloud_quotas_api"
            entry["confidence"] = "authoritative_project_quota"
            entry["quota_tier"] = tier
            entry["cloud_quota_project_number"] = project_number
            entry["last_cloud_quota_refresh"] = now_utc()
            entry.setdefault("cloud_quota_ids", {})[field] = quota_id
            updated += 1

    data["last_cloud_quotas_refresh"] = now_utc()
    data["cloud_quotas_project_number"] = project_number
    data["cloud_quotas_tier"] = tier
    return updated, raw_relevant


def merge_official_classification(
    data: dict[str, Any],
    classification: dict[str, Any],
    source_label: str,
) -> int:
    """Merge a captured official Free-tier classification into the limits map.

    Each model entry maps to per-field numbers (rpm/rpd/tpm/tpd) or an explicit
    `free_tier: false`; billing-only entries are skipped here and are resolved by
    the caller's billing set instead.
    """
    models = classification.get("models") or {}
    if not isinstance(models, dict):
        raise ValueError(
            "official classification file must be an object with a 'models' map"
        )
    source = classification.get("source") or source_label
    captured_at = classification.get("captured_at") or now_utc()
    updated = 0
    for model_id, fields in models.items():
        if not isinstance(fields, dict) or fields.get("free_tier") is False:
            continue
        entry = data.setdefault("limits", {}).setdefault(model_id, {})
        # Numeric values from official sources are the most trusted. A live
        # Cloud Quotas entry is authoritative and keeps precedence; the official
        # pricing classification only fills in models the project quota did not
        # cover, and overrides non-official values (e.g. observed 429s).
        if entry.get("provenance") in ("google_cloud_quotas_api", "official_classification"):
            continue
        for field in OFFICIAL_CLASSIFICATION_FIELDS:
            value = coerce_scalar_number(fields.get(field))
            if value is not None:
                entry[field] = value
        entry["provenance"] = "official_classification"
        entry["confidence"] = "official"
        entry["official_classification_source"] = source
        entry["official_classification_at"] = captured_at
        updated += 1
    if updated:
        data["last_official_classification_refresh"] = now_utc()
        data["official_classification_source"] = source
    return updated


def is_free_tier_candidate(model_id: str, meta: Any) -> bool:
    if not isinstance(meta, dict):
        return False
    methods = meta.get("supported_generation_methods") or meta.get("supportedActions") or []
    if not ("generateContent" in methods or "bidiGenerateContent" in methods):
        return False
    # Non-chat generation families: they expose generateContent but produce
    # audio/music (lyria), images (imagen) or video (veo), not chat completion.
    for prefix in ("lyria", "imagen", "veo"):
        if model_id.startswith(prefix):
            return False
    return True


def build_resolution_sets(
    model_tiers: dict[str, set[str]],
    official_free: set[str],
    official_billing: set[str],
    observed_429: set[str],
) -> tuple[set[str], set[str]]:
    """Return (resolved_free, resolved_billing_only) model sets.

    Free resolution comes from FreeTier quota dimensions, an official Free-tier
    classification, or an observed 429 quota failure. A model seen only under paid
    quota dimensions or marked billing-only is resolved as billing-only.
    """
    free: set[str] = set(official_free) | set(observed_429)
    billing_only: set[str] = set(official_billing)
    for model, tiers in (model_tiers or {}).items():
        if "FreeTier" in tiers or model in free:
            free.add(model)
        else:
            billing_only.add(model)
    return free, billing_only


def extract_quota_violations(payload: Any) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for d in walk(payload):
        if isinstance(d, dict) and d.get("@type") == "type.googleapis.com/google.rpc.QuotaFailure":
            for v in d.get("violations", []) or []:
                if isinstance(v, dict):
                    violations.append(v)
    return violations


def merge_quota_error(data: dict[str, Any], error_payload: Any, source_name: str) -> int:
    updated = 0
    for v in extract_quota_violations(error_payload):
        quota_id = v.get("quotaId")
        field = QUOTA_ID_TO_FIELD.get(quota_id)
        dims = v.get("quotaDimensions") or {}
        model = dims.get("model") if isinstance(dims, dict) else None
        raw_value = v.get("quotaValue")

        if not (field and model and raw_value is not None):
            continue

        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            continue

        entry = data.setdefault("limits", {}).setdefault(model, {})
        entry[field] = value
        entry["provenance"] = "observed_from_own_429_quota_failure"
        entry["confidence"] = "high"
        entry["last_observed_at"] = now_utc()
        entry["last_observed_quota_id"] = quota_id
        entry["last_observed_source"] = source_name
        updated += 1

    if updated:
        data["last_quota_observation"] = now_utc()
    return updated


def ensure_source_metadata(data: dict[str, Any]) -> None:
    sources = data.setdefault("source_of_truth", {})
    sources["cloud_quotas_endpoint_template"] = CLOUD_QUOTAS_URL_TEMPLATE
    sources["cloud_quotas_service"] = CLOUD_QUOTAS_SERVICE
    sources.setdefault("active_limits_ui", "https://aistudio.google.com/rate-limit")
    sources.setdefault("models_docs", "https://ai.google.dev/api/models")
    sources.setdefault("models_endpoint", MODELS_URL)
    sources.setdefault("rate_limits_docs", "https://ai.google.dev/gemini-api/docs/rate-limits")

    # Gemini quotas are always per-project (never per API key) and RPD resets at
    # midnight Pacific; encode the invariants so later JSON edits cannot drift.
    data.setdefault("rate_limit_scope", "per_project")
    data.setdefault("rpd_reset", "midnight Pacific Time")

    # Canonical limit-window semantics (shared schema across all providers in
    # docs/providers). Per-model numeric values live in the `limits` map;
    # this block only classifies WHAT kind of limit each one is.
    data.setdefault(
        "limit_semantics",
        {
            "throughput": {"rpm": "per_model", "rps": None, "tpm": "per_model"},
            "hard_usage_windows": {
                "rpd": "per_model",
                "requests_per_month": None,
                "reset": {
                    "type": "hard_daily",
                    "timezone": "America/Los_Angeles",
                    "next_reset_at": None,
                    "rule": "Every RPD quota resets at midnight Pacific Time.",
                },
            },
            "credit_allowance": {"usd": None, "window": None, "reset_policy": None},
            "capacity_estimates": None,
            "notes": [
                "RPM/TPM are per-model, per-project; see the limits map.",
                "RPD is a hard daily quota that resets at midnight Pacific Time (America/Los_Angeles).",
                "No included monthly credit allowance on the free tier (usage is free-model-quota bound).",
            ],
        },
    )


def print_litellm(data: dict[str, Any]) -> None:
    print("model_list:")
    for model, lim in sorted(data.get("limits", {}).items()):
        rpm = lim.get("rpm")
        tpm = lim.get("tpm")
        if rpm is None and tpm is None:
            continue
        print(f"  - model_name: {model}")
        print("    litellm_params:")
        print(f"      model: gemini/{model}")
        print("      api_key: os.environ/GEMINI_API_KEY")
        if rpm is not None:
            print(f"      rpm: {int(rpm)}")
        if tpm is not None:
            print(f"      tpm: {int(tpm)}")
        if lim.get("rpd") is not None:
            print(f"    # Google RPD (not a normal LiteLLM deployment setting): {int(lim['rpd'])}")
        if lim.get("tpd") is not None:
            print(f"    # Google TPD: {int(lim['tpd'])}")
        if lim.get("confidence"):
            print(f"    # limit confidence: {lim['confidence']} ({lim.get('provenance', 'unknown')})")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=Path, default=DEFAULT_JSON, help="Limits JSON to update")
    p.add_argument("--project", help="Google Cloud project ID or number; enables Cloud Quotas refresh")
    p.add_argument("--project-number", help="Google Cloud numeric project number; enables Cloud Quotas refresh")
    p.add_argument(
        "--cloud-quotas",
        action="store_true",
        help="Force Cloud Quotas refresh; error if project/auth is unavailable",
    )
    p.add_argument(
        "--no-cloud-quotas",
        action="store_true",
        help="Disable Cloud Quotas refresh even when --project/--project-number is supplied",
    )
    p.add_argument(
        "--access-token",
        help="OAuth access token for cloudquotas.googleapis.com; normally auto-read from gcloud",
    )
    p.add_argument(
        "--quota-project",
        help="Optional x-goog-user-project for OAuth user credentials / quota billing",
    )
    p.add_argument(
        "--quota-tier",
        default="free",
        help="Quota tier to import (default: free; accepts free, Tier1, all)",
    )
    p.add_argument(
        "--dump-cloud-quotas",
        type=Path,
        help="Write the raw Cloud Quotas API response items to this JSON file",
    )
    p.add_argument(
        "--quota-error",
        type=Path,
        action="append",
        default=[],
        help="Captured Gemini HTTP 429 JSON body; may be passed multiple times",
    )
    p.add_argument("--no-model-refresh", action="store_true", help="Do not call Gemini /v1beta/models")
    p.add_argument(
        "--official-classification",
        type=Path,
        default=DEFAULT_OFFICIAL_CLASSIFICATION,
        help=(
            "Captured official Free-tier classification JSON ({source, captured_at, "
            "models: {model_id: {rpm, rpd, tpm, tpd} | {free_tier: false}}}); "
            "defaults to the sibling gemini_official_classification.json; "
            "a missing or empty file is skipped. "
            "Free-tier usability is resolved from Cloud Quotas data and this file only"
        ),
    )
    p.add_argument("--print-litellm", action="store_true", help="Print a LiteLLM model_list YAML fragment")
    args = p.parse_args()

    if args.cloud_quotas and args.no_cloud_quotas:
        p.error("--cloud-quotas and --no-cloud-quotas are mutually exclusive")

    data = load_json(args.json)
    raw_source_responses = dict(data.get("raw_source_responses") or {})
    ensure_source_metadata(data)

    catalog_refreshed = False
    if not args.no_model_refresh:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set; skipping /models refresh.", file=sys.stderr)
        else:
            models = fetch_all_models(api_key, raw_source_responses)
            data["available_models"] = models
            data["last_models_refresh"] = now_utc()
            catalog_refreshed = True

    project_hint = args.project or args.project_number
    if not args.no_cloud_quotas:
        project_hint = (
            project_hint
            or os.getenv("GOOGLE_CLOUD_PROJECT")
            or os.getenv("GCLOUD_PROJECT")
            or os.getenv("GCP_PROJECT")
            or gcloud_default_project()
        )
    should_cloud_quotas = not args.no_cloud_quotas and bool(args.cloud_quotas or project_hint)
    cloud_updates = 0
    model_tiers: dict[str, set[str]] = {}
    cloud_free_count: int | None = None

    if should_cloud_quotas:
        try:
            project_number = resolve_project_number(args.project, args.project_number)
            if not project_number:
                raise RuntimeError(
                    "Cloud Quotas refresh needs --project or --project-number "
                    "(or GOOGLE_CLOUD_PROJECT/GCLOUD_PROJECT/GCP_PROJECT)."
                )
            access_token = get_access_token(args.access_token)
            if not access_token:
                raise RuntimeError(
                    "No OAuth access token available for Cloud Quotas. Run "
                    "`gcloud auth application-default login`, set GOOGLE_OAUTH_ACCESS_TOKEN, "
                    "or pass --access-token. The Gemini API key cannot authenticate this API."
                )

            infos = fetch_cloud_quota_infos(
                project_number,
                access_token,
                quota_project=args.quota_project,
                raw=raw_source_responses,
            )
            tier = normalize_tier_name(args.quota_tier)
            cloud_updates, relevant_infos = merge_cloud_quota_infos(
                data,
                infos,
                project_number=project_number,
                tier=tier,
            )
            model_tiers = collect_model_tiers(infos)
            data["cloud_quotas_free_tier_models"] = sorted(
                model for model, tiers in model_tiers.items() if "FreeTier" in tiers
            )
            data["cloud_quotas_billing_only_models"] = sorted(
                model for model, tiers in model_tiers.items() if "FreeTier" not in tiers
            )
            cloud_free_count = len(data["cloud_quotas_free_tier_models"])

            if args.dump_cloud_quotas:
                with args.dump_cloud_quotas.open("w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "endpoint": CLOUD_QUOTAS_URL_TEMPLATE.format(project_number=project_number),
                            "project_number": project_number,
                            "tier": tier,
                            "quotaInfos": infos,
                        },
                        f,
                        indent=2,
                    )
                    f.write("\n")
        except Exception as exc:
            if args.cloud_quotas:
                raise
            print(f"Cloud Quotas refresh skipped/failed: {exc}", file=sys.stderr)

    total_429_updates = 0
    for error_path in args.quota_error:
        with error_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        total_429_updates += merge_quota_error(data, payload, error_path.name)

    official_updates = 0
    official_classification: dict[str, Any] | None = None
    if args.official_classification:
        official_classification = load_json(args.official_classification)
        raw_source_responses["official_classification"] = official_classification
        official_updates = merge_official_classification(
            data, official_classification, args.official_classification.name
        )

    observed_429_models = {
        model
        for model, entry in data.get("limits", {}).items()
        if entry.get("provenance") == "observed_from_own_429_quota_failure"
    }
    live_classification_run = (
        not args.no_model_refresh
        or should_cloud_quotas
        or bool(args.official_classification)
    )
    if live_classification_run:
        official_free: set[str] = set()
        official_billing: set[str] = set()
        for model_id, fields in (official_classification or {}).get("models", {}).items():
            if isinstance(fields, dict) and fields.get("free_tier") is False:
                official_billing.add(model_id)
            else:
                official_free.add(model_id)
        free, billing_only = build_resolution_sets(
            model_tiers, official_free, official_billing, observed_429_models
        )
        catalog = data.get("available_models") or {}
        stale = []
        for model_id, entry in list(data.get("limits", {}).items()):
            if entry.get("confidence") == "unknown" or entry.get("provenance") == "unknown_pending_cloud_quotas":
                stale.append(model_id)
                continue
            # Known model removed from the live catalog: drop its limits.
            if catalog_refreshed and model_id not in catalog:
                stale.append(model_id)
                continue
            if model_id in billing_only:
                stale.append(model_id)
                continue
            if is_free_tier_candidate(
                model_id, catalog.get(model_id, {})
            ) and model_id not in free:
                stale.append(model_id)
        for model_id in stale:
            data["limits"].pop(model_id)

    data["tool_history_caveat"] = {
        "known_issue": "Gemini can return empty STOP responses when tool results appear in the conversation history without corresponding tool_call entries, or when tool-call ID history is inconsistent.",
        "mitigation": "Always pair tool_call assistant messages with matching tool role results; do not inject tool results without a preceding tool_call from the same model.",
        "source": "https://ai.google.dev/gemini-api/docs/function-calling",
    }
    data["sampling_defaults"] = {
        model_id: {
            "temperature": meta.get("temperature"),
            "top_p": meta.get("topP"),
            "top_k": meta.get("topK"),
            "max_temperature": meta.get("maxTemperature"),
        }
        for model_id, meta in (data.get("available_models") or {}).items()
        if isinstance(meta, dict) and meta.get("temperature") is not None
    }
    data["thinking_models"] = [
        model_id
        for model_id, meta in (data.get("available_models") or {}).items()
        if isinstance(meta, dict) and meta.get("thinking") is True
    ]
    data["raw_source_responses"] = raw_source_responses
    save_json(args.json, data)

    print(f"Updated: {args.json}")
    if cloud_free_count is not None:
        print(f"Cloud Quotas free-tier models: {cloud_free_count}")
    if should_cloud_quotas:
        print(f"Cloud Quotas fields merged: {cloud_updates}")
    if args.official_classification:
        print(f"Official classification models merged: {official_updates}")
    if args.quota_error:
        print(f"Quota fields learned from 429 payload(s): {total_429_updates}")
    if args.print_litellm:
        print()
        print_litellm(data)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())