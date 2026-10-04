#!/usr/bin/env python3
"""Refresh NVIDIA Build / hosted NIM metadata for LiteLLM using strongest available sources.

Source priority used by this updater:
  1. Authenticated NVIDIA hosted API: GET https://integrate.api.nvidia.com/v1/models
     - authoritative for model IDs currently exposed to your API key.
  2. Official NVIDIA API reference pages on https://docs.api.nvidia.com/nim/reference/
     - authoritative for published model specs and request schema (context window,
       modalities, max_tokens, tools/reasoning fields when documented).
  3. Signed-in NVIDIA Build UI / public catalog
     - best available source for Free Endpoint / Downloadable flags and your
       account-visible RPM snapshot. NVIDIA states hosted trial rate limits can
       vary by model/use case/load, so an observed account RPM is a snapshot,
       not a contractual per-model guarantee.
  4. Existing curated JSON
     - fallback only when NVIDIA does not expose the field programmatically.

The updater deliberately does NOT invent TPM/RPD values. It also does not call
/chat/completions unless you add such probing yourself; normal refreshes do not
consume inference requests.

Examples:
  export NVIDIA_NIM_API_KEY='nvapi-...'

  # Live model inventory only (fastest, no browser):
  python update_nvidia_build_models.py

  # Strongest metadata refresh from official docs as well:
  python update_nvidia_build_models.py --refresh-docs

  # Include signed-in Build catalog + account rate-limit snapshot:
  pip install playwright
  playwright install chromium
  python update_nvidia_build_models.py \
      --refresh-docs --scrape-build --scrape-account-rate --apply-account-rpm

  # Generate LiteLLM model_list YAML:
  python update_nvidia_build_models.py --print-litellm
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

utc_now = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "nvidia_build_free_models.json"
DEFAULT_API_BASE = "https://integrate.api.nvidia.com/v1"
DEFAULT_DOCS_BASE = "https://docs.api.nvidia.com/nim/reference"
DEFAULT_BUILD_URL = "https://build.nvidia.com/models?pageSize=96&filters=nimType%3Anim_type_preview"
BUILD_ACCOUNT_URLS = (
    "https://build.nvidia.com/settings/api-key",
    "https://build.nvidia.com/settings/credits",
    "https://build.nvidia.com/",
)
KEY_ENVS = ("NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY", "NGC_API_KEY")
DEDICATED_VLM_API_BASE = "https://ai.api.nvidia.com"
CHAT_ENDPOINT = "/chat/completions"
EMBED_ENDPOINT = "/embeddings"
CHAT_ROUTE = "nvidia_nim_chat"
CHAT_ROUTE_UNVERIFIED = "nvidia_nim_chat_unverified"

_EMBEDDING_MARKERS = ("embed", "embedqa", "retriever", "nvclip", "arctic-embed", "bge", "-e5-", "gte-")
_SPECIALIZED_MODEL_KINDS = {
    "cosmos": "video_generation",
    "streampetr": "autonomous_driving_perception",
    "bevformer": "autonomous_driving_perception",
    "sparsedrive": "autonomous_driving_stack",
    "bnr": "audio_enhancement",
    "studiovoice": "audio_enhancement",
    "magpie": "text_to_speech",
    "synthetic-video": "video_forensics",
    "active-speaker-detection": "video_audio_perception",
    "voicechat": "realtime_voice",
    "ising-calibration": "specialized_vlm",
}
_DEDICATED_VLM_MODELS = {"google/deplot", "google/paligemma"}
_SPECIALIZED_DIRECT_MODELS = {
    "nvidia/ai-synthetic-video-detector": ("video_forensics", ["media_forensics"]),
}


def endpoint_types_for_category(category: str, model_id: str | None = None) -> list[str]:
    if category == "chat_completion":
        return ["chat_completions"]
    if category == "embedding":
        return ["embeddings"]
    if category == "dedicated_vlm_api":
        return ["dedicated_vlm_endpoint"]
    if category == "rerank":
        return ["rerank"]
    if category == "redirect":
        return []
    return ["specialized_dedicated_endpoint"]


def classify_endpoint_compatibility(model_id: str) -> tuple[str, list[str]]:
    key = model_id.strip("/").lower()
    if key in _SPECIALIZED_DIRECT_MODELS:
        return _SPECIALIZED_DIRECT_MODELS[key]
    if key in _DEDICATED_VLM_MODELS:
        return "dedicated_vlm_api", ["dedicated_vlm_endpoint"]
    for marker, category in _SPECIALIZED_MODEL_KINDS.items():
        if marker in key:
            return category, ["specialized_dedicated_endpoint"]
    for marker in _EMBEDDING_MARKERS:
        if marker in key:
            return "embedding", ["embeddings"]
    return "chat_completion", ["chat_completions"]


def find_api_key(explicit_env: str | None = None) -> tuple[str, str]:
    candidates = (explicit_env,) if explicit_env else KEY_ENVS
    for name in candidates:
        if name and os.getenv(name):
            return name, os.environ[name]
    raise RuntimeError("No NVIDIA API key found. Set one of: " + ", ".join(KEY_ENVS))


def api_get_json(url: str, api_key: str, timeout: int = 30) -> tuple[dict[str, Any], dict[str, str]]:
    body, headers = http.http_request(
        url, api_key=api_key, timeout=timeout, accept="application/json"
    )
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception as e:
        raise RuntimeError(f"Non-JSON response from {url}: {body[:500]!r}") from e
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unexpected JSON response from {url}: expected object")
    return payload, headers


def extract_rate_headers(headers: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if "ratelimit" in kl or "rate-limit" in kl or "quota" in kl or kl == "retry-after":
            out[k] = v
    return out


def normalize_models_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise RuntimeError("Unexpected /v1/models response: missing list field 'data'")
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)]


def minimal_discovered_model(model_id: str, category: str, endpoint_types: list[str]) -> dict[str, Any]:
    publisher = model_id.split("/", 1)[0] if "/" in model_id else None
    direct_api_url = None
    if category == "chat_completion":
        route_type = CHAT_ROUTE_UNVERIFIED
        lit_model = f"nvidia_nim/{model_id}"
        api_base = DEFAULT_API_BASE
        endpoint = CHAT_ENDPOINT
    elif category == "embedding":
        route_type = "openai_like_embedding"
        lit_model = None
        api_base = DEFAULT_API_BASE
        endpoint = EMBED_ENDPOINT
        direct_api_url = DEFAULT_API_BASE.rstrip("/") + EMBED_ENDPOINT
    elif category == "dedicated_vlm_api":
        route_type = "custom_http_dedicated_vlm"
        lit_model = None
        api_base = DEDICATED_VLM_API_BASE
        endpoint = "/v1/vlm/" + model_id.strip("/")
        direct_api_url = DEDICATED_VLM_API_BASE.rstrip("/") + endpoint
    else:
        route_type = "specialized_nim_not_standard_chat"
        lit_model = None
        api_base = None
        endpoint = None
    return {
        "n": None,
        "publisher": publisher,
        "display_name": model_id.split("/", 1)[-1],
        "catalog_slug": model_id,
        "api_model_id": model_id,
        "status": "discovered_via_models_api",
        "free_endpoint": None,
        "downloadable": None,
        "category": category,
        "supported_endpoint_types": endpoint_types,
        "pricing": {
            "build_trial_free_endpoint": None,
            "permanent_zero_price": None,
            "price_per_million_input_tokens": None,
            "price_per_million_output_tokens": None,
        },
        "litellm": {
            "route_type": route_type,
            "model": lit_model,
            "api_base": api_base,
            "endpoint": endpoint,
            "rpm": None,
            "tpm": None,
        },
        "context_window_tokens": None,
        "hosted_input_limit_tokens": None,
        "max_output_tokens_hard": None,
        "api_example_max_tokens": None,
        "parameters_total_b": None,
        "parameters_active_b": None,
        "input_modalities": [],
        "output_modalities": [],
        "capabilities": [],
        "route_contract": route_contract(
            protocol="openai_chat",
            json_object=capability("reported", wire="guided_json", enforcement="backend_dependent",
                                   source="https://docs.api.nvidia.com/nim/reference/",
                                   note="NVIDIA NIM uses guided_json wire format, not response_format.json_object"),
            json_schema=capability("reported", wire="guided_json", enforcement="backend_dependent",
                                   source="https://docs.api.nvidia.com/nim/reference/",
                                   note="NVIDIA NIM uses guided_json wire format; enforcement depends on serving backend"),
            tools=capability("reported", source="https://docs.api.nvidia.com/nim/reference/"),
            reasoning={
                "supported": None,
                "default": "unknown",
                "minimum": "unknown",
                "can_disable": None,
                "disable_wire": None,
                "response_fields": [],
                "shares_completion_budget": None,
            },
        ),
        "supports_tool_calling": None,
        "supports_reasoning": None,
        "supports_streaming": None,
        "direct_api_url": direct_api_url,
        "notes": [
            "Discovered from NVIDIA /v1/models. Route/capabilities remain unverified until official NVIDIA docs are parsed."
        ],
        "source_url": f"https://build.nvidia.com/{model_id}",
    }


def refresh_from_models_api(
    data: dict[str, Any], api_key: str, add_discovered: bool, timeout: int, raw: dict[str, Any]
) -> None:
    provider = data.setdefault("provider", {})
    base = provider.get("standard_api_base") or DEFAULT_API_BASE
    url = base.rstrip("/") + "/models"
    payload, headers = api_get_json(url, api_key, timeout=timeout)
    raw["models"] = {"url": url, "fetched_at": utc_now(), "body": payload}
    live_rows = normalize_models_payload(payload)
    now = utc_now()

    by_id = {
        m.get("api_model_id"): m
        for m in data.setdefault("models", [])
        if isinstance(m, dict) and m.get("api_model_id")
    }
    embeddings = data.setdefault("embedding_inventory", [])
    specialized = data.setdefault("specialized_inventory", [])
    live_ids: set[str] = set()
    added = 0
    chat_returned = 0
    emb_returned = 0
    spec_returned = 0

    def mark_live(rec: dict[str, Any], row: dict[str, Any]) -> None:
        live = rec.setdefault("live_api", {})
        live.update(
            {
                "present": True,
                "last_seen": now,
                "object": row.get("object"),
                "owned_by": row.get("owned_by"),
                "created": row.get("created"),
            }
        )
        live.pop("raw_fields", None)
        live.pop("checked_at", None)
        max_len = row.get("max_model_len")
        if isinstance(max_len, int) and max_len > 0:
            live["max_model_len"] = max_len
            rec["context_window_tokens"] = max_len
            rec["context_window_source"] = "nvidia_v1_models"

    for row in live_rows:
        model_id = row["id"]
        live_ids.add(model_id)
        category, endpoint_types = classify_endpoint_compatibility(model_id)
        m = by_id.get(model_id)
        if m is not None:
            if m.get("category") == "unknown_openai_compatible":
                m["category"] = category
            m["supported_endpoint_types"] = endpoint_types_for_category(m.get("category"), model_id)
            mark_live(m, row)
        if category == "chat_completion":
            chat_returned += 1
            if m is None and add_discovered:
                m = minimal_discovered_model(model_id, category, endpoint_types)
                data["models"].append(m)
                by_id[model_id] = m
                added += 1
                mark_live(m, row)
            continue
        if category == "embedding":
            emb_returned += 1
            rec = next((r for r in embeddings if r.get("api_model_id") == model_id), None)
            if rec is None:
                rec = minimal_discovered_model(model_id, category, endpoint_types)
                embeddings.append(rec)
            mark_live(rec, row)
            continue
        spec_returned += 1
        rec = next((r for r in specialized if r.get("api_model_id") == model_id), None)
        if rec is None:
            rec = minimal_discovered_model(model_id, category, endpoint_types)
            specialized.append(rec)
        mark_live(rec, row)

    def mark_absent(rec: dict[str, Any]) -> None:
        if not isinstance(rec.get("api_model_id"), str):
            return
        live = rec.setdefault("live_api", {})
        live.pop("raw_fields", None)
        live["present"] = False
        live["checked_at"] = now

    for m in data["models"]:
        mid = m.get("api_model_id")
        if not mid or mid in live_ids:
            continue
        if m.get("category") in {"chat_completion", "embedding", "unknown_openai_compatible"}:
            mark_absent(m)
    for rec in embeddings:
        if rec["api_model_id"] not in live_ids:
            mark_absent(rec)
    for rec in specialized:
        if rec["api_model_id"] not in live_ids:
            mark_absent(rec)

    data.setdefault("update_state", {})["models_api"] = {
        "url": url,
        "checked_at": now,
        "returned_model_count": len(live_rows),
        "returned_model_ids": sorted(live_ids),
        "chat_compatible_returned": chat_returned,
        "embedding_returned": emb_returned,
        "specialized_returned": spec_returned,
        "embedding_inventory_count": len(embeddings),
        "specialized_inventory_count": len(specialized),
        "added_unreviewed_count": added,
        "rate_limit_headers": extract_rate_headers(headers),
        "endpoint_classification": (
            "/v1/models is authoritative; chat models enter the curated pool only with --add-discovered, "
            "embeddings/specialized are always preserved in separate inventories and never routed as standard chat"
        ),
    }


class _TextExtractor(HTMLParser):
    BLOCK = {
        "address", "article", "aside", "blockquote", "br", "div", "dl", "dt", "dd",
        "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4",
        "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
        "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self.skip += 1
        elif tag in self.BLOCK and not self.skip:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK and not self.skip:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)

    def text(self) -> str:
        s = html.unescape("".join(self.parts)).replace("\xa0", " ")
        s = re.sub(r"[ \t\r\f\v]+", " ", s)
        s = re.sub(r"\n\s*\n+", "\n", s)
        return s.strip()


def html_to_text(raw: bytes) -> str:
    p = _TextExtractor()
    p.feed(raw.decode("utf-8", errors="replace"))
    return p.text()


def parse_human_number(value: str, unit: str | None = None) -> int | float | None:
    value = value.strip().replace(",", "")
    try:
        n = float(value)
    except ValueError:
        return None
    mul = 1.0
    if unit:
        u = unit.strip().upper()
        mul = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}.get(u, 1.0)
    out = n * mul
    if out.is_integer():
        return int(out)
    return out


def params_to_billions(value: str, unit: str | None) -> float | int | None:
    absolute = parse_human_number(value, unit)
    if absolute is None:
        return None
    b = float(absolute) / 1e9
    return int(b) if b.is_integer() else b


def _line_value(text: str, label: str) -> str | None:
    # Works well on NVIDIA ReadMe-generated API docs after HTML-to-text conversion.
    m = re.search(rf"(?im)^\s*{re.escape(label)}\s*:\s*(.+?)\s*$", text)
    return m.group(1).strip() if m else None


def parse_overview_doc(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}

    m = re.search(r"Input Context Length(?:\s*\(ISL\))?\s*:\s*([\d,.]+)\s*tokens", text, re.I)
    if m:
        out["context_window_tokens"] = int(m.group(1).replace(",", "").replace(".", ""))

    for label, field in (("Total Parameters", "parameters_total_b"), ("Active Parameters", "parameters_active_b")):
        m = re.search(rf"{re.escape(label)}\s*:\s*([\d.]+)\s*([KMBT]?)\b", text, re.I)
        if m:
            out[field] = params_to_billions(m.group(1), m.group(2))

    input_types = _line_value(text, "Input Types")
    if input_types:
        out["input_modalities"] = [x.strip().lower() for x in input_types.split(",") if x.strip()]
    output_types = _line_value(text, "Output Types")
    if output_types:
        out["output_modalities"] = [x.strip().lower() for x in output_types.split(",") if x.strip()]

    geography = _line_value(text, "Deployment Geography")
    if geography:
        out["deployment_geography"] = geography

    arch = _line_value(text, "Architecture Type")
    if arch:
        out["architecture_type"] = arch
    network = _line_value(text, "Network Architecture")
    if network:
        out["network_architecture"] = network

    # These are conservative: set True only when the official page clearly says so.
    low = text.lower()
    if "tool definitions" in low or "function and tool calls" in low or "tool calling" in low:
        out["supports_tool_calling"] = True
    if "reasoning" in low or "thinking" in low:
        out["supports_reasoning"] = True

    return out


def parse_infer_doc(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    low = text.lower()

    # ReadMe pages render e.g. "max_tokens ... 1 to 65536".
    m = re.search(r"max_tokens.{0,220}?\b([\d,]+)\s+to\s+([\d,]+)\b", text, re.I | re.S)
    if m:
        out["max_tokens_min"] = int(m.group(1).replace(",", ""))
        out["max_tokens_max"] = int(m.group(2).replace(",", ""))

    if "tools" in low and ("tool calls" in low or "tool_calls" in low or "function calling" in low):
        out["supports_tool_calling"] = True
    if "reasoning_effort" in low or "reasoning content" in low or "reasoning_content" in low:
        out["supports_reasoning"] = True
    if "stream" in low and "text/event-stream" in low:
        out["supports_streaming"] = True

    modalities: set[str] = set()
    if "images are passed" in low or "image_url" in low:
        modalities.add("image")
    if "videos are passed" in low or "video_url" in low:
        modalities.add("video")
    if "audio is passed" in low or "audio_url" in low or "input_audio" in low:
        modalities.add("audio")
    if modalities:
        out["request_media_modalities"] = sorted(modalities)

    reasoning_values: list[str] = []
    for val in ("low", "medium", "high", "max"):
        if re.search(rf"\b{val}\b", text, re.I) and "reasoning" in low:
            reasoning_values.append(val)
    if reasoning_values:
        out["reasoning_effort_values_observed"] = reasoning_values

    return out


def docs_slug_candidates(model_id: str) -> list[str]:
    base = model_id.strip("/")
    vals = [
        base.replace("/", "-"),
        base.replace("/", "-").replace("_", "-"),
    ]
    # Some docs pages omit publisher punctuation differences; keep ordered unique list.
    out: list[str] = []
    for v in vals:
        if v not in out:
            out.append(v)
    return out


def fetch_first_doc(candidates: Iterable[str], suffix: str, docs_base: str, timeout: int) -> tuple[str | None, str | None]:
    errors: list[str] = []
    for slug in candidates:
        url = docs_base.rstrip("/") + "/" + slug + suffix
        try:
            raw, _ = http.http_request(url, timeout=timeout, accept="text/html,application/xhtml+xml")
            text = html_to_text(raw)
            # ReadMe's generic 404 page can still return HTML. Require substantive NVIDIA reference content.
            if len(text) < 300 or re.search(r"\b(page not found|404)\b", text[:1200], re.I):
                errors.append(f"{url}: no reference content")
                continue
            return url, text
        except Exception as e:
            errors.append(f"{url}: {e}")
    return None, None


def refresh_official_docs(
    data: dict[str, Any],
    *,
    docs_base: str,
    timeout: int,
    limit: int | None = None,
    strict: bool = False,
) -> None:
    now = utc_now()
    updated = 0
    failed: list[dict[str, str]] = []
    attempted = 0

    for m in data.get("models", []):
        model_id = m.get("api_model_id") or m.get("catalog_slug")
        if not isinstance(model_id, str) or "/" not in model_id:
            continue
        if limit is not None and attempted >= limit:
            break
        attempted += 1

        candidates = docs_slug_candidates(model_id)
        overview_url, overview_text = fetch_first_doc(candidates, "", docs_base, timeout)
        infer_url, infer_text = fetch_first_doc(candidates, "-infer", docs_base, timeout)

        if not overview_text and not infer_text:
            failed.append({"model": model_id, "error": "official reference page not found/parsible"})
            if strict:
                raise RuntimeError(f"Could not parse official NVIDIA docs for {model_id}")
            continue

        official = m.setdefault("official_nvidia_docs", {})
        official["checked_at"] = now
        if overview_url:
            official["overview_url"] = overview_url
        if infer_url:
            official["infer_url"] = infer_url

        parsed: dict[str, Any] = {}
        if overview_text:
            parsed.update(parse_overview_doc(overview_text))
        infer_parsed = parse_infer_doc(infer_text or "")
        official["parsed"] = {**parsed, **infer_parsed}

        # Official docs override curated AI-produced metadata when explicitly parsed.
        if isinstance(parsed.get("context_window_tokens"), int):
            m["context_window_tokens"] = parsed["context_window_tokens"]
            m["context_window_source"] = "official_nvidia_api_docs"
        if parsed.get("parameters_total_b") is not None:
            m["parameters_total_b"] = parsed["parameters_total_b"]
        if parsed.get("parameters_active_b") is not None:
            m["parameters_active_b"] = parsed["parameters_active_b"]
        if parsed.get("input_modalities"):
            m["input_modalities"] = parsed["input_modalities"]
        if parsed.get("output_modalities"):
            m["output_modalities"] = parsed["output_modalities"]

        for flag in ("supports_tool_calling", "supports_reasoning"):
            if parsed.get(flag) is True or infer_parsed.get(flag) is True:
                m[flag] = True
        if infer_parsed.get("supports_streaming") is True:
            m["supports_streaming"] = True
        if isinstance(infer_parsed.get("max_tokens_max"), int):
            m["max_output_tokens_hard"] = infer_parsed["max_tokens_max"]
            m["max_output_tokens_source"] = "official_nvidia_api_docs"

        req = m.setdefault("official_request_schema", {})
        req.update(infer_parsed)
        updated += 1

    data.setdefault("update_state", {})["official_docs"] = {
        "base_url": docs_base,
        "checked_at": now,
        "attempted": attempted,
        "updated": updated,
        "failed_count": len(failed),
        "failures": failed[:50],
    }


def _get_playwright():
    try:
        from playwright.sync_api import sync_playwright
        return sync_playwright
    except ImportError as e:
        raise RuntimeError(
            "Playwright is required for Build/account scraping. Install with:\n"
            "  pip install playwright\n"
            "  playwright install chromium"
        ) from e


_BUILD_CATALOG_EXTRACTOR_JS = r"""
() => {
  const out = [];
  const seen = new Set();
  const anchors = Array.from(document.querySelectorAll('a[href]'));
  for (const a of anchors) {
    let u;
    try { u = new URL(a.getAttribute('href') || '', location.origin); } catch { continue; }
    if (u.hostname !== 'build.nvidia.com') continue;
    const parts = u.pathname.split('/').filter(Boolean);
    if (parts.length !== 2 || ['models','docs','search','settings'].includes(parts[0])) continue;
    const slug = parts.join('/');
    if (seen.has(slug)) continue;
    let node = a, card = null;
    for (let i = 0; i < 9 && node; i++, node = node.parentElement) {
      const text = (node.innerText || '').replace(/\s+/g, ' ').trim();
      if (/Free Endpoint/i.test(text)) { card = node; break; }
    }
    if (!card) continue;
    const text = (card.innerText || '').replace(/\s+/g, ' ').trim();
    const labels = [];
    for (const el of card.querySelectorAll('a,button,span')) {
      const t = (el.innerText || '').trim();
      if (t && t.length <= 80 && !/^(Free Endpoint|Downloadable)$/i.test(t)) labels.push(t);
    }
    seen.add(slug);
    out.push({
      catalog_slug: slug,
      href: u.origin + u.pathname,
      display_name: (a.innerText || '').trim() || parts[1],
      free_endpoint: /Free Endpoint/i.test(text),
      downloadable: /Downloadable/i.test(text),
      labels: Array.from(new Set(labels)).slice(0, 30),
      card_text: text.slice(0, 1800)
    });
  }
  return out;
}
"""


def scrape_build_catalog(
    url: str, headed: bool, profile_dir: Path, timeout_ms: int, login_timeout_s: int = 240
) -> list[dict[str, Any]]:
    """Open the rendered Build catalog and poll until Free Endpoint cards render.

    Lazy CSR page: networkidle can fire before the model grid mounts. When run
    headed with a fresh profile the poll also acts as a login window — the
    reviewer can sign in at build.nvidia.com and the scrape proceeds the moment
    cards appear, instead of closing the browser after ~20s with 0 cards.
    A previously signed-in profile resolves in a few ticks. Headless runs get a
    short settle allowance (30s) so they still fail loudly instead of scraping
    an empty grid.
    """
    sync_playwright = _get_playwright()
    profile_dir.mkdir(parents=True, exist_ok=True)

    def extract(page) -> list[dict[str, Any]]:
        try:
            return list(page.evaluate(_BUILD_CATALOG_EXTRACTOR_JS))
        except Exception:
            return []

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            str(profile_dir), headless=not headed, viewport={"width": 1600, "height": 1200}
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        try:
            page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 20000))
        except Exception:
            pass

        render_limit_s = login_timeout_s if headed else 30
        if headed:
            print(
                "[nvidia] Build catalog opening. If sign-in is requested, log in now; "
                f"scrape starts when cards render (waits up to {login_timeout_s}s).",
                flush=True,
            )
        started = time.monotonic()
        rows: list[dict[str, Any]] = []
        while True:
            rows = extract(page)
            if rows:
                page.wait_for_timeout(1500)
                rows = extract(page)
                break
            elapsed = int(time.monotonic() - started)
            if elapsed >= render_limit_s:
                break
            print(f"[nvidia] waiting for Build catalog cards to render ({elapsed}s/{render_limit_s}s)...", flush=True)
            page.wait_for_timeout(2500)
        context.close()
    return rows


def merge_build_catalog(data: dict[str, Any], rows: list[dict[str, Any]], add_discovered: bool) -> None:
    now = utc_now()
    models = data.setdefault("models", [])
    by_slug = {m.get("catalog_slug"): m for m in models if m.get("catalog_slug")}
    seen: set[str] = set()
    added = 0

    for row in rows:
        slug = row.get("catalog_slug")
        if not isinstance(slug, str):
            continue
        seen.add(slug)
        m = by_slug.get(slug)
        if m is None and add_discovered:
            category, endpoint_types = classify_endpoint_compatibility(slug)
            m = minimal_discovered_model(slug, category, endpoint_types)
            m["status"] = "discovered_via_build_catalog"
            models.append(m)
            by_slug[slug] = m
            added += 1
        if m is None:
            continue
        m["free_endpoint"] = bool(row.get("free_endpoint"))
        m["downloadable"] = bool(row.get("downloadable"))
        m["source_url"] = row.get("href") or m.get("source_url")
        cat = m.setdefault("build_catalog", {})
        cat.update({
            "present": True,
            "last_seen": now,
            "labels": row.get("labels") or [],
            "card_text": row.get("card_text"),
        })

    for m in models:
        slug = m.get("catalog_slug")
        if slug and slug not in seen and m.get("free_endpoint") is True:
            cat = m.setdefault("build_catalog", {})
            cat["present"] = False
            cat["checked_at"] = now

    data.setdefault("update_state", {})["build_catalog"] = {
        "url": DEFAULT_BUILD_URL,
        "checked_at": now,
        "free_endpoint_cards_found": len(rows),
        "added_unreviewed_count": added,
    }


def scrape_account_rate_limit(
    *, headed: bool, profile_dir: Path, timeout_ms: int
) -> dict[str, Any]:
    sync_playwright = _get_playwright()
    profile_dir.mkdir(parents=True, exist_ok=True)
    matches: list[dict[str, Any]] = []
    visited: list[str] = []

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            str(profile_dir), headless=not headed, viewport={"width": 1440, "height": 1000}
        )
        page = context.pages[0] if context.pages else context.new_page()
        for url in BUILD_ACCOUNT_URLS:
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                try:
                    page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 15000))
                except Exception:
                    pass
                page.wait_for_timeout(1000)
                text = page.locator("body").inner_text(timeout=5000)
                visited.append(page.url)
                # Prefer explicit "up to N RPM" / "rate limit N" language.
                patterns = [
                    r"(?i)up\s+to\s+([\d,]+)\s*(?:RPM|requests\s+per\s+minute)",
                    r"(?i)rate\s*limit[^\d]{0,60}([\d,]+)\s*(?:RPM|requests\s+per\s+minute)",
                    r"(?i)\b([\d,]+)\s*(?:RPM|requests\s+per\s+minute)\b",
                ]
                for pat in patterns:
                    for m in re.finditer(pat, text):
                        value = int(m.group(1).replace(",", ""))
                        if 0 < value < 1_000_000:
                            matches.append({"rpm": value, "url": page.url, "snippet": m.group(0)[:180]})
                if matches:
                    break
            except Exception:
                continue
        context.close()

    unique = sorted({m["rpm"] for m in matches})
    return {
        "checked_at": utc_now(),
        "visited_urls": visited,
        "observed_rpm_values": unique,
        "matches": matches[:20],
        "rpm": unique[0] if len(unique) == 1 else None,
        "note": (
            "Account UI snapshot. NVIDIA-hosted free-tier effective rate can vary by model, use case, and load; "
            "do not interpret as a guaranteed per-model sustained rate."
        ),
    }


def set_rpm(data: dict[str, Any], rpm: int, *, source: str) -> None:
    rl = data.setdefault("provider", {}).setdefault("rate_limit", {})
    rl["rpm_from_user_account"] = rpm
    rl["rpm_source"] = source
    rl["rpm_observed_at"] = utc_now()
    for m in data.get("models", []):
        lit = m.get("litellm") or {}
        if lit.get("route_type") in {CHAT_ROUTE, CHAT_ROUTE_UNVERIFIED}:
            lit["rpm"] = rpm
            lit["rpm_source"] = source


def recompute_counts(data: dict[str, Any]) -> None:
    models = data.get("models", [])
    data["counts"] = {
        "total": len(models),
        "standard_chat_completion": sum(m.get("category") == "chat_completion" for m in models),
        "embedding": sum(m.get("category") == "embedding" for m in models),
        "specialized_nonstandard": sum(
            m.get("category") not in {"chat_completion", "embedding", "redirect", "unknown_openai_compatible"}
            for m in models
        ),
        "redirected_catalog_entry": sum(m.get("category") == "redirect" for m in models),
        "unreviewed_discovered": sum(m.get("category") == "unknown_openai_compatible" for m in models),
        "embedding_inventory": len(data.get("embedding_inventory", [])),
        "specialized_inventory": len(data.get("specialized_inventory", [])),
    }
    for i, m in enumerate(models, 1):
        if m.get("n") is None:
            m["n"] = i


def litellm_yaml(data: dict[str, Any], include_unverified: bool = False) -> str:
    lines = [
        "# Generated from NVIDIA hosted NIM inventory",
        "# Specialized NVIDIA endpoints are intentionally omitted.",
        "model_list:",
    ]
    count = 0
    for m in data.get("models", []):
        lit = m.get("litellm") or {}
        route = lit.get("route_type")
        if route != CHAT_ROUTE and not (include_unverified and route == CHAT_ROUTE_UNVERIFIED):
            continue
        if m.get("category") != "chat_completion" or lit.get("endpoint") != CHAT_ENDPOINT:
            continue
        model = lit.get("model")
        if not model:
            continue
        alias = m.get("api_model_id") or m.get("catalog_slug") or m.get("display_name")
        lines.extend([
            f"  - model_name: {alias}",
            "    litellm_params:",
            f"      model: {model}",
            f"      api_base: {lit.get('api_base') or DEFAULT_API_BASE}",
            "      api_key: os.environ/NVIDIA_NIM_API_KEY",
        ])
        if isinstance(lit.get("rpm"), int):
            lines.append(f"      rpm: {lit['rpm']}")
        if isinstance(lit.get("tpm"), int):
            lines.append(f"      tpm: {lit['tpm']}")
        if isinstance(m.get("context_window_tokens"), int):
            lines.append(f"    # official/curated context window: {m['context_window_tokens']}")
        if isinstance(m.get("max_output_tokens_hard"), int):
            lines.append(f"    # max output tokens: {m['max_output_tokens_hard']}")
        count += 1
    lines.insert(2, f"# Chat deployments emitted: {count}")
    return "\n".join(lines) + "\n"


def configure_metadata(data: dict[str, Any]) -> None:
    data["schema_version"] = "1.2"
    provider = data.setdefault("provider", {})
    provider.setdefault("name", "NVIDIA Build / NVIDIA NIM hosted API catalog")
    provider["standard_api_base"] = provider.get("standard_api_base") or DEFAULT_API_BASE
    provider["models_endpoint"] = provider["standard_api_base"].rstrip("/") + "/models"
    provider["official_docs_base"] = DEFAULT_DOCS_BASE
    provider["build_catalog_url"] = DEFAULT_BUILD_URL
    provider["litellm_provider_prefix"] = "nvidia_nim/"
    provider["recommended_key_env"] = "NVIDIA_NIM_API_KEY"
    provider["accepted_key_envs_for_updater"] = list(KEY_ENVS)
    provider.setdefault("rate_limit", {})["tpm_status"] = (
        "No stable public NVIDIA hosted-API TPM quota endpoint was found; keep null unless NVIDIA explicitly exposes it."
    )
    provider["models_api_authority"] = (
        "GET /v1/models is the authoritative current Build/NIM hosted catalog; every returned id is preserved "
        "(chat-compatible ids in the curated pool when --add-discovered, embeddings/specialized always in their "
        "separate inventories) so nothing returned is dropped."
    )
    provider["inventory_keys"] = {
        "chat_pool": "models[] entries with category == chat_completion",
        "embedding": "embedding_inventory[]",
        "specialized": "specialized_inventory[]",
        "pricing": "free_endpoint/downloadable describe Build trial access only; permanent_zero_price tracks a verified $0, never assumed",
    }
    provider["updater_policy"] = {
        "source_priority": [
            "authenticated_nvidia_v1_models",
            "official_docs_api_nvidia_com_model_reference",
            "signed_in_build_nvidia_account_and_catalog",
            "existing_curated_json_fallback",
        ],
        "model_ids": "refresh from authenticated NVIDIA /v1/models; embeddings and specialized ids are preserved in separate inventories and never emitted as standard chat routes",
        "model_specs": "refresh from official docs.api.nvidia.com model overview and infer reference pages when --refresh-docs is used",
        "free_endpoint_and_downloadable": "refresh from rendered build.nvidia.com catalog when --scrape-build is used",
        "rpm": "numeric rate limits are applied only when returned by current account/dashboard evidence (--rpm manual snapshot or --scrape-account-rate); no universal hardcoded default is assumed",
        "tpm_rpd": "do not invent; keep null unless NVIDIA explicitly returns/documents numeric limits",
        "missing_model": "record missing/present state; do not automatically delete or mark inactive",
    }

    data.setdefault(
        "limit_semantics",
        {
            "throughput": {"rpm": "observed_account_ui_only", "rps": None, "tpm": None},
            "hard_usage_windows": {
                "rpd": None,
                "requests_per_month": None,
                "reset": {
                    "type": None,
                    "timezone": None,
                    "next_reset_at": None,
                    "rule": "No published daily/monthly reset window for the free tier.",
                },
            },
            "credit_allowance": {
                "usd": None,
                "window": None,
                "reset_policy": "One-time trial credits on Build, then pay-as-you-go; no recurring included credit documented.",
            },
            "capacity_estimates": None,
            "notes": [
                "NVIDIA does not publish stable free-tier RPM/TPM/RPD numbers; rpm may appear from a signed-in account UI snapshot (non-guaranteed).",
                "RPD/TPD are never invented (updater policy: tpm_rpd do not invent).",
            ],
        },
    )
    notes = data.setdefault("limit_semantics", {}).setdefault("notes", [])
    trial_note = (
        "Build trial/free-endpoint access (free_endpoint/downloadable) is tracked separately from a permanent "
        "zero-price; a free trial endpoint is not a verified permanent $0 price."
    )
    if trial_note not in notes:
        notes.append(trial_note)


def finalize_inventory(data: dict[str, Any]) -> None:
    data.setdefault("embedding_inventory", [])
    data.setdefault("specialized_inventory", [])
    for m in data.get("models", []):
        if "supported_endpoint_types" not in m:
            m["supported_endpoint_types"] = endpoint_types_for_category(
                m.get("category"), m.get("api_model_id") or m.get("catalog_slug")
            )
        if "pricing" not in m:
            m["pricing"] = {
                "build_trial_free_endpoint": m.get("free_endpoint"),
                "permanent_zero_price": None,
                "price_per_million_input_tokens": None,
                "price_per_million_output_tokens": None,
            }
        live = m.get("live_api")
        if isinstance(live, dict):
            live.pop("raw_fields", None)
        lit = m.get("litellm") or {}
        if lit.get("route_type") in {CHAT_ROUTE, CHAT_ROUTE_UNVERIFIED} and lit.get("rpm") is not None:
            if lit.get("rpm_source") is None:
                lit["rpm"] = None
    rl = data.get("provider", {}).get("rate_limit")
    if isinstance(rl, dict) and rl.get("rpm_from_user_account") is not None and not rl.get("rpm_source"):
        rl["rpm_from_user_account"] = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default=str(DEFAULT_JSON), help="inventory JSON to update")
    ap.add_argument("--key-env", help="specific environment variable containing NVIDIA API key")
    ap.add_argument("--no-models-api", action="store_true", help="skip authenticated GET /v1/models")
    ap.add_argument("--add-discovered", action="store_true", help="add model IDs/cards not already in curated JSON")

    ap.add_argument("--refresh-docs", action="store_true", help="refresh metadata from official docs.api.nvidia.com model references")
    ap.add_argument("--docs-base", default=DEFAULT_DOCS_BASE)
    ap.add_argument("--docs-limit", type=int, help="only refresh first N model docs (debug/testing)")
    ap.add_argument("--strict-docs", action="store_true", help="fail if a model's official docs cannot be parsed")

    ap.add_argument("--scrape-build", action="store_true", help="scrape rendered NVIDIA Build Free Endpoint catalog with Playwright")
    ap.add_argument("--scrape-account-rate", action="store_true", help="scrape signed-in Build account UI for visible RPM")
    ap.add_argument("--apply-account-rpm", action="store_true", help="if one RPM is observed in account UI, apply it to LiteLLM chat deployments")
    ap.add_argument("--headed", action="store_true", help="show Chromium for Build/account scraping")
    ap.add_argument("--profile-dir", default=".nvidia-build-playwright-profile")
    ap.add_argument("--browser-timeout-ms", type=int, default=60000)
    ap.add_argument("--login-timeout-s", type=int, default=240, help="max seconds to wait for the Build catalog to render / for sign-in when --headed (default 240)")

    ap.add_argument("--rpm", type=int, help="manually set your known account RPM snapshot")
    ap.add_argument("--timeout", type=int, default=30, help="HTTP timeout in seconds")
    ap.add_argument("--print-litellm", action="store_true")
    ap.add_argument("--write-litellm", metavar="PATH")
    ap.add_argument("--include-unverified", action="store_true")
    args = ap.parse_args()

    path = Path(args.json)
    if not path.exists():
        raise SystemExit(f"Inventory not found: {path}")
    data = load_json(path)
    raw_source_responses = dict(data.get("raw_source_responses") or {})
    configure_metadata(data)

    if args.rpm is not None:
        if args.rpm <= 0:
            raise SystemExit("--rpm must be > 0")
        set_rpm(data, args.rpm, source="manual_cli_snapshot")

    if not args.no_models_api:
        _, key = find_api_key(args.key_env)
        refresh_from_models_api(data, key, args.add_discovered, args.timeout, raw_source_responses)

    if args.refresh_docs:
        refresh_official_docs(
            data,
            docs_base=args.docs_base,
            timeout=args.timeout,
            limit=args.docs_limit,
            strict=args.strict_docs,
        )

    profile = Path(args.profile_dir)
    if args.scrape_build:
        rows = scrape_build_catalog(
            DEFAULT_BUILD_URL,
            headed=args.headed,
            profile_dir=profile,
            timeout_ms=args.browser_timeout_ms,
            login_timeout_s=args.login_timeout_s,
        )
        merge_build_catalog(data, rows, args.add_discovered)

    if args.scrape_account_rate:
        account = scrape_account_rate_limit(
            headed=args.headed,
            profile_dir=profile,
            timeout_ms=args.browser_timeout_ms,
        )
        data.setdefault("provider", {})["account_rate_limit_observation"] = account
        data.setdefault("update_state", {})["account_rate_limit"] = account
        if args.apply_account_rpm and isinstance(account.get("rpm"), int):
            set_rpm(data, account["rpm"], source="signed_in_build_account_ui")

    data["verified_on"] = dt.date.today().isoformat()
    data.setdefault("update_state", {})["last_local_update"] = utc_now()
    data["raw_source_responses"] = raw_source_responses
    finalize_inventory(data)
    recompute_counts(data)
    save_json(path, data)

    yml = litellm_yaml(data, include_unverified=args.include_unverified)
    if args.write_litellm:
        Path(args.write_litellm).write_text(yml, encoding="utf-8")
    if args.print_litellm:
        print(yml, end="")
    else:
        print(f"Updated {path} ({data['counts']['total']} records)")
        state = data.get("update_state", {})
        if state.get("models_api"):
            print(f"/v1/models returned {state['models_api']['returned_model_count']} models")
        if state.get("official_docs"):
            d = state["official_docs"]
            print(f"Official NVIDIA docs updated {d['updated']}/{d['attempted']} attempted models")
        if state.get("build_catalog"):
            print(f"Build scrape found {state['build_catalog']['free_endpoint_cards_found']} Free Endpoint cards")
        if state.get("account_rate_limit"):
            print(f"Account RPM observations: {state['account_rate_limit'].get('observed_rpm_values')}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(1)