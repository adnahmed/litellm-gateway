# Provider State Reference

This directory contains live reference data for each LLM provider used in the LiteLLM gateway. Each provider has its own subdirectory holding its JSON state files **and** its updater script together. The data is refreshed by the updaters and consumed by the **LiteLLM Agent Fabric generator** (`../guides/generate_from_inventories.py`) to produce `litellm.yaml`, `provider_quotas.generated.json` and `selection-report.json` under `../guides/`. (Historically these JSONs were used as reference for manually editing `litellm-multi.yaml`, which is now superseded and preserved as `litellm-multi.yaml.bak`.)

## Directory Layout

```
docs/providers/
├── README.md
├── refresh_all.py                        # one command — runs every provider updater (keys from ~/.applypilot/.env)
├── common/                               # shared library used by every updater + refresh_all
│   ├── __init__.py                       #   exports fs/http/parse/html/yaml/playwright/probe/env
│   ├── fs.py                             #   now_utc/today_iso/load_json/save_json (atomic tmp+replace)
│   ├── http.py                           #   http_request/http_json/http_text (urllib, RuntimeError on failure)
│   ├── parse.py                          #   walk/number/parse_num/first
│   ├── html.py                           #   to_text + Tables HTMLParser
│   ├── yaml.py                           #   yaml_quote/emit_model_entry
│   ├── playwright.py                     #   require_playwright/captures_by_profile
│   ├── probe.py                          #   probe_headers (one 1-token chat probe)
│   └── env.py                            #   load_env/merged_env
├── agnes/
│   ├── update_agnes_free_models.py
│   └── agnes_free_models.json               # free/default RPM pool + key-pool semantics (schema 1.0)
├── orcarouter/
│   ├── update_orcarouter_free_models.py
│   └── orcarouter_free_models.json         # free aliases + difficulty-routed virtual router, rate-not-allowance semantics (schema 1.0)
├── requesty/
│   ├── update_requesty_free_models.py
│   └── requesty_free_models.json           # zero-cost routes + Free-plan 200 RPD (hard daily), upstream-vs-gateway separation (schema 1.0)
├── poolside/
│   ├── update_poolside_free_models.py
│   └── poolside_free_models.json           # temporary zero-cost preview (Laguna S/XS 2.1), no universal quota published (schema 1.0)
├── openxlab/
│   ├── update_openxlab_intern_free_models.py
│   └── openxlab_intern_models.json         # Intern/浦语 ChatAPI — 30 RPM/user public default, billing NOT documented (schema 1.0)
├── gemini/
│   ├── update_gemini.py
│   ├── gemini_free_tier_limits.json        # live model + quota state
│   └── gemini_lane_config.json             # operator routing decisions
├── nvidia/
│   ├── update_nvidia_build_models.py
│   └── nvidia_build_free_models.json       # per-model inventory (schema 1.2)
├── opencode/
│   ├── update_opencode_zen_free_models.py
│   └── opencode_zen_free_models.json       # Zen free-model inventory (schema 1.0)
├── openrouter/
│   ├── update_openrouter_free_models.py
│   └── openrouter_free_models.json         # free-model inventory (schema 1.0)
├── groq/
│   ├── update_groq_free_models.py
│   └── groq_free_models.json               # Free-plan inventory (schema 1.0)
├── kilo/
│   ├── update_kilo_gateway_free_models.py
│   └── kilo_gateway_free_models.json       # zero-cost inventory (schema 1.0)
├── mistral/
│   ├── update_mistral_free_mode_models.py
│   └── mistral_free_mode_models.json       # free-mode inventory (schema 4.0)
├── cloudflare/
│   ├── update_cloudflare_workers_ai_free_models.py
│   └── cloudflare_workers_ai_free_models.json  # Neurons/day budget + capacity (schema 1.0)
├── siliconflow/
│   ├── update_siliconflow_free_models.py
│   └── siliconflow_free_models.json        # zero-cost inventory + per-model fixed quotas (schema 1.0)
├── sensenova/
│   ├── update_sensenova_token_plan_models.py
│   └── sensenova_token_plan_models.json    # regional Token Plan 5h-window inventory (schema 1.0)
├── vercel/
│   ├── update_vercel_ai_gateway.py
│   └── vercel_ai_gateway_free_models.json  # two-resource free inventory
└── zai/
    ├── update_zai_free_models.py
    └── zai_free_models.json                # zero-priced Flash models + account-specific limits (schema 1.0)
```

Each provider is self-contained: the script and its JSON live side by side, so
`python update_X.py` from any cwd always targets the right file (`DEFAULT_JSON`
is `Path(__file__).parent / "<name>.json"`).

## Shared Infrastructure (`docs/providers/common/`)

The updater scripts used to each re-implement the same ~30 helper functions
inline (HTTP/JSON fetchers, `walk`, number parsing, YAML quoting, the `Tables`
HTML parser, Playwright session scaffolding, and the 1-token chat `probe`).
That duplicated infrastructure now lives once in the `common/` package:

* `fs.py` — `now_utc()` (UTC ISO, s-precision), `today_iso()`, `load_json()`
  (returns `{}` when missing), `save_json()` (atomic tmp+replace).
* `http.py` — `http_request(url, *, api_key=..., method, body, accept,
  timeout)` → `(bytes, lowercased_headers)`; `http_json()`, `http_text()`.
  HTTP/URLError is converted to a readable `RuntimeError`.
* `parse.py` — `walk()` (recursive dict/list), `number()` (float; `"free"`→0.0),
  `parse_num()` (int/float with `k/m/b` suffixes), `first()`.
* `html.py` — `to_text()` (strip tags) and the `Tables` `HTMLParser`.
* `yaml.py` — `yaml_quote()`, `emit_model_entry()`.
* `playwright.py` — `require_playwright()`, `captures_by_profile()` (persistent
  context + JSON-response watcher).
* `probe.py` — `probe_headers(chat_url, model_id, api_key, *, note=...)` — the
  one-real-request quota-header capture.
* `env.py` — `load_env(path)`, `merged_env(loaded)` (in-shell vars win).

**Import convention:** `docs/providers/` and `docs/providers/<provider>` have no
`__init__.py`, so every consumer inserts the parent dir on `sys.path` before
importing:

```python
from __future__ import annotations
import argparse, ...            # stdlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse, yaml, html  # noqa: E402
from common.probe import probe_headers           # noqa: E402
```

Scripts keep a thin local alias (`now = fs.now_utc`, `walk = parse.walk`) where a
bare name was heavily used, and call `http.http_json(url, api_key=key)` /
`http.http_text(url)` for sparse call sites. Provider-specific parsing (model
extraction, quota interpretation, per-ATS HTML row parsers, Playwright scrapers
that need page-body text) stays in the updater, exactly as before — only
duplicated generic infrastructure was consolidated.


## Why This Exists

Free-tier model lists, rate limits, and expiry dates change frequently. The generated config (`litellm.yaml`) and the markdown doc (`litellm-multi-provider.md`) become stale over time. These JSON files + updater scripts provide a way to see what's **currently** available so you know when to regenerate the gateway config.

## Three-Layer System

```
Layer 1 (live data)              Layer 2 (generation)               Layer 3 (documentation)
──────────────────────           ───────────────────────            ─────────────────────
gemini/*.json                    generate_from_inventories.py    litellm-multi-provider.md
nvidia/*.json                    ─→ litellm.yaml           (documents WHY each lane
opencode/*.json                     provider_quotas.generated.json   exists and its ordering)
openrouter/*.json                   selection-report.json
groq/*.json
kilo/*.json
mistral/*.json
cloudflare/*.json
siliconflow/*.json
sensenova/*.json
vercel/*.json
zai/*.json
agnes/*.json
orcarouter/*.json
requesty/*.json
poolside/*.json
openxlab/*.json
*/update_*.py
```

**Layer 1** — Provider subdirectories with JSON state + updater scripts. Each provider keeps a limits/inventory JSON (models, quotas, expiry) and optionally a lane config JSON (operator routing decisions: which models get lanes, timeouts, parallel caps). Updater scripts refresh the state JSON from live APIs.

**Layer 2** — The **LiteLLM Agent Fabric generator** (`../guides/generate_from_inventories.py`) consumes Layer 1 data and produces `litellm.yaml`, `provider_quotas.generated.json` and `selection-report.json` under `docs/guides/`. Different providers have different quota models (daily RPD, monthly credits, RPM-only), so the generator records those decisions as descriptive lane metadata. The old
custom pool-based quota guard is retired; native deployment RPM/TPM limits do
not enforce shared-account, per-IP, daily/hourly or credit pools.

**Layer 3** — `litellm-multi-provider.md`. Documents the rationale behind lane ordering, fallback chains, and cooldown settings. (The historical hand-edited `litellm-multi.yaml` is superseded and preserved as `litellm-multi.yaml.bak`.)

## Update Workflow

For the normal end-to-end workflow, run from the repository root:

```bash
python docs/refresh_gateway.py              # refresh → generate → publish
python docs/refresh_gateway.py --plan       # print stages without executing anything
```

From `docs/providers/`, the same entry point is `python ../refresh_gateway.py`.
The provider refresh stays parallel internally; dependent stages run sequentially.
The generated files are staged before replacement, and no service is restarted.
See [Gateway refresh and recovery](../GATEWAY_REFRESH.md).

For provider-only maintenance, keep the existing commands below. Run the
`refresh_all.py` commands from `docs/providers/`; switch into an individual provider
directory only before running that provider's own `update_*.py` script.

```bash
cd docs/providers

# 0. One command for every provider. Keys are loaded from ~/.applypilot/.env
#    automatically (in-shell exports win). Runs in parallel (-j auto ~4) and
#    auto-scrapes signed-in browser sessions when a profile already has one.
python refresh_all.py                                  # live refresh, all 17 providers
python refresh_all.py openxlab requesty                # targeted subset (substring match)
python refresh_all.py --offline                        # no network: rebuild from existing data
python refresh_all.py --probe                          # ONE tiny real request per probe-capable provider
python refresh_all.py --scrape=always --headed         # first-time signed-in login (do this once per provider)
python refresh_all.py --scrape=never                   # public paths only, no browser
python refresh_all.py -j 1                             # force sequential
# Provider errors are recorded and retain prior JSON; successful providers continue.

# 1. Refresh provider state from live APIs.

# Gemini — with an API key only (models list + optional 429-quota learning):
python update_gemini.py
python update_gemini.py --print-litellm     # preview what's available

# Gemini — authoritative per-project limits (Cloud Quotas API, OAuth/IAM):
gcloud auth application-default login
python update_gemini.py --project my-gcp-project
python update_gemini.py --project my-gcp-project --dump-cloud-quotas cloud_quotas_raw.json

# NVIDIA Build (single key — models list is authoritative for what your key can reach):
export NVIDIA_NIM_API_KEY="nvapi-..."
python update_nvidia_build_models.py                        # live /v1/models inventory
python update_nvidia_build_models.py --refresh-docs         # + official per-model specs
python update_nvidia_build_models.py --print-litellm        # preview LiteLLM fragment

# Vercel AI Gateway (public models endpoint; auth optional):
python update_vercel_ai_gateway.py                          # zero-cost inventory
python update_vercel_ai_gateway.py --refresh-endpoints      # + per-model endpoints
python update_vercel_ai_gateway.py --scrape-free-catalog    # render catalog, exact-id verify
python update_vercel_ai_gateway.py --print-litellm          # preview LiteLLM fragment

# OpenCode Zen (public — pricing table is authoritative for free status, NOT -free suffix):
python update_opencode_zen_free_models.py                   # free-model inventory
python update_opencode_zen_free_models.py --no-models-dev   # skip Models.dev enrichment
python update_opencode_zen_free_models.py --print-litellm   # preview LiteLLM fragment

# OpenRouter (multi-key; official Free Models collection + all-billable-dimension
# zero-pricing are authoritative, NOT the :free suffix alone):
export OPENROUTER_API_KEY="sk-or-v1-..."                      # primary account
export OPENROUTER_MANAGEMENT_API_KEY="..."                    # optional: primary's mgmt key
export OPENROUTER_KEY_1="sk-or-v1-..."                        # lane accounts 1..7
export OPENROUTER_MANAGEMENT_KEY_1="..."                      # optional: lane mgmt key
python update_openrouter_free_models.py                       # free-model inventory
python update_openrouter_free_models.py --refresh-endpoints   # + provider-specific endpoints
python update_openrouter_free_models.py --credit-tier under10 # explicit tier override
python update_openrouter_free_models.py --print-litellm       # preview LiteLLM fragment
python update_openrouter_free_models.py --offline             # round-trip: no network/keys

# Mistral (no-arg refreshes GET /v1/models when MISTRAL_API_KEY is present;
# --no-models gives the offline round-trip):
ENV MISTRAL_API_KEY  # optional but enables the live model list
python update_mistral_free_mode_models.py                                # live /v1/models + admin snapshot
python update_mistral_free_mode_models.py --no-models                    # offline round-trip (no key/network)
python update_mistral_free_mode_models.py --no-models --with-admin-text capacity.txt --with-admin-api  # + org RPS/TPM from docs/admin API
python update_mistral_free_mode_models.py --dry-parse some_mistral_capacity.txt  # sanity-check the heuristic parser
python update_mistral_free_mode_models.py --json mistral_free_mode_models.json --no-models  # round-trip (2nd run = no-op)

# GroqCloud (table refresh needs no key; full inventory refresh needs GROQ_API_KEY):
export GROQ_API_KEY="gsk_..."                                    # primary account
export GROQ_KEY_1="gsk_..."                                      # lane accounts 1..7 (presumed separate orgs)
python update_groq_free_models.py                                # live /v1/models + Free-plan rate table
python update_groq_free_models.py --no-model-refresh             # table-only refresh (no key needed)
python update_groq_free_models.py --refresh-model-details        # + per-model /models/{id} metadata
python update_groq_free_models.py --scrape-console-limits --headed       # exact org limits from Console
python update_groq_free_models.py --scrape-console-limits --project-limits --headed  # project limits
python update_groq_free_models.py --probe-headers openai/gpt-oss-20b    # ONE real request; captures RPD/TPM/reset headers
python update_groq_free_models.py --print-litellm                # preview LiteLLM fragment

# Kilo Code AI Gateway (/models + usage docs need NO key — full live refresh):
python update_kilo_gateway_free_models.py                             # live /models zero-price inventory
python update_kilo_gateway_free_models.py --refresh-providers         # + GET /providers snapshot
python update_kilo_gateway_free_models.py --probe-headers inclusionai/ling-3.0-flash:free  # ONE real request; captures runtime quota headers
python update_kilo_gateway_free_models.py --no-include-auto-free      # drop the kilo-auto/free virtual router
python update_kilo_gateway_free_models.py --emit-conservative-rpm --print-litellm  # floor(200/60)=3 rpm per deployment
python update_kilo_gateway_free_models.py --print-litellm                    # preview LiteLLM fragment

# Cloudflare Workers AI (account-scoped catalog needs CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN;
# public pricing page is scanned regardless — 10,000 Neurons/day, reset 00:00 UTC):
export CLOUDFLARE_ACCOUNT_ID="..."
export CLOUDFLARE_API_TOKEN="..."
python update_cloudflare_workers_ai_free_models.py                            # live native + OpenRouter-format catalog merge
python update_cloudflare_workers_ai_free_models.py --no-model-refresh         # pricing-page-only refresh (no key needed)
python update_cloudflare_workers_ai_free_models.py --fetch-account-usage      # optional billable/usage (Alpha; may 401 cleanly)
python update_cloudflare_workers_ai_free_models.py --write-litellm cloudflare_free_models.yaml   # OpenAI-compatible fragment
python update_cloudflare_workers_ai_free_models.py --litellm-mode native --print-litellm        # LiteLLM cloudflare/ fragment
python update_cloudflare_workers_ai_free_models.py --print-litellm            # preview LiteLLM fragment

# SiliconFlow (authenticated /v1/models is authoritative; pricing page confirms 免费;
# exact free-model quotas come from Model Plaza extraction — never guessed from category ranges):
export SILICONFLOW_API_KEY="sk-..."
python update_siliconflow_free_models.py                                        # live catalog + pricing cross-check
python update_siliconflow_free_models.py --no-model-refresh                     # pricing-only refresh (no key needed)
python update_siliconflow_free_models.py --scrape-model-plaza --headed           # exact per-model RPM/TPM/RPD/etc.
python update_siliconflow_free_models.py --scrape-model-plaza --dump-plaza-network sf_plaza_network.json --dump-plaza-text sf_plaza.txt  # inspect backing API
python update_siliconflow_free_models.py --print-litellm                        # preview LiteLLM fragment

# SenseNova Token Plan (defaults to international .ai; --region cn for token.sensenova.cn.
# Plan pages are public — the quota parse needs no key; the model list needs SENSENOVA_API_KEY):
python update_sensenova_token_plan_models.py                                    # global: live /v1/models + plan page
python update_sensenova_token_plan_models.py --no-model-refresh                 # plan/round-trip refresh (no key needed)
python update_sensenova_token_plan_models.py --region cn                        # China platform (60,000 points/5h)
python update_sensenova_token_plan_models.py --probe-headers sensenova-6.8-flash-lite  # ONE tiny request; captures rate/quota headers verbatim
python update_sensenova_token_plan_models.py --rate-limit-response sensenova_429.json   # learn from a saved 429 (FREE_QUOTA_EXHAUSTED etc.)
python update_sensenova_token_plan_models.py --print-litellm                    # preview LiteLLM fragment

# Z.AI (OpenAPI schema + pricing page are public; rate limits need a signed-in browser):
python update_zai_free_models.py                                                # live OpenAPI catalog + pricing page
python update_zai_free_models.py --no-openapi-refresh --no-pricing-refresh      # round-trip refresh (no network)
python update_zai_free_models.py --scrape-rate-limits --headed                  # sign in once; exact per-model RPM/TPM/RPD
python update_zai_free_models.py --scrape-rate-limits                           # later runs reuse the persistent session
python update_zai_free_models.py --scrape-rate-limits --dump-rate-network zai_net.json --dump-rate-text zai_page.txt   # inspect backing API
python update_zai_free_models.py --probe-headers glm-4.7-flash                  # ONE tiny request; captures rate/quota headers verbatim (needs ZAI_API_KEY)
python update_zai_free_models.py --rate-limit-response zai_429.json             # learn from a saved 429 (code 1303/1304/1305/1308, next_flush_time)
python update_zai_free_models.py --print-litellm                                # preview LiteLLM fragment

# Agnes AI (docs are public; live /v1/models + platform console need AGNES_API_KEY / sign-in):
python update_agnes_free_models.py                                              # official MODEL_CATALOG.md + TOKEN_PLAN_FAQ.md
python update_agnes_free_models.py --no-doc-refresh --no-live-models            # round-trip refresh (no network)
export AGNES_API_KEY="sk-..."
python update_agnes_free_models.py                                              # + best-effort live /v1/models merge
python update_agnes_free_models.py --scrape-platform --headed                   # account-specific limits (sign in once)
python update_agnes_free_models.py --scrape-platform                            # later runs reuse the persistent session
python update_agnes_free_models.py --scrape-platform --dump-platform-network agnes_net.json --dump-platform-text agnes_platform.txt   # inspect backing API
python update_agnes_free_models.py --print-litellm                              # preview LiteLLM fragment

# OrcaRouter (public Free-router page + seed aliases work WITHOUT a key; /v1/models needs
# ORCAROUTER_API_KEY; exact workspace/per-model rate limits come from signed-in observation or a probe):
python update_orcarouter_free_models.py                                               # bootstrap: seed free aliases + live Free-router page
export ORCAROUTER_API_KEY="or-..."
python update_orcarouter_free_models.py                                               # + live /v1/models merge
python update_orcarouter_free_models.py --no-model-refresh --no-router-page-refresh   # round-trip refresh (no network)
python update_orcarouter_free_models.py --scrape-workspace --headed                  # account/workspace rate limits (sign in once)
python update_orcarouter_free_models.py --scrape-workspace                           # later runs reuse the persistent session
python update_orcarouter_free_models.py --probe-headers deepseek/deepseek-v4-flash-free  # ONE tiny request; captures rate/Retry-After headers verbatim
python update_orcarouter_free_models.py --print-litellm                              # preview LiteLLM fragment

# Requesty (public Free Models/pricing pages work WITHOUT a key; authenticated /v1/models
# is approval-scoped and needs REQUESTY_API_KEY; org usage + probe are optional):
python update_requesty_free_models.py                                                # bootstrap: 12 seeded $0 routes + live plan pages (200 RPD)
export REQUESTY_API_KEY="req_..."                                                    # user's real key prefix
python update_requesty_free_models.py                                                # live /v1/models → key-approved zero-price routes
python update_requesty_free_models.py --no-model-refresh --no-plan-refresh           # round-trip refresh (no network)
python update_requesty_free_models.py --fetch-org-usage                              # today's org usage (analytics observation only)
python update_requesty_free_models.py --probe-headers nvidia/nemotron-3.5-lightning-30b-a3b  # ONE tiny request; captures rate/quota headers verbatim
python update_requesty_free_models.py --print-litellm                                # preview LiteLLM fragment (provider-pinned only by default)
python update_requesty_free_models.py --no-litellm-pinned-only --print-litellm        # include managed $0 IDs too

# Poolside (models page is public — preview status confirmed without a key; authenticated
# /v1/models + platform observation need POOLSIDE_API_KEY / sign-in):
python update_poolside_free_models.py                                               # bootstrap: public preview status + Laguna S 2.1 / XS 2.1 seeds
export POOLSIDE_API_KEY="plsid_..."                                                  # user's real key prefix
python update_poolside_free_models.py                                               # live /v1/models → key-visible model IDs
python update_poolside_free_models.py --no-model-refresh --no-preview-refresh        # round-trip refresh (no network)
python update_poolside_free_models.py --scrape-platform --headed                    # account-specific limits (sign in once)
python update_poolside_free_models.py --scrape-platform                             # later runs reuse the persistent session
python update_poolside_free_models.py --probe-headers poolside/laguna-s-2.1          # ONE tiny request; captures rate/quota headers verbatim
python update_poolside_free_models.py --print-litellm                               # preview LiteLLM fragment

# OpenXLab Intern / 浦语 ChatAPI (bootstrap seeds official model table; authenticated
# /api/v1/models + alias refresh need OPENXLAB_INTERN_API_KEY; Intern tokens are valid 6 months):
python update_openxlab_intern_free_models.py                                        # bootstrap: 10 documented models, 30 RPM/user, billing=unknown
export OPENXLAB_INTERN_API_KEY="your-token"                                          # Bearer Intern ChatAPI token (NOT OpenXLab AK/SK)
python update_openxlab_intern_free_models.py                                        # live /api/v1/models → key-visible models + ref_model alias targets
python update_openxlab_intern_free_models.py --billing-mode free                    # only if your console confirms zero billing for Intern API
python update_openxlab_intern_free_models.py --no-model-refresh                     # round-trip refresh (no network)
python update_openxlab_intern_free_models.py --probe-headers intern-s2-preview-397b # ONE tiny request; captures rate/quota headers verbatim
python update_openxlab_intern_free_models.py --print-litellm                        # preview LiteLLM fragment (pinned versions only)
python update_openxlab_intern_free_models.py --no-litellm-pinned-only --print-litellm # include moving *-latest aliases too

# 2. Review what changed
#    - Which models appeared or disappeared?
#    - Did limits shift?
#    - Any models approaching expiry? (gemini `last_models_refresh`,
#      nvidia `update_state`, vercel `removed_since_previous_refresh`,
#      opencode `diagnostics.live_freeish_ids_not_currently_free_in_pricing_table`,
#      openrouter `diagnostics.expired_free_model_ids_excluded`)

# 3. Regenerate the gateway config (from docs/guides/)
#    python generate_from_inventories.py --providers-root ../providers \
#        --base-config litellm.yaml --out-dir ./
#    - Add/remove model groups, adjust timeouts/parallel caps/fallback
#      ordering, remove expired models via the generator + provider lane configs

# 4. Update litellm-multi-provider.md with the WHY
```

## Limit Semantics (converged schema)

Every provider JSON now carries a top-level **`limit_semantics`** block that
normalizes "what limits exist and how they reset" so the gateway generator (and a human
reviewing `selection-report.json`) can compare providers / emit quotas on the same axis. It is always
top-level (NOT `provider.limit_semantics`, and NOT the key `limits` — Gemini's
existing top-level per-model `limits` map must not collide with it).

```json
"limit_semantics": {
  "throughput":         { "rpm": null, "rps": null, "tpm": null },
  "hard_usage_windows": {
    "rpd": null,
    "requests_per_month": null,
    "reset": {
      "type": null,            // "daily" | "monthly" | null
      "timezone": null,        // e.g. "America/Los_Angeles" — Pacific for Gemini
      "next_reset_at": null,   // ALWAYS null in committed state (no zoneinfo dep)
      "rule": "..."            // prose: the actual reset rule, never implied
    }
  },
  "credit_allowance":   { "usd": null, "window": null, "reset_policy": "..." },
  "capacity_estimates": null,
  "notes": ["..."]
}
```

Table of semantics per provider (what "limit" means, honored by the updaters):

| Provider | RPM | RPD | Reset rule | Credit model |
|----------|-----|-----|------------|--------------|
| Gemini | per-model (limits map) | hard daily per project | midnight Pacific (`America/Los_Angeles`) | free tier, daily reset |
| OpenRouter | 20 **account-wide** (never per deployment) | 50 or 1000 by confirmed tier | daily, **clock unknown — never assume midnight UTC** | $10+ top-up raises RPD (only /credits confirms) |
| GroqCloud | per-model (Free-plan table) | per-model (Free-plan table) | daily windows; **fixed clock not documented** — use `x-ratelimit-reset-requests` runtime header | none — hard quotas only (no dollar credit pool) |
| Kilo | **not RPM** — 200/hour/**IP** shared across all free models | **none published** | hourly window; **no fixed reset clock documented** | none — zero-cost free models, no balance consumed |
| NVIDIA | per-account snapshot, non-guaranteed trial ceiling | **null — never invented** | none published | one-time Build credits, then pay-as-you-go |
| Zen | null (not published) | null | none published | free tier via pricing table |
| Mistral | org-scoped (from admin/docs, informational) | null | monthly billing period | $10/mo included credit, resets next billing period |
| Cloudflare | task/model-specific (default text generation 300) | **none** — shared 10,000 Neurons/day/account | **exactly 00:00 UTC** (documented clock) | none — Neuron budget, not dollars; exhaustion fails, never bills |
| SiliconFlow | **per-model** (fixed for free models; e.g. chat 1000–10,000, embedding 2000–10,000) | per-model RPD/TPD/IPD where published (Model Plaza) | daily window; **clock/timezone NOT documented — never guess** | none — free models are zero-cost; fixed limits, independent of spending tier (L0–L5) |
| SenseNova | none published (RPM only if /models provides) | none — quota is calls-or-points per 5h | **5-hour sliding window; no fixed reset clock** (global 1,500 calls/model; CN 60,000 points) | $0 public beta — throttles on exceed (FREE_QUOTA_EXHAUSTED), never bills |
| Z.AI | **account-specific** (signed-in z.ai/manage-apikey/rate-limits; not public) | account-specific RPD | **none public** — no invented clock; error code 1308 may return `next_flush_time` | no credit window — the three Flash models are $0 input+output; optional Web Search tool ($0.01/use) still bills |
| Agnes | **text 30 public / 20 actual RPM; image resolution-dependent (1K 20, 2K 10, 3K/4K 1); video 1** — all actual | **none public** (rpd null; 28,800/day etc. are derived capacity, not quotas) | **minute RPM window; no public daily/weekly reset** | $0/month Free/default tier; per-token $0/M not explicitly published — same key type shares one pool (7 keys do NOT multiply quota) |
| OrcaRouter | **null (not published)** — free usage is rate-constrained, not RPM-documented; workspace limit scales with lifetime paid, per-model may be stricter | **null** — no fixed consumable RPD / monthly call allowance | **none public** — no fixed reset clock; HTTP 429 + `Retry-After`, access restores automatically (renewing rate pool, not a finite balance) | $0 free aliases never touch wallet balance; virtual `orcarouter/free` difficulty-routed $0 — keys share the workspace pool (3 keys do NOT multiply quota) |
| Requesty | **null (not published/imposed)** — Requesty docs state no general gateway RPM/TPM; upstream provider 429s may still apply | **200 hard (plan allowance, shared across free-model usage; scope per key/user/org not specified)** | **daily**; exact clock/timezone **null — never assumed** (fixed reset clock not found in public docs) | $0/month Free plan, no credit card — allowance is a request quota (200/day), not a dollar credit; derived 7d/30d capacity flagged `is_monthly_quota: false` |
| Poolside | **null (not published)** — limits are account-specific, not one universal number; Poolside can raise limits on request | **null** — no hard RPD/monthly quota documented | **null** — no fixed reset clock/timezone documented | $0 **temporary preview** (`temporary_zero_cost_preview`, permanent free tier = **false**); no monthly dollar credit — free access can end independently of any quota window |
| OpenXLab Intern | **30 RPM/user (documented public default), tpm null — no universal numeric TPM published; error `-20053` fires on exceeding requests/min OR tokens/min** | **null** — no hard RPD/monthly request quota documented | **null** — no fixed reset clock/timezone documented (frequency window, `429`-style, not a dated quota) | **unknown — NOT documented** (`account_billing.mode: unknown`, `free_router_eligibility: null`); docs publish access/models/rate limits but no universal price schedule → strict-$0 router must wait for `--billing-mode free` (account-confirmed); Intern tokens valid **6 months**; OpenXLab AK/SK ≠ Intern Bearer token |
| Vercel | null (not published) | null | 30 days after first gateway request | $5/mo credit window; zero-price models don't touch it |

Rules of the road:
- `next_reset_at` is always `null` in committed JSON; the reset rule lives in
  `reset.rule` (or `reset.timezone` for Gemini's Pacific midnight). No
  zoneinfo/date arithmetic in reference data.
- A missing/unknown number is `null`, never a guess. Updaters that cannot learn
  a window leave it null and say so in `notes`.
- `capacity_estimates` holds derivation context when it exists (Mistral's
  budget-vs-capacity model); it is `null` elsewhere.

## Providers

| Provider | State JSON | Lane Config | Updater (co-located) |
|----------|-----------|-------------|----------------------|
| Google Gemini | `gemini/gemini_free_tier_limits.json` | `gemini/gemini_lane_config.json` | `gemini/update_gemini.py` |
| NVIDIA Build (hosted NIM) | `nvidia/nvidia_build_free_models.json` | _(per-model routing lives in the JSON itself)_ | `nvidia/update_nvidia_build_models.py` |
| OpenCode Zen | `opencode/opencode_zen_free_models.json` | _(per-model `litellm{}` + protocol in records)_ | `opencode/update_opencode_zen_free_models.py` |
| OpenRouter | `openrouter/openrouter_free_models.json` | _(multi-key; account-wide shared limits; `OPENROUTER_KEY_N` are key slots that may share one account — never assumed distinct)_ | `openrouter/update_openrouter_free_models.py` |
| GroqCloud | `groq/groq_free_models.json` | _(hard quota model: RPM/RPD/TPM/TPD + audio; console-exact via Playwright)_ | `groq/update_groq_free_models.py` |
| Kilo Code AI Gateway | `kilo/kilo_gateway_free_models.json` | _(shared 200 req/hour/IP gateway quota; zero-cost models; virtual auto router)_ | `kilo/update_kilo_gateway_free_models.py` |
| Mistral | `mistral/mistral_free_mode_models.json` | _(org-scoped limits; capacity estimates per model)_ | `mistral/update_mistral_free_mode_models.py` |
| Cloudflare Workers AI | `cloudflare/cloudflare_workers_ai_free_models.json` | _(Neurons/day shared budget; RPM separate; hard-vs-derived capacity)_ | `cloudflare/update_cloudflare_workers_ai_free_models.py` |
| SiliconFlow | `siliconflow/siliconflow_free_models.json` | _(account-level, fixed per-model quotas; independent — not a shared pool)_ | `siliconflow/update_siliconflow_free_models.py` |
| SenseNova | `sensenova/sensenova_token_plan_models.json` | _(regional global/cn; 1,500 calls or 60,000 points per 5h sliding window; special models excluded)_ | `sensenova/update_sensenova_token_plan_models.py` |
| Z.AI | `zai/zai_free_models.json` | _(3 $0 Flash models; exact RPM/TPM/RPD account-specific, not public; tools billed separately)_ | `zai/update_zai_free_models.py` |
| Agnes AI | `agnes/agnes_free_models.json` | _(free/default RPM pool — public 30/actual 20 text, image 1K/2K/3K/4K, video 1; same-type keys share one pool; paid Token Plans recorded for comparison only)_ | `agnes/update_agnes_free_models.py` |
| OrcaRouter | `orcarouter/orcarouter_free_models.json` | _(virtual `orcarouter/free` difficulty router + concrete free aliases; keys share the workspace pool — do NOT multiply quota)_ | `orcarouter/update_orcarouter_free_models.py` |
| Requesty | `requesty/requesty_free_models.json` | _(Free-plan 200 RPD hard daily allowance + zero-price routes; managed-vs-provider-pinned distinction; upstream limits tracked separately)_ | `requesty/update_requesty_free_models.py` |
| Poolside | `poolside/poolside_free_models.json` | _(temporary zero-cost preview — Laguna S/XS 2.1; no universal quota; account-scoped observation only; M.1 not auto-carried forward)_ | `poolside/update_poolside_free_models.py` |
| OpenXLab Intern | `openxlab/openxlab_intern_models.json` | _(Intern/浦语 ChatAPI — 30 RPM/user public default, -20053 frequency error, ref_model alias targets refreshed live; billing unknown until account-confirmed; 6-month token validity)_ | `openxlab/update_openxlab_intern_free_models.py` |
| Vercel AI Gateway | `vercel/vercel_ai_gateway_free_models.json` | _(single key; two-resource free model)_ | `vercel/update_vercel_ai_gateway.py` |

## File Conventions

### Gemini limits JSON (`gemini/gemini_free_tier_limits.json`)

Captures what the provider API exposes (or what we've observed from 429 responses):

| Field | Description |
|-------|-------------|
| `available_models` | Full model inventory from provider's API |
| `limits.{model_id}.rpm` | Requests per minute (observed or documented) |
| `limits.{model_id}.tpm` | Tokens per minute (observed or documented) |
| `limits.{model_id}.rpd` | Requests per day (observed or documented) |
| `limits.{model_id}.confidence` | `authoritative_project_quota` (Cloud Quotas API), `high` (from our own 429), `medium` (community), `unknown` |
| `limits.{model_id}.provenance` | Where this value came from |
| `last_models_refresh` | When `available_models` was last fetched |
| `last_quota_observation` | When a 429 payload last updated a limit value |

### Gemini Cloud Quotas (V3.0)

The Gemini updater can pull **authoritative per-project limits** from the Google
Cloud Quotas API instead of relying on community-observed values:

```text
GET https://cloudquotas.googleapis.com/v1/projects/{PROJECT_NUMBER}/locations/global/
    services/generativelanguage.googleapis.com/quotaInfos
```

This endpoint requires **OAuth** (`cloudplatform` scope + `cloudquotas.quotas.get`
IAM permission) — the Gemini API key does NOT authenticate it. Token resolution
order: `--access-token` → `GOOGLE_OAUTH_ACCESS_TOKEN` / `GOOGLE_ACCESS_TOKEN` →
`gcloud auth application-default print-access-token` → `gcloud auth print-access-token`.

When merged, each model entry gains:

```json
{
  "rpm": 5,
  "provenance": "google_cloud_quotas_api",
  "confidence": "authoritative_project_quota",
  "quota_tier": "FreeTier",
  "cloud_quota_project_number": "123456789012",
  "cloud_quota_ids": {
    "rpm": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
  }
}
```

Notes:
- `--quota-tier` selects which tier to import (default `free`; also `Tier1`, `all`).
  Only quota IDs suffixed with your tier are imported.
- Non-`global` locations are skipped so a region-specific value is never mistaken
  for the global limit.
- 429 QuotaFailure parsing remains as a fallback when Cloud Quotas is unavailable.

### NVIDIA Build model inventory (`nvidia/nvidia_build_free_models.json`)

NVIDIA uses a per-model inventory list (schema_version `1.2`) rather than a
`limits{}` table — each entry carries its own `litellm{}` block and curated
metadata:

```json
{
  "api_model_id": "moonshotai/kimi-k3",
  "category": "chat_completion",
  "free_endpoint": true,
  "downloadable": true,
  "context_window_tokens": 1048576,
  "supports_tool_calling": true,
  "litellm": {
    "route_type": "nvidia_nim_chat",
    "model": "nvidia_nim/moonshotai/kimi-k3",
    "api_base": "https://integrate.api.nvidia.com/v1",
    "rpm": 40,
    "tpm": null
  }
}
```

| Field | Description |
|-------|-------------|
| `models[].api_model_id` | NVIDIA model ID (also `catalog_slug`) |
| `models[].category` | `chat_completion`, `embedding`, `redirect`, `specialized_nonstandard`, `unknown_openai_compatible` |
| `models[].free_endpoint` / `downloadable` | From the Build catalog (needs `--scrape-build`) |
| `models[].litellm.route_type` | `nvidia_nim_chat` (reviewed) vs `nvidia_nim_chat_unverified` (auto-discovered) |
| `models[].litellm.rpm` | Account snapshot when `--scrape-account-rate`/`--rpm` applied |
| `models[].context_window_tokens` | `nvidia_v1_models` or `official_nvidia_api_docs` provenance |
| `models[].official_nvidia_docs` | Raw + parsed specs from `docs.api.nvidia.com/nim/reference/` |
| `update_state.models_api` | Live `/v1/models` reconcile result + rate-limit headers |

Source priority (strongest first): authenticated `/v1/models` → official
`docs.api.nvidia.com` reference pages → signed-in Build catalog/account →
existing curated JSON. **TPM/RPD are never invented** — NVIDIA doesn't expose
them programmatically, so they stay `null` unless documented.

This is a **single API key** provider — unlike Gemini's 7-key rotation, the
updater emits one deployment per model with `api_key: os.environ/NVIDIA_NIM_API_KEY`.
Model-list churn alert: NVIDIA regularly adds/deprecates hosted models; run the
updater periodically and watch `update_state.models_api.returned_model_count` +
non-global `model` dimensions for drift.

### Vercel AI Gateway inventory (`vercel/vercel_ai_gateway_free_models.json`)

Two-resource free model inventory (schema_version `1.0`). Vercel's free tier is
**two separate things**, and the inventory tracks both:

1. **Zero-price models** — the model's own pricing is all-zero across
   input/output/cache/fast/tiers (checked recursively over every numeric
   pricing field). These do NOT burn the credit; their constraint is
   unpublished per-model rate limits.
2. **The $5/30-day gateway credit** (`free_resources.monthly_gateway_credit`)
   — pays any non-zero-priced usage; the window "refreshes 30 days after the
   first AI Gateway request in a window" (user-confirmed 2026-08-28).

```json
{
  "id": "inclusionai/ling-3.0-tiny-free",
  "type": "language",
  "free": true,
  "pricing_kind": "zero",
  "free_detection_signals": ["models_api_tag_free", "model_id_explicit_free"],
  "rate_limits": { "rpm": null, "tpm": null, "rpd": null, "tpd": null },
  "budget": { "cost_per_1k_tokens": { "input": 0, "output": 0 } },
  "capacity": { "tokens_per_minute_estimate": "((rpm_unknown) * avg_input_tokens) - output_tokens_in_response" },
  "litellm": {
    "provider": "vercel_ai_gateway",
    "model": "vercel_ai_gateway/inclusionai/ling-3.0-tiny-free",
    "api_key_env": "VERCEL_AI_GATEWAY_API_KEY"
  }
}
```

| Field | Description |
|-------|-------------|
| `free_models[].type` | `language` (LiteLLM-eligible) vs non-language (excluded from YAML) |
| `free_models[].free_detection_signals` | Why this model qualified: `models_api_tag_free`, `model_id_explicit_free`, `models_api_zero_input_output_price`, `vercel_filtered_free_catalog_ui` |
| `free_models[].pricing_kind` | `zero` (no credit burn) vs `nonzero` (credit-consuming but free-listed) vs `unpublished` |
| `free_models[].budget` / `capacity` | Per-model pricing summary + token-capacity estimate |
| `free_models[].rate_limits` | Note intentionally `null` — Vercel publishes no stable numeric free-tier limits |
| `capacity_for_credit` | Mistral-style light/normal/agentic profiles given the $5 credit window |
| `free_resources` | `monthly_gateway_credit` ($5/30d, rolling) — replaces the old single `provider.free_tier` note |
| `provider.limit_semantics` → `credit_allowance` | $5/30d, "refreshes 30 days after the first AI Gateway request in a window" |
| `detection.*` | Counts + rules applied on this refresh |
| `removed_since_previous_refresh` | Models that no longer qualify |

Whether a model is **included** (listed) is separate from whether its pricing is
zero: a free-listed model with nonzero pricing (e.g. the
`minimax/minimax-m3-free` family) is still recorded — `pricing_kind: nonzero` —
and flagged via `models_api_nonzero_pricing_free_listed`, because it consumes
credit and changes capacity math. Inclusion is decided by the free-listing
signals; `pricing_kind` labels the consequence. Zero pricing requires **all**
numeric pricing fields to be zero (absent is fine); one nonzero image/audio unit
keeps the model `nonzero`.

The models endpoint needs no auth; passing `VERCEL_AI_GATEWAY_API_KEY` /
`AI_GATEWAY_API_KEY` is optional. `--scrape-free-catalog` requires Playwright
and cross-checks exact ids against Vercel's rendered filtered catalog. Live
refresh: `python update_vercel_ai_gateway.py --no-auth`.

### OpenCode Zen inventory (`opencode/opencode_zen_free_models.json`)

Sources, in priority order:

1. **Zen pricing table** (`opencode.ai/docs/zen/`) — the ONLY authority for
   free status. A model is free only when its Input AND Output are `Free`.
2. **Zen endpoint table** — maps display name → Model ID → endpoint + protocol.
3. **Live `/zen/v1/models`** — confirms the ID is currently served.
4. **Models.dev** (`models.dev/models.json`) — enrichment ONLY (context/output
   limits, reasoning/tool/structured-output capabilities). Models.dev pricing
   never decides free status.

Free status is `free_status: authoritative_opencode_zen_pricing_table`. The
updater deliberately ignores `-free` suffixes in the live list: temporary free
aliases can appear there without being in the pricing table. Discrepancies are
logged, not silently accepted, in:

```json
"diagnostics": {
  "live_freeish_ids_not_currently_free_in_pricing_table": ["..."],
  "removed_since_previous_refresh": ["..."]
}
```

`big-pickle` is intentionally absent from `MODELS_DEV_ALIASES` (OpenCode calls
it a stealth model); `ling-3.0-tiny-free` is left to name-based matching until a
stable canonical ID exists. $0/null RPM/TPM/RPD/TPD fields are preserved across
refreshes via `preserve_observed_limits` — the docs publish no numeric
per-model quota, so the updater never invents one.

LiteLLM routing: all currently-free Zen models use the OpenAI-compatible
`/zen/v1/chat/completions` endpoint, so records carry
`litellm.model: openai/<model_id>` + `api_base: https://opencode.ai/zen/v1`.
Non-chat-completions protocols (e.g. `muse-spark-1.2-contributor-free` →
`openai_responses`) get `recommended_route: protocol_specific_manual_configuration`
and are excluded from the generated YAML.

### OpenRouter free inventory (`openrouter/openrouter_free_models.json`)

Sources, in priority order:

1. **Official Free Models collection** (`openrouter.ai/collections/free-models`,
   preserved as `raw_source_responses.free_collection_page`) — the authoritative
   free-list signal. A model on it is free even without the `:free` suffix and
   even if it is non-text (image/video/audio).
2. **`/api/v1/models?output_modalities=all`** (authenticated) — model ID, canonical
   slug, pricing across **all billable dimensions** (prompt, completion, request,
   image, audio, web_search, internal_reasoning, cache), context, top-provider
   limits, architecture/modalities, supported parameters, `per_request_limits`,
   expiration.
3. **`/api/v1/key`** (authenticated, **per detected account**) — safe account
   fields (`is_free_tier`, usage, budget); the deprecated `rate_limit` field is
   deliberately dropped.
4. **Per-model `/endpoints`** (`--refresh-endpoints`) — provider-specific
   endpoint details.
5. **`/api/v1/credits`** (per-account management key) — auto-detects the
   documented free-tier daily cap: **20 RPM shared, 50 RPD <$10 credits,
   1000 RPD ≥$10**.
6. Official free-tier policy docs. TPM is never invented.

**Multiple accounts (lane rotation):** each `OPENROUTER_KEY_N` is its own
OpenRouter account with an optional `OPENROUTER_MANAGEMENT_KEY_N` management
key (primary = `OPENROUTER_API_KEY` + `OPENROUTER_MANAGEMENT_API_KEY`). The
credential strings are used for API calls only and are **never written to the
JSON**. `key_accounts[]` records each account's observable state —
`key_number`, `key_env`, `management_key_present`, safe `key_state`, `credits`
totals, `free_model_limits` (incl. `tier_source`), `checked_at` — so the fleet
knows which key has ≥$10 purchased and which hasn't. To raise a key to the
$10+ tier: set its management key, re-run; the management `/credits` check is
the **only** tier source that counts as "confirmed". When a management key is
later absent but a prior run confirmed the account, that earlier tier is
preserved as `last_confirmed_free_model_limits`. The aggregate
`account_free_model_limits.rpd` is the conservative **minimum** across
accounts (1000 only when *every* detected account is confirmed ≥$10) so one
$10+ lane can never over-credit the fleet.

Free detection iterates four candidate sources: the official Free Models
collection, the `openrouter/free` router, explicit `:free`/`(free)` variants,
and current zero-price `/models` records. A model is free when it is
**authoritatively on the official Free Models collection** (so a model that
became free without the `:free` suffix — including non-text image/video/audio
models — is not missed) OR it is an explicit free variant whose **every**
present numeric price field is 0 (across
prompt/completion/request/image/audio/web_search/internal_reasoning/cache), so a
`:free` model with a nonzero `image` unit stays PAID. `:free`/`(free)` are
recorded as signals only; `official_free_models_collection` is the free-list
signal. Non-listed image/video/audio models are not called free on zero
prompt/completion alone — an explicit free marker plus full billable-dimension
validation is required.

Free image/video/audio models are **kept in `free_models[]`** (not deleted for
being non-text); a separate `chat_text_output_free_models[]` text-output chat
subset is maintained for LiteLLM routing. The `openrouter/free` router lives
separately under `virtual_free_router[]` (`virtual_router: true`), not in
`free_models[]`. `--offline` rebuilds everything from the previous run's
preserved `/models` payload + free-collection page with no network and no keys.

Context is stored both as the model's own `context_length_tokens`
and the `top_provider`'s served limit — the top-provider value is safer for
routing (e.g. Nemotron 3 Super is natively 1M but OpenRouter serves 262K).

The **20 RPM and the 50/1000 RPD are account-wide free-model quotas**, so the
YAML fragment emits the 20 RPM only as a comment, never per deployment (N
models × 20 RPM would be wrong), and RPD is never multiplied by API-key count.
Expired `:free` variants (explicit `expiration_date` in the past) are
auto-excluded and listed in `diagnostics.expired_free_model_ids_excluded`
unless `--include-expired`.

### GroqCloud Free inventory (`groq/groq_free_models.json`)

Groq Free has **no dollar-credit model** — it is hard rate/usage quotas per
organization: RPM + RPD + TPM + TPD, plus ASH/ASD **audio** quotas for Whisper
(both Whisper models: RPM 20, RPD 2,000, ASH 7,200s, ASD 28,800s ≈ 8h audio/day;
TPM/TPD are null for them). The published table is the organization-level base;
exact org limits can differ and a project can impose lower ones.

Source priority (strongest first) — makes the account-vs-table hierarchy
explicit, matching `provider.free_plan` + `source_priority` in the JSON:

1. **Signed-in Console limits** (`--scrape-console-limits [--project-limits]`,
   Playwright, persistent profile) — watches the browser's JSON network
   responses rather than scraping text; records `console_exact_limits` (org or
   project scope) per model.
2. **One real inference response** (`--probe-headers MODEL`) — sends a 1-token
   `"Hi"` request and captures Groq's documented rate-limit headers into
   `observed_account_headers.interpreted` (RPD limit/remaining, reset
   countdowns, TPM limit/remaining). Consumes exactly one request; never run by
   default.
3. **Official Free Plan table** (`console.groq.com/docs/rate-limits`) — 13
   documented entries with RPM/RPD/TPM/TPD/ASH/ASD. The HTML parser uses a
   header match when the page exposes column titles, else falls back to the
   positional 7-column form (column order is stable:
   [model, rpm, rpd, tpm, tpd, ash, asd]) — records `header_mode` per refresh.
4. **Live `/openai/v1/models`** (`GROQ_API_KEY`) — exact model metadata
   (context window, max completion tokens, active status); `--refresh-model-details`
   additionally fetches `/models/{id}` per model.

Reset semantics are handled honestly: Groq documents RPD/TPD as **daily**
windows but publishes **no fixed reset clock/timezone**, so nothing is invented —
each model's `reset_semantics` stores the daily/hour window and, for RPD, the
`runtime_reset_header` (`x-ratelimit-reset-requests`) as the authoritative
runtime source. `derived_capacity` is quota-based, not dollar-based:
`max_requests_per_30d_if_daily_quota_fully_used` (RPD×30), `max_tokens_...`
(TPD×30), and `max_audio_hours_per_day`/`..._per_30d` (ASD/3600, ASD×30/3600).

`free_plan_limits` is deliberately a flat {field: value} map (source, scope
`organization_base_plan`); `console_exact_limits` and
`observed_account_headers` override it per field in the emitted LiteLLM
fragment (`effective()`). Whisper routes to `audio_transcription` (excluded
from chat YAML); compound models use `compound_chat`; prompt-guard/safeguard
use `safety_chat`; everything chat-eligible gets `groq/<model>` deployments via
`GROQ_API_KEY`. The updater is a single primary key (
`GROQ_API_KEY`) + optionally 7 lane keys (`GROQ_KEY_1..7`, each presumed its
own Groq org — verify before multiplying caps); lane keys are never written to
the JSON.

### Kilo Code AI Gateway inventory (`kilo/kilo_gateway_free_models.json`)

Two distinct products, tracked separately (schema_version `1.0`):

1. **Concrete free models** — the live catalog rule is Kilo's own `isFree`
   flag from `/models`, which is **authoritative**: `isFree: false` is never
   admitted, even when `pricing.prompt`/`pricing.completion` are zero (that
   zero-token test otherwise lets per-generation/per-media paid models through,
   e.g. Google Lyria music generation). When `/models` omits `isFree`, a model
   is accepted only for an explicit `:free` ID suffix or via
   `DOCUMENTED_FREE_MODEL_IDS` — pricing alone is never used to infer freedom.
   `free_detection_signals` lists which signals fired for each model. Every
   concrete entry carries `free: true`, `is_free_from_api`, `consumes_kilo_balance: false`,
   and the raw `/models` record is preserved under `raw_models_api` (so `isFree`
   stays auditable). The landing free-models page is a 60-second-revalidated
   human cross-check, never the source of truth.
2. **`kilo-auto/free`** — a documented **virtual** dynamic router
   (`virtual_model: true`, `routing.dynamic: true`), not a normal model, with a
   data-handling warning (may route to providers that train on prompts — NVIDIA
   endpoints included). Counted separately
   (`counts.virtual_free_models`, never blended into the concrete count).

`/models` and `/providers` are **public** (no key), so a full live refresh needs
no credentials — the updater runs to completion offline. `KILO_API_KEY` is only
used for inference and for the optional `--probe-headers MODEL` (one tiny
request; returns only ratelimit/rate-limit/quota/retry-after headers verbatim,
**uninterpreted** because Kilo documents no header schema comparable to Groq's).

The key quota — shared **200 requests/hour/IP across ALL Kilo free-model
requests, authenticated or anonymous** — is refreshed (`authoritative_kilo_docs`
when the regex parses, `verified_fallback` otherwise) and recorded in
`gateway_free_quota` + `gateway_free_quota_source`. Honesty rules:
`rpm: 200` is never emitted (that would be wildly wrong), and the "sustainable"
3.333 RPM is never emitted by default either — Kilo enforces per hour, not per
minute. `derived_capacity` (3.333 avg RPM, 4,800/day, 144,000/30d) is explicit
capacity math, not an RPD/month reset quota, and upstream providers can clamp
it lower. `--emit-conservative-rpm` is the opt-in that writes
`floor(hourly/60)` = 3 RPM per deployment with a comment explaining it's
stricter than the native hourly limit.

LiteLLM: Kilo is OpenAI-compatible, so the fragment emits
`model: openai/<model_id>`, `api_base: https://api.kilo.ai/api/gateway`,
`api_key: os.environ/KILO_API_KEY`. Single primary key (`KILO_API_KEY`) +
optional `KILO_KEY_1..7` lanes — but the hourly quota is **shared per IP**, so
lane keys do NOT create separate 200/hour buckets (rotate for identity/
aliasing, not for capacity).

### Cloudflare Workers AI inventory (`cloudflare/cloudflare_workers_ai_free_models.json`)

Cloudflare is the cleanest fit in this repo for the **hard-quota vs
budget-derived-capacity** distinction (schema_version `1.0`). The free allowance
is explicit and account-scoped: **10,000 Neurons/day/account**, resetting
**exactly 00:00 UTC** (documented clock — one of only two providers here with a
real timezone; the other is Gemini's Pacific midnight). It applies on both
Workers Free and Paid; on Free, exhausted Neurons make inference **fail**, not
bill.

```json
"free_allocation": {
  "neurons_per_day": 10000,
  "scope": "account_shared_across_models",
  "reset": { "frequency": "daily", "clock": "00:00", "timezone": "UTC" },
  "hard_rpd": null
}
```

Key honesty rules:

- **RPD is none** (`"hard_rpd": null`). Whatever requests/day a model "supports"
  is **derived capacity**, never a quota. The updater converts Cloudflare's
  published per-M input/output Neuron costs into `estimated_neurons_per_request`
  and `estimated_requests_per_day_from_neuron_budget` per profile
  (`light_chat` 1K/0.5K, `normal_chat` 4K/1K, `agentic_coding` 16K/4K), each
  flagged `"is_hard_rpd": false`. Example (validated against Cloudflare's own
  examples): `@cf/openai/gpt-oss-20b` ≈ 100 Neurons/request → ~99 req/day;
  `@cf/ibm-granite/granite-4.0-h-micro` ≈ 16.33 → ~612 req/day.
- **RPM is separate from the Neuron budget** and task/model-specific: default
  text generation 300, embeddings 3000, ASR 720, image-to-text 720,
  classification 2000, summarization 1500, image/text-to-image 720, translation
  720 (`task_rate_limits_rpm`), with per-model overrides (`MODEL_RPM`, e.g.
  kimi-k2.6/2.7-code 20). No TPM/TPD are published (`null`).
- **Paid-only models are excluded, not assumed free.** `paid_billing_required_models`
  (from the pricing page's "paid billing method" callout, fallback set listed in
  the updater) sets `free_plan_access: false` + `free_plan_access_reason:
  "requires_paid_billing_method"` — this catches kimi-k2.6/2.7-code, glm-5.2/5.3,
  deepseek-v4-flash/pro. Cloudflare's own callout (July 2026) moved resource-heavy
  frontier models to Workers Paid.
- `limit_semantics` matches this: `throughput.rpm` task/model-specific,
  `hard_usage_windows` RPD/RPM-null with `reset.rule` pointing at
  `free_allocation.reset` (next_reset_at baked by the script — real clock, not a
  guess), `credit_allowance` describing exhaustion-fails-not-bills. `capacity_estimates`
  carries the "these are derived, not RPD" note.

LiteLLM: two generator modes.
`--litellm-mode openai-compatible` (default, recommended) emits Cloudflare's
**official OpenAI-compatible endpoint** —
`model: openai/<model_id>`, `api_base:
https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1`
(`CLOUDFLARE_WORKERS_AI_OPENAI_BASE`), `api_key: os.environ/CLOUDFLARE_API_TOKEN`,
plus `rpm:` and the shared-budget comment. `--litellm-mode native` emits
LiteLLM's native `cloudflare/<model_id>` form (`CLOUDFLARE_API_KEY` +
`CLOUDFLARE_ACCOUNT_ID`); kept available but defaulted off due to recent
compatibility reports with newer Workers AI response formats. Only
`free_plan_access` + text-generation models enter the YAML.

Credentials: the **catalog** refresh needs `CLOUDFLARE_ACCOUNT_ID`
(`CF_ACCOUNT_ID`) + `CLOUDFLARE_API_TOKEN` (Workers AI Read or Write — also
honored from `CLOUDFLARE_API_KEY`/`CF_API_TOKEN`); the **pricing snapshot never
needs a key** (public page), so `--no-model-refresh` still rebuilds top-level
state. `--fetch-account-usage` hits the Alpha/Restricted
`/accounts/{id}/billable/usage` endpoint — a 401 is recorded under
`account_usage_snapshot`, never fatal. Primary token + `CLOUDFLARE_KEY_1..7`
lanes; the Neuron budget is **per account**, so 7 keys on 7 accounts = 7×
10,000/day (verify each key's account before multiplying caps — same caveat as
Groq's orgs). Keys are never written to the JSON.

### SiliconFlow zero-cost inventory (`siliconflow/siliconflow_free_models.json`)

SiliconFlow is the **anti-Kilo** on quota sharing: limits are **account-level
(not per API key) but independent per model** — one model exhausting its limit
does NOT consume another model's budget (verified explicit in their docs).
Free limits are **fixed**, not tied to the paid spend tiers. That is the best
property a router can get: exhaustion of one lane leaves every other lane
unscathed. `limit_scope` on every free record captures this:

```json
"limit_scope": {
  "account_level_not_api_key": true,
  "independent_per_model": true,
  "free_model_limits_fixed": true
}
```

Free status is **never inferred from the model ID** — a non-`Pro/` model is not
necessarily free. `price_map()` scans the official pricing page (`siliconflow.cn/pricing`)
and a model counts as zero-cost only when the segment around its exact ID
contains **免费** (`free_status: official_pricing_page_free`). The seeded set is
deliberately non-exhaustive (GLM-Z1-9B-0414, PaddleOCR-VL-1.5, Hunyuan-MT-7B,
BAAI bge-m3/reranker-v2-m3/zh/en embeddings, Kwai-Kolors/Kolors, XingChen ASR/GSR
family, Qwen3-ASR, SenseVoice) — the first run with a live key rebuilds the
full set from `/v1/models` filtered by `sub_type`/`type` (chat, embedding,
reranker, image, speech-to-text, video), cross-checked against the pricing page.

**Exact rate limits are deliberately NOT invented.** The global docs give ranges
and category guidance (chat RPM 1,000–10,000 etc.) that live verbatim in
`category_limit_guide` — they never become `"rpm": 1000` on every chat model.
Each record's `rate_limits` starts as all-null (RPM/RPH/RPD/TPM/TPD/IPM/IPD).
Exact values come only from **Model Plaza extraction**
(`--scrape-model-plaza`: watches the site's network JSON for objects carrying a
model id + rate fields, falls back to the rendered card text around the model
ID; `--dump-plaza-network`/`--dump-plaza-text` expose the backing data so the
updater can later be switched from Playwright to a direct request — same idea as
Mistral's heuristic reading). `preserve()` carries previously-observed exact
limits forward across runs that don't scrape.

RPD/TPD/IPD reset handling is honest: window units are documented
(`reset_semantics.metrics.<field>.window` minute/hour/day) but **no fixed reset
clock/timezone exists in the docs** — `quota_semantics.daily_reset_clock` and
`daily_reset_timezone` are `null` and a per-model `rpd` also records
`fixed_reset_clock: null`. Paid tiers (L0–L5, ¥/month spend, higher of previous
calendar month vs month-to-date) are recorded as `paid_usage_tiers` for
explanation only — free models are unaffected (`free_models_unaffected: true`).

May 2026 verification tightening: free models require completed **real-name
account verification** (`real_name_verification_required_for_free_models` on
every record + `free_semantics.real_name_verification_required`). LiteLLM
fragment: OpenAI-compatible `openai/<model_id>` against
`https://api.siliconflow.cn/v1` with `SILICONFLOW_API_KEY`; only
`route_kind == 'chat'` free models are emitted. Primary key `SILICONFLOW_API_KEY`
+ `SILICONFLOW_KEY_1..7` lanes; limits are per-account so 7 accounts = 7× budget
(verify each key's account). Keys are never written to the JSON.

### SenseNova Token Plan inventory (`sensenova/sensenova_token_plan_models.json`)

Regional splits make SenseNova distinct: the **international** platform
(`token.sensenova.ai`) and the **China** platform (`token.sensenova.cn`) have
different Token Plan accounting (schema_version `1.0`, one region per JSON
instance via `--region global|cn`, default `global` or `SENSENOVA_REGION`):

| Region | Current free allowance | Window | Hard RPD? |
|--------|------------------------|--------|-----------|
| International `.ai` | 1,500 **calls per model** | 5 hours | No |
| China `.cn` | 60,000 **points** | 5 hours | No |
| Price | $0 / ¥0 public beta | — | — |
| API keys | up to 20 | — | — |

The plan page regexes are validated against both live pages: global parses
`1,500 calls / 5 hours`, `per_model` scope, `window_type: sliding`, `Up to 20 API
keys`; CN parses `60,000 points / 5 hours` with scope explicitly
`not_explicit_on_current_public_page`. On parse failure the updater uses the
`verified_fallback` plan (1500/60000) and records `refresh_error`.

**The 1,500/5h is represented without false precision.** The JSON carries the
native window verbatim (`calls_per_5_hours: 1500`, `window_type: sliding`,
`fixed_reset_clock: null`, `rpd: null`) and only then
`derived_call_capacity`: 300/hr, 5/min, ~7,200/day, ~216,000/30d theoretical
continuity — each with `is_hard_rpd: false`. SenseNova's own Skills FAQ says
the free quota uses a **5-hour sliding window** (throttles on exceed,
recovers as the window resets, `FREE_QUOTA_EXHAUSTED`) — so inventing a daily
reset would be wrong, and the updater never does.

**Special models are NOT blindly assigned 1,500.** Only the standard models
explicitly highlighted on the current global plan page
(`GLOBAL_STANDARD_PLAN_MODELS` = sensenova-6.8-flash-lite, sensenova-u1-fast)
get the generic allowance (`source: official_global_token_plan_default`,
`generic_plan_rule_applied: true`). Reseller/special models (deepseek-v4-flash,
glm-5.2, future ones) keep `calls_per_5_hours: null` unless live `/models`
metadata supplies a number — community figures are deliberately not promoted to
authoritative. `exact_quota()` preserves any `/models`-provided exact fields
(rpm/rph/rpd/tpm/tpd/calls/points) first.

**CN points are handled without manufactured request counts.** `quota_unit:
points`, `points_per_5_hours: 60000`, scope not explicit; since no universal
`X points = 1 request` is published, no requests/day are derived — unless
`/models` starts exposing `points_per_request`, which the updater is already
wired to convert (`60,000 ÷ 40 = 1,500 requests/5h` + hourly/daily capacity).

**U1 Fast stays out of the chat pool.** `route_kind` derives from
`output_modalities` (image) or the `u1-fast` id → `image_generation`; the
official FAQ warns it must not go through `/chat/completions`. Only chat
`free_public_beta` models land in the LiteLLM fragment
(`openai/<id>` @ `token.sensenova.ai/v1`, `SENSENOVA_API_KEY`), with a comment
`# Native quota: 1500 calls / 5-hour window (not RPM/RPD).`

Observability without waste: `--probe-headers MODEL` consumes **one tiny
1-token request** and stores rate/quota/remaining/reset/retry-after headers
**verbatim** (no invented semantics) under `observed_runtime_headers`;
`--rate-limit-response FILE` ingests a saved 429 and recognizes
`FREE_QUOTA_EXHAUSTED`, `rate_limit`, `150 calls / 5 hours`,
`60000 points / 5 hours` into `rate_limit_error_snapshot`. Both persist via
`preserve()`. Primary key `SENSENOVA_API_KEY` + `SENSENOVA_KEY_1..7` lanes; the
5h quota is per model and independent, so 7 accounts multiply capacity (but each
key/account should be verified). Keys never enter the JSON.

### Z.AI zero-priced inventory (`zai/zai_free_models.json`)

Z.AI does not document a `GET /models` endpoint, so discovery is **OpenAPI
schema-first** (schema_version `1.0`):

```
docs.z.ai/openapi.json
        ↓
supported model IDs / protocol (ChatCompletionTextRequest, ChatCompletionVisionRequest enums)
        ↓
official pricing page (https://docs.z.ai/guides/overview/pricing)
        ↓
which models are actually $0?
```

Currently exactly **three** models where **both** Input and Output inference are
Free:

| Model | Context | Max output | Modality | Routes |
|-------|---------|-----------|----------|--------|
| GLM-4.7-Flash | 200K | 128K | Text | chat_text |
| GLM-4.5-Flash | 128K | 96K | Text | chat_text |
| GLM-4.6V-Flash | 128K | ~32K | Text + image + video + file | chat_vision |

The live OpenAPI enums currently enumerate 20 chat model IDs (GLM-5.2, GLM-5.1,
GLM-4.7, GLM-4.7-Flash/FlashX, GLM-4.5-Flash, GLM-4.6V-Flash, GLM-5.3-Flash,
…); the pricing page is what separates the three $0 models from everything else.
`free_status: official_pricing_input_and_output_free` is only set when the raw
table cells parse to `Free`/`Free`.

**The cached-storage trap is handled.** Paid models advertise
`Cached Input Storage: Limited-time Free` (GLM-5.2 is $1.40/$4.40 with exactly
that banner). The updater records that as
`cached_input_storage_display: "Limited-time Free"` but free detection requires
`input_usd_per_m_tokens == 0` **and** `output_usd_per_m_tokens == 0` — GLM-5.2
correctly stays out. The pricing snapshot is stored under `pricing_snapshot` with
a separate `built_in_tools` table: **Web Search currently costs $0.01/use even on
zero-token-price models**, so per-model `optional_costs` keeps tool cost
separate from inference cost (LiteLLM fragment carries a
`# Token inference is $0; optional built-in tools such as Web Search may still
be billed.` comment).

**Exact rate limits are account-specific and only visible signed-in.** Z.AI's
own FAQ points at `https://z.ai/manage-apikey/rate-limits`, so the updater uses
the same network-first Playwright approach as Mistral/SiliconFlow —
`--scrape-rate-limits` (first run `--headed` to sign in once; the persistent
session lives in `zai/.zai-rate-limits-playwright-profile`). JSON/XHR responses
are watched for model-id-keyed `RATE_FIELDS` (rpm/rph/rpd/tpm/tpd/qps/
concurrency); a rendered-DOM fallback matches the exact model id against the page
text. `--dump-rate-network`/`--dump-rate-text` expose the backing API/response so
a direct JSON refresh can be added later if Z.AI's UI has a stable internal
endpoint. Until then, `rate_limits.rpm/rpd/tpm/tpd` default to `null` —
`models_with_exact_account_limits: 0` and `source: account_specific_console`.
Because limits vary per account, top-level `limit_semantics` carries no invented
numbers (all `null`, reset `type: null`, honest `rule` notes).

**Reset semantics are not invented.** Z.AI's documented API errors include
`1303` (high-frequency usage), `1304` (daily call limit reached), `1305` (API
rate limit), `1308` (usage limit reached; **resets at `next_flush_time`**). The
JSON records exactly that: `quota_semantics.daily_reset_clock: null`,
`error_codes` table verbatim, and per-model
`reset_semantics.runtime_reset_source: "error code 1308 may include
next_flush_time"` — no midnight-UTC assumption. `--rate-limit-response FILE`
parses a saved 429 for those codes and captures `next_flush_time` when present.
`--probe-headers MODEL` consumes **one tiny 1-token request** (requires
`ZAI_API_KEY`) and stores returned rate/quota/reset/`retry-after` headers
verbatim without interpreting undocumented semantics.

**The Coding Plan endpoint is explicitly out of scope.** `general_api_base` is
`https://api.z.ai/api/paas/v4` (OpenAI-compatible); the separate
`https://api.z.ai/api/coding/paas/v4` is recorded as intentionally excluded.
The LiteLLM fragment emits `openai/<id>` for the three zero-priced models (vision
model included; multimodal routing is upstream's concern) with
`api_key: os.environ/ZAI_API_KEY`. Primary key + `ZAI_KEY_1..7` lanes — 7 keys
multiply account-specific limits, but each key/account needs verification. Keys
never enter the JSON.

### Agnes AI free/default inventory (`agnes/agnes_free_models.json`)

Agnes's official public reference is unusually specific about free/default
throughput (schema_version `1.0`), and the updater captures it exactly:

```
Free/default
├── Text   → 30 public request RPM / 20 actual executable RPM
├── Image  → 1K: 20 actual RPM · 2K: 10 actual RPM · 3K: 1 actual RPM · 4K: 1 actual RPM
├── Video  → 2 public RPM / 1 actual RPM
└── Pool   → shared by ALL Free/default keys; separate from Enterprise / Token Plan pools
```

**No hard RPD is invented.** Free/default docs publish no daily/weekly/monthly
request quota, so `rate_limits.rpd: null`,
`free_default.hard_rpd/weekly/monthly: null`. The JSON then records the derived
**throughput** — 20 actual text RPM ⇒ ≈1,200/hr, ≈28,800/day, ≈864,000/30d;
video 1 RPM ⇒ 1,440/day; per-resolution image daily figures — each flagged
`is_hard_rpd: false` (image `is_hard_ipd: false`) with an explicit
"throughput calculations, not RPD/monthly quotas" note. Same discipline in
`free_default.derived_capacity`, `limit_semantics.hard_usage_windows` (reset
`type: minute_rpm_window`, `next_reset_at: null`).

**The Trademarked trap: multiple keys do NOT multiply quota.** `key_pool_semantics`
records `same_key_type_shares_one_pool: true`,
`multiple_free_keys_increase_quota: false`,
`free_enterprise_token_plan_pools_are_separate: true`. Two free/default keys
share the same free pool; your 7 keys are capacity/uptime redundancy, not
throughput multiplication — each key must be verified. The LiteLLM fragment
carries `# Free/default RPM pool is shared by all free keys of the same key
type.` and the honest `# No public hard RPD is documented for the free/default
tier.`

**Free access ≠ invented $0/M pricing.** Agnes documents a Free/default access
type and a Free API, but the catalog also says availability/billing depends on
account/API-key permissions. So each model records
`free_default_access.status: public_reference_free_default_tier` with
`zero_dollar_inference_price_explicitly_documented: null` — Agnes simply does not
publish per-token $0/M prices the way Z.AI or Vercel do, and the updater refuses
to fabricate them. Live-only models discovered via `/v1/models` get
`live_key_available_but_free_billing_not_independently_verified`.

**Token Plan quotas are recorded — but separately.** The JSON includes the paid
plans for comparison (Starter $4: 1,500 req/5h + 15,000/week; Plus $10:
7,500/5h + 75,000/week; Pro $50: 30,000/5h + 300,000/week; 4,000 images/day and
500 video-sec/day across plans), gated by
`paid_text_5h_and_weekly_quotas_apply_only_to_token_plan_keys: true`. Token Plan
text also gets 1,000 actual RPM — so the updater deliberately never writes
"Agnes Free = 1,500 / 5 hours"; that is a Starter figure, not a free figure.

**Sources, ranked:** best-effort authenticated `/v1/models`
(`live_models_snapshot`, non-fatal — the official docs don't formally specify it
as canonical) → official `MODEL_CATALOG.md` (ids/specs/RPM, incl. agnes-2.5-flash
512K/~65.5K, the recommended free-router coding entry) → `TOKEN_PLAN_FAQ.md`
(pool/key semantics) → optional `--scrape-platform` console network capture
(`models *models* account-specific RPM/RPD/TPM/TPD/requests_per_5h/
requests_per_week`, stored separately as `observed_account_limits`; no
undocumented endpoint is hard-coded). `--dump-platform-network`/`--dump-platform-`
`text` expose whatever endpoint the platform currently uses so a direct API
refresh can be added later. Primary key `AGNES_API_KEY` + 7 lane keys; since keys
share one pool the lanes are used for verification/rotation, not quota increase.

### OrcaRouter free aliases + virtual free router (`orcarouter/orcarouter_free_models.json`)

OrcaRouter's Hacker plan is $0/month with 3 API keys, and free-model inference is
rate-limited rather than drawn from a consumable allowance. The inventory
(schema_version `1.0`) captures that semantics honestly:

**No consumable allowance, all rate.** `free_semantics` keeps
`fixed_consumable_request_allowance: null`, `hard_rpd_publicly_documented: null`,
`hard_monthly_requests_publicly_documented: null`, and
`primary_constraint: request_rate`. There is no RPD or monthly free-call quota to
write, so `quota_semantics.rpd`, `.monthly_call_quota` and `.reset_clock` are all
`null` and `limit_semantics.hard_usage_windows` carries
`quota_type: request_rate_not_consumable_call_allowance`.

**429 + Retry-After, self-healing.** When a workspace or per-model rate limit is
hit, the API returns HTTP 429 with a `Retry-After` header and access restores
automatically once the window passes — recorded in `free_semantics.on_limit`
(`http_status: 429`, `retry_header: Retry-After`, `automatic_recovery: true`) and
the virtual router's `reset_semantics`. There is no exhausted monthly free balance
to wait for; OrcaRouter behaves like a renewing rate-limited free compute pool,
unlike OpenRouter's finite daily free-call allowance.

**Keys share a workspace pool.** Hacker plan includes 3 API keys, but pooling is
workspace-level (`quota_semantics.workspace_pool: true`): additional keys do NOT
multiply free-model quota. `rate_limits.workspace` records
`scope: workspace_free_tier` and `scales_with_lifetime_amount_paid: true`;
`rate_limits.per_model` records `can_be_stricter_than_workspace: true`.

**No invented RPM.** Public docs publish no universal numeric free-rate cap, so
every `rate_limits` field is `null` and `derived_capacity` reports
`no_numeric_public_or_observed_rate_limit`. No RPM is extrapolated from a
Retry-After value. Numeric limits enter only via observation — `--scrape-workspace`
(signed-in browser network/workspace pages) or `--probe-headers` (ONE tiny real
request, headers captured verbatim) — and are stored per-account, not promoted to
public defaults.

**Virtual router vs concrete aliases.** `orcarouter/free` is a difficulty-routed
VIRTUAL $0 model (`routing.difficulty_based: true`): the underlying free target can
change and may differ per workspace. Its current public target(s) are captured in
`routing.current_public_targets`. Concrete free aliases
(`deepseek/deepseek-v4-flash-free` 1M ctx/384K out, `qwen/qwen3.8-27b-free` ~65K
ctx with tools/structured/reasoning) are tracked separately. Live `/v1/models` is
authoritative for which aliases your key can access; without a key the updater
bootstraps from the verified seed + the public Free-router page
(`live_models_snapshot.status: bootstrap_no_api_key`), fully offline-capable.

**LiteLLM.** `openai/<id>` @ `https://api.orcarouter.ai/v1`,
`api_key: os.environ/ORCAROUTER_API_KEY`. Primary key + `ORCAROUTER_KEY_1..7` for
verification/rotation; keys share the workspace pool, so they are capacity/uptime
redundancy, not throughput multiplication. Keys never enter the JSON.

### Requesty zero-cost routes + Free-plan quota (`requesty/requesty_free_models.json`)

Requesty's Free plan is unambiguous: $0, access to the free-model catalog, and a
**hard 200 requests/day allowance** (`schema_version 1.0`). The inventory
normalizes that as a plan-level usage window, not a rate limit:

**200 RPD is a plan quota, not RPM.** `free_plan.usage_limit.hard_requests_per_day:
200`, `window: day`, `scope: free_plan_level`. `reset.frequency: daily` with
`clock: null` / `timezone: null` — the **exact reset clock is not publicly
documented, so the updater never assumes midnight UTC/local** (`status:
"fixed reset clock/timezone not found in public documentation"`). Derived
throughput — 1,400 requests/7d and **6,000 requests/30d** if each daily allowance
is used — is stored with `is_monthly_quota: false`; it is capacity math, never a
monthly cap (`limit_semantics` mirrors rpd 200, `requests_per_month: null`).

**Gateway vs upstream limits are kept separate.** Requesty's API-limits docs say
it imposes **no general request rate limit** of its own; upstream provider limits
may still return HTTP 429. So `free_plan.general_gateway_rate_limit` has
`requesty_imposed_rpm: null` / `requesty_imposed_tpm: null`, and each model record
carries its own `upstream_provider_limits` (rpm/rpd/tpm/tpd null until observed).

**Free detection is strict.** A live `/v1/models` record is free only when BOTH
`input_price` exists and `== 0` AND `output_price` exists and `== 0`. Missing
pricing does NOT count as free. The Free Models page currently lists **12
zero-cost models**; the seed mirrors those exact direct/pinned `$0` deployments
(context shown for e.g. `nvidia/nemotron-3-ultra-550b-a55b` ≈1M/66K,
`novita/inclusionai/ling-3.0-tiny` ≈262K/33K,
`google/gemma-4-31b-it` ≈262K/8K).

**Managed vs provider-pinned.** Requesty distinguishes managed model IDs
(`muse-glimmer-30b` — routable across providers) from provider-pinned deployments
(`nvidia/muse-glimmer-30b`). The LiteLLM generator **defaults to provider-pinned
zero-price routes** (`--litellm-pinned-only`, deterministic provider/price/data
handling); `--no-litellm-pinned-only` also includes managed `$0` IDs. The
generated YAML deliberately does **NOT** set `rpm: 200` — 200 is RPD, not RPM.

**Optional observation, not quota claims.** `--fetch-org-usage` calls the
documented Management API (`GET /v1/manage/org/usage`) and stores the snapshot as
analytics only — the updater does **not** subtract today's usage from 200, because
the Free-plan reset clock/counter scope isn't public. `--probe-headers MODEL`
captures real rate/quota/retry headers verbatim without guessing their meaning.

**LiteLLM.** `openai/<id>` @ `https://router.requesty.ai/v1`,
`api_key: os.environ/REQUESTY_API_KEY` (EU base `https://router.eu.requesty.ai/v1`).
Primary key + `REQUESTY_KEY_1..7` for verification/rotation. Keys never enter the
JSON.

### Poolside temporary zero-cost preview (`poolside/poolside_free_models.json`)

Poolside-hosted inference is OpenAI-compatible at `https://inference.poolside.ai/v1`
with a documented authenticated `GET /v1/models`. The inventory
(`schema_version 1.0`) treats the current offer exactly as Poolside words it —
**"Free to use for a limited time"**:

**Temporary preview, not a permanent free tier.** `public_preview.billing_model:
temporary_zero_cost_preview`, `permanent_free_tier: false`,
`preview_can_end_without_quota_reset: true`. Unlike Gemini's or Requesty's
daily windows, Poolside's free access itself can simply expire. The updater
re-fetches the models page and keys the `$0` bootstrap to the literal
"Free to use for a limited time" wording (`public_preview_snapshot.active,
refreshed_at`).

**No fabricatable quota → everything null.** Poolside publishes no hard RPD,
monthly-call quota, TPM/TPD, monthly dollar credit, universal default RPM/RPH, or
fixed reset clock/timezone. All of `rpd`, `requests_per_month`, `tpm`, `rpd`-
related fields, `reset_clock` stay **null**; `capacity` reports
`no_public_or_observed_numeric_quota`. `quota_semantics` records
`higher_limits_available_on_request: true` — Poolside can raise API rate limits on
request, which is treated as evidence that limits are account-specific rather than
one universal public number.

**Current lineup.** `poolside/laguna-s-2.1` (≈1M context, 118B total/8B active)
and `poolside/laguna-xs-2.1` (≈256K context, 33B total/3B active), both marked
`free_status: temporary_public_preview` with `billing.per_token_price_usd: 0`.

**M.1 is not auto-carried forward.** Poolside's May 2026 promo made Laguna M.1 /
XS.2 free via the API, but the current models page moved to S 2.1 / XS 2.1. The
updater refuses to let that old promotion become permanent: M.1 is retained in the
live catalog only if `/v1/models` returns it, and only enters `free_models` with
live `$0` metadata or a signed-in platform explicit-free signal. The rule is
recorded as `diagnostics.historical_free_model_not_auto_carried_forward:
poolside/laguna-m.1`.

**Observation-only limits.** `--scrape-platform` watches signed-in Platform JSON
for RPM/RPH/RPD/TPM/TPD/RPS/concurrency/pricing/free/usage/remaining/reset
metadata (`platform_account_snapshot`), promoted only from what it actually
observes and stored account-scoped. `--probe-headers MODEL` captures one tiny
request's rate/quota/reset/Retry-After headers verbatim. Neither invents a
universal number.

**LiteLLM.** `openai/<id>` @ `https://inference.poolside.ai/v1`,
`api_key: os.environ/POOLSIDE_API_KEY`, with a `# revalidate regularly` comment
(no `rpm`/`tpm`/`rpd` until observed). Primary key + `POOLSIDE_KEY_1..7` for
verification/rotation. Keys never enter the JSON.

### OpenXLab Intern / 浦语 ChatAPI (`openxlab/openxlab_intern_models.json`)

The Intern ChatAPI is the LLM-facing service under the OpenXLab 浦源 platform:
OpenAI-compatible at `https://intern.openxlab.org.cn/api/v1` (`GET /models`,
`/chat/completions`), plus a separate Claude-like `x-api-key` endpoint at
`https://intern.openxlab.org.cn/v1/messages`. The inventory
(`schema_version 1.0`) ships the 10 documented models/aliases (S2 Preview 397b /
35B, S1 Pro / S1 / S1-mini, InternVL3.5 241B-A28B, 3 moving `*latest` aliases,
1 legacy alias) and treats live-quota metadata conservatively:

**30 RPM/user is a documented public default; the rest is not.** `public_quota.rpm:
30, rpm_scope: per_user` with higher limits on request. No universal numeric TPM
is published — the docs only error `-20053` for exceeding requests/minute or
tokens/minute — so `tpm/rpd/tpd/monthly_requests/monthly_credit` stay **null**.
The 43,200/day is derived math from 30 RPM sustained (`is_hard_rpd: false`), never
presented as an RPD.

**Billing is unknown — the strict-$0 router must not assume free.** Public docs
confirm access, `/models`, and rate limits but publish no universal price
schedule. `account_billing.mode` defaults to `unknown` with
`free_router_eligibility: null`; only `--billing-mode free` (your account's console
confirms zero billing) flips it to `free`/eligible and sets
`diagnostics.billing_confirmation_required_for_strict_zero_cost_router: false`.
That is the intended account-observed vs. public-policy distinction.

**Aliases are refreshed, but routing prefers pins.** The live `/models` response
includes `ref_model`; the updater stores each alias's current target
(`intern-latest → intern-s2-preview-397b`, `internvl3.5-latest →
internvl3.5-241b-a28b`, `intern-s2-preview → intern-s2-preview-35b`) rather than
assuming it never changes. Generated LiteLLM lists default to pinned versions,
excluding moving `*-latest` aliases unless `--no-litellm-pinned-only`.

**Credentials.** Intern API tokens use `Authorization: Bearer <token>` and are
documented as valid for **6 months** (`credential_semantics.documented_validity_months`).
The generic OpenXLab platform AK/SK (SDK/repository APIs) is a **separate**
credential pair and never used by this updater. Keys never enter the JSON; every
model record carries `litellm.api_key_env: OPENXLAB_INTERN_API_KEY` (the Claude-like
route is `x-api-key` and marked as an alternative only).

**Observation.** `--probe-headers MODEL` performs ONE tiny `/chat/completions`
request and records any rate/limit/quota/remaining/reset/Retry-After headers
verbatim (`observed_runtime_headers`) without guessing their meaning. Nothing else
writes inferred numbers.

**LiteLLM.** `openai/<id>` @ `https://intern.openxlab.org.cn/api/v1`,
`api_key: os.environ/OPENXLAB_INTERN_API_KEY`, `rpm: 30` (the documented public
default). Primary key + `OPENXLAB_INTERN_KEY_1..14` for verification/rotation.
Note: 30 RPM/user is **per user** — 14 keys all on **one** account share that one
user bucket (no multiplication); only keys on separate user accounts multiply.
Keys never enter the JSON.

### Mistral free-mode inventory (`mistral/mistral_free_mode_models.json`)

Free-mode inventory (schema_version `4.0`) derived from the provider's own
capacity/budgeting model, designed to round-trip:

```json
{
  "api_model_id": "mistral-large-latest",
  "mode": "free",
  "profile": "agentic_coding",
  "weight_class": "normal",
  "budget_capacity_estimates": {
    "computed_from": {
      "rps": null, "tpm": null,
      "output_ms_per_token": 9.0, "input_price_per_1k_input_tokens": 0.0,
      "credit_usd": 10.0, "scan_period_days": 30.0, "profile": "agentic_coding"
    },
    "light_chat":    { "inputs_per_day": 2000 },
    "normal_chat":   { "inputs_per_day": 1600 },
    "agentic_coding":{ "inputs_per_day": 400 }
  },
  "limit_semantics": {
    "throughput": { "rpm": null, "rps": "...admin_org_window...", "tpm": "...admin_org_window..." },
    "hard_usage_windows": { "rpd": null, "requests_per_month": null,
      "reset": { "type": "monthly", "timezone": null, "next_reset_at": null,
                 "rule": "Included credit resets at the next billing period." } },
    "credit_allowance": { "usd": 10.0, "window": "monthly",
      "reset_policy": "Included API credit is consumed for calls; any activity beyond expires at each billing boundary." },
    "capacity_estimates": { ... }
  }
}
```

Semantics ("what a limit means at Mistral", per the provider docs):

- **Free** = 30-day (billing-period) recursion of `$10` in included API credit,
  plus an always-available throughput allowance. RPS + TPM are separate
  **org-level** limits; RPM (RPS×60) is informational only.
- RPS/TPM are *not endpoints-per-model*: whether they are account-wide vs
  per-workspace is decided from the fetched source (`admin` = account-wide via
  `--with-admin-api`/`--with-admin-text`, otherwise the docs' default view).
- `available_to_key` is interpreted as `null` unless present; the key is used
  for API/admin calls only and is **never written to the JSON**.
- `budget_capacity_estimates` blocks are idempotent: the updater injects a
  `computed_from` input signature, and a profile block whose inputs match is
  left untouched even if the freshly-computed outputs drift. Non-chat blocks
  (embedding / audio / tts / `throughput_only` / empty) are preserved verbatim.

The updater is **offline-safe**: embedding/audio/tts and static metadata need
no key, so `--with-models` alone produces/reproduces the inventory. Admin
numbers come from `--with-admin-api` (Mistral admin rate-limit endpoint) or
`--with-admin-text FILE` (the v4 docs' capacity-equation prose is read
heuristically — verify with `--dry-parse FILE`). Round-trip acceptance test:
first run upgrades, a second run prints "No changes (round-trip preserved)".
Mistral is a **single primary key + 7 lane keys** provider
(`MISTRAL_API_KEY` + `MISTRAL_KEY_1..7`), and because limits are org-scoped,
adding lane keys rotates identity without multiplying the cap.

### Lane Config JSON (`*_lane_config.json`)

Captures operator routing decisions that the updater script cannot derive from API data:

| Field | Description |
|-------|-------------|
| `lane_prefix` | LiteLLM group name prefix (e.g. `browser-gemini`) |
| `api_key_env_pattern` | Env var pattern for key rotation (`GEMINI_KEY_{N}`) |
| `num_keys` | Number of API keys to generate deployments for |
| `lanes[].model_id` | Provider model ID |
| `lanes[].litellm_group` | LiteLLM model_name group |
| `lanes[].timeout` | Request timeout in seconds |
| `lanes[].max_parallel_requests` | Per-key concurrency cap |
| `lanes[].priority` | Order in fallback chain (1 = first fallback) |
