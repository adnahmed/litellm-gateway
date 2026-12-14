#!/usr/bin/env python3
"""refresh_all.py — run every provider updater from this directory in one command.

Each provider dir owns an `update_*.py` (standalone, argparse-based). The canonical
"live refresh" for every provider is its no-arg invocation with the right env keys,
so this script's default mode spawns each script as a subprocess with no flags and a
per-provider timeout, inheriting keys loaded from ~/.applypilot/.env (without
overriding anything already in the environment, so in-shell keys win).

Matrix option groups (defaults are the safe, keyed refresh):

  --offline   pass each provider's --no-*-refresh flags to rebuild JSONs without
              network (providers with no offline flag are skipped, never run blind).
  --probe     pass --probe-headers <first model id from that provider's JSON> to the
              probe-capable scripts (groq/kilo/openxlab/orcarouter/poolside/requesty/
              sensenova/zai). Costs ONE tiny real inference request per provider.
  --scrape    auto (default) | always | never. auto = run OPTIONAL browser-console
              enrichment only for providers that already have a reusable Playwright
              profile with cookies. This is separate from API-key authentication.
              always = force browser scraping; never = API/public refresh only.
  --headed    launch the scrape browser visible (implies --scrape=always).

Parallel (-j) defaults to a small auto-tuned worker count; pass -j 1 for sequential.
Provider failures retain their previous JSON and remain visible in monitoring.
Exit code 0 includes partial refreshes that can continue to gateway generation.
"""
from __future__ import annotations
import argparse, os, subprocess, sys, json, time, shutil, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import env  # noqa: E402
from common.custom import resolve as resolve_custom
from common.refresh_errors import capture as capture_refresh_error, redact

HERE = Path(__file__).resolve().parent
DEFAULT_ENV = HERE.parent / '.env'
DEFAULT_STATUS = Path(os.getenv('APPLYPILOT_DIR', str(Path.home() / '.applypilot'))) / 'operations' / 'provider_refresh_status.json'

OFFLINE_FLAGS = {
    'agnes': ['--no-live-models', '--no-doc-refresh'],
    'cloudflare': ['--no-model-refresh', '--no-pricing-refresh'],
    'gemini': ['--no-model-refresh', '--no-cloud-quotas'],
    'groq': ['--no-model-refresh', '--no-public-limits-refresh'],
    'kilo': ['--no-model-refresh', '--no-policy-refresh'],
    'nvidia': ['--no-models-api'],
    'opencode': ['--offline'],
    'openxlab': ['--no-model-refresh'],
    'orcarouter': ['--no-model-refresh', '--no-router-page-refresh'],
    'poolside': ['--no-model-refresh', '--no-preview-refresh'],
    'requesty': ['--no-model-refresh', '--no-plan-refresh'],
    'sensenova': ['--no-model-refresh', '--no-plan-refresh'],
    'siliconflow': ['--no-model-refresh', '--no-pricing-refresh'],
    'zai': ['--no-openapi-refresh', '--no-pricing-refresh'],
    'mistral': ['--no-models'],
    'openrouter': ['--offline'],
    'vercel': ['--offline'],
}

SCRAPE_FLAGS = {
    'agnes': ['--scrape-platform'],
    'orcarouter': ['--scrape-workspace'],
    'poolside': ['--scrape-platform'],
    'siliconflow': ['--scrape-model-plaza'],
    'zai': ['--scrape-rate-limits'],
    'nvidia': ['--scrape-account-rate', '--scrape-build'],
    'vercel': ['--scrape-free-catalog'],
}

SCRAPE_PROFILES = {
    'agnes': '.agnes-platform-playwright-profile',
    'orcarouter': '.orcarouter-playwright-profile',
    'poolside': '.poolside-platform-playwright-profile',
    'siliconflow': '.siliconflow-playwright-profile',
    'zai': '.zai-rate-limits-playwright-profile',
    'nvidia': '.nvidia-build-playwright-profile',
}

PROBE_CAPABLE = {'groq', 'kilo', 'openxlab', 'orcarouter', 'poolside', 'requesty', 'sensenova', 'zai'}

PRIMARY_KEYS = {
    'agnes': 'AGNES_API_KEY', 'cloudflare': 'CLOUDFLARE_API_TOKEN', 'gemini': 'GEMINI_API_KEY',
    'groq': 'GROQ_API_KEY', 'kilo': 'KILO_API_KEY', 'mistral': 'MISTRAL_API_KEY',
    'nvidia': ['NVIDIA_NIM_API_KEY', 'NVIDIA_API_KEY', 'NGC_API_KEY'], 'opencode': None, 'openrouter': 'OPENROUTER_API_KEY',
    'openxlab': 'OPENXLAB_INTERN_API_KEY', 'orcarouter': 'ORCAROUTER_API_KEY',
    'poolside': 'POOLSIDE_API_KEY', 'requesty': 'REQUESTY_API_KEY', 'sensenova': 'SENSENOVA_API_KEY',
    'siliconflow': 'SILICONFLOW_API_KEY', 'vercel': 'VERCEL_TOKEN', 'zai': 'ZAI_API_KEY',
}


AUDIT_JSON = {
    'agnes': 'agnes_free_models.json',
    'cloudflare': 'cloudflare_workers_ai_free_models.json',
    'gemini': 'gemini_free_tier_limits.json',
    'groq': 'groq_free_models.json',
    'kilo': 'kilo_gateway_free_models.json',
    'mistral': 'mistral_free_mode_models.json',
    'nvidia': 'nvidia_build_free_models.json',
    'opencode': 'opencode_zen_free_models.json',
    'openrouter': 'openrouter_free_models.json',
    'openxlab': 'openxlab_intern_models.json',
    'orcarouter': 'orcarouter_free_models.json',
    'poolside': 'poolside_free_models.json',
    'requesty': 'requesty_free_models.json',
    'sensenova': 'sensenova_token_plan_models.json',
    'siliconflow': 'siliconflow_free_models.json',
    'vercel': 'vercel_ai_gateway_free_models.json',
    'zai': 'zai_free_models.json',
}


KEYLESS_OR_OPTIONAL = {'opencode', 'vercel'}


def snapshot_provider_jsons(provider_dir: Path):
    """Read provider JSONs for a human-friendly before/after summary."""
    out = {}
    for path in sorted(provider_dir.glob('*.json')):
        if 'lane_config' in path.name:
            continue
        try:
            out[path.name] = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            out[path.name] = None
    return out


def _interesting_count_key(key: str) -> bool:
    key = key.lower()
    return any(token in key for token in (
        'free', 'model', 'chat', 'text', 'image', 'video',
        'account', 'route', 'live', 'available',
    ))


def summarize_provider_changes(before, after, limit=3):
    """
    Return concise inventory deltas. We deliberately ignore timestamps and raw
    catalog blobs; the goal is to tell the operator what materially changed.
    """
    changes = []

    for filename in sorted(set(before) | set(after)):
        old = before.get(filename)
        new = after.get(filename)

        if old is None and isinstance(new, dict):
            changes.append(f'{filename}: created')
            continue
        if not isinstance(old, dict) or not isinstance(new, dict):
            continue

        old_counts = old.get('counts') if isinstance(old.get('counts'), dict) else {}
        new_counts = new.get('counts') if isinstance(new.get('counts'), dict) else {}

        keys = [
            k for k in new_counts
            if isinstance(new_counts.get(k), int)
            and isinstance(old_counts.get(k), int)
            and new_counts[k] != old_counts[k]
            and _interesting_count_key(k)
        ]
        # Prefer free/model counts, then shorter labels.
        keys.sort(key=lambda k: (
            0 if 'free' in k.lower() else 1 if 'model' in k.lower() else 2,
            len(k),
            k,
        ))
        for key in keys:
            changes.append(f'{key} {old_counts[key]}→{new_counts[key]}')
            if len(changes) >= limit:
                return changes

    if changes:
        return changes[:limit]

    # Tell the user whether something changed without dumping timestamp noise.
    if before != after:
        return ['metadata refreshed; inventory counts unchanged']
    return ['no JSON changes']


def format_scrape_status(job_list, a):
    """Human wording for optional Playwright console enrichment."""
    if a.scrape == 'never':
        return (
            'disabled',
            [],
            [],
        )
    if a.scrape == 'always':
        forced = [n for n, _ in job_list if n in SCRAPE_FLAGS]
        return (
            'forced for ' + ', '.join(forced) if forced else 'forced (no scrape-capable providers selected)',
            forced,
            [],
        )

    reusable = []
    missing = []
    for name, script in job_list:
        profile_name = SCRAPE_PROFILES.get(name)
        if not profile_name:
            continue
        if session_ok(script.parent / profile_name):
            reusable.append(name)
        else:
            missing.append(name)

    if reusable:
        text = 'auto; saved Playwright login available for ' + ', '.join(reusable)
    else:
        text = 'auto; no saved Playwright login profiles (optional console scraping skipped)'
    return text, reusable, missing


def read_json_safe(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    except Exception:
        return {}


def write_refresh_status(path: Path, payload):
    """Atomically publish a non-secret summary for the local monitoring exporter."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    data = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + '\n'
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def refresh_status_payload(*, started_at, finished_at, overall_status, exit_code, args,
                           provider_records, audit_errors, audit_warnings, missing_credentials):
    return {
        'schema_version': 1,
        'started_at_epoch': started_at,
        'finished_at_epoch': finished_at,
        'duration_seconds': max(0.0, finished_at - started_at),
        'overall_status': overall_status,
        'exit_code': exit_code,
        'mode': 'offline' if args.offline else 'live',
        'probe': bool(args.probe),
        'check_only': False,
        'selected_providers': list(provider_records),
        'missing_credentials': sorted(missing_credentials),
        'audit_error_count': len(audit_errors),
        'audit_warning_count': len(audit_warnings),
        'provider_error_count': sum(item.get('status') not in {'OK', 'DISABLED', 'SKIP'} for item in provider_records.values()),
        'generation_allowed': exit_code == 0,
        'providers': provider_records,
    }


def inventory_free_count(provider, data):
    if not isinstance(data, dict):
        return None
    counts = data.get('counts') or {}
    field = {
        'openrouter': 'current_free_models',
        'agnes': 'free_router_chat_models',
        'siliconflow': 'current_free_models',
        'cloudflare': 'free_plan_models',
    }.get(provider)
    value = counts.get(field) if field else None
    return value if isinstance(value, int) else None


FREE_INVENTORY_FILE = {
    'agnes': 'agnes_free_models.json',
    'cloudflare': 'cloudflare_workers_ai_free_models.json',
    'gemini': 'gemini_free_tier_limits.json',
    'groq': 'groq_free_models.json',
    'kilo': 'kilo_gateway_free_models.json',
    'mistral': 'mistral_free_mode_models.json',
    'nvidia': 'nvidia_build_free_models.json',
    'opencode': 'opencode_zen_free_models.json',
    'openrouter': 'openrouter_free_models.json',
    'openxlab': 'openxlab_intern_models.json',
    'orcarouter': 'orcarouter_free_models.json',
    'poolside': 'poolside_free_models.json',
    'requesty': 'requesty_free_models.json',
    'sensenova': 'sensenova_token_plan_models.json',
    'siliconflow': 'siliconflow_free_models.json',
    'vercel': 'vercel_ai_gateway_free_models.json',
    'zai': 'zai_free_models.json',
}


def _free_model_states(provider, data):
    """Return [(model_id, is_free_bool_or_None), ...] for a provider's inventory.

    The free-model inventory schema differs per provider, so map each one to a
    normalized (id, free?) view. is_free may be None when the provider does not
    track an explicit free flag (used only for added/removed diffs, never for
    free<->paid claims).
    """
    if not isinstance(data, dict):
        return []
    out = []
    if provider == 'openrouter':
        for m in data.get('free_models') or []:
            out.append((m.get('id'), bool(m.get('free'))))
    elif provider == 'agnes':
        for m in data.get('models') or []:
            out.append((m.get('id'), bool(m.get('free_router_eligible'))))
    elif provider == 'cloudflare':
        for m in data.get('models') or []:
            out.append((m.get('id'), bool(m.get('free_plan_access'))))
    elif provider == 'groq':
        for m in data.get('models') or []:
            out.append((m.get('id'), bool(m.get('free_plan_documented'))))
    elif provider == 'mistral':
        # This inventory is the current Mistral free-mode/account-visible model
        # catalog but does not carry a per-model free boolean. Track additions
        # and removals without inventing free<->paid transitions.
        for m in data.get('models') or []:
            out.append((m.get('id'), None))
    elif provider == 'nvidia':
        # NVIDIA's curated records use api_model_id rather than id.
        for m in data.get('models') or []:
            out.append((m.get('api_model_id'), bool(m.get('free_endpoint'))))
    elif provider == 'openxlab':
        for m in data.get('models') or []:
            out.append((m.get('id'), (m.get('billing') or {}).get('mode') == 'free'))
    elif provider == 'siliconflow':
        # The zero-price subset lives in free_models; all_models also contains
        # paid/unknown models and would turn catalog churn into false billing
        # transitions.
        for m in data.get('free_models') or []:
            free = m.get('free') if 'free' in m else m.get('free_status') == 'official_pricing_page_free'
            out.append((m.get('id'), free))
    elif provider == 'gemini':
        for mid, lim in (data.get('limits') or {}).items():
            out.append((mid, True))
        for mid in (data.get('available_models') or {}).keys():
            if mid not in (data.get('limits') or {}):
                out.append((mid, False))
    elif provider in ('kilo', 'opencode', 'orcarouter', 'poolside', 'requesty', 'zai'):
        for m in data.get('free_models') or []:
            out.append((m.get('id', m.get('model_id')), bool(m.get('free'))))
    elif provider == 'sensenova':
        for mid in data.get('zero_price_models') or []:
            out.append((mid, True))
    elif provider == 'vercel':
        for m in data.get('zero_cost_models') or data.get('free_models') or []:
            kind = m.get('pricing_kind')
            cred = m.get('budget') or {}
            free = bool(m.get('free'))
            out.append((m.get('id'), free and (kind == 'zero' or cred.get('consumes_vercel_5usd_credit') is False)))
    return out


def model_free_changes(provider, before, after):
    """Return (added, removed, free_to_paid, paid_to_free) model id lists."""
    before_file = FREE_INVENTORY_FILE.get(provider)
    after_file = FREE_INVENTORY_FILE.get(provider)
    old_states = _free_model_states(provider, before.get(before_file)) if before_file else {}
    new_states = _free_model_states(provider, after.get(after_file)) if after_file else {}
    # Ignore malformed rows with no stable model identifier; mixing None and
    # strings would also make deterministic sorting fail on Python 3.
    old = {str(mid): free for mid, free in old_states if mid}
    new = {str(mid): free for mid, free in new_states if mid}
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    free_to_paid = sorted(
        mid for mid in (set(old) & set(new))
        if old[mid] is True and new[mid] is False
    )
    paid_to_free = sorted(
        mid for mid in (set(old) & set(new))
        if old[mid] is False and new[mid] is True
    )
    return added, removed, free_to_paid, paid_to_free


def siliconflow_region(data):
    if not isinstance(data, dict):
        return None
    provider = data.get('provider') or {}
    region = provider.get('region')
    if region in ('cn', 'global'):
        return region
    base = str(provider.get('api_base') or '')
    if 'siliconflow.cn' in base:
        return 'cn'
    if 'siliconflow.com' in base:
        return 'global'
    return None


def audit_provider(provider, before, after):
    """Validate the refreshed evidence, not a fixed catalogue of model names.

    ERROR means do not trust regenerated config. Providers may retire any model
    or their entire free offering; membership/count changes alone never block.
    """
    issues = []
    if not isinstance(after, dict) or not after:
        return [('ERROR', 'inventory JSON missing/unreadable after successful updater run')]

    old_count = inventory_free_count(provider, before)
    new_count = inventory_free_count(provider, after)
    if isinstance(old_count, int) and isinstance(new_count, int) and old_count > 0:
        if new_count == 0:
            # A free offer can end. Fetch/parse failures must be detected from
            # source evidence, not inferred from a historical model count.
            issues.append(('WARN', f'free-model count changed {old_count} -> 0; the refreshed free pool is empty (non-blocking catalogue change)'))
        elif new_count > old_count * 5:
            issues.append(('WARN', f'free-model count jumped {old_count} -> {new_count} (>5x)'))

    if provider == 'openrouter':
        bad = []
        for model in after.get('free_models', []):
            if not isinstance(model, dict):
                continue
            signals = model.get('free_detection_signals') or []
            # Authoritative free-list membership (official Free Models collection)
            # is sufficient on its own: it covers non-text image/video/audio and
            # models that became free without the :free suffix.
            if 'official_free_models_collection' in signals:
                continue
            mid = str(model.get('id') or '')
            name = str(model.get('name') or '')
            explicit = mid.endswith(':free') or '(free)' in name.lower()
            zero = (model.get('pricing_validation') or {}).get('all_present_numeric_prices_zero') is True
            if not explicit or not zero:
                bad.append(mid)
        if bad:
            sample = ', '.join(bad[:8])
            issues.append(
                ('ERROR',
                 f'{len(bad)} OpenRouter records fail free invariant (must be on the '
                 f'official Free Models collection, or an explicit zero-price free '
                 f'variant across all billable dimensions): {sample}')
            )
        counts = after.get('counts') or {}
        if 'openrouter_accounts_detected' in counts:
            issues.append(('ERROR', 'legacy OpenRouter account-count field still present; API-key count must not be treated as account count'))

    elif provider == 'agnes':
        bad = []
        for model in after.get('models', []):
            if not isinstance(model, dict):
                continue
            status = (model.get('free_default_access') or {}).get('status')
            unverified = status in (
                'no_trusted_free_signal_not_router_eligible',
                'live_key_available_but_free_billing_not_independently_verified',
                'official_catalog_present_but_free_billing_not_independently_verified',
            )
            if unverified and (
                model.get('free_router_eligible') is not False
                or model.get('litellm') is not None
                or model.get('rate_limits') not in (None, {})
            ):
                bad.append(str(model.get('id')))
        if bad:
            issues.append(('ERROR', f'{len(bad)} Agnes billing-unverified models are still router/quota eligible: {", ".join(bad[:8])}'))

    elif provider == 'siliconflow':
        old_region = siliconflow_region(before)
        new_region = siliconflow_region(after)
        if old_region and new_region and old_region != new_region:
            issues.append(('ERROR', f'SiliconFlow region changed {old_region} -> {new_region}'))

    elif provider == 'cloudflare':
        paid = set((after.get('diagnostics') or {}).get('paid_billing_required_models') or [])
        wrongly_free = [
            str(m.get('id'))
            for m in after.get('models', [])
            if isinstance(m, dict) and m.get('id') in paid and m.get('free_plan_access') is True
        ]
        if wrongly_free:
            issues.append(('ERROR', f'Cloudflare paid-billing-required models marked Workers-Free: {", ".join(wrongly_free[:8])}'))

    elif provider == 'openxlab':
        unknown = [
            str(m.get('id'))
            for m in after.get('models', [])
            if isinstance(m, dict) and (m.get('billing') or {}).get('mode') == 'unknown'
        ]
        if unknown:
            issues.append(('ERROR', f'OpenXLab still records billing_mode=unknown on {len(unknown)} model(s): {", ".join(unknown[:8])}; entitlement must be resolved (confirmed free/paid), never left unknown.'))

    elif provider == 'kilo':
        bad = []
        for m in after.get('free_models', []):
            if not isinstance(m, dict):
                continue
            if m.get('virtual_router') or m.get('virtual_model'):
                continue
            # isFree was authoritative during refresh; an explicitly-non-free
            # model must not appear in the concrete free pool.
            if m.get('is_free_from_api') is False:
                bad.append(str(m.get('id') or m.get('name')))
        if bad:
            issues.append(('ERROR', f'Kilo explicitly-isFree=false record(s) in the concrete free pool: {", ".join(bad[:8])}'))

    elif provider == 'vercel':
        # Account-credit consumers must never be labeled permanent-zero.
        credit_in_zero = []
        for m in after.get('zero_cost_models') or []:
            if not isinstance(m, dict):
                continue
            budget = m.get('budget') or {}
            kind = m.get('pricing_kind')
            if (budget.get('consumes_vercel_5usd_credit') is True) or (kind == 'nonzero'):
                credit_in_zero.append(str(m.get('id')))
        # Backwards-compat: old schema had free_models[] with pricing_kind nonzero.
        for m in after.get('free_models') or []:
            if isinstance(m, dict) and (m.get('pricing_kind') == 'nonzero' and m.get('free') is True):
                credit_in_zero.append(str(m.get('id')))
        if credit_in_zero:
            issues.append(('ERROR', f'Vercel account-credit model(s) inside the permanent-zero pool: {", ".join(dict.fromkeys(credit_in_zero))}'))

    elif provider == 'requesty':
        rec = (after.get('diagnostics') or {}).get('reconciliation')
        if isinstance(rec, dict):
            status = rec.get('status')
            if status in ('warn', 'fail', 'mismatch', 'unreconciled'):
                unmapped = rec.get('unmapped_public_models') or rec.get('unmapped_public_to_route') or rec.get('unmapped') or []
                extra = rec.get('live_routes_without_public_mapping') or rec.get('live_without_public') or rec.get('extra') or []
                issues.append(('ERROR', f'Requesty free-page/live-zero-price mismatch ({status}): unmapped={unmapped[:8]} extra={extra[:8]}'))
            elif status not in ('ok', 'confirmed'):
                issues.append(('ERROR', f'Requesty reconciliation status is unresolved: {status}'))
        else:
            # Fall back: compare public logical count vs live zero-price count.
            diag = after.get('diagnostics') or {}
            pub = diag.get('public_free_model_count')
            live = diag.get('live_zero_price_record_count')
            if isinstance(pub, int) and isinstance(live, int) and pub != live:
                issues.append(('ERROR', f'Requesty public free-model count ({pub}) != live zero-price routes ({live}); reconciliation failed.'))

    elif provider == 'gemini':
        # Per-project free-tier only; billing-only models must not appear in limits
        billing_only = (after.get('diagnostics') or {}).get('cloud_quotas_billing_only_models') or []
        free_limits = set(after.get('limits') or {})
        leaked = [m for m in billing_only if m in free_limits]
        if leaked:
            issues.append(('ERROR', f'Gemini billing-required model(s) present in free-tier limits: {leaked[:8]}'))

    # Agnes: a live-only model promoted to the free router without catalog evidence
    # is a FAIL (authoritative free signal is the official catalog / free-default).
    if provider == 'agnes':
        promoted = []
        for m in after.get('models', []):
            if not isinstance(m, dict):
                continue
            free = m.get('free_router_eligible') is True
            doc = m.get('documented_in_official_catalog') is True
            known = m.get('known_free_default_reference') is True
            if free and not (doc or known):
                promoted.append(str(m.get('id')))
        if promoted:
            issues.append(('ERROR', f'Agnes live-only model(s) promoted to free router without catalog evidence: {", ".join(promoted[:8])}'))

    return issues


# Archived provider files are retained for provenance, never refreshed or routed.
DISABLED_PROVIDERS = {"vercel": "payment-method requirement is outside this deployment's free-only policy"}


def provider_dirs():
    return sorted(d for d in HERE.iterdir()
                  if d.is_dir() and d.name not in DISABLED_PROVIDERS and list(d.glob('update_*.py')))


def pick_probe_model(prov_dir):
    jsons = sorted(p for p in prov_dir.glob('*.json') if 'lane_config' not in p.name)
    for p in jsons:
        try:
            data = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            continue
        models = data.get('models') if isinstance(data, dict) else None
        if isinstance(models, list) and models and isinstance(models[0], dict) and models[0].get('id'):
            return models[0]['id']
    return None


def session_ok(profile: Path):
    if not profile.is_dir():
        return False
    for cookies in profile.rglob('Cookies'):
        try:
            if cookies.stat().st_size > 4096:
                return True
        except OSError:
            continue
    return False


def build_flags(provider, script, a):
    flags = []
    if provider == 'gemini':
        # Free-tier resolution signal captured from the official pricing page (no
        # GCP project/OAuth needed). Skipped when absent so the updater refuses
        # rather than inventing classifications.
        cls = script.parent / 'gemini_official_classification.json'
        if cls.exists():
            flags += ['--official-classification', str(cls)]
    if provider == 'openxlab':
        # Confirmed entitlement decision: OPENXLAB_INTERN_API_KEY is on the
        # free/zero-cost Intern plan. Deterministic vs runtime account-sniffing.
        flags += ['--billing-mode', 'free']
    if provider == 'siliconflow' and a.siliconflow_region:
        flags += ['--region', a.siliconflow_region]
        if a.allow_siliconflow_region_change:
            flags += ['--allow-region-change']
    if a.offline:
        off = OFFLINE_FLAGS.get(provider)
        if off is None:
            return None
        flags += off
    if a.probe and provider in PROBE_CAPABLE:
        model = pick_probe_model(script.parent)
        if model:
            flags += ['--probe-headers', model]
    if a.scrape == 'always':
        flags += SCRAPE_FLAGS.get(provider, [])
        if a.headed:
            flags += ['--headed']
    elif a.scrape == 'auto':
        if provider == 'nvidia':
            # Free Endpoint catalog renders from the public preview-NIM filter —
            # no login, so keep it fresh on every normal run. Account-RPM snapshot
            # (signed-in UI) only when a populated Build profile exists.
            flags += ['--scrape-build']
            if session_ok(script.parent / '.nvidia-build-playwright-profile'):
                flags += ['--scrape-account-rate']
        else:
            prof = SCRAPE_PROFILES.get(provider)
            if prof and session_ok(script.parent / prof):
                flags += SCRAPE_FLAGS.get(provider, [])
                if a.headed:
                    flags += ['--headed']
    return flags


def run_one(provider, script, env, a):
    flagline = build_flags(provider, script, a)
    if flagline is None:
        return provider, 'SKIP', 0.0, ['no offline flag for this provider; refusing to hit network'], env
    cmd = [sys.executable, str(script)] + flagline
    started = time.monotonic()
    previous = {path.name: path.read_bytes() for path in script.parent.glob('*.json')}

    def restore():
        for path in script.parent.glob('*.json'):
            if path.name not in previous:
                path.unlink()
        for name, contents in previous.items():
            path = script.parent / name
            if path.exists() and path.read_bytes() == contents:
                continue
            fd, temporary = tempfile.mkstemp(prefix='.restore-', dir=script.parent)
            try:
                with os.fdopen(fd, 'wb') as handle:
                    handle.write(contents)
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)

    try:
        r = subprocess.run(cmd, cwd=str(script.parent), env=env, timeout=a.timeout,
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        elapsed = time.monotonic() - started
        tail = (r.stdout or '') + (r.stderr or '')
        tail = tail.strip().splitlines()[-12:]
        status = 'OK' if r.returncode == 0 else 'FAIL'
        if status == 'OK' and not a.no_audit and provider in AUDIT_JSON:
            old = json.loads(previous.get(AUDIT_JSON[provider], b'{}'))
            issues = audit_provider(provider, old, read_json_safe(script.parent / AUDIT_JSON[provider]))
            errors = [message for level, message in issues if level == 'ERROR']
            if errors:
                status, tail = 'AUDIT_FAIL', errors
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - started
        status, tail = 'TIMEOUT', ['exceeded %ss timeout' % a.timeout]
    except Exception as exc:
        elapsed = time.monotonic() - started
        status, tail = 'FAIL', [str(exc)]
    if status != 'OK':
        try:
            restore()
        except OSError as exc:
            status, tail = 'RESTORE_FAIL', [f'Could not restore previous inventory: {exc}']
    return provider, status, elapsed, [redact(line, env) for line in tail], env


def run_check_only(a):
    """Run the normal refresh against a temporary provider tree and publish only its summary.

    This is the proactive catalog-discovery path for Grafana: it can discover new
    models without changing the checked-in/local provider inventories. Browser
    scraping is intentionally disabled in this mode so saved login profiles and
    browser state are never copied into the temporary workspace. API-key/public
    catalog checks still run normally; --probe remains opt-in.
    """
    with tempfile.TemporaryDirectory(prefix='applypilot-provider-check-') as temp:
        temp_root = Path(temp) / 'providers'
        shutil.copytree(
            HERE, temp_root,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache', '*-playwright-profile'),
        )
        temp_status = Path(temp) / 'provider_refresh_status.json'
        cmd = [sys.executable, str(temp_root / 'refresh_all.py')]
        cmd.extend(a.providers)
        cmd.extend(['--env', str(a.env.expanduser().resolve())])
        if a.offline:
            cmd.append('--offline')
        if a.probe:
            cmd.append('--probe')
        cmd.extend(['--scrape', 'never'])
        cmd.extend(['--jobs', str(a.jobs), '--timeout', str(a.timeout)])
        if a.no_audit:
            cmd.append('--no-audit')
        if a.siliconflow_region:
            cmd.extend(['--siliconflow-region', a.siliconflow_region])
        if a.allow_siliconflow_region_change:
            cmd.append('--allow-siliconflow-region-change')
        cmd.extend(['--status-file', str(temp_status)])

        print('CHECK ONLY: refreshing a temporary copy; real provider JSONs will not be modified.', flush=True)
        if a.scrape != 'never' or a.headed:
            print('CHECK ONLY: browser-console scraping is disabled; API-key/public catalog checks still run.', flush=True)
        child_env = dict(os.environ, APPLYPILOT_CHECK_ONLY_CHILD='1')
        result = subprocess.run(cmd, cwd=str(temp_root), env=child_env)
        status = read_json_safe(temp_status)
        if status:
            status['check_only'] = True
            status['source_inventories_modified'] = False
            try:
                write_refresh_status(a.status_file, status)
                print('Catalog-check status: %s' % a.status_file)
            except OSError as exc:
                print('WARN: could not write catalog-check status (%s)' % type(exc).__name__)
        else:
            print('WARN: temporary catalog check did not produce a status summary')
        print('CHECK ONLY: source inventories were not modified.')
        return result.returncode


def main():
    p = argparse.ArgumentParser(description='Refresh every provider JSON from this repo.')
    p.add_argument('providers', nargs='*', help='restrict to providers whose dir name contains this substring')
    p.add_argument('--env', type=Path, default=DEFAULT_ENV)
    p.add_argument('--offline', action='store_true', help='rebuild JSONs from existing data only (no network)')
    p.add_argument('--check-only', action='store_true', help='poll providers in a temporary copy, report catalog/account changes, and leave real inventory JSONs untouched')
    p.add_argument('--probe', action='store_true', help='send ONE tiny probe request per probe-capable provider')
    p.add_argument('--scrape', choices=('auto', 'always', 'never'), default='auto', help='optional browser-console enrichment: auto uses only saved Playwright login profiles; API-key refresh is unaffected')
    p.add_argument('--headed', action='store_true', help='launch scrape browser visible (implies --scrape=always)')
    p.add_argument('-j', '--jobs', type=int, default=min(4, (os.cpu_count() or 1)), help='parallel providers (default auto ~%s)' % min(4, (os.cpu_count() or 1)))
    p.add_argument('--timeout', type=int, default=300, help='per-provider timeout seconds')
    p.add_argument('--no-audit', action='store_true', help='skip post-refresh invariant checks (not recommended)')
    p.add_argument('--siliconflow-region', choices=('cn','global'), help='explicit SiliconFlow product region')
    p.add_argument('--allow-siliconflow-region-change', action='store_true', help='allow one reviewed cn <-> global SiliconFlow migration')
    p.add_argument('--status-file', type=Path, default=DEFAULT_STATUS, help='write a non-secret refresh summary for Grafana/Prometheus')
    a = p.parse_args()
    started_at = time.time()

    # The v2 summary lines use UTF-8 glyphs (→, —); force them through even on a
    # legacy cp1252 Windows console instead of crashing with UnicodeEncodeError.
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    if a.headed and a.scrape == 'never':
        print('--headed was given with --scrape=never; defaulting scrape to always so the browser is used')
        a.scrape = 'always'
    elif a.headed and a.scrape == 'auto':
        a.scrape = 'always'

    if a.check_only:
        return run_check_only(a)

    loaded = env.load_env(a.env)
    merged = env.refresh_credentials(env.merged_env(loaded))

    print("Disabled providers (not refreshed): " + ", ".join(sorted(DISABLED_PROVIDERS)))
    job_list = []
    for d in provider_dirs():
        name = d.name
        if a.providers and not any(s in name for s in a.providers):
            continue
        script = sorted(d.glob('update_*.py'))[0]
        job_list.append((name, script))
    if not job_list and not (HERE / 'custom_providers.json').exists():
        print('No providers matched.')
        return 2

    # Snapshot every provider before refresh for useful change summaries.
    before_snapshots = {
        name: snapshot_provider_jsons(script.parent)
        for name, script in job_list
    }

    audit_before = {}
    if not a.no_audit:
        for name, script in job_list:
            fn = AUDIT_JSON.get(name)
            if fn:
                audit_before[name] = read_json_safe(script.parent / fn)

    def has(key_name):
        if isinstance(key_name, list):
            return any(merged.get(n) for n in key_name)
        return bool(key_name and merged.get(key_name))

    configured = [
        name for name, _ in job_list
        if has(PRIMARY_KEYS.get(name))
    ]
    keyless = [
        name for name, _ in job_list
        if name in KEYLESS_OR_OPTIONAL and not has(PRIMARY_KEYS.get(name))
    ]
    missing = [
        name for name, _ in job_list
        if name not in KEYLESS_OR_OPTIONAL
        and PRIMARY_KEYS.get(name)
        and not has(PRIMARY_KEYS.get(name))
    ]

    scrape_text, reusable_sessions, missing_sessions = format_scrape_status(job_list, a)

    print('Refresh all provider inventories')
    print('  Environment : %s (%d vars loaded%s)' % (
        a.env if a.env.exists() else 'MISSING',
        len(loaded),
        '; merged with current shell' if loaded else '',
    ))
    print('  Providers   : %d' % len(job_list))
    print('  Workers     : %d' % a.jobs)
    mode_bits = ['offline' if a.offline else 'live']
    if a.probe:
        mode_bits.append('probe')
    print('  Mode        : %s' % ' + '.join(mode_bits))
    print('  Credentials : %d configured%s' % (
        len(configured),
        ('; public/keyless: ' + ', '.join(keyless)) if keyless else '',
    ))
    if missing:
        print('  Credentials : not configured for %s (those updaters may fall back to public/bootstrap data)' % ', '.join(missing))
    print('  Browser data: %s' % scrape_text)
    if a.scrape == 'auto' and not reusable_sessions and missing_sessions:
        print('                This only skips OPTIONAL signed-in web-console enrichment.')
        print('                API-key/public refreshes still run normally.')
    print()

    results = []
    print('Refreshing...')
    if a.jobs > 1:
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            futures = {
                ex.submit(run_one, name, script, merged, a): name
                for name, script in job_list
            }
            done = 0
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                done += 1
                name, status, elapsed, _, _ = result
                print('  [%02d/%02d] %-12s %-7s %6.1fs' % (
                    done, len(job_list), name, status, elapsed
                ), flush=True)
    else:
        for idx, (name, script) in enumerate(job_list, 1):
            result = run_one(name, script, merged, a)
            results.append(result)
            _, status, elapsed, _, _ = result
            print('  [%02d/%02d] %-12s %-7s %6.1fs' % (
                idx, len(job_list), name, status, elapsed
            ), flush=True)

    result_by_name = {r[0]: r for r in results}
    results = [result_by_name[name] for name, _ in job_list if name in result_by_name]
    fails = [r for r in results if r[1] != 'OK']

    provider_records = {}
    print('\nInventory changes')
    for name, script in job_list:
        result = result_by_name.get(name)
        if not result:
            continue
        status = result[1]
        provider_records[name] = {
            'status': status,
            'elapsed_seconds': round(float(result[2]), 3),
            'changes': [],
            'models_added': [],
            'models_removed': [],
            'free_to_paid': [],
            'paid_to_free': [],
            'inventory_retained': status != 'OK' and status != 'RESTORE_FAIL',
            'error': '\n'.join(result[3]) if status != 'OK' else None,
        }
        if status != 'OK':
            print('  %-12s %s' % (name, status))
            continue
        after = snapshot_provider_jsons(script.parent)
        changes = summarize_provider_changes(before_snapshots.get(name, {}), after)
        provider_records[name]['changes'] = changes
        print('  %-12s %s' % (name, '; '.join(changes)))

        # Model-level added/removed/free<->paid deltas for EVERY provider (not just
        # the specialized audit set). raw_source_responses is deliberately ignored.
        added, removed, f2p, p2f = model_free_changes(
            name, before_snapshots.get(name, {}), after)
        provider_records[name].update(
            models_added=added, models_removed=removed,
            free_to_paid=f2p, paid_to_free=p2f,
        )
        tokens = []
        if added:
            tokens.append('added: ' + ', '.join(added[:6]) + ('…' if len(added) > 6 else ''))
        if removed:
            tokens.append('removed: ' + ', '.join(removed[:6]) + ('…' if len(removed) > 6 else ''))
        if f2p:
            tokens.append('free→paid: ' + ', '.join(f2p[:6]) + ('…' if len(f2p) > 6 else ''))
        if p2f:
            tokens.append('paid→free: ' + ', '.join(p2f[:6]) + ('…' if len(p2f) > 6 else ''))
        if tokens:
            for t in tokens:
                print('    %-10s %s' % ('', t))

    custom_definitions, custom_outcomes = resolve_custom(HERE, refresh=not a.offline, filters=a.providers, environment=merged)
    for name, outcome in custom_outcomes.items():
        record = {'changes': [], 'models_added': [], 'models_removed': [], 'free_to_paid': [], 'paid_to_free': [], **outcome}
        if record.get('error'):
            record['error'] = redact(record['error'], merged)
        provider_records[name] = record
        print('  %-12s %s' % (name, record['status']))
    if not job_list and not custom_outcomes:
        print('No providers matched.')
        return 2

    for name, record in provider_records.items():
        if record['status'] in {'OK', 'DISABLED', 'SKIP'}:
            continue
        keys = PRIMARY_KEYS.get(name)
        keys = keys if isinstance(keys, list) else [keys] if keys else []
        custom = custom_definitions.get(name, {})
        slot = record.get('credential_slot') or custom.get('api_key_env') or next((key for key in keys if merged.get(key)), keys[0] if keys else 'public:' + name)
        try:
            capture_refresh_error(name, record['status'], record.get('error') or record['status'], slot, merged)
        except OSError as exc:
            print('WARN: could not write provider refresh evidence (%s)' % type(exc).__name__)

    audit_errors = [(r[0], message) for r in results if r[1] == 'AUDIT_FAIL' for message in r[3]]
    audit_warnings = []
    checked = []
    if not a.no_audit:
        for name, script in job_list:
            result = result_by_name.get(name)
            if not result or result[1] != 'OK' or name not in AUDIT_JSON:
                continue
            checked.append(name)
            after = read_json_safe(script.parent / AUDIT_JSON[name])
            issues = audit_provider(name, audit_before.get(name, {}), after)
            for level, msg in issues:
                if level == 'ERROR':
                    audit_errors.append((name, msg))
                else:
                    audit_warnings.append((name, msg))

        print('\nSafety checks')
        if checked:
            if not audit_errors and not audit_warnings:
                print('  PASS  %d specialized checks: %s' % (len(checked), ', '.join(checked)))
            else:
                print('  Checked: %s' % ', '.join(checked))
                for name, msg in audit_warnings:
                    print('  WARN  %-12s %s' % (name, msg))
                for name, msg in audit_errors:
                    print('  FAIL  %-12s %s' % (name, msg))
        else:
            print('  No specialized provider invariants selected for this run.')
        unaudited = [name for name, _ in job_list if name not in AUDIT_JSON]
        if unaudited:
            print('  Note: the remaining %d providers completed their own updater validation; no extra cross-provider invariant is defined yet.' % len(unaudited))

    if fails:
        print('\nFailures')
        for name, status, elapsed, tail, _ in fails:
            print('  %s [%s, %.1fs]' % (name, status, elapsed))
            for ln in tail:
                print('    ' + ln)
    errors = [record for record in provider_records.values() if record['status'] not in {'OK', 'DISABLED', 'SKIP'}]
    if any(r[1] == 'RESTORE_FAIL' for r in results):
        print('\nResult: BLOCKED — previous inventory could not be restored after a provider failure.')
        exit_code, overall_status = 2, 'blocked'
    elif errors:
        print('\nResult: PARTIAL — %d provider error(s) recorded; continuing with successful updates and retained inventories.' % len(errors))
        exit_code, overall_status = 0, 'partial'
    else:
        print('\nResult: OK — %d provider inventory outcome(s) recorded.' % len(provider_records))
        if audit_warnings:
            print('There are %d non-blocking audit warning(s) above.' % len(audit_warnings))
        exit_code, overall_status = 0, 'ok'

    try:
        write_refresh_status(a.status_file, refresh_status_payload(
            started_at=started_at, finished_at=time.time(), overall_status=overall_status,
            exit_code=exit_code, args=a, provider_records=provider_records,
            audit_errors=audit_errors, audit_warnings=audit_warnings,
            missing_credentials=missing,
        ))
        if not os.getenv('APPLYPILOT_CHECK_ONLY_CHILD'):
            print('Refresh status: %s' % a.status_file)
    except OSError as exc:
        print('WARN: could not write refresh status (%s)' % type(exc).__name__)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
