"""Native LiteLLM deployments with optional OpenAI-compatible model discovery."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

from .http import http_json

CONFIG = 'custom_providers.json'
CACHE = 'custom_provider_inventory.json'


def _object(value, name):
    if not isinstance(value, dict):
        raise TypeError(f'{name} must be a JSON object')
    return value


def _limits(value):
    value = _object(value, 'rate limits')
    for name, amount in value.items():
        if name not in {'rpm', 'rpd', 'tpm', 'tpd'} or isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount <= 0:
            raise ValueError('Shared quotas require positive rpm, rpd, tpm, or tpd values')
    return value


def _url(value):
    parsed = urlsplit(value) if isinstance(value, str) else None
    if not parsed or parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Discovery requires an HTTP(S) URL without credentials, query, or fragment')
    return value.rstrip('/')


def provider_name(entry):
    info = _object(entry.get('model_info', {}), 'model_info')
    identifier = info.get('provider') or entry.get('model_name')
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError('Deployment requires model_name or model_info.provider')
    identifier = re.sub(r'[^a-z0-9-]+', '-', identifier.lower()).strip('-').removeprefix('custom-')
    if not identifier:
        raise ValueError('Custom provider needs a stable name')
    return 'custom-' + identifier


def normalize(entry, provider):
    entry = deepcopy(_object(entry, 'Deployment'))
    name = entry.get('model_name')
    if not isinstance(name, str) or not name.strip() or name.startswith(('agent-', 'family-')) or name in {'browser', 'smart-agent'}:
        raise ValueError('Use a nonempty model_name outside the gateway alias namespace')
    params = _object(entry.get('litellm_params'), 'litellm_params')
    route = params.get('model')
    if not isinstance(route, str) or not route.strip():
        raise ValueError('litellm_params.model must name a native LiteLLM route')
    info = _object(entry.get('model_info', {}), 'model_info')
    if info.get('access_class', 'zero_cost') not in {'zero_cost', 'account_confirmed_free', 'temporary_preview', 'included_credit', 'trial'}:
        raise ValueError('Custom deployments must satisfy the gateway free-access policy')
    key = params.get('api_key')
    if key not in (None, 'none') and (not isinstance(key, str) or not re.fullmatch(r'os\.environ/[A-Z][A-Z0-9_]*', key)):
        raise ValueError('Use an os.environ/KEY reference, not a literal api_key')
    slot = info.get('credential_slot') or (key.removeprefix('os.environ/') if key and key != 'none' else 'public:' + provider)
    if not isinstance(slot, str) or (not slot.startswith('public:') and not re.fullmatch(r'[A-Z][A-Z0-9_]*', slot)):
        raise ValueError('credential_slot must name an environment variable or public identity')
    if key and key != 'none' and slot != key.removeprefix('os.environ/'):
        raise ValueError('credential_slot must match the api_key environment reference')
    _limits(info.get('account_rate_limits', {}))
    _limits(info.get('rate_limits', {}))
    _limits({name: params[name] for name in ('rpm', 'tpm') if params.get(name) is not None})
    entry.update(id=info.get('inventory_model_id') or (route if params.get('custom_llm_provider') else route.split('/', 1)[-1]), credential_slot=slot)
    if not isinstance(entry['id'], str) or not entry['id'].strip():
        raise ValueError('inventory_model_id must name the physical model')
    if 'metadata' in params:
        _object(params['metadata'], 'litellm_params.metadata')
    return entry


def resolve(root: Path, *, refresh=False, filters=(), environment=None):
    """Return provider inventories and outcomes; failures retain the previous inventory."""
    path, cache_path = root / CONFIG, root / CACHE
    environment = os.environ if environment is None else environment
    try:
        saved = _object(json.loads(cache_path.read_text(encoding='utf-8')), 'Inventory')
        cache = _object(saved.get('providers', {}), 'providers') if saved.get('schema_version') == 2 else {}
    except (OSError, ValueError, TypeError):
        cache = {}
    if not path.exists():
        return {}, {}
    try:
        entries = _object(json.loads(path.read_text(encoding='utf-8')), 'Custom catalog').get('model_list')
        if not isinstance(entries, list):
            raise TypeError('Custom catalog requires a native LiteLLM model_list array')
    except (OSError, ValueError, TypeError) as exc:
        return cache, {'custom-catalog': {'status': 'FAIL', 'error': str(exc), 'inventory_retained': bool(cache)}}
    groups = {}
    for index, raw in enumerate(entries):
        try:
            name = provider_name(_object(raw, 'Deployment'))
        except (ValueError, TypeError):
            name = f'custom-entry-{index}'
        groups.setdefault(name, []).append(raw)
    usable, outcomes, next_cache = {}, {}, dict(cache)
    for name, rows in groups.items():
        if filters and not any(part in name for part in filters):
            continue
        models, seen, entry = [], set(), None
        try:
            for raw in rows:
                entry = normalize(raw, name)
                params, info = entry['litellm_params'], entry.get('model_info', {})
                if params['model'].rsplit('/', 1)[-1] == '*':
                    if not refresh:
                        models.extend(row for row in cache.get(name, {}).get('models', [])
                                      if row['model_name'] == entry['model_name'] and row.get('_discovery_route') == params['model']
                                      and row['credential_slot'] == entry['credential_slot'])
                        continue
                    key = params.get('api_key')
                    token = environment.get(key.removeprefix('os.environ/')) if key and key != 'none' else None
                    if key and key != 'none' and not token:
                        raise ValueError('Model discovery requires the configured credential')
                    url = _url(info.get('models_url') or _url(params.get('api_base')) + '/models')
                    response = http_json(url, api_key=token, timeout=30)
                    if not isinstance(response, dict) or not isinstance(response.get('data'), list):
                        raise ValueError('/models must return an OpenAI-compatible data array')
                    discovered = []
                    for model in response['data']:
                        identifier = model.get('id') if isinstance(model, dict) else None
                        if not isinstance(identifier, str) or not identifier.strip() or '*' in identifier:
                            raise ValueError('Discovery returned an invalid model ID')
                        row = deepcopy(entry)
                        row['litellm_params']['model'] = (params['model'][:-1] if params['model'] != '*' else '') + identifier
                        row['_discovery_route'] = params['model']
                        row['id'] = identifier
                        discovered.append(row)
                    if not discovered:
                        raise ValueError('Discovery returned no models; retaining the previous inventory')
                    models.extend(discovered)
                else:
                    identity = (entry['model_name'], params['model'], entry['credential_slot'])
                    if identity in seen:
                        raise ValueError('Duplicate native deployment for one credential')
                    seen.add(identity)
                    models.append(entry)
            identities = [(m['model_name'], m['litellm_params']['model'], m['credential_slot']) for m in models]
            if len(identities) != len(set(identities)):
                raise ValueError('Duplicate discovered deployment for one credential')
            inventory = {'_custom': True, 'models': models}
            usable[name] = next_cache[name] = inventory
            old = {m['id'] for m in cache.get(name, {}).get('models', [])}
            new = {m['id'] for m in models}
            outcomes[name] = {'status': 'OK', 'inventory_retained': not refresh and any(r['litellm_params']['model'].rsplit('/', 1)[-1] == '*' for r in rows),
                              'model_count': len(models), 'models_added': sorted(new - old), 'models_removed': sorted(old - new),
                              'changes': ['custom definition updated' if cache.get(name) != inventory else 'no JSON changes']}
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            if name in cache:
                usable[name] = cache[name]
            outcomes[name] = {'status': 'FAIL', 'error': str(exc), 'inventory_retained': name in cache,
                              'credential_slot': entry.get('credential_slot') if entry else None}
    if refresh:
        next_cache = {name: entry for name, entry in next_cache.items() if name in groups}
        fd, temporary = tempfile.mkstemp(prefix='.custom-inventory-', dir=root)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump({'schema_version': 2, 'providers': next_cache}, handle, indent=2)
                handle.write('\n')
            os.replace(temporary, cache_path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return usable, outcomes
