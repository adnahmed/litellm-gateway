"""JSON-defined OpenAI-compatible providers, with optional /models discovery."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

from .http import http_json

CONFIG = 'custom_providers.json'
CACHE = 'custom_provider_inventory.json'
CAPABILITIES = {'tools', 'tool_choice', 'json_schema', 'reasoning', 'vision', 'file_input', 'video_input', 'streaming', 'coding'}
LIMITS = {'rpm', 'rpd', 'tpm', 'tpd'}


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be a JSON object')
    return value


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a positive number')
    return value


def _url(value, name):
    if not isinstance(value, str):
        raise ValueError(f'{name} must be an HTTP(S) URL')
    parsed = urlsplit(value)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f'{name} must be an HTTP(S) URL without credentials, query, or fragment')
    return value.rstrip('/')


def _limits(value):
    value = _object(value, 'rate_limits')
    if set(value) - LIMITS:
        raise ValueError('rate_limits supports rpm, rpd, tpm, and tpd')
    return {key: _positive(amount, key) for key, amount in value.items()}


def _caps(value):
    value = _object(value, 'capabilities')
    if set(value) - CAPABILITIES or any(type(v) is not bool for v in value.values()):
        raise ValueError('Capabilities must be supported boolean fields')
    return value


def normalize(entry):
    entry = _object(entry, 'Custom provider')
    identifier = entry.get('id')
    if not isinstance(identifier, str) or not re.fullmatch(r'[a-z][a-z0-9-]{0,63}', identifier):
        raise ValueError('Custom provider id must be a lowercase name with optional digits and hyphens')
    allowed = {'id', 'enabled', 'api_base', 'api_key_env', 'models', 'models_url', 'capabilities', 'rate_limits',
               'context_tokens', 'max_output_tokens', 'timeout_seconds', 'max_parallel_requests', 'access_class'}
    if set(entry) - allowed:
        raise ValueError('Unknown custom-provider fields: ' + ', '.join(sorted(set(entry) - allowed)))
    if type(entry.get('enabled', True)) is not bool:
        raise ValueError('enabled must be a boolean')
    if entry.get('enabled') is False:
        return {'id': identifier, 'enabled': False}
    base = _url(entry.get('api_base'), 'api_base')
    if base.endswith('/chat/completions'):
        base = base[:-len('/chat/completions')]
    key = entry.get('api_key_env')
    if key is not None and (not isinstance(key, str) or not re.fullmatch(r'[A-Z][A-Z0-9_]*', key)):
        raise ValueError('api_key_env must name an environment variable, or be omitted for a public API')
    access = entry.get('access_class', 'zero_cost')
    if access not in {'zero_cost', 'account_confirmed_free', 'temporary_preview', 'included_credit', 'trial'}:
        raise ValueError('Unsupported access_class')
    result = dict(entry, id=identifier, api_base=base, api_key_env=key, access_class=access,
                  rate_limits=_limits(entry.get('rate_limits', {})), capabilities=_caps(entry.get('capabilities', {})))
    for name in ('context_tokens', 'max_output_tokens', 'timeout_seconds', 'max_parallel_requests'):
        if name in result:
            amount = _positive(result[name], name)
            if int(amount) != amount:
                raise ValueError(f'{name} must be an integer')
    if 'models_url' in entry:
        result['models_url'] = _url(entry['models_url'], 'models_url')
    if 'models' in entry:
        if not isinstance(entry['models'], list):
            raise ValueError('models must be an array of model IDs or objects')
        result['models'] = normalize_models(entry['models'])
    return result


def normalize_models(models):
    result, seen = [], set()
    for model in models:
        model = {'id': model} if isinstance(model, str) else _object(model, 'Model')
        if set(model) - {'id', 'capabilities', 'rate_limits', 'context_tokens', 'max_output_tokens'}:
            raise ValueError('Unknown custom model fields')
        identifier = model.get('id')
        if not isinstance(identifier, str) or not identifier.strip() or identifier == '*':
            raise ValueError('Every custom model needs a concrete model ID')
        if identifier in seen:
            raise ValueError('Duplicate custom model ID')
        seen.add(identifier)
        item = dict(model, capabilities=_caps(model.get('capabilities', {})), rate_limits=_limits(model.get('rate_limits', {})))
        for name in ('context_tokens', 'max_output_tokens'):
            if name in item and int(_positive(item[name], name)) != item[name]:
                raise ValueError(f'{name} must be an integer')
        result.append(item)
    return result


def resolve(root: Path, *, refresh=False, filters=(), environment=None):
    """Return usable definitions plus per-provider outcomes; failed discovery retains its cache."""
    path, cache_path = root / CONFIG, root / CACHE
    environment = os.environ if environment is None else environment
    try:
        cache = json.loads(cache_path.read_text(encoding='utf-8')).get('providers', {})
        if not isinstance(cache, dict):
            cache = {}
    except (OSError, ValueError, AttributeError):
        cache = {}
    if not path.exists():
        return {}, {}
    try:
        config = _object(json.loads(path.read_text(encoding='utf-8')), 'Custom catalog')
        if config.get('schema_version') != 1 or not isinstance(config.get('providers'), list):
            raise ValueError('Custom catalog requires schema_version: 1 and a providers array')
        entries = config['providers']
        ids = [entry.get('id') for entry in entries if isinstance(entry, dict)]
        if any(not isinstance(identifier, str) for identifier in ids) or len(ids) != len(set(ids)):
            raise ValueError('Custom provider IDs must be unique strings')
    except (OSError, ValueError) as exc:
        return cache, {'custom-catalog': {'status': 'FAIL', 'error': str(exc), 'inventory_retained': bool(cache)}}
    usable, outcomes, next_cache = {}, {}, dict(cache)
    configured_names = set()
    for index, raw in enumerate(entries):
        identifier = raw.get('id') if isinstance(raw, dict) else None
        name = 'custom-' + identifier if isinstance(identifier, str) and re.fullmatch(r'[a-z][a-z0-9-]{0,63}', identifier) else f'custom-entry-{index}'
        configured_names.add(name)
        if filters and not any(part in name for part in filters):
            continue
        entry = None
        try:
            entry = normalize(raw)
            if entry.get('enabled') is False:
                next_cache.pop(name, None)
                outcomes[name] = {'status': 'DISABLED', 'inventory_retained': False}
                continue
            if 'models' not in entry:
                if not refresh:
                    if name in cache:
                        usable[name] = cache[name]
                        outcomes[name] = {'status': 'OK', 'inventory_retained': True, 'model_count': len(cache[name].get('models', []))}
                    continue
                key = entry.get('api_key_env')
                if key and not environment.get(key):
                    raise ValueError(f'Model discovery requires the configured {key} credential')
                response = http_json(entry.get('models_url') or entry['api_base'] + '/models',
                                        api_key=environment.get(key) if key else None, timeout=30)
                if not isinstance(response, dict) or not isinstance(response.get('data'), list):
                    raise ValueError('/models must return an OpenAI-compatible data array')
                entry['models'] = normalize_models([{'id': model.get('id')} for model in response['data'] if isinstance(model, dict)])
            entry['_custom'] = True
            usable[name] = entry
            next_cache[name] = entry
            old_models = {model['id'] for model in cache.get(name, {}).get('models', [])}
            new_models = {model['id'] for model in entry['models']}
            outcomes[name] = {'status': 'OK', 'inventory_retained': False, 'model_count': len(entry['models']),
                              'models_added': sorted(new_models - old_models), 'models_removed': sorted(old_models - new_models),
                              'changes': ['custom definition updated' if cache.get(name) != entry else 'no JSON changes']}
        except (OSError, ValueError, RuntimeError) as exc:
            if name in cache:
                usable[name] = cache[name]
            outcomes[name] = {'status': 'FAIL', 'error': str(exc), 'inventory_retained': name in cache,
                              'credential_slot': entry.get('api_key_env') if entry else None}
    if refresh:
        next_cache = {name: entry for name, entry in next_cache.items() if name in configured_names}
        fd, temporary = tempfile.mkstemp(prefix='.custom-inventory-', dir=root)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump({'schema_version': 1, 'providers': next_cache}, handle, indent=2)
                handle.write('\n')
            os.replace(temporary, cache_path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return usable, outcomes
