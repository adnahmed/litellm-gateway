"""Owner-selected provider/credential exclusions, reloaded between requests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading

_lock = threading.Lock()
_stamp = None
_settings = {}
_MAX_BYTES = 256 * 1024


def _initial():
    return {'schema': 1, 'revision': 'initial', 'disabled_providers': [],
            'disabled_credentials': {}, 'preferred_providers': []}


def _identifier(value):
    return isinstance(value, str) and 0 < len(value) <= 128 and value.strip() == value


def _identifiers(value):
    return isinstance(value, list) and len(value) <= 4096 and all(_identifier(item) for item in value)


def _validate(value):
    if (not isinstance(value, dict) or set(value) != set(_initial())
            or type(value.get('schema')) is not int or value['schema'] != 1
            or not _identifier(value.get('revision'))
            or not _identifiers(value.get('disabled_providers'))
            or not _identifiers(value.get('preferred_providers'))
            or not isinstance(value.get('disabled_credentials'), dict)
            or any(not _identifier(provider) or not _identifiers(slots)
                   for provider, slots in value['disabled_credentials'].items())):
        raise ValueError('Provider controls contain invalid selections; restore the saved settings')
    return value


def settings():
    global _stamp, _settings
    path = Path(os.getenv('PROVIDER_ERROR_DIRECTORY', '/app/provider-errors')) / 'controls.json'
    try:
        stat = path.stat()
        stamp = (str(path), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        with _lock:
            _stamp, _settings = None, _initial()
            return _settings
    with _lock:
        if stamp != _stamp:
            with path.open('rb') as source:
                raw = source.read(_MAX_BYTES + 1)
            if len(raw) > _MAX_BYTES:
                raise ValueError('Provider controls exceed the supported file size')
            value = _validate(json.loads(raw.decode('utf-8-sig')))
            _settings, _stamp = value, stamp
        return _settings


def exclusion(profile, selected=None):
    selected = settings() if selected is None else selected
    provider = profile.get('provider', 'unknown')
    credential = profile.get('credential_slot') or profile.get('quota_credential', 'unknown')
    # Only advertised zero-cost/account-confirmed-free routes are admitted.
    # Credit/trial/preview routes require independently verified no-charge
    # account policy before being classified as account_confirmed_free.
    if profile.get('access_class') is not None and profile.get('access_class') not in {
        'zero_cost', 'account_confirmed_free', 'local'
    }:
        return 'route lacks confirmed zero-cost access'
    if profile.get('credential_required') is True and not os.getenv(credential, '').strip():
        return 'required provider credential is not loaded'
    if provider in selected.get('disabled_providers', []):
        return 'provider paused by owner'
    if credential in selected.get('disabled_credentials', {}).get(provider, []):
        return 'credential paused by owner'
    return None
