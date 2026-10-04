"""Write redacted refresh failures into the existing provider-health evidence stream."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def redact(text, environment):
    text = str(text)
    for name, value in environment.items():
        if value and len(value) >= 8 and re.search(r'key|token|secret|password|cookie|authorization', name, re.I):
            text = text.replace(value, '[REDACTED]')
    text = re.sub(r'(?i)\bBearer\s+[^\s,;"<>]+', 'Bearer [REDACTED]', text)
    text = re.sub(r'(?i)([\w+.-]+://)[^\s/@]+:[^\s/@]+@', r'\1[REDACTED]@', text)
    text = re.sub(r'(?i)(api.?key|token|secret|password|authorization|cookie)(["\s]*[:=]["\s]*)[^\s,;}]+', r'\1\2[REDACTED]', text)
    return text[:4096]


def capture(provider, status, detail, slot, environment):
    message = redact(detail, environment)
    classification = ('timeout' if status == 'TIMEOUT' else 'request_configuration' if status == 'AUDIT_FAIL' else
                      'account_access' if 'ACCOUNT_STATE_INVALID' in message else
                      'credential_auth' if re.search(r'401|invalid.api.key|unauthorized', message, re.I) else
                      'rate_limit' if re.search(r'429|rate.limit', message, re.I) else 'provider_outage')
    value = environment.get(slot)
    fingerprint = hashlib.sha256(('applypilot-provider-credential-v1\0' + slot + '\0' + value).encode()).hexdigest() if value else None
    event = {'schema': 2, 'outcome': 'failed', 'evidence_id': uuid.uuid4().hex,
             'at': datetime.now(timezone.utc).isoformat(), 'provider': provider,
             'model': 'catalog refresh', 'lane': None, 'credential_slot': slot,
             'credential_fingerprint': fingerprint, 'classification': classification,
             'exception_type': status, 'error_message': message, 'operation': 'inventory_refresh'}
    directory = Path(os.getenv('PROVIDER_ERROR_DIRECTORY', str(Path(__file__).resolve().parents[2] / 'guides' / 'runtime' / 'provider-errors')))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ('provider-refresh-' + datetime.now(timezone.utc).strftime('%Y%m%d') + '.jsonl')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(event) + '\n')
    return message
