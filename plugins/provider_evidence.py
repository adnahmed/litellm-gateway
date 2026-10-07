"""Bounded private evidence for original upstream failures, before holds exist."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import hashlib
import logging
import os
from pathlib import Path
import queue
import re
import threading
import time
import uuid

log=logging.getLogger('applypilot.provider_evidence')
_queue=queue.Queue(maxsize=64)
_lock=threading.Lock()
_started=False
_last_warning=0.0
_sensitive=re.compile(r'authorization|cookie|password|secret|api.?key|access.?token|refresh.?token',re.I)


def request_metadata(data):
    """Read correlation through both Messages and Chat adapter envelopes."""
    result = {}
    params = data.get('litellm_params')
    for parent in (params, data):
        if isinstance(parent, dict):
            for name in ('litellm_metadata', 'metadata'):
                metadata = parent.get(name)
                if isinstance(metadata, dict):
                    result.update({key: value for key, value in metadata.items() if value is not None})
    return result


def request_attribution(data):
    metadata = request_metadata(data)
    return {
        'logical_task_id': metadata.get('logical_task_id') or metadata.get('_applypilot_request_id'),
        'application_id': metadata.get('application_id') if re.fullmatch(r'[a-f0-9]{32}', str(metadata.get('application_id') or '')) else None,
        'requested_alias': metadata.get('applypilot_requested_alias') if re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', str(metadata.get('applypilot_requested_alias') or '')) else None,
    }


def credential_fingerprint(slot):
    """Private comparison marker for the value loaded by this gateway process."""
    value = os.environ.get(slot)
    if not value:
        return None
    return hashlib.sha256(('applypilot-provider-credential-v1\0' + slot + '\0' + value).encode('utf-8')).hexdigest()


def _redact(text):
    for name,value in os.environ.items():
        if _sensitive.search(name) or name.endswith('_KEY') or re.search(r'_KEY_\d+$',name):
            if len(value)>=8:
                text=text.replace(value,'[REDACTED]')
    text=re.sub(r'(?i)\bBearer\s+[^\s,;"<>]+','Bearer [REDACTED]',text)
    text=re.sub(r'(?i)([\w+.-]+://)[^\s/@]+:[^\s/@]+@',r'\1[REDACTED]@',text)
    text=re.sub(r'(?i)(["\']?(?:api_key|token|client_secret|secret|access_token|refresh_token|password|authorization|cookie)["\']?\s*[:=]\s*)(?:"[^"]*"|\'[^\']*\'|[^\s,;}]+)',r'\1"[REDACTED]"',text)
    return text


def _warn():
    global _last_warning
    now=time.monotonic()
    if now-_last_warning>60:
        _last_warning=now
        log.warning('provider_failure_evidence_unavailable; inference unchanged')


def _write_loop():
    root=Path(os.getenv('PROVIDER_ERROR_DIRECTORY','/app/provider-errors'))
    segments={}
    while True:
        event=_queue.get()
        try:
            root.mkdir(mode=0o700,parents=True,exist_ok=True)
            # Routing decisions are not physical provider observations. Keep
            # them out of the health dashboard's provider-event input stream.
            kind='routing' if event.get('outcome') in {'routing', 'selected', 'blocked'} else 'provider'
            segment=segments.get(kind)
            if segment is None or not segment.exists() or segment.stat().st_size>=8*1024**2:
                segment=root/f'{kind}-{os.getpid()}-{time.time_ns()}.jsonl'
                segments[kind]=segment
            encoded=(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
            fd=os.open(segment,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            with os.fdopen(fd,'ab') as output:
                output.write(encoded)
            files=sorted([*root.glob('provider-*.jsonl'), *root.glob('routing-*.jsonl')],key=lambda p:p.stat().st_mtime)
            total=sum(p.stat().st_size for p in files)
            for path in files:
                if path==segment:
                    continue
                stat=path.stat()
                if stat.st_mtime<time.time()-3*86400 or total>128*1024**2:
                    path.unlink();total-=stat.st_size
        except Exception:
            _warn()
        finally:
            _queue.task_done()


def capture_failure(data, exception, identity, classification):
    """Never store prompts, request headers or credential values."""
    global _started
    existing=getattr(exception,'_applypilot_evidence_id',None)
    if existing:
        return existing
    evidence_id=uuid.uuid4().hex
    exception._applypilot_evidence_id=evidence_id
    try:
        response=getattr(exception,'response',None)
        headers=getattr(exception,'headers',None) or getattr(response,'headers',{}) or {}
        body=getattr(exception,'body',None)
        if response is not None:
            try: body=response.text
            except Exception: pass
        if not isinstance(body,str):
            body=json.dumps(body,ensure_ascii=False,default=str) if body is not None else None
        event={'schema':2,'outcome':'failed','evidence_id':evidence_id,'at':datetime.now(timezone.utc).isoformat(),
               **request_attribution(data),
               'provider':identity['provider'],'model':identity['model'],'lane':identity['lane'],
               'credential_slot':identity['credential'],'classification':classification,
               'credential_fingerprint':credential_fingerprint(identity['credential']),
               'exception_type':type(exception).__name__,'http_status':getattr(exception,'status_code',None),
               'error_message':_redact(str(exception))[:65536],
               'response_body':_redact(body)[:65536] if body else None,
               'body_truncated':bool(body and len(body)>65536),
               'headers':{str(k).lower():_redact(str(v))[:300] for k,v in dict(headers).items()
                          if str(k).lower() in {'retry-after','x-request-id','request-id','content-type'}}}
        with _lock:
            if not _started:
                threading.Thread(target=_write_loop,name='provider-evidence',daemon=True).start()
                _started=True
        _queue.put_nowait(event)
    except Exception:
        _warn()
    return evidence_id


def capture_observation(data, identity, outcome, **details):
    """Record completed physical calls and holds, with no model content."""
    global _started
    try:
        from plugins.provider_controls import settings
        event = {'schema': 2, 'evidence_id': uuid.uuid4().hex,
                 'at': datetime.now(timezone.utc).isoformat(), 'outcome': outcome,
                 'provider': identity['provider'], 'model': identity['model'],
                 'lane': identity['lane'], 'credential_slot': identity['credential'],
                 'credential_fingerprint': credential_fingerprint(identity['credential']),
                 **request_attribution(data),
                 'controls_revision': settings().get('revision'),
                 **{key: value for key, value in details.items() if key in {
                     'classification', 'hold_until', 'scope', 'original_evidence_id', 'duration_ms',
                     'call_type', 'contract', 'streaming', 'reason_code', 'tools', 'vision', 'files'}}}
        with _lock:
            if not _started:
                threading.Thread(target=_write_loop, name='provider-evidence', daemon=True).start()
                _started = True
        _queue.put_nowait(event)
    except Exception:
        _warn()


def capture_routing(data, profile, eligible, rejected):
    """Bounded route eligibility evidence; never include request/model content."""
    global _started
    try:
        # Alias families repeat credentials. Collapse those repeats so a large
        # account pool cannot hide another provider's rejection from the bound.
        rejections = {}
        for row in rejected:
            family = row['scope'].split(':key-', 1)[0]
            key = (family, row['reason'])
            if key not in rejections:
                rejections[key] = {'family': family, 'reason': row['reason'], 'lane_count': 0}
            rejections[key]['lane_count'] += 1
        event = {'schema': 2, 'evidence_id': uuid.uuid4().hex,
                 'at': datetime.now(timezone.utc).isoformat(), 'outcome': 'routing',
                 **request_attribution(data),
                 'requirements': {name: getattr(profile, name) for name in (
                     'requires_vision', 'requires_tools', 'requires_streaming',
                     'requires_files', 'requires_json_schema', 'requires_json_object')},
                 'eligible_routes': list(eligible[:64]),
                 'rejected_routes': list(rejections.values())[:64],
                 'eligible_count': len(eligible), 'rejected_count': len(rejected),
                 'routes_truncated': len(eligible) > 64 or len(rejections) > 64}
        with _lock:
            if not _started:
                threading.Thread(target=_write_loop, name='provider-evidence', daemon=True).start()
                _started = True
        _queue.put_nowait(event)
    except Exception:
        _warn()
