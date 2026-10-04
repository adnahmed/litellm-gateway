"""Gateway refresh metrics without an application database or Python package."""
import json
import os
from pathlib import Path
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATUS = Path(os.getenv('GATEWAY_STATUS_FILE', '/workspace/operations/provider_refresh_status.json'))


def metrics():
    lines = []

    def emit(name, value, **labels):
        suffix = '{' + ','.join(f'{key}={json.dumps(str(item))}' for key, item in labels.items()) + '}' if labels else ''
        lines.append(f'applypilot_provider_refresh_{name}{suffix} {float(value):g}')

    try:
        status = json.loads(STATUS.read_text(encoding='utf-8'))
        if not isinstance(status, dict) or status.get('schema_version') != 1:
            raise ValueError('Unsupported refresh status')
    except (OSError, ValueError):
        emit('status_up', 0)
        return '\n'.join(lines) + '\n'
    emit('status_up', 1)
    emit('run_success', status.get('overall_status') == 'ok')
    emit('run_completed', status.get('overall_status') in {'ok', 'partial'})
    emit('run_blocked', status.get('overall_status') == 'blocked')
    emit('errors', status.get('provider_error_count', 0))
    emit('check_only', bool(status.get('check_only')))
    emit('audit_errors', status.get('audit_error_count', 0))
    emit('audit_warnings', status.get('audit_warning_count', 0))
    timestamp = status.get('finished_at_epoch') or status.get('started_at_epoch') or 0
    emit('age_seconds', max(0, time.time() - float(timestamp)))
    for provider, entry in (status.get('providers') or {}).items():
        if not isinstance(entry, dict):
            continue
        emit('provider_ok', entry.get('status') == 'OK', provider=provider)
        emit('inventory_retained', bool(entry.get('inventory_retained')), provider=provider)
        emit('changed', any(item != 'no JSON changes' for item in entry.get('changes', [])), provider=provider)
        for field in ('models_added', 'models_removed', 'free_to_paid', 'paid_to_free'):
            emit(field, len(entry.get(field) or []), provider=provider)
    return '\n'.join(lines) + '\n'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in {'/metrics', '/health'}:
            self.send_error(404)
            return
        body = (metrics() if self.path == '/metrics' else 'ok\n').encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; version=0.0.4; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    ThreadingHTTPServer(('0.0.0.0', 9108), Handler).serve_forever()
