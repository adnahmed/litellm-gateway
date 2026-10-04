"""Per-source persistent candidate snapshots, NOT exit/country verification evidence.

Only nonempty complete successes replace saved snapshots. Failed/partial refreshes
may reuse the last complete snapshot until its original max-stale deadline. Files
are local JSON, never pickle or executable config; normal admission still verifies.
"""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from .base import EgressCandidate


def _identity(source) -> str:
    # A feed URL/config change must not resurrect another feed's cache.
    attrs = {k: getattr(source,k) for k in ('url','urls','index_url','index_url_mirror','fallback_url','fallback_url_mirror','url_mirror','max_items') if hasattr(source,k)}
    return hashlib.sha256(json.dumps([source.name, type(source).__name__, attrs], sort_keys=True, default=str).encode()).hexdigest()


def _candidate_key(c: EgressCandidate) -> str:
    return json.dumps([c.protocol, c.endpoint, c.extra.get('singbox_outbound')], sort_keys=True)


class SourceSnapshots:
    def __init__(self, directory: Path | str, *, max_stale: float | None = None):
        self.directory = Path(directory)
        self.max_stale = float(max_stale if max_stale is not None else os.getenv('EGRESS_FEED_MAX_STALE_SECONDS','3600'))

    def load(self, source) -> tuple[list[EgressCandidate], float | None]:
        path = self.directory / (_identity(source)+'.json')
        try:
            if path.is_symlink() or path.stat().st_size > 64*1024*1024:
                return [], None
            payload = json.loads(path.read_text())
            age = time.time()-float(payload['fetched_at'])
            if payload.get('identity') != _identity(source) or not 0 <= age <= self.max_stale:
                return [], None
            rows = payload['candidates']
            if not isinstance(rows, list):
                return [], None
            candidates = [EgressCandidate(**row) for row in rows]
            if any(not isinstance(c.extra,dict) or not isinstance(c.endpoint,str) or not isinstance(c.protocol,str) for c in candidates):
                return [], None
            return candidates, age
        except (OSError, ValueError, TypeError, KeyError):
            return [], None

    def save(self, source, items: list[EgressCandidate]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        key = _identity(source)
        content = json.dumps({'identity':key,'fetched_at':time.time(),
                              'candidates':[asdict(c) for c in items]}, separators=(',',':'))
        fd, name = tempfile.mkstemp(prefix='.feed-',dir=self.directory)
        temporary = Path(name)
        try:
            with os.fdopen(fd, 'w') as f:
                f.write(content)
            # mkstemp is 0600; free tunnel credentials are still not public logs.
            os.replace(temporary,self.directory/(key+'.json'))
        finally:
            temporary.unlink(missing_ok=True)

    def merge(self, source, items: list[EgressCandidate], *, failed: bool) -> tuple[list[EgressCandidate],dict]:
        old, age = self.load(source) if failed else ([],None)
        if not failed and items:
            self.save(source,items)
        result = list(items)
        known = {_candidate_key(c) for c in items}
        retained = 0
        for c in old:
            key = _candidate_key(c)
            if key not in known:
                result.append(c); known.add(key); retained += 1
        return result, {'retained_candidates':retained, 'retained_age_seconds':round(age,1) if age is not None else None,
                        'cached_data_is_admission':False}
