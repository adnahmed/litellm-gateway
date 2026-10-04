"""Local measured yield + checked-feed priors, with starvation-free exploration.

Publisher labels influence ordering only. They never certify exit IPs, regions,
TLS, credentials, or leases. Statistics only consume our keyless discovery tests.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import replace
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import time
from typing import Callable, TypeVar
from .sources.base import EgressCandidate
from .scheduling import interleave

T = TypeVar('T')
# Priors, NOT a trust allowlist. A few failed local batches overwhelm this bonus.
CHECKED_PRIORS = {
    'proxmint': .35, 'naravid19': .30, 'thordata': .35,
    'kangproxy-tested': .18, 'vann-checked': .18, 'elliott-checked': .18,
    'proxymaster': .25, 'monosans': .25, 'relayglass': .25,
    '0xradikal': .35, 'au1rxx': .18, '0xradikal-all': .04,
}


def prior(source: str) -> float:
    return CHECKED_PRIORS.get(source, .06)


def _number(value, default: float = 0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else default
    except (ValueError, TypeError):
        return default


def candidate_priority(c: EgressCandidate) -> tuple:
    # A fresh publisher's observation survives first-source-wins deduplication.
    stamp = _number(c.extra.get('publisher_updated_at'))
    stale = bool(stamp and (time.time()-stamp > 86400 or stamp-time.time() > 300))
    bonus = prior(c.source) if not stale else .04
    return (bonus, min(100, _number(c.extra.get('publisher_score'))),
            min(30, _number(c.extra.get('publisher_streak'))),
            -_number(c.extra.get('publisher_latency_ms'), 15000))


def quality_proxy_universe(candidates: list[EgressCandidate]) -> list[EgressCandidate]:
    best: dict[str, EgressCandidate] = {}
    provenance: dict[str, set[str]] = {}
    for c in candidates:
        if not c.is_proxy or not c.proxy_url:
            continue
        try:
            # Public-feed discovery must not become a high-parallelism internal
            # port scanner when a legacy JSON adapter accepts a malformed row.
            if not ipaddress.ip_address(c.host).is_global or not 1 <= int(c.port) <= 65535:
                continue
        except (ValueError, TypeError):
            continue
        key = c.proxy_url
        provenance.setdefault(key, set()).add(c.source)
        if key not in best or candidate_priority(c) > candidate_priority(best[key]):
            best[key] = c
    buckets: dict[str, dict[str, list]] = {}
    for key, c in best.items():
        c = replace(c, extra={**c.extra, 'seen_in_sources': sorted(provenance[key])})
        buckets.setdefault(c.source, {}).setdefault(c.protocol, []).append(c)
    by_source = {}
    for source, protocols in buckets.items():
        for batch in protocols.values():
            batch.sort(key=lambda c: (tuple(-x for x in candidate_priority(c)),
                                      hashlib.sha256(c.proxy_url.encode()).digest()))
        # SOCKS5 cannot disappear behind thousands of HTTP entries.
        by_source[source] = interleave({p: protocols[p] for p in sorted(protocols)})
    return interleave({s: by_source[s] for s in sorted(by_source)})


class QualityScheduler:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.data = {'version': 1, 'cursors': {}, 'stats': {}, 'explore_cursor': 0}
        self.last_selection: dict = {}
        self.persistence_error = ''
        if path:
            try:
                loaded = json.loads(path.read_text())
                if loaded.get('version') == 1 and isinstance(loaded.get('stats'), dict) and isinstance(loaded.get('cursors'), dict):
                    self.data.update(loaded)
                    self.data['stats'] = {str(k): v for k, v in loaded['stats'].items() if isinstance(v, dict)}
            except (OSError, ValueError, TypeError, AttributeError):
                pass

    def _stats(self, source: str) -> dict:
        now = time.time()
        row = self.data['stats'].setdefault(source, {})
        age = max(0, now - _number(row.get('updated_at'), now))
        decay = .5 ** min(64, age / 3600)  # One-hour half-life; do not punish forever.
        for key in ('attempts', 'verified', 'admitted', 'latency_ms'):
            row[key] = _number(row.get(key)) * decay
        row['updated_at'] = now
        return row

    def weight(self, source: str) -> float:
        row = self._stats(source)
        n = row['attempts']
        p = prior(source)
        # Retained unique capacity has more value than duplicate verified configs.
        success = (.75 * row['admitted'] + .25 * row['verified'] + 16*p) / (n+16)
        cost = (row['latency_ms'] + 16*5000) / (n+16)
        return max(.002, success) / max(1, min(15, cost/1000))

    def observe(self, source: str, result: dict, *, admitted: bool = False) -> None:
        if result.get('error') in {'target_met_skipped', 'banned-by-history', 'quarantine_active'}:
            return
        # Local queue exhaustion is not useful evidence about a remote source.
        errs = result.get('reflector_errors', {})
        if result.get('error') == 'local_budget_exhausted' or (errs and set(errs.values()) == {'local_budget_wait'}):
            return
        row = self._stats(source)
        if row['attempts'] >= 512:
            for k in ('attempts', 'verified', 'admitted', 'latency_ms'):
                row[k] *= .5
        row['attempts'] += 1
        row['verified'] += bool(result.get('verified'))
        row['admitted'] += bool(admitted)
        row['latency_ms'] += min(60000, _number(result.get('latency_ms'), 15000))

    def select(self, buckets: dict[str, list[T]], budget: int, *, eligible: Callable[[T], bool] = lambda _: True) -> list[T]:
        """Each feed advances independently; a huge tail cannot starve small feeds.

        Every fifth selection explores uniformly across nonempty sources; remaining
        slots use smooth weighted round-robin. All skipped cursor positions advance.
        """
        sources = sorted(s for s, rows in buckets.items() if rows)
        inspected = Counter()
        selected = Counter()
        credits = dict.fromkeys(sources, 0.0)
        weights = {s: self.weight(s) for s in sources}
        for source in sources:
            # Explicitly old/future publisher timestamps cannot retain the checked bonus.
            rows = buckets[source]
            if rows and isinstance(rows[0], EgressCandidate):
                multipliers = [min(1., candidate_priority(c)[0] / prior(source)) for c in rows]
                weights[source] *= sum(multipliers) / len(multipliers)
        out = []
        explore = int(_number(self.data.get('explore_cursor')))
        while sources and len(out) < max(0, budget):
            if len(out) % 5 == 0:
                source = sources[explore % len(sources)]
                explore += 1
            else:
                for s in sources:
                    credits[s] += weights[s]
                source = max(sources, key=lambda s: (credits[s], s))
                credits[source] -= sum(weights[s] for s in sources)
            batch = buckets[source]
            cursor = int(_number(self.data['cursors'].get(source)))
            chosen = None
            while inspected[source] < len(batch):
                item = batch[cursor % len(batch)]
                cursor += 1
                inspected[source] += 1
                if eligible(item):
                    chosen = item
                    break
            self.data['cursors'][source] = cursor
            if chosen is not None:
                out.append(chosen)
                selected[source] += 1
            if inspected[source] >= len(batch):
                sources.remove(source)
        self.data['explore_cursor'] = explore
        self.last_selection = {s: {'selected': selected[s], 'inspected': inspected[s],
                                  'weight': round(weights[s], 6), 'universe': len(buckets[s])}
                               for s in weights}
        return out

    def report(self) -> dict:
        return {'policy': 'local_yield_weighted_80_percent_exploration_20_percent',
                'publisher_evidence_is_admission': False,
                'sources': self.last_selection,
                'recent_stats': {s: {k: round(_number(v), 3) for k,v in r.items() if k != 'updated_at'}
                                 for s,r in self.data['stats'].items()},
                'persistence_error': self.persistence_error}

    def save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.data, sort_keys=True))
            tmp.replace(self.path)
            self.persistence_error = ''
        except OSError as exc:
            self.persistence_error = type(exc).__name__
