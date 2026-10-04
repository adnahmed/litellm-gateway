"""V5 quality scheduling: deterministic fixtures, no public network requests."""
import asyncio
from collections import Counter
from dataclasses import replace
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from vpngate_egress.sources import build_sources, fetch_all
from vpngate_egress.sources.checked import parse_checked_json, checked_sources, _num, _stamp
from vpngate_egress.sources.base import EgressCandidate
from vpngate_egress.source_quality import QualityScheduler, quality_proxy_universe, candidate_priority
from vpngate_egress import parallelism as p
from vpngate_egress import raw_runtime as raw, singbox_controller as sb
from vpngate_egress.candidate_history import CandidateHistory
from test_egress_v4_regressions import state  # mock locking Redis, not a Redis server


def candidate(source='broad', i=1, proto='http', **extra):
    return EgressCandidate(source, proto, f'11.0.0.{i}:8080', extra=extra)


@pytest.mark.parametrize('source,row,latency', [
    ('proxmint', {'ip':'8.8.8.8','port':80,'protocol':'http','latencyMs':2,'score':98,'uptimePct':99}, 2),
    ('naravid19', {'host':'8.8.8.8','port':1080,'protocol':'socks5','timeout':2.5,'exit_ip':'9.9.9.9','geolocation':{'country':'US'}}, 2500),
    ('thordata', {'ip':'8.8.8.8','port':443,'type':'https','latency_ms':4,'streak':7,'country_code':'US'}, 4),
])
def test_checked_json_metadata_never_certifies_an_exit(source,row,latency):
    data={'proxies':[row], 'updatedAt':'2026-09-09T00:00:00Z'} if source=='proxmint' else [row]
    c,=parse_checked_json(json.dumps(data),source=source)
    assert c.country is None and c.reported_exit_ip is None and c.reliability is None
    assert c.extra['publisher_latency_ms']==latency
    assert c.protocol==row.get('protocol',row.get('type'))
    assert 'verified_at' not in c.extra and c.latency_ms is None


@pytest.mark.parametrize('row', [
    {'ip':'127.0.0.1','port':80,'protocol':'http'},
    {'ip':'10.0.0.1','port':80,'protocol':'http'},
    {'ip':'100.64.0.1','port':80,'protocol':'http'},
    {'ip':'169.254.169.254','port':80,'protocol':'http'},
    {'ip':'evil.invalid','port':80,'protocol':'http'},
    {'ip':'8.8.8.8','port':0,'protocol':'http'},
    {'ip':'8.8.8.8','port':65536,'protocol':'http'},
    {'ip':'8.8.8.8','port':80,'protocol':'socks4'},
    {'ip':'8.8.8.8','port':80,'protocol':'wireguard'},
    {'ip':'8.8.8.8','port':80,'protocol':'http','username':'secret'},
    {'ip':'8.8.8.8','port':80,'protocol':'http','password':'secret'},
    {'ip':'8.8.8.8/path','port':80,'protocol':'http'},
    'not-an-object', None,
])
def test_checked_json_rejects_unsupported_private_and_authenticated_rows(row):
    assert parse_checked_json(json.dumps([row]),source='proxmint')==[]


@pytest.mark.parametrize('value',[None,'x',float('nan'),float('inf'),-1])
def test_invalid_quality_numbers_are_not_scores(value):
    assert _num(value) is None


def test_ipv6_endpoint_is_unambiguous():
    c,=parse_checked_json('[{"ip":"2606:4700:4700::1111","port":80,"protocol":"http"}]',source='proxmint')
    assert c.proxy_url=='http://[2606:4700:4700::1111]:80'


@pytest.mark.parametrize('text',['{}','null','"text"','['+' '* (8*1024*1024)+']'])
def test_invalid_or_oversized_json_rejected(text):
    with pytest.raises(ValueError):parse_checked_json(text,source='proxmint')


def test_registry_and_explicit_disable(monkeypatch):
    monkeypatch.delenv('EGRESS_RAW_SOURCES',raising=False)
    monkeypatch.delenv('EGRESS_DISABLED_SOURCES',raising=False)
    names={s.name for s in build_sources(exclude={'vpngate','vpnbook'})}
    assert len(names)==28 and {s.name for s in checked_sources()} <= names
    assert 'warp' not in names and 'vpngate' not in names
    monkeypatch.setenv('EGRESS_RAW_SOURCES','proxmint,naravid19,thordata')
    monkeypatch.setenv('EGRESS_DISABLED_SOURCES','thordata')
    assert {s.name for s in build_sources()}=={'proxmint','naravid19'}


@pytest.mark.asyncio
async def test_six_new_adapters_with_actual_httpx_mock_responses():
    responses={
        'proxmint':'{"updatedAt":"2026-09-09T00:00:00Z","proxies":[{"ip":"8.8.8.8","port":80,"protocol":"http"}]}',
        'naravid19':'[{"host":"8.8.8.8","port":1080,"protocol":"socks5"}]',
        'thordata':'[{"ip":"8.8.8.8","port":80,"type":"http"}]',
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200,
            text=next((v for k,v in responses.items() if k.lower() in str(req.url).lower()),
                      'http://8.8.8.8:80\nsocks5://9.9.9.9:1080')))) as client:
        for adapter in checked_sources(client):
            assert await adapter.fetch(), adapter.name


def test_dedupe_retains_checked_evidence_and_provenance():
    a=candidate('thespeedx');b=candidate('proxmint',publisher_score=99)
    result=quality_proxy_universe([a,b,a])
    assert len(result)==1 and result[0].source=='proxmint'
    assert result[0].extra['seen_in_sources']==['proxmint','thespeedx']


def test_http_and_socks_same_endpoint_stay_distinct_and_interleaved():
    rows=[candidate('proxmint',i) for i in range(1,80)]+[candidate('proxmint',1,'socks5')]
    out=quality_proxy_universe(rows)
    assert len(out)==80 and {c.protocol for c in out[:2]}=={'http','socks5'}


@pytest.mark.parametrize('stamp',[time.time()-90000,time.time()+99999])
def test_explicitly_stale_or_future_feed_timestamp_loses_prior(stamp):
    a=candidate('proxmint',publisher_updated_at=stamp)
    assert candidate_priority(a)[0] < candidate_priority(candidate('broad'))[0]
    scheduler=QualityScheduler()
    scheduler.select({'proxmint':[a],'broad':[candidate()]},2)
    assert scheduler.last_selection['proxmint']['weight'] < scheduler.last_selection['broad']['weight']


def test_short_checked_feed_is_not_starved_by_large_tail():
    s=QualityScheduler();buckets={'0xradikal':list(range(20)), '0xradikal-all':list(range(10000))}
    results=[]
    for _ in range(20):
        s.select(buckets,30)
        results.append(s.last_selection['0xradikal']['selected'])
    assert min(results)>0
    assert s.data['cursors']['0xradikal']>20


def test_yield_learning_dominates_publisher_prior_but_keeps_exploration():
    s=QualityScheduler()
    for _ in range(128):
        s.observe('proxmint',{'verified':False,'latency_ms':15000})
        s.observe('productive',{'verified':True,'latency_ms':200},admitted=True)
    rows=s.select({'proxmint':[0]*1000,'productive':[1]*1000},200)
    assert rows.count(1)>160 and rows.count(0)>=15


def test_quality_cursor_skips_bans_advances_and_persists(tmp_path):
    path=tmp_path/'quality.json';s=QualityScheduler(path)
    assert s.select({'x':list(range(10))},3,eligible=lambda x:x>=2)==[2,3,4]
    s.save();s=QualityScheduler(path)
    assert s.select({'x':list(range(10))},3)==[5,6,7]


@pytest.mark.parametrize('text',['bad','[]','{"version":1,"stats":{"x":null},"cursors":{"x":"bad"}}'])
def test_corrupt_quality_state_is_nonfatal(tmp_path,text):
    path=tmp_path/'q.json';path.write_text(text)
    s=QualityScheduler(path)
    assert len(s.select({'x':[1,2]},1))==1
    json.dumps(s.report());s.save()


def test_local_queue_exhaustion_not_scored_as_bad_source():
    s=QualityScheduler()
    s.observe('proxmint',{'reflector_errors':{'one':'local_budget_wait'},'verified':False})
    assert not s.data['stats']


@pytest.mark.parametrize('workers,expected',[(96,256),(48,192)])
def test_batch_scales_with_concurrency_but_does_not_change_pool_target(monkeypatch,workers,expected):
    monkeypatch.delenv('EGRESS_CANDIDATE_WORKERS',raising=False)
    monkeypatch.delenv('EGRESS_DISCOVERY_BATCH_WAVES',raising=False)
    monkeypatch.delenv('EGRESS_DISCOVERY_BATCH_CEILING',raising=False)
    assert p.discovery_batch(190,workers)==expected
    monkeypatch.setenv('EGRESS_CANDIDATE_WORKERS','190')
    assert p.discovery_batch(190,workers)==190


@pytest.mark.asyncio
async def test_actual_raw_refresh_prioritizes_sources_and_admits_no_more_than_target(state,monkeypatch,tmp_path):
    monkeypatch.setattr(raw,'CURSOR_PATH',tmp_path/'cursor.json')
    monkeypatch.setattr(raw,'resolve_target_active',lambda:2)
    monkeypatch.setattr(raw,'resolve_target_healthy',lambda _:2)
    monkeypatch.setenv('EGRESS_CANDIDATE_WORKERS','50')
    async def fetch(*a,report,**kw):return [candidate('thespeedx',i) for i in range(1,70)]+[candidate('proxmint',i) for i in range(1,30)]
    seen=[]
    async def probe(url,**kwargs):
        seen.append(url);await asyncio.sleep(.001)
        return {'verified':True,'exit_ip':url.split('//')[1].split(':')[0],'checked_at':time.time(),'latency_ms':1}
    monkeypatch.setattr(raw,'fetch_all',fetch);monkeypatch.setattr(raw,'probe_discovery',probe)
    children=await raw.refresh(state,concurrency=16,timeout=1)
    assert len(children)==2 and len({r['exit_ip'] for r in children.values()})==2
    stats=json.loads((tmp_path/'raw_source_quality.json').read_text())['stats']
    assert stats['proxmint']['attempts']>0
    assert sum(row['admitted'] for row in stats.values())==pytest.approx(2,abs=.01)


@pytest.mark.parametrize('endpoint',['127.0.0.1:80','10.0.0.1:80','169.254.169.254:80','100.64.0.1:80','internal:80','user@8.8.8.8:80','8.8.8.8:65536'])
def test_legacy_feed_private_rows_rejected_before_parallel_discovery(endpoint):
    assert quality_proxy_universe([EgressCandidate('legacy','http',endpoint)])==[]
