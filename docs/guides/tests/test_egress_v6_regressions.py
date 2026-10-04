"""V6: regression tests for unbounded dispatch and the observed feed-loss failure.

Local loopback and mocked HTTPS only; none of these fixtures certify live exits.
"""
from __future__ import annotations
import asyncio
import errno
import ipaddress
import json
from pathlib import Path
import socket
import time
from types import SimpleNamespace
import httpx
import pytest
import yaml

from vpngate_egress import parallelism as p, raw_runtime as raw, verification as v, singbox_controller as sb
from vpngate_egress.refill import DiscoveryCache
from vpngate_egress.sources import fetch_all
from vpngate_egress.sources.base import EgressCandidate
from vpngate_egress.sources.common import PlainListSource
from vpngate_egress.sources.snapshot import SourceSnapshots, _identity
from vpngate_egress.sources.transport import FeedClient, github_mirror
from vpngate_egress.network_diagnostics import exception_details, process_resources
from vpngate_egress.candidate_history import CandidateHistory
from test_egress_v4_regressions import state, mock_network


@pytest.fixture
def unlimited(monkeypatch):
    monkeypatch.setenv('EGRESS_PARALLELISM_MODE','unbounded')
    p._POOLS.clear()


@pytest.mark.parametrize('count',[96,288,576])
@pytest.mark.asyncio
async def test_unbounded_dispatch_starts_all_selected_work(unlimited,count):
    entered=0; all_entered=asyncio.Event(); release=asyncio.Event()
    async def work(i):
        nonlocal entered
        async with p.concurrency_gate(2):
            entered+=1
            if entered==count:all_entered.set()
            await release.wait()
            return i
    task=asyncio.create_task(p.parallel_map(work,range(count),2))
    try:
        await asyncio.wait_for(all_entered.wait(),2)
        assert entered==count
    finally:
        release.set()
        result=await task
    assert result==list(range(count))


@pytest.mark.parametrize('lane',['discovery','maintenance','country'])
@pytest.mark.asyncio
async def test_unlimited_http_lanes_ignore_old_caps(unlimited,monkeypatch,lane):
    for key in ('EGRESS_DISCOVERY_HTTP_CONCURRENCY','EGRESS_MAINTENANCE_HTTP_CONCURRENCY','GEMINI_EGRESS_HTTP_CONCURRENCY'):
        monkeypatch.setenv(key,'2')
    entered=0; full=asyncio.Event(); release=asyncio.Event()
    async def work(i):
        nonlocal entered
        with p.probe_lane(lane):
            async with p.request_slot():
                entered+=1
                if entered==200:full.set()
                await release.wait()
    task=asyncio.create_task(p.parallel_map(work,range(200),2))
    try:
        await asyncio.wait_for(full.wait(),2)
        row=p.parallelism_status()[lane]
        assert row['active']==200 and row['limit']==0 and row['unlimited']
        assert row['queue_seconds']==0
    finally:
        release.set();await task
    assert p.parallelism_status()[lane]['active']==0


@pytest.mark.parametrize('external',[False,True])
@pytest.mark.asyncio
async def test_unbounded_cancellation_drains_all_tasks(unlimited,external):
    active=0; started=asyncio.Event()
    async def work(i):
        nonlocal active
        active+=1
        try:
            if active==200:started.set()
            if i==0:
                await started.wait()
                if not external:raise ValueError('fixture')
            await asyncio.sleep(10)
        finally:active-=1
    task=asyncio.create_task(p.parallel_map(work,range(200),1))
    await asyncio.wait_for(started.wait(),2)
    if external:task.cancel()
    with pytest.raises(asyncio.CancelledError if external else ValueError):await task
    assert active==0


@pytest.mark.asyncio
async def test_loopback_128_connections_dispatch_without_two_connection_cap(unlimited):
    accepted=0; server_tasks=set(); ready=asyncio.Event(); release=asyncio.Event()
    async def serve(reader,writer):
        nonlocal accepted
        server_tasks.add(asyncio.current_task())
        try:
            accepted+=1
            if accepted==128:ready.set()
            await release.wait()
            writer.write(b'ok');await writer.drain()
        finally:
            writer.close();await writer.wait_closed();server_tasks.discard(asyncio.current_task())
    server=await asyncio.start_server(serve,'127.0.0.1',0,backlog=256)
    async def client(i):
        writer=None
        try:
            async with p.request_slot():
                reader,writer=await asyncio.open_connection('127.0.0.1',server.sockets[0].getsockname()[1])
                return await reader.read(2)
        finally:
            if writer is not None:writer.close();await writer.wait_closed()
    task=asyncio.create_task(p.parallel_map(client,range(128),2))
    try:
        await asyncio.wait_for(ready.wait(),5)
        assert accepted==128 and p.parallelism_status()['discovery']['active']==128
    finally:
        release.set()
        result=await task
        server.close();await server.wait_closed()
        await asyncio.gather(*list(server_tasks))
    assert result==[b'ok']*128


def test_positive_concurrency_has_no_hidden_maximum(monkeypatch):
    monkeypatch.setenv('EGRESS_PARALLELISM_MODE','bounded')
    monkeypatch.setenv('EGRESS_PROBE_CONCURRENCY','2048')
    assert p.read_concurrency('EGRESS_PROBE_CONCURRENCY',96)==2048
    assert p.concurrency_limit(0)==0
    assert p.http_limits(0).max_connections is None
    with pytest.raises(ValueError):p.concurrency_limit(-1)


def test_invalid_mode_rejected(monkeypatch):
    monkeypatch.setenv('EGRESS_PARALLELISM_MODE','typo')
    with pytest.raises(ValueError):p.unbounded()


@pytest.mark.asyncio
async def test_unbounded_verified_probe_removes_httpx_pool_cap(unlimited,monkeypatch):
    async def handler(req):
        await asyncio.sleep(.005)
        return httpx.Response(200,text='8.8.8.8')
    capture=mock_network(monkeypatch,handler)
    result=await v.verify_public_ipv4('http://fixture:80',timeout=.2)
    assert result['verified'] and result['reflector_attempts']==5
    assert capture[0]['limits'].max_connections is None
    assert capture[0]['trust_env'] is False
    assert capture[0]['verify'].check_hostname


@pytest.mark.asyncio
async def test_raw_default_no_tcp_cutoff(monkeypatch):
    monkeypatch.delenv('EGRESS_RAW_TCP_PREFLIGHT',raising=False)
    async def wrong(*a,**k):pytest.fail('TCP preflight must be opt-in')
    async def verified(*a,**k):return {'verified':True,'exit_ip':'8.8.8.8','timeout_received':k['timeout']}
    monkeypatch.setattr(asyncio,'open_connection',wrong)
    monkeypatch.setattr(raw,'verify_public_ipv4',verified)
    result=await raw.probe_discovery('http://8.8.8.8:80',timeout=15)
    assert result['verified'] and result['timeout_received']==15


@pytest.mark.parametrize('resource_errno',[errno.EMFILE,errno.ENFILE,errno.ENOBUFS,errno.EADDRNOTAVAIL])
def test_host_resource_errors_redacted_and_not_named_remote_refusal(resource_errno):
    inner=OSError(resource_errno,'secret credential URL and password')
    outer=httpx.ConnectError('do not log https://secret@host');outer.__cause__=inner
    assert v.error_kind(outer)=='local_resource_exhaustion'
    text=json.dumps(exception_details(outer))
    assert 'secret' not in text and str(resource_errno) in text


def test_dns_cause_preserved_without_message():
    inner=socket.gaierror(socket.EAI_AGAIN,'sensitive-hostname')
    outer=httpx.ConnectError('secret');outer.__cause__=inner
    detail=exception_details(outer)
    assert detail['error_chain'][-1]['errno_name']=='EAI_AGAIN'
    assert 'secret' not in json.dumps(detail) and 'sensitive' not in json.dumps(detail)


@pytest.mark.parametrize('source,expected',[
 ('https://raw.githubusercontent.com/O/R/main/a.txt','https://cdn.jsdelivr.net/gh/O/R@main/a.txt'),
 ('https://raw.githubusercontent.com/O/R/refs/heads/main/x/a.txt','https://cdn.jsdelivr.net/gh/O/R@main/x/a.txt'),
 ('https://raw.githubusercontent.com/O/R/main/a.txt?token=secret',None),
 ('https://raw.githubusercontent.com.evil/O/R/main/a.txt',None),
 ('https://u:p@raw.githubusercontent.com/O/R/main/a.txt',None),
 ('http://raw.githubusercontent.com/O/R/main/a.txt',None),
])
def test_mirror_mapping(source,expected):assert github_mirror(source)==expected


@pytest.mark.asyncio
async def test_feed_transport_mirror_retry_and_redacted_trace(monkeypatch):
    monkeypatch.setenv('EGRESS_PARALLELISM_MODE','unbounded')
    monkeypatch.delenv('EGRESS_SOURCE_PROXY_URL',raising=False)
    calls=[]
    async def handler(req):
        calls.append(req.url.host)
        if req.url.host=='raw.githubusercontent.com':
            e=httpx.ConnectError('must not show credentials',request=req)
            e.__cause__=socket.gaierror(socket.EAI_AGAIN,'sensitive-host')
            raise e
        return httpx.Response(200,text='8.8.8.8:80\n')
    class Fixture(PlainListSource):
        name='fixture';urls=[('http','https://raw.githubusercontent.com/O/R/main/a.txt')]
    async with FeedClient(transport=httpx.MockTransport(handler)) as client:
        assert client.client._transport is not None
        report={};rows=await fetch_all([Fixture(client=client)],report=report)
    assert len(rows)==1 and calls==['raw.githubusercontent.com','cdn.jsdelivr.net']
    assert not report['fixture']['fetch_failed']
    assert report['fixture']['transport_attempts'][0]['error_chain'][-1]['errno_name']=='EAI_AGAIN'
    assert 'credentials' not in json.dumps(report) and 'sensitive-host' not in json.dumps(report)


@pytest.mark.parametrize('code',[401,403,429])
@pytest.mark.asyncio
async def test_feed_denial_is_not_retried_or_mirrored(code):
    calls=[]
    async def handler(req):calls.append(req.url.host);return httpx.Response(code)
    async with FeedClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.get('https://raw.githubusercontent.com/O/R/main/a.txt')
    assert len(calls)==1


@pytest.mark.asyncio
async def test_cold_empty_feed_retried_after_ten_seconds(monkeypatch):
    from vpngate_egress import refill
    clock=[100.0];monkeypatch.setattr(refill.time,'monotonic',lambda:clock[0])
    monkeypatch.setenv('EGRESS_FEED_RETRY_SECONDS','10')
    cache=DiscoveryCache(ttl=300);calls=0
    async def fetch(report):
        nonlocal calls
        calls+=1
        if calls==1:
            report['source']={'candidates':0,'fetch_failed':True};return {}
        report['source']={'candidates':1};return {'source':[{'outbound':{}}]}
    assert (await cache.get(fetch))[0]=={}
    clock[0]=109;assert (await cache.get(fetch))[0]=={} and calls==1
    clock[0]=111;assert (await cache.get(fetch))[0] and calls==2
    assert cache.last_error==''


@pytest.mark.asyncio
async def test_partial_fetch_retried_without_waiting_300(monkeypatch):
    from vpngate_egress import refill
    clock=[100.0];monkeypatch.setattr(refill.time,'monotonic',lambda:clock[0])
    cache=DiscoveryCache(ttl=300);calls=0
    async def fetch(report):
        nonlocal calls
        calls+=1;report['ok']={'candidates':2};report['failed']={'candidates':0,'fetch_failed':True}
        return [1,2]
    await cache.get(fetch);clock[0]=111;await cache.get(fetch)
    assert calls==2 and cache.last_error=='partial_feed_refresh'


class FixtureSource:
    name='fixture';url='https://fixture.invalid/list'
    def __init__(self,rows):self.rows=rows;self.calls=0;self.last_report={}
    async def fetch(self):self.calls+=1;return self.rows


def candidate(proto='http',endpoint='8.8.8.8:80'):
    return EgressCandidate('fixture',proto,endpoint)


@pytest.mark.asyncio
async def test_per_source_snapshots_survive_restart_and_expire(monkeypatch,tmp_path):
    from vpngate_egress.sources import snapshot
    clock=[1000.0];monkeypatch.setattr(snapshot.time,'time',lambda:clock[0])
    monkeypatch.setenv('EGRESS_FEED_MAX_STALE_SECONDS','3600')
    source=FixtureSource([candidate()]);cache=SourceSnapshots(tmp_path)
    await fetch_all([source],cache_dir=tmp_path)
    saved=json.loads((tmp_path/(_identity(source)+'.json')).read_text())
    assert saved['fetched_at']==1000 and len(saved['candidates'])==1
    # Independent new object simulates controller restart while network is down.
    source=FixtureSource([]);clock[0]=1400.0;report={}
    rows=await fetch_all([source],report=report,cache_dir=tmp_path)
    assert rows==[candidate()] and report['fixture']['retained_candidates']==1
    assert report['fixture']['fetch_failed'] and source.calls==1
    assert json.loads((tmp_path/(_identity(source)+'.json')).read_text())['fetched_at']==1000
    clock[0]=4601
    assert await fetch_all([source],cache_dir=tmp_path)==[]


@pytest.mark.asyncio
async def test_healthy_source_not_refetched_during_other_sources_retries(tmp_path):
    good=FixtureSource([candidate()]);bad=FixtureSource([]);bad.name='bad'
    await fetch_all([good,bad],cache_dir=tmp_path)
    report={};await fetch_all([good,bad],cache_dir=tmp_path,report=report)
    assert good.calls==1 and bad.calls==2
    assert report['fixture']['source_cache_hit']


@pytest.mark.asyncio
async def test_partial_protocol_failure_keeps_previous_candidates(monkeypatch,tmp_path):
    from vpngate_egress.sources import snapshot
    clock=[1000.0];monkeypatch.setattr(snapshot.time,'time',lambda:clock[0])
    source=FixtureSource([candidate(),candidate('socks5','9.9.9.9:1080')])
    await fetch_all([source],cache_dir=tmp_path)
    clock[0]=1400;source.rows=[candidate()];source.last_report={'socks5':{'error_type':'ConnectError'}}
    rows=await fetch_all([source],cache_dir=tmp_path)
    assert {c.protocol for c in rows}=={'http','socks5'}


def test_changed_feed_url_does_not_load_another_snapshots(tmp_path):
    s=FixtureSource([candidate()]);cache=SourceSnapshots(tmp_path);cache.save(s,s.rows)
    s.url='https://new.invalid/feed';assert cache.load(s)==([],None)


def test_invalid_snapshot_ignored(tmp_path):
    s=FixtureSource([]);(tmp_path/(_identity(s)+'.json')).write_text('malformed')
    assert SourceSnapshots(tmp_path).load(s)==([],None)


@pytest.mark.asyncio
async def test_source_parallelism_unbounded_without_gate(unlimited):
    active=0;all_started=asyncio.Event();release=asyncio.Event()
    class Source:
        def __init__(self,i):self.name=f'source{i}'
        async def fetch(self):
            nonlocal active
            active+=1
            if active==40:all_started.set()
            await release.wait();return []
    task=asyncio.create_task(fetch_all([Source(i) for i in range(40)],concurrency=1))
    try:await asyncio.wait_for(all_started.wait(),2);assert active==40
    finally:release.set();await task


@pytest.mark.asyncio
async def test_unbounded_singbox_still_enforces_target_and_exclusive_leases(unlimited,state,monkeypatch,tmp_path):
    monkeypatch.setattr(sb,'CURSOR_PATH',tmp_path/'cursor.json')
    monkeypatch.setenv('EGRESS_CANDIDATE_WORKERS','288')
    async def discover(report):
        return {'0xradikal':[{'outbound':{'type':'vless','server':f'host{i}.invalid','server_port':443,'uuid':str(i)}} for i in range(288)]}
    active=peak=0;release=asyncio.Event()
    async def nothing(*a,**kw):pass
    async def bound(*a,**kw):return True
    async def port(*a,**kw):return False
    async def probe(url,**kw):
        nonlocal active,peak
        active+=1;peak=max(peak,active)
        if active==288:release.set()
        try:
            await asyncio.wait_for(release.wait(),3)
            n=int(url.rsplit(':',1)[1])-sb.SINGBOX_PORT_BASE
            return {'verified':True,'exit_ip':str(ipaddress.ip_address('11.1.0.1')+n),'checked_at':time.time()}
        finally:active-=1
    for name,fn in [('_discover_nodes',discover),('_port_open',port),('_verify_v4_exit',probe)]:monkeypatch.setattr(sb,name,fn)
    for name,fn in [('start',nothing),('wait_bound',bound),('stop',nothing)]:monkeypatch.setattr(sb._SingboxChild,name,fn)
    children=await sb._refresh_singbox(state,concurrency=2,timeout=4,history=CandidateHistory())
    assert peak==288 and active==0 and len(children)==126
    leases=await asyncio.gather(*(state.assign_lease(f'credential_{i}') for i in range(105)))
    assert all(leases) and len({x.worker_id for x in leases})==105 and len({x.exit_ip for x in leases})==105


def test_compose_activates_unbounded_and_removes_preflight_default():
    services=yaml.safe_load((Path(__file__).resolve().parents[1]/'docker-compose.litellm.yml').read_text())['services']
    for name in ('egress-raw-proxy-controller','egress-singbox-controller','egress-region-controller','litellm'):
        assert services[name]['environment']['EGRESS_PARALLELISM_MODE']=='${EGRESS_PARALLELISM_MODE:-unbounded}'
    assert services['egress-raw-proxy-controller']['environment']['EGRESS_RAW_TCP_PREFLIGHT'].endswith(':-false}')
    assert not services['egress-singbox-controller'].get('ports')


def test_network_diagnostic_does_not_echo_environment_secrets(monkeypatch):
    monkeypatch.setenv('HTTPS_PROXY','http://password-secret@private:80')
    monkeypatch.setenv('EGRESS_SOURCE_PROXY_URL','http://password-secret@private:80')
    result=process_resources()
    assert 'HTTPS_PROXY' in result['proxy_environment_present']
    assert 'password-secret' not in json.dumps(result) and result['feed_route']=='explicit_source_proxy'


@pytest.mark.asyncio
async def test_source_retry_after_survives_new_feed_client_in_same_process():
    calls=[]
    async def handler(req):calls.append(req.url.host);return httpx.Response(429,headers={'Retry-After':'60'})
    for _ in range(2):
        async with FeedClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.HTTPStatusError):await client.get('https://source-rate-test.invalid/feed')
    assert calls==['source-rate-test.invalid']


@pytest.mark.asyncio
async def test_verified_transport_local_exhaustion_is_inconclusive(unlimited,monkeypatch):
    async def handler(req):
        exc=httpx.ConnectError('fixture',request=req);exc.__cause__=OSError(errno.EMFILE,'secret')
        raise exc
    mock_network(monkeypatch,handler)
    result=await v.verify_public_ipv4('http://fixture:80',timeout=.2)
    assert not result['verified'] and result['worker_penalty'] is False and result['outcome']=='inconclusive'
