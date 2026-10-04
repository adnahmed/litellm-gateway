"""V5 bounded real asyncio workloads, mocked HTTP endpoints and loopback TCP."""
import asyncio
from contextlib import asynccontextmanager
import ipaddress
import json
from pathlib import Path
import ssl
import time
import httpx
import pytest
import yaml
from vpngate_egress import parallelism as p, raw_runtime as raw, verification as v, singbox_controller as sb
from vpngate_egress.sources import fetch_all
from vpngate_egress.candidate_history import CandidateHistory
from warp_egress import regions
from test_egress_v4_regressions import mock_network, state


@pytest.mark.parametrize('concurrency',[16,48,96])
@pytest.mark.asyncio
async def test_bounded_workload_hits_but_never_exceeds_limit(concurrency):
    active=peak=0
    async def work(i):
        nonlocal active,peak
        active+=1;peak=max(active,peak)
        try:await asyncio.sleep(.002);return i*2
        finally:active-=1
    result=await p.bounded_map(work,range(concurrency*3),concurrency)
    assert peak==concurrency and active==0 and result==[i*2 for i in range(concurrency*3)]


@pytest.mark.parametrize('external_cancel',[True,False])
@pytest.mark.asyncio
async def test_cancellation_and_exception_drain_entire_worker_group(external_cancel):
    active=0;started=asyncio.Event()
    async def work(i):
        nonlocal active
        active+=1
        try:
            if i==0:started.set();await asyncio.sleep(.01);raise ValueError('fixture')
            await asyncio.sleep(10)
        finally:active-=1
    task=asyncio.create_task(p.bounded_map(work,range(1000),48))
    await started.wait()
    if external_cancel:task.cancel()
    with pytest.raises(asyncio.CancelledError if external_cancel else ValueError):await task
    assert active==0


@pytest.mark.asyncio
async def test_http_cap_and_maintenance_lane_are_independent(monkeypatch):
    monkeypatch.setenv('EGRESS_DISCOVERY_HTTP_CONCURRENCY','2')
    monkeypatch.setenv('EGRESS_MAINTENANCE_HTTP_CONCURRENCY','2')
    p._POOLS.pop(asyncio.get_running_loop(),None)
    gate=asyncio.Event();occupied=0;full=asyncio.Event()
    async def use(_):
        nonlocal occupied
        async with p.request_slot():
            occupied+=1
            if occupied==2:full.set()
            await gate.wait()
    task=asyncio.create_task(p.bounded_map(use,range(20),20))
    await full.wait()
    with p.probe_lane('maintenance'):
        async with asyncio.timeout(.2):
            async with p.request_slot():pass
    stats=p.parallelism_status()
    assert stats['discovery']['active']==2 and stats['discovery']['peak']==2
    assert stats['maintenance']['requests']==1
    gate.set();await task
    assert all(row['active']==0 for row in p.parallelism_status().values())


@pytest.mark.asyncio
async def test_source_download_parallelism_is_bounded(monkeypatch):
    monkeypatch.setenv('EGRESS_SOURCE_CONCURRENCY','16')
    active=peak=0
    class Source:
        def __init__(self,i):self.name=str(i)
        async def fetch(self):
            nonlocal active,peak
            active+=1;peak=max(active,peak)
            try:await asyncio.sleep(.005);return []
            finally:active-=1
    await fetch_all([Source(i) for i in range(40)])
    assert peak==16 and active==0


@pytest.mark.asyncio
async def test_tcp_refusal_avoids_all_reflector_work(monkeypatch):
    monkeypatch.setenv("EGRESS_RAW_TCP_PREFLIGHT", "true")
    async def refused(*a,**kw):raise ConnectionRefusedError()
    async def should_not_probe(*a,**kw):pytest.fail('TCP refusal must not fan out')
    monkeypatch.setattr(asyncio,'open_connection',refused)
    monkeypatch.setattr(raw,'verify_public_ipv4',should_not_probe)
    result=await raw.probe_discovery('http://8.8.8.8:80',timeout=1)
    assert result['reflector_attempts']==0 and result['worker_penalty']


@pytest.mark.asyncio
async def test_tcp_timeout_is_inconclusive_not_banned(monkeypatch):
    monkeypatch.setenv("EGRESS_RAW_TCP_PREFLIGHT", "true")
    async def slow(*a,**kw):await asyncio.sleep(10)
    monkeypatch.setattr(asyncio,'open_connection',slow)
    monkeypatch.setenv('EGRESS_RAW_TCP_TIMEOUT','.1')
    result=await raw.probe_discovery('http://8.8.8.8:80',timeout=1)
    assert result['reflector_attempts']==0 and result['worker_penalty'] is False
    assert result['outcome']=='inconclusive' and not result['verified']


@pytest.mark.asyncio
async def test_loopback_preflight_closes_connection_and_requires_quorum(monkeypatch):
    monkeypatch.setenv("EGRESS_RAW_TCP_PREFLIGHT", "true")
    finished=asyncio.Event()
    async def serve(reader,writer):
        await reader.read();writer.close();await writer.wait_closed();finished.set()
    server=await asyncio.start_server(serve,'127.0.0.1',0)
    calls=[]
    async def verify(url,**kw):
        calls.append((url,kw));return {'verified':False,'worker_penalty':False,'reflector_votes':{'8.8.8.8':1}}
    monkeypatch.setattr(raw,'verify_public_ipv4',verify)
    async with server:
        port=server.sockets[0].getsockname()[1]
        result=await raw.probe_discovery(f'http://127.0.0.1:{port}',timeout=1)
        await asyncio.wait_for(finished.wait(),1)
    assert result['tcp_preflight']=='connected' and not result['verified'] and len(calls)==1


@pytest.mark.asyncio
async def test_tcp_preflight_can_be_disabled(monkeypatch):
    monkeypatch.setenv('EGRESS_RAW_TCP_PREFLIGHT','false')
    async def verify(*a,**kw):return {'test':True}
    monkeypatch.setattr(raw,'verify_public_ipv4',verify)
    assert await raw.probe_discovery('http://8.8.8.8:80',timeout=1)=={'test':True}


@pytest.mark.asyncio
async def test_proxy_reflector_fanout_is_at_most_three(monkeypatch):
    active=peak=0
    async def handler(req):
        nonlocal active,peak
        active+=1;peak=max(peak,active)
        try:await asyncio.sleep(.03);return httpx.Response(503)
        finally:active-=1
    mock_network(monkeypatch,handler)
    result=await v.verify_public_ipv4('http://proxy.invalid:80',timeout=.3)
    assert peak==3 and active==0 and result['reflector_attempts']==5
    assert not result['worker_penalty']


@pytest.mark.asyncio
async def test_oversized_reflector_body_is_not_an_exit(monkeypatch):
    mock_network(monkeypatch,lambda req:httpx.Response(200,text='8.8.8.8'+' '*300))
    result=await v.verify_public_ipv4('http://proxy.invalid:80',timeout=.3)
    assert not result['verified'] and result['error_counts']['body_too_large']==5


@pytest.mark.asyncio
async def test_local_http_queue_expiry_cannot_quarantine_proxy(monkeypatch):
    monkeypatch.setenv('EGRESS_DISCOVERY_HTTP_CONCURRENCY','2');p._POOLS.pop(asyncio.get_running_loop(),None)
    @asynccontextmanager
    async def occupied():
        await asyncio.sleep(10);yield
    monkeypatch.setattr(v,'request_slot',occupied)
    mock_network(monkeypatch,lambda req:pytest.fail('must not reach network'))
    result=await v.verify_public_ipv4('http://proxy.invalid:80',timeout=.025)
    assert not result['worker_penalty'] and set(result['reflector_errors'].values())=={'local_budget_wait'}


def country_mock(monkeypatch,handler):
    cls=httpx.AsyncClient
    def client(**kw):
        kw.pop('proxy');return cls(**kw,transport=httpx.MockTransport(handler))
    monkeypatch.setattr(regions.httpx,'AsyncClient',client)


@pytest.mark.parametrize('strict',[False,True])
@pytest.mark.asyncio
async def test_country_early_quorum_and_optional_strict_veto(monkeypatch,strict):
    monkeypatch.setenv('GEMINI_EGRESS_EARLY_QUORUM','false' if strict else 'true')
    cancelled=[]
    async def handler(req):
        if req.url.host=='api.myip.com':
            try:await asyncio.sleep(.05)
            except asyncio.CancelledError:cancelled.append(True);raise
            return httpx.Response(200,json={'ip':'8.8.8.8','cc':'GB'})
        return httpx.Response(200,json={'ip':'8.8.8.8','country_iso':'US','country_code':'US'})
    country_mock(monkeypatch,handler)
    result=await regions.probe_country('http://fixture:80','8.8.8.8',timeout=.5)
    if strict:
        assert result['error']=='conflicting_exit_evidence' and not cancelled
    else:
        assert result['country_code']=='US' and result['early_quorum'] and cancelled==[True]
        assert result['pending_requests_cancelled']==1


@pytest.mark.parametrize('mismatch',[True,False])
@pytest.mark.asyncio
async def test_observed_country_or_ip_conflict_always_vetoes(monkeypatch,mismatch):
    async def handler(req):
        if req.url.host=='api.myip.com':
            return httpx.Response(200,json={'ip':'9.9.9.9' if mismatch else '8.8.8.8','cc':'GB'})
        return httpx.Response(200,json={'ip':'8.8.8.8','country_iso':'US','country_code':'US'})
    country_mock(monkeypatch,handler)
    result=await regions.probe_country('http://fixture:80','8.8.8.8',timeout=.5)
    assert result['error']=='conflicting_exit_evidence' and result['country_verified_at']==0


@pytest.mark.asyncio
async def test_high_concurrency_singbox_keeps_credential_pool_cap(state,monkeypatch,tmp_path):
    monkeypatch.setattr(sb,'CURSOR_PATH',tmp_path/'cursor.json')
    monkeypatch.setenv('EGRESS_CANDIDATE_WORKERS','350')
    async def discover(report):
        return {'0xradikal':[{'outbound':{'type':'vless','server':f'host{i}.invalid','server_port':443,'uuid':str(i)}} for i in range(350)]}
    active=peak=0
    async def start(self):pass
    async def bound(self):return True
    async def stop(self):pass
    async def port(port):return False
    async def probe(url,**kw):
        nonlocal active,peak
        active+=1;peak=max(peak,active)
        try:
            await asyncio.sleep(.002)
            n=int(url.rsplit(':',1)[1])-sb.SINGBOX_PORT_BASE
            return {'verified':True,'exit_ip':str(ipaddress.ip_address('11.1.0.1')+n),'checked_at':time.time()}
        finally:active-=1
    for name,fn in [('_discover_nodes',discover),('_port_open',port),('_verify_v4_exit',probe)]:monkeypatch.setattr(sb,name,fn)
    for name,fn in [('start',start),('wait_bound',bound),('stop',stop)]:monkeypatch.setattr(sb._SingboxChild,name,fn)
    children=await sb._refresh_singbox(state,concurrency=48,timeout=1,history=CandidateHistory())
    assert len(children)==126 and peak==48 and active==0
    leases=await asyncio.gather(*(state.assign_lease(f'credential_{i}') for i in range(105)))
    assert all(leases) and len({x.worker_id for x in leases})==105


def test_compose_wires_new_defaults_no_host_proxy_port():
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'docker-compose.litellm.yml').read_text())['services']
    a=cfg['egress-raw-proxy-controller']['environment'];b=cfg['egress-singbox-controller']['environment'];g=cfg['egress-region-controller']['environment']
    assert a['EGRESS_PROBE_CONCURRENCY'].endswith(':-96}')
    assert b['EGRESS_SINGBOX_SPAWN_CONCURRENCY'].endswith(':-48}')
    assert g['GEMINI_EGRESS_GEO_CONCURRENCY'].endswith(':-16}')
    for name in ('egress-raw-proxy-controller','egress-singbox-controller','egress-region-controller'):
        assert not cfg[name].get('ports')
    assert not any(name.startswith(('warp-','wow-')) for name in cfg)


def test_summary_has_no_samples_or_probe_side_effects():
    import importlib.util
    path=Path(__file__).resolve().parents[1]/'scripts/diagnose_egress.py'
    spec=importlib.util.spec_from_file_location('v5diag',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    raw={'capacity':{'fresh_verified_unique_exits':55},'sample_workers':[{'proxy':'secret'}],
         'controllers':{'raw_proxy':{'candidate_concurrency':96,'current_pass_completed':5,'source_scheduler':{'secret':'omitted'}}}}
    out=mod.compact_report(raw)
    assert out['controllers']['raw_proxy']['candidate_concurrency']==96
    assert 'secret' not in json.dumps(out) and out['capacity']==raw['capacity']
