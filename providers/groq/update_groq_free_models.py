#!/usr/bin/env python3
"""Refresh Groq Free-plan models + quotas for LiteLLM.

Sources, strongest first:
  * Signed-in Console limits (optional Playwright): exact org/project values
  * One real inference response (optional): exact RPD/TPM remaining/reset headers
  * Official public Free Plan table: RPM/RPD/TPM/TPD/ASH/ASD
  * GET https://api.groq.com/openai/v1/models: live model metadata

On every live refresh the free catalog is recomputed as (Free Plan table) ∩
(/models): newly-listed table models are added automatically, models that leave
the table stop being free (kept in inventory only when /models still serves
them), and table-only models are never retained as a static list.

The optional --probe-headers MODEL consumes one real chat request. It is never
run by default. Its x-ratelimit-* headers update only the RPD/TPM remaining +
reset observations (observed_account_headers); documented hard limits stay in
free_plan_limits and are never overwritten by live headers. Groq documents RPD
as a daily limit but does not document a fixed midnight/reset timezone, so this
script stores the dynamic reset header instead of inventing one.
"""
from __future__ import annotations
import argparse, datetime as dt, json, os, re, sys, urllib.error, urllib.parse, urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE=Path(__file__).resolve().parent
DEFAULT_JSON=HERE/'groq_free_models.json'
API_BASE='https://api.groq.com/openai/v1'
MODELS_URL=f'{API_BASE}/models'; CHAT_URL=f'{API_BASE}/chat/completions'
RATE_URL='https://console.groq.com/docs/rate-limits'
MODELS_DOCS='https://console.groq.com/docs/models'
TOOLS_URL='https://console.groq.com/docs/tool-use/overview'
ORG_LIMITS='https://console.groq.com/settings/limits'
PROJECT_LIMITS='https://console.groq.com/settings/project/limits'
PROFILE=HERE/'.groq-console-playwright-profile'
RATE_FIELDS=('rpm','rpd','tpm','tpd','ash','asd','itpm','otpm')

now = fs.now_utc
load = fs.load_json
save = fs.save_json
q = parse.parse_num
walk = parse.walk

class Tables(HTMLParser):
    def __init__(self): super().__init__(convert_charrefs=True); self.tables=[]; self.t=self.r=self.c=None
    def handle_starttag(self,tag,attrs):
        if tag=='table': self.t=[]
        elif tag=='tr' and self.t is not None: self.r=[]
        elif tag in ('th','td') and self.r is not None: self.c=[]
        elif tag=='br' and self.c is not None: self.c.append(' ')
    def handle_data(self,d):
        if self.c is not None: self.c.append(d)
    def handle_endtag(self,tag):
        if tag in ('th','td') and self.c is not None and self.r is not None:
            self.r.append(re.sub(r'\s+',' ',''.join(self.c)).strip()); self.c=None
        elif tag=='tr' and self.r is not None and self.t is not None:
            if self.r: self.t.append(self.r)
            self.r=None
        elif tag=='table' and self.t is not None:
            if self.t: self.tables.append(self.t)
            self.t=None

def public_limits(raw):
    html=http.http_text(RATE_URL)
    raw['rate_limits_page']={'url':RATE_URL,'fetched_at':now(),'body':html}
    p=Tables(); p.feed(html); candidates=[]
    need={'model id','rpm','rpd','tpm','tpd','ash','asd'}
    for t in p.tables:
        if not t: continue
        h=[re.sub(r'\s+',' ',x).strip().lower() for x in t[0]]
        if need.issubset(set(h)): candidates.append((t,h,'headers'))
    if not candidates:
        cols=['model id','rpm','rpd','tpm','tpd','ash','asd']
        def numish(cell):
            s=cell.strip()
            if s in ('-','—','–','n/a','N/A'): return True
            return q(cell) is not None
        for t in p.tables:
            rows=[r for r in t if len(r)>=7 and r[0].strip()]
            if not rows: continue
            if rows[0][0].strip().lower() in need: continue
            body=[r for r in rows if not all(c.strip() in ('-','—','–','n/a','N/A') for c in r[1:])]
            if not body: continue
            ranked=[len(r) for r in body]
            valid=[r for r in body if all(numish(c) for c in r[1:7])]
            if len(valid) >= max(1, len(body)*3//4):
                candidates.append((body,cols,'positional'))
    if not candidates: raise RuntimeError('Groq Free Plan rate table not found; docs markup changed')
    t,h,mode=max(candidates,key=lambda x:len(x[0])); idx={x:h.index(x) for x in need}
    out=[]
    data_rows = t[1:] if mode=='headers' else t
    for row in data_rows:
        if len(row)<=idx['model id']: continue
        mid=row[idx['model id']].strip()
        if not mid: continue
        r={'model_id':mid,'plan':'free','source':RATE_URL,'header_mode':mode}
        for f in ('rpm','rpd','tpm','tpd','ash','asd'):
            r[f]=q(row[idx[f]]) if idx[f]<len(row) else None
        out.append(r)
    return out

def live_models(key, raw=None):
    d=http.http_json(MODELS_URL, api_key=key)
    if raw is not None:
        raw['models']={'url':MODELS_URL,'fetched_at':now(),'body':d}
    a=d.get('data') if isinstance(d,dict) else None
    if not isinstance(a,list): raise RuntimeError('Unexpected /models response')
    return [x for x in a if isinstance(x,dict) and x.get('id')]

def detail(mid,key): return http.http_json(f"{MODELS_URL}/{urllib.parse.quote(mid,safe='')}", api_key=key)
def route(mid):
    x=mid.lower()
    if 'whisper' in x: return 'audio_transcription'
    if 'orpheus' in x: return 'text_to_speech'
    if 'prompt-guard' in x or 'safeguard' in x: return 'safety_chat'
    if x.startswith('groq/compound'): return 'compound_chat'
    return 'chat_completion'

def caps(mid):
    r={'chat':route(mid) in ('chat_completion','safety_chat','compound_chat'),'streaming':route(mid) in ('chat_completion','safety_chat','compound_chat'),'tool_use':None,'parallel_tool_use':None,'json_mode':None,'built_in_tools':False,'reasoning':None,'audio_transcription':route(mid)=='audio_transcription','text_to_speech':route(mid)=='text_to_speech'}
    x=mid.lower()
    if x in ('openai/gpt-oss-20b','openai/gpt-oss-120b'): r.update(tool_use=True,parallel_tool_use=False,json_mode=True,built_in_tools=True,reasoning=True)
    elif x=='openai/gpt-oss-safeguard-20b': r.update(tool_use=True,parallel_tool_use=False,json_mode=True,reasoning=True)
    elif x=='qwen/qwen3.6-27b': r.update(tool_use=True,parallel_tool_use=True,json_mode=True,reasoning=True)
    elif x=='qwen/qwen3.8-27b': r.update(tool_use=True,parallel_tool_use=False,json_mode=True,reasoning=True)
    elif x in ('groq/compound','groq/compound-mini'): r.update(tool_use=False,json_mode=True,built_in_tools=True)
    return r

# Groq structured output: three levels per model.
# json_object = documented for all chat models
# json_schema = best_effort (Groq tries but does not strictly enforce server-side)
# forced_tool = used when json_schema not available
# Only model-specific controls/capabilities documented by Groq are asserted.

def route_contract_groq(mid):
    c = caps(mid)
    has_json_mode = c.get('json_mode') is True
    has_tools = c.get('tool_use') is True
    has_reasoning = c.get('reasoning') is True
    gpt_oss = mid.lower() in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
    qwen_toggle = mid.lower() == "qwen/qwen3.6-27b"
    return route_contract(
        protocol="openai_chat",
        json_object=capability("documented", wire="response_format.json_object", enforcement="json_syntax",
                               source="https://console.groq.com/docs/openai") if has_json_mode else capability("unsupported"),
        # JSON mode is NOT evidence of JSON Schema support. Unknown models need a probe.
        json_schema=capability("documented", wire="response_format.json_schema", enforcement="strict",
                               source="https://console.groq.com/docs/structured-outputs") if gpt_oss else capability("unknown"),
        forced_tool_schema=capability("documented", wire="openai_tools", enforcement="best_effort",
                                      source="https://console.groq.com/docs/tool-use/overview") if has_tools else capability("unsupported"),
        tools=capability("documented", source="https://console.groq.com/docs/tool-use/overview") if has_tools else capability("unsupported"),
        reasoning={
            "supported": has_reasoning,
            "default": "medium" if gpt_oss else ("default" if qwen_toggle else ("unknown" if has_reasoning else "none")),
            "minimum": "low" if gpt_oss else ("none" if qwen_toggle or not has_reasoning else "unknown"),
            "can_disable": qwen_toggle,
            "disable_wire": "reasoning_effort=none" if qwen_toggle else None,
            "format_supported": False if gpt_oss else None,
            "source": "https://console.groq.com/docs/reasoning",
            "response_fields": ["reasoning", "reasoning_content"] if has_reasoning else [],
            "shares_completion_budget": True,
        },
    )

def normalize(m,lim=None):
    mid=str(m['id']); rate={f:None for f in RATE_FIELDS}; rate.update(source=None,scope='organization_base_plan')
    if lim:
        for f in ('rpm','rpd','tpm','tpd','ash','asd'): rate[f]=lim.get(f)
        rate['source']=RATE_URL
    der={}
    if rate['rpd'] is not None: der['max_requests_per_30d_if_daily_quota_fully_used']=int(rate['rpd']*30)
    if rate['tpd'] is not None: der['max_tokens_per_30d_if_daily_quota_fully_used']=int(rate['tpd']*30)
    if rate['asd'] is not None:
        der['max_audio_hours_per_day']=round(rate['asd']/3600,4); der['max_audio_hours_per_30d_if_daily_quota_fully_used']=round(rate['asd']*30/3600,4)
    return {'id':mid,'object':m.get('object'),'created':m.get('created'),'owned_by':m.get('owned_by'),'active':m.get('active'),'context_window_tokens':m.get('context_window'),'max_completion_tokens':m.get('max_completion_tokens'),'public_apps':m.get('public_apps'),'route_type':route(mid),'capabilities':caps(mid),'route_contract':route_contract_groq(mid),'free_plan_documented':lim is not None,'free_plan_limits':rate,'derived_capacity':der,'reset_semantics':{'rpd':{'window':'day' if rate['rpd'] is not None else None,'fixed_reset_clock':None,'fixed_reset_timezone':None,'runtime_reset_header':'x-ratelimit-reset-requests' if rate['rpd'] is not None else None},'tpd':{'window':'day' if rate['tpd'] is not None else None,'fixed_reset_clock':None,'fixed_reset_timezone':None},'ash':{'window':'hour' if rate['ash'] is not None else None},'asd':{'window':'day' if rate['asd'] is not None else None}},'observed_account_headers':None,'console_exact_limits':None,'litellm':{'provider':'groq','model':f'groq/{mid}','api_key_env':'GROQ_API_KEY'},'sources':{'models_api':MODELS_URL,'rate_limits':RATE_URL if lim else None,'tool_use':TOOLS_URL}}

def dur(s):
    if not isinstance(s,str): return None
    m=re.fullmatch(r'(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?',s.strip().lower())
    if not m or not any(m.groups()): return None
    h,mi,se=m.groups(); return float(h or 0)*3600+float(mi or 0)*60+float(se or 0)

def probe(mid,key):
    body=json.dumps({'model':mid,'messages':[{'role':'user','content':'Hi'}],'max_completion_tokens':1,'temperature':0}).encode()
    raw,h=http.http_request(CHAT_URL, api_key=key, method='POST', body=body); json.loads(raw.decode())
    names=('x-ratelimit-limit-requests','x-ratelimit-remaining-requests','x-ratelimit-reset-requests','x-ratelimit-limit-tokens','x-ratelimit-remaining-tokens','x-ratelimit-reset-tokens','retry-after')
    hh={n:h[n] for n in names if n in h}; n=dt.datetime.now(dt.timezone.utc); rr=dur(hh.get('x-ratelimit-reset-requests')); rt=dur(hh.get('x-ratelimit-reset-tokens'))
    def i(nm):
        try:return int(hh[nm])
        except:return None
    return {'model_id':mid,'observed_at':n.replace(microsecond=0).isoformat(),'consumed_one_inference_request':True,'headers':hh,'interpreted':{'rpd_limit':i('x-ratelimit-limit-requests'),'rpd_remaining_after_probe':i('x-ratelimit-remaining-requests'),'rpd_reset_after_seconds':rr,'rpd_reset_estimated_at':(n+dt.timedelta(seconds=rr)).replace(microsecond=0).isoformat() if rr is not None else None,'tpm_limit':i('x-ratelimit-limit-tokens'),'tpm_remaining_after_probe':i('x-ratelimit-remaining-tokens'),'tpm_reset_after_seconds':rt,'tpm_reset_estimated_at':(n+dt.timedelta(seconds=rt)).replace(microsecond=0).isoformat() if rt is not None else None},'source':'groq_inference_response_headers'}

def extract_console(o,source):
    aliases={'rpm':('rpm','requests_per_minute','requestsPerMinute'),'rpd':('rpd','requests_per_day','requestsPerDay'),'tpm':('tpm','tokens_per_minute','tokensPerMinute'),'tpd':('tpd','tokens_per_day','tokensPerDay'),'ash':('ash','audio_seconds_per_hour','audioSecondsPerHour'),'asd':('asd','audio_seconds_per_day','audioSecondsPerDay'),'itpm':('itpm','input_tokens_per_minute','inputTokensPerMinute'),'otpm':('otpm','output_tokens_per_minute','outputTokensPerMinute')}
    found={}
    for d in walk(o):
        if not isinstance(d,dict): continue
        mid=next((d[k] for k in ('model','model_id','modelId','id') if isinstance(d.get(k),str)),None)
        if not mid: continue
        r={'model_id':mid,'source':source}; hit=False
        for f,ks in aliases.items():
            v=next((d[k] for k in ks if k in d),None); v=q(v)
            if v is not None: r[f]=v; hit=True
        if hit: found[mid]=r
    return list(found.values())

def scrape_console(profile,headed,project,dump_network=None):
    try: from playwright.sync_api import sync_playwright
    except ImportError as e: raise RuntimeError('Install Playwright: pip install playwright && playwright install chromium') from e
    profile.mkdir(parents=True,exist_ok=True); url=PROJECT_LIMITS if project else ORG_LIMITS; captures=[]
    with sync_playwright() as p:
        c=p.chromium.launch_persistent_context(user_data_dir=str(profile),headless=not headed,viewport={'width':1440,'height':1100}); page=c.pages[0] if c.pages else c.new_page()
        def onresp(resp):
            try:
                if 'json' not in (resp.headers.get('content-type') or '').lower(): return
                payload=resp.json(); rows=extract_console(payload,f'groq_console_network:{resp.url}')
                if rows: captures.append({'url':resp.url,'limits':rows,'payload':payload if dump_network else None})
            except: pass
        page.on('response',onresp); page.goto(url,wait_until='domcontentloaded',timeout=90000)
        if 'login' in page.url.lower() or 'auth' in page.url.lower():
            if not headed: c.close(); raise RuntimeError('Login required; rerun once with --headed')
            page.wait_for_url(re.compile(r'https://console\.groq\.com/.*'),timeout=300000)
        try: page.wait_for_load_state('networkidle',timeout=90000)
        except: pass
        page.wait_for_timeout(2000); merged={}
        for x in captures:
            for r in x['limits']: merged[r['model_id']]=r
        if dump_network: dump_network.write_text(json.dumps(captures,indent=2,ensure_ascii=False))
        meta={'source':url,'scope':'project' if project else 'organization','captured_json_responses_with_limits':len(captures),'parsed_models':len(merged),'scraped_at':now()}; c.close()
    return list(merged.values()),meta

def effective(r):
    x=dict(r.get('free_plan_limits') or {}); c=r.get('console_exact_limits') or {}
    for f in RATE_FIELDS:
        if c.get(f) is not None: x[f]=c[f]
    return x

def yaml(data):
    lines=['model_list:']
    for r in data.get('models',[]):
        if not r.get('free_plan_documented') or r.get('active') is False or r.get('route_type') not in ('chat_completion','safety_chat','compound_chat'): continue
        mid=r['id']; e=effective(r); lines += [f'  - model_name: {json.dumps(mid)}','    litellm_params:',f'      model: {json.dumps("groq/"+mid)}','      api_key: os.environ/GROQ_API_KEY']
        if e.get('rpm') is not None: lines.append(f"      rpm: {int(e['rpm'])}")
        if e.get('tpm') is not None: lines.append(f"      tpm: {int(e['tpm'])}")
        if e.get('rpd') is not None: lines.append(f"    # Groq RPD: {int(e['rpd'])}; fixed reset timezone not publicly documented")
        if e.get('tpd') is not None: lines.append(f"    # Groq TPD: {int(e['tpd'])}")
        lines.append('')
    return '\n'.join(lines).rstrip()+'\n'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--json',type=Path,default=DEFAULT_JSON); p.add_argument('--no-model-refresh',action='store_true'); p.add_argument('--refresh-model-details',action='store_true'); p.add_argument('--no-public-limits-refresh',action='store_true'); p.add_argument('--scrape-console-limits',action='store_true'); p.add_argument('--project-limits',action='store_true'); p.add_argument('--headed',action='store_true'); p.add_argument('--profile-dir',type=Path,default=PROFILE); p.add_argument('--dump-console-network',type=Path); p.add_argument('--probe-headers',metavar='MODEL_ID'); p.add_argument('--print-litellm',action='store_true'); p.add_argument('--write-litellm',type=Path); a=p.parse_args()
    prev=load(a.json); key=os.getenv('GROQ_API_KEY')
    raw_source_responses=dict(prev.get('raw_source_responses') or {})
    if not a.no_model_refresh and not key: raise SystemExit('GROQ_API_KEY required unless --no-model-refresh')
    pubs=prev.get('public_free_plan_limits',[]) if a.no_public_limits_refresh else public_limits(raw_source_responses); by={x['model_id']:x for x in pubs}; records={}; errors={}
    if a.no_model_refresh:
        records={x['id']:x for x in prev.get('models',[]) if isinstance(x,dict) and x.get('id')}
        for mid, record in records.items():
            record.setdefault('route_contract', {})['reasoning'] = route_contract_groq(mid)['reasoning']
    else:
        for m in live_models(key,raw_source_responses):
            mid=str(m['id']); mm=dict(m)
            if a.refresh_model_details:
                try:mm.update(detail(mid,key))
                except Exception as e:errors[mid]=str(e)
            records[mid]=normalize(mm,by.get(mid)); records[mid]['available_to_current_key']=True
        old={x.get('id'):x for x in prev.get('models',[]) if isinstance(x,dict)}
        for mid,r in records.items():
            if mid in old:
                for k in ('observed_account_headers','console_exact_limits','user_notes'):
                    if old[mid].get(k) is not None:r[k]=old[mid][k]
    meta=None; unmatched=[]
    if a.scrape_console_limits:
        rows,meta=scrape_console(a.profile_dir,a.headed,a.project_limits,a.dump_console_network)
        for x in rows:
            mid=x['model_id']
            if mid not in records: unmatched.append(x); continue
            records[mid]['console_exact_limits']={**{f:x.get(f) for f in RATE_FIELDS if f in x},'scope':'project' if a.project_limits else 'organization','source':x.get('source'),'observed_at':now()}
    snap=None
    if a.probe_headers:
        if not key: raise SystemExit('--probe-headers requires GROQ_API_KEY')
        if a.probe_headers not in records: raise SystemExit('probe model not in inventory')
        if records[a.probe_headers].get('route_type') not in ('chat_completion','safety_chat','compound_chat'): raise SystemExit('probe supports chat-compatible models only')
        snap=probe(a.probe_headers,key); records[a.probe_headers]['observed_account_headers']=snap
    prev_ids={x.get('id') for x in prev.get('models',[]) if isinstance(x,dict)}; cur=set(records)
    data={'schema_version':'1.0','verified_on':dt.datetime.now(dt.timezone.utc).date().isoformat(),'last_refresh_utc':now(),'purpose':'Groq Free-plan model inventory and hard quota metadata for LiteLLM routing','provider':{'name':'GroqCloud','api_base':API_BASE,'models_url':MODELS_URL,'rate_limits_url':RATE_URL,'models_docs_url':MODELS_DOCS,'organization_limits_url':ORG_LIMITS,'project_limits_url':PROJECT_LIMITS,'api_key_env':'GROQ_API_KEY','litellm_provider_prefix':'groq/','free_plan':{'billing':'fee-free within Free-plan usage/rate limits','monthly_credit_usd':None,'capacity_model':'hard RPM/RPD/TPM/TPD and audio quotas'}},'quota_semantics':{'scope':'public limits are organization-level base limits; projects may set lower limits','cached_tokens_count_toward_rate_limits':False,'windows':{'rpm':'minute','rpd':'day','tpm':'minute','tpd':'day','ash':'hour','asd':'day','itpm':'minute','otpm':'minute'},'daily_reset':{'fixed_clock':None,'timezone':None,'status':'not specified in public docs','runtime_source':'x-ratelimit-reset-requests'},'response_header_semantics':{'x-ratelimit-limit-requests':'RPD limit','x-ratelimit-remaining-requests':'RPD remaining','x-ratelimit-reset-requests':'RPD reset countdown','x-ratelimit-limit-tokens':'TPM limit','x-ratelimit-remaining-tokens':'TPM remaining','x-ratelimit-reset-tokens':'TPM reset countdown'}},'source_priority':['Signed-in Groq Console exact org/project limits','Observed inference response headers for RPD/TPM/reset','Official public Free Plan table','Authenticated /openai/v1/models'],'public_free_plan_limits':pubs,'console_limits_snapshot':meta,'probe_snapshot':snap,'raw_source_responses':raw_source_responses,'diagnostics':{'model_detail_errors':errors,'unmatched_console_limit_rows':unmatched,'removed_since_previous_refresh':sorted(x for x in prev_ids if x and x not in cur)},'counts':{'all_records':len(records),'public_free_plan_models':len(pubs),'free_plan_models_present_in_current_inventory':sum(1 for r in records.values() if r.get('free_plan_documented') and r.get('available_to_current_key') is not False),'chat_routable_free_models':sum(1 for r in records.values() if r.get('free_plan_documented') and r.get('available_to_current_key') is not False and r.get('route_type') in ('chat_completion','safety_chat','compound_chat'))},'models':[records[k] for k in sorted(records)]}
    data['limit_semantics']={
        'throughput':{'rpm':'per_model_in_free_plan_limits','rps':None,'tpm':'per_model_in_free_plan_limits'},
        'hard_usage_windows':{'rpd':'per_model_in_free_plan_limits','requests_per_month':None,'reset':{'type':'daily','timezone':None,'next_reset_at':None,'rule':'RPD/TPD are daily windows; fixed reset clock is NOT publicly documented — read the live x-ratelimit-reset-requests/-tokens headers from an inference response instead of assuming midnight.'}},
        'credit_allowance':{'usd':None,'window':None,'reset_policy':'No monthly dollar credit pool; Groq Free is hard RPM/RPD/TPM/TPD rates plus ASH/ASD audio quotas, counted per organization.'},
        'capacity_estimates':None,
        'notes':['Derivation avoids dollar estimates: per-model derived_capacity uses RPD/TPD/ASD directly (max requests/tokens/audio-hours per 30d).','Per-model reset_semantics + provider quota_semantics.response_header_semantics document the x-ratelimit-* contract.','Whisper models use audio quotas (ASH/ASD) instead of TPM/TPD.'],
    }
    save(a.json,data); print(f'Updated: {a.json}\nPublic Free-plan models: {len(pubs)}\nRecords: {len(records)}')
    y=yaml(data)
    if a.write_litellm:a.write_litellm.write_text(y); print(f'Wrote: {a.write_litellm}')
    if a.print_litellm:print('\n'+y,end='')
    return 0
if __name__=='__main__': raise SystemExit(main())
