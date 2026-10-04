#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime as dt, json, math, os, re, sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402
from common.probe import probe_headers  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / 'sensenova_token_plan_models.json'
REGIONS = {
  'global': {'api_base':'https://token.sensenova.ai/v1','plan_url':'https://www.sensenova.ai/token-plan','platform_url':'https://platform.sensenova.ai'},
  'cn': {'api_base':'https://token.sensenova.cn/v1','plan_url':'https://www.sensenova.cn/token-plan','platform_url':'https://platform.sensenova.cn'},
}

def extract_models(payload):
    if isinstance(payload,dict) and isinstance(payload.get('data'),list): return [x for x in payload['data'] if isinstance(x,dict) and x.get('id')]
    if isinstance(payload,list): return [x for x in payload if isinstance(x,dict) and x.get('id')]
    raise RuntimeError('Unexpected SenseNova /models response; expected data[].')

def fetch_models(base,key,raw=None):
    url=base.rstrip('/')+'/models'; payload=http.http_json(url,api_key=key)
    if raw is not None: raw['models']={'url':url,'fetched_at':fs.now_utc(),'body':payload}
    return extract_models(payload)

# walk / numeric are provided by common.parse; aliased here for brevity.
walk = parse.walk
numeric = parse.parse_num

def find_num(obj,names):
    names={x.lower() for x in names}
    for node in walk(obj):
        if isinstance(node,dict):
            for k,v in node.items():
                if str(k).lower() in names:
                    n=numeric(v)
                    if n is not None:return n
    return None

def exact_quota(model):
    aliases={
      'rpm':('rpm','requests_per_minute','requestsPerMinute'), 'rph':('rph','requests_per_hour','requestsPerHour'),
      'rpd':('rpd','requests_per_day','requestsPerDay'), 'tpm':('tpm','tokens_per_minute','tokensPerMinute'),
      'tpd':('tpd','tokens_per_day','tokensPerDay'), 'calls_per_5_hours':('calls_per_5_hours','callsPer5Hours','requests_per_5_hours','requestsPer5Hours','quota_5h'),
      'points_per_5_hours':('points_per_5_hours','pointsPer5Hours','credits_per_5_hours','creditsPer5Hours'),
      'points_per_request':('points_per_request','pointsPerRequest','credits_per_request','creditsPerRequest')}
    out={}
    for k,names in aliases.items():
        v=find_num(model,names)
        if v is not None: out[k]=v
    return out

def pricing_zero(m):
    p=m.get('pricing')
    if p is None:return None
    if isinstance(p,(int,float,str)):
        n=numeric(p); return None if n is None else n==0
    if isinstance(p,dict):
        vals=[numeric(x) for x in p.values()]; vals=[x for x in vals if x is not None]
        return all(x==0 for x in vals) if vals else None
    return None

def tokenplan_business(m):
    b=m.get('businesses')
    if b is None:return None
    s=' '.join(map(str,b)) if isinstance(b,list) else str(b)
    s=s.lower(); return 'tokenplan' in s or 'token_plan' in s

def route_kind(m):
    mid=str(m.get('id','')).lower(); outs=m.get('output_modalities') or m.get('outputModalities') or []
    if isinstance(outs,str):outs=[outs]
    if 'image' in [str(x).lower() for x in outs] or 'u1-fast' in mid:return 'image_generation'
    return 'chat'

def parse_plan(region,html):
    text=re.sub(r'<script\b[^>]*>.*?</script>',' ',html,flags=re.I|re.S); text=re.sub(r'<style\b[^>]*>.*?</style>',' ',text,flags=re.I|re.S); text=re.sub(r'<[^>]+>',' ',text); text=re.sub(r'\s+',' ',text)
    out={'region':region,'plan':'Free · Public beta','monthly_price':0,'window_hours':5,'special_models_excluded':True,'source':REGIONS[region]['plan_url'],'refreshed_at':fs.now_utc()}
    k=re.search(r'(?:Up to|最多)\s*([0-9,]+)\s*(?:API keys?|个 API Key)',text,re.I)
    if k:out['up_to_api_keys']=int(k.group(1).replace(',',''))
    c=re.search(r'(?:Per model\s*[:：]?\s*)?([0-9][0-9,]*)\s*calls?\s*/\s*5\s*hours?',text,re.I)
    if c:
        out.update({'quota_unit':'calls','calls_per_5_hours':int(c.group(1).replace(',','')),'scope':'per_model' if 'per model' in text.lower() else 'not_explicit','window_type':'sliding'})
        return out
    p=re.search(r'([0-9][0-9,]*)\s*(?:积分|points?)\s*/\s*5\s*(?:小时|hours?)',text,re.I)
    if p:
        out.update({'quota_unit':'points','points_per_5_hours':int(p.group(1).replace(',','')),'scope':'not_explicit_on_current_public_page','window_type':'5_hour_window_public_page_does_not_specify_fixed_vs_sliding'})
        return out
    raise RuntimeError('Could not parse Token Plan allowance')

def _plan_text(html):
    t=re.sub(r'<script\b[^>]*>.*?</script>',' ',html,flags=re.I|re.S); t=re.sub(r'<style\b[^>]*>.*?</style>',' ',t,flags=re.I|re.S); t=re.sub(r'<[^>]+>',' ',t); return re.sub(r'\s+',' ',t).lower()

def plan_covered_ids(html,model_ids):
    t=_plan_text(html); covered=set()
    for mid in model_ids:
        if mid.lower() in t or mid.replace('-',' ').lower() in t:covered.add(mid)
    return covered

def fallback_plan(region):
    if region=='global': return {'region':'global','plan':'Free · Public beta','monthly_price':0,'quota_unit':'calls','calls_per_5_hours':1500,'window_hours':5,'window_type':'sliding','scope':'per_model','special_models_excluded':True,'up_to_api_keys':20,'source':REGIONS['global']['plan_url'],'confidence':'verified_fallback'}
    return {'region':'cn','plan':'Free · Public beta','monthly_price':0,'quota_unit':'points','points_per_5_hours':60000,'window_hours':5,'window_type':'5_hour_window_public_page_does_not_specify_fixed_vs_sliding','scope':'not_explicit_on_current_public_page','special_models_excluded':True,'up_to_api_keys':20,'source':REGIONS['cn']['plan_url'],'confidence':'verified_fallback'}

def derived_calls(c):
    if c is None:return None
    c=float(c); return {'calls_per_5_hours':int(c) if c.is_integer() else c,'sustainable_average_calls_per_hour':round(c/5,6),'sustainable_average_calls_per_minute':round(c/300,6),'theoretical_calls_per_day_if_continuously_utilized':math.floor(c/5*24),'theoretical_calls_per_30d_if_continuously_utilized':math.floor(c/5*24*30),'is_hard_rpd':False,'note':'Derived from the 5-hour quota; daily/monthly figures are capacity estimates, not reset quotas.'}

def quota_for(region,m,plan,covered):
    q=exact_quota(m); mid=str(m['id']); out={k:q.get(k) for k in ('rpm','rph','rpd','tpm','tpd','calls_per_5_hours','points_per_5_hours','points_per_request')}; out.update({'fixed_reset_clock':None,'fixed_reset_timezone':None,'source':'live_models_metadata' if q else None,'generic_plan_rule_applied':False})
    if region=='global' and out['calls_per_5_hours'] is None and mid in covered and plan.get('calls_per_5_hours') is not None:
        out['calls_per_5_hours']=plan['calls_per_5_hours']; out['source']='official_global_token_plan_default'; out['generic_plan_rule_applied']=True
    if region=='cn' and out['points_per_5_hours'] is None and plan.get('points_per_5_hours') is not None:
        out['plan_points_per_5_hours_reference']=plan['points_per_5_hours']; out['plan_points_scope']=plan.get('scope')
    out['derived_call_capacity']=derived_calls(out['calls_per_5_hours'])
    if out['points_per_5_hours'] is not None and out['points_per_request'] not in (None,0):
        req5=math.floor(float(out['points_per_5_hours'])/float(out['points_per_request'])); out['derived_from_points']={'estimated_requests_per_5_hours':req5,'estimated_requests_per_day_continuous':math.floor(req5/5*24),'is_hard_rpd':False}
    else:out['derived_from_points']=None
    return out

def normalize(region,m,plan,covered):
    mid=str(m['id']); route=route_kind(m); ins=m.get('input_modalities') or m.get('inputModalities'); outs=m.get('output_modalities') or m.get('outputModalities')
    zero=pricing_zero(m) is True; covered_by_plan=mid in covered
    free=True if tokenplan_business(m) is True or zero else None
    has_reasoning_field = mid.startswith('sensenova-6.')
    rc = route_contract(
        protocol="openai_chat",
        json_object=capability("unknown", note="SenseNova structured output support not verified"),
        json_schema=capability("unsupported", note="SenseNova does not document json_schema response_format"),
        tools=capability("unknown"),
        reasoning={
            "supported": has_reasoning_field,
            "default": "unknown",
            "minimum": "unknown",
            "can_disable": None,
            "disable_wire": None,
            "response_fields": ["reasoning_content"] if has_reasoning_field else [],
            "shares_completion_budget": None,
            "note": "reasoning_field is a response channel, not a mode — does not guarantee reasoning output",
        },
    )
    return {'id':mid,'name':m.get('name'),'object':m.get('object'),'owned_by':m.get('owned_by'),'created':m.get('created'),'route_kind':route,'context_window_tokens':m.get('context_length') or m.get('context_window') or m.get('max_context_length'),'max_output_tokens':m.get('max_output_tokens') or m.get('max_completion_tokens') or m.get('max_output_length') or m.get('max_tokens'),'modalities':{'input':ins,'output':outs},'pricing':m.get('pricing'),'pricing_is_zero':pricing_zero(m),'zero_price':zero,'token_plan_business':tokenplan_business(m),'available_to_current_key':True,'free_public_beta':free,'token_plan_covered':covered_by_plan,'quota':quota_for(region,m,plan,covered),'capabilities':{'chat_completions':route=='chat','image_generation':route=='image_generation','streaming':route=='chat','multimodal_input':('image' in [str(x).lower() for x in ins]) if isinstance(ins,list) else None,'reasoning_field':has_reasoning_field},'supported_features':m.get('supported_features') or [],'supported_sampling_parameters':m.get('supported_sampling_parameters') or [],'deployment':{k:m.get(k) for k in ('quantization','datacenters') if m.get(k) is not None},'route_contract':rc,'endpoints':{'models':REGIONS[region]['api_base']+'/models','chat_completions':REGIONS[region]['api_base']+'/chat/completions' if route=='chat' else None,'images_generations':REGIONS[region]['api_base']+'/images/generations' if route=='image_generation' else None},'litellm':{'chat':{'provider':'openai_compatible','model':'openai/'+mid,'api_base':REGIONS[region]['api_base'],'api_key_env':'SENSENOVA_API_KEY'} if route=='chat' else None},'raw_models_api':m}

def preserve(records,old):
    by={x.get('id'):x for x in old.get('models',[]) if isinstance(x,dict) and x.get('id')}
    for mid,r in records.items():
        p=by.get(mid)
        if not p:continue
        for f in ('observed_runtime_headers','observed_rate_limit_errors','user_notes'):
            if p.get(f) is not None:r[f]=p[f]
        oq=p.get('quota'); nq=r.get('quota')
        if isinstance(oq,dict) and isinstance(nq,dict):
            for f in ('rpm','rph','rpd','tpm','tpd','points_per_5_hours','points_per_request'):
                if nq.get(f) is None and oq.get(f) is not None:nq[f]=oq[f]
            if nq.get('calls_per_5_hours') is None and oq.get('calls_per_5_hours') is not None and r.get('token_plan_covered') is True:nq['calls_per_5_hours']=oq['calls_per_5_hours']
            if not nq.get('source') and oq.get('source'):nq['source']=oq['source']
            nq['derived_call_capacity']=derived_calls(nq.get('calls_per_5_hours'))

def probe(base,mid,key):
    return probe_headers(
        base.rstrip('/')+'/chat/completions', mid, key,
        note='Captured verbatim; no undocumented header semantics inferred.',
    )

def parse_error(path):
    text=path.read_text(encoding='utf-8',errors='replace'); low=text.lower(); out={'source_file':path.name,'parsed_at':fs.now_utc(),'raw_excerpt':text[:2000],'free_quota_exhausted':'free_quota_exhausted' in low,'mentions_429':'429' in low or 'rate limit' in low or 'rate_limit' in low}
    m=re.search(r'([0-9][0-9,]*)\s*(?:calls?|requests?)\s*/\s*5\s*(?:hours?|h)',text,re.I)
    if m:out['calls_per_5_hours']=int(m.group(1).replace(',',''))
    p=re.search(r'([0-9][0-9,]*)\s*(?:points?|积分)\s*/\s*5\s*(?:hours?|h|小时)',text,re.I)
    if p:out['points_per_5_hours']=int(p.group(1).replace(',',''))
    return out

def yq(v):return json.dumps(v)
def lite_yaml(data):
    lines=['model_list:']; base=data['provider']['api_base']
    for r in data.get('models',[]):
        if r.get('route_kind')!='chat' or r.get('free_public_beta') is False:continue
        mid=r['id']; q=r.get('quota') or {}; lines += [f'  - model_name: {yq(mid)}','    litellm_params:',f'      model: {yq("openai/"+mid)}',f'      api_base: {yq(base)}','      api_key: os.environ/SENSENOVA_API_KEY']
        if q.get('rpm') is not None:lines.append(f"      rpm: {int(q['rpm'])}")
        if q.get('tpm') is not None:lines.append(f"      tpm: {int(q['tpm'])}")
        if q.get('calls_per_5_hours') is not None:lines.append(f"    # Native quota: {int(q['calls_per_5_hours'])} calls / 5-hour window (not RPM/RPD).")
        if q.get('points_per_5_hours') is not None:lines.append(f"    # Native quota: {int(q['points_per_5_hours'])} points / 5-hour window.")
        lines.append('')
    return '\n'.join(lines).rstrip()+'\n'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--region',choices=('global','cn'),default=os.getenv('SENSENOVA_REGION','global')); p.add_argument('--json',type=Path,default=DEFAULT_JSON); p.add_argument('--no-model-refresh',action='store_true'); p.add_argument('--no-plan-refresh',action='store_true'); p.add_argument('--probe-headers',metavar='MODEL_ID'); p.add_argument('--rate-limit-response',type=Path); p.add_argument('--print-litellm',action='store_true'); p.add_argument('--write-litellm',type=Path); a=p.parse_args()
    cfg=REGIONS[a.region]; old=fs.load_json(a.json); key=os.getenv('SENSENOVA_API_KEY'); raw_source_responses=dict(old.get('raw_source_responses') or {})
    if not a.no_model_refresh and not key:raise SystemExit('SENSENOVA_API_KEY is required unless --no-model-refresh is used.')
    plan=None; plan_html=None; plan_from_live=False
    if a.no_plan_refresh:plan=old.get('token_plan') if old.get('token_plan',{}).get('region')==a.region else fallback_plan(a.region)
    else:
        try:
            plan_html=http.http_text(cfg['plan_url']); raw_source_responses['plan_page']={'url':cfg['plan_url'],'fetched_at':fs.now_utc(),'body':plan_html}; plan=parse_plan(a.region,plan_html); plan['confidence']='authoritative_public_plan_page'; plan_from_live=True
        except Exception as e:print(f'Warning: plan refresh failed: {e}',file=sys.stderr); plan=fallback_plan(a.region); plan['refresh_error']=str(e)
    raw=[x.get('raw_models_api') or {'id':x['id']} for x in old.get('models',[]) if isinstance(x,dict) and x.get('id')] if a.no_model_refresh else fetch_models(cfg['api_base'],key,raw_source_responses)
    present=[str(m['id']) for m in raw if m.get('id')]
    if plan_from_live and plan_html is not None:
        covered=plan_covered_ids(plan_html,present)
    else:
        prev=old.get('models',[])
        covered={x for x in (old.get('token_plan_quota_models') or []) if x in present}
        covered|={x['id'] for x in prev if isinstance(x,dict) and x.get('id') in present and (x.get('token_plan_covered') is True or (x.get('quota') or {}).get('source')=='official_global_token_plan_default')}
    records={};
    for m in raw:
        r=normalize(a.region,m,plan,covered); records[r['id']]=r
    preserve(records,old); err=parse_error(a.rate_limit_response) if a.rate_limit_response else None; pr=None
    if a.probe_headers:
        if not key:raise SystemExit('--probe-headers requires SENSENOVA_API_KEY')
        if a.probe_headers not in records:raise SystemExit(f'{a.probe_headers!r} not found in /models')
        if records[a.probe_headers].get('route_kind')!='chat':raise SystemExit('--probe-headers supports chat models only')
        pr=probe(cfg['api_base'],a.probe_headers,key); records[a.probe_headers]['observed_runtime_headers']=pr
    prev={x.get('id') for x in old.get('models',[]) if isinstance(x,dict) and x.get('id')}; cur=set(records)
    data={'schema_version':'1.0','verified_on':dt.datetime.now(dt.timezone.utc).date().isoformat(),'last_refresh_utc':fs.now_utc(),'purpose':'SenseNova Token Plan live model inventory, regional free-plan quota semantics, and LiteLLM routing metadata','provider':{'name':'SenseNova','region':a.region,'api_base':cfg['api_base'],'models_url':cfg['api_base']+'/models','chat_completions_url':cfg['api_base']+'/chat/completions','images_generations_url':cfg['api_base']+'/images/generations','plan_url':cfg['plan_url'],'platform_url':cfg['platform_url'],'api_key_env':'SENSENOVA_API_KEY','openai_compatible_chat':True},'token_plan':plan,'quota_semantics':{'hard_rpd':None,'hard_tpd':None,'fixed_reset_clock':None,'fixed_reset_timezone':None,'global_documented_window':'5-hour sliding','api_key_sharing_scope':'not_publicly_documented','special_models_can_have_different_limits':True,'daily_monthly_capacity_is_derived_not_reset_quota':True},'region_difference':{'global':{'current_public_allowance':'1,500 calls per model / 5 hours','source':REGIONS['global']['plan_url']},'cn':{'current_public_allowance':'60,000 points / 5 hours','source':REGIONS['cn']['plan_url'],'note':'Current CN page does not state a universal points/request conversion or explicit per-model scope.'}},'source_priority':['Authenticated GET /v1/models','Region-specific official Token Plan page','Official OpenSenseNova SenseNova6.8 API docs','Official OpenSenseNova Skills/FAQ','Optional observed headers or saved 429 evidence'],'probe_snapshot':pr,'rate_limit_error_snapshot':err,'diagnostics':{'removed_since_previous_refresh':sorted(x for x in prev if x and x not in cur),'models_without_exact_5h_quota':sorted(mid for mid,r in records.items() if not (r.get('quota') or {}).get('calls_per_5_hours') and not (r.get('quota') or {}).get('points_per_5_hours'))},'counts':{'models_available_to_key':len(records),'zero_price_models':sum(r.get('pricing_is_zero') is True for r in records.values()),'token_plan_quota_models':sum(r.get('token_plan_covered') is True for r in records.values()),'chat_models':sum(r.get('route_kind')=='chat' for r in records.values()),'image_generation_models':sum(r.get('route_kind')=='image_generation' for r in records.values()),'models_with_exact_call_quota':sum((r.get('quota') or {}).get('calls_per_5_hours') is not None for r in records.values())},'zero_price_models':sorted(mid for mid,r in records.items() if r.get('pricing_is_zero') is True),'token_plan_quota_models':sorted(mid for mid,r in records.items() if r.get('token_plan_covered') is True),'models':[records[m] for m in sorted(records)]}
    data['limit_semantics']={
      'throughput':{'rpm':None,'rps':None,'tpm':None},
      'hard_usage_windows':{'rpd':None,'requests_per_month':None,'reset':{'type':'5_hour_sliding_window','timezone':None,'next_reset_at':None,'rule':'Free public beta quota: 1,500 calls per model (global) / 60,000 points (cn) in a 5-hour SLIDING window (FREE_QUOTA_EXHAUSTED throttling on exceed; recovers as the window rolls). No fixed reset clock/timezone.'}},
      'credit_allowance':{'usd':0,'window':'5_hours','reset_policy':'Public beta — $0 (or ¥0 cn). Exceeding the 5h window throttles; never bills.'},
      'capacity_estimates':{'note':'Theoretical averages (300/hr, 5/min, ~7,200/day, ~216k/30d for a 1,500/5h model) are DERIVED capacity from quota.derived_call_capacity — NOT RPD/reset quotas.'},
      'notes':["Special models can have different quotas — the generic 1,500/5h applies only to standard models explicitly highlighted on the global plan page (GLOBAL_STANDARD_PLAN_MODELS); reseller/special models (deepseek-v4-flash, glm-5.2, etc.) keep calls_per_5_hours null unless /models metadata or another reliable source provides a number.",'CN region uses points (60,000/5h) with no published universal points-per-request conversion; request counts are not manufactured unless /models exposes points_per_request.'],
    }
    data['raw_source_responses']=raw_source_responses
    fs.save_json(a.json,data); print(f'Updated: {a.json}'); print(f'Region: {a.region}'); print(f'Models: {len(records)}'); print('Plan:', plan.get('calls_per_5_hours') or plan.get('points_per_5_hours'), plan.get('quota_unit'), '/ 5h')
    y=lite_yaml(data)
    if a.write_litellm:a.write_litellm.write_text(y,encoding='utf-8'); print(f'Wrote: {a.write_litellm}')
    if a.print_litellm:print('\n'+y,end='')
    return 0
if __name__=='__main__': raise SystemExit(main())