#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime as dt, json, os, re, sys, urllib.request, urllib.error
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse, html  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402
from common.probe import probe_headers  # noqa: E402

HERE=Path(__file__).resolve().parent
DEFAULT_JSON=HERE/'zai_free_models.json'
OPENAPI_URL='https://docs.z.ai/openapi.json'
PRICING_URL='https://docs.z.ai/guides/overview/pricing'
RATE_URL='https://z.ai/manage-apikey/rate-limits'
ERRORS_URL='https://docs.z.ai/api-reference/api-code'
API_BASE='https://api.z.ai/api/paas/v4'
CHAT_URL=API_BASE+'/chat/completions'
PROFILE=HERE/'.zai-rate-limits-playwright-profile'
RATE_FIELDS=('rpm','rph','rpd','tpm','tpd','qps','concurrency')
META={
 'glm-4.7-flash':{'context_window_tokens':200000,'max_output_tokens':128000,'input_modalities':['text'],'output_modalities':['text'],'guide_url':'https://docs.z.ai/guides/llm/glm-4.7','capabilities':{'thinking':True,'streaming':True,'function_calling':True,'context_caching':True,'structured_output':True,'vision':False}},
 'glm-4.5-flash':{'context_window_tokens':128000,'max_output_tokens':96000,'input_modalities':['text'],'output_modalities':['text'],'guide_url':'https://docs.z.ai/guides/llm/glm-4.5','capabilities':{'thinking':True,'streaming':True,'function_calling':True,'context_caching':True,'structured_output':True,'vision':False}},
 'glm-4.6v-flash':{'context_window_tokens':128000,'max_output_tokens':32768,'input_modalities':['text','image','video','file'],'output_modalities':['text'],'guide_url':'https://docs.z.ai/guides/vlm/glm-4.6v','capabilities':{'thinking':None,'streaming':True,'function_calling':True,'context_caching':None,'structured_output':True,'vision':True}},
}

now = fs.now_utc
load = fs.load_json
save = fs.save_json
num = parse.parse_num
walk = parse.walk

def openapi_catalog(spec):
 s=spec.get('components',{}).get('schemas',{}); out={}
 for name,route in [('ChatCompletionTextRequest','chat_text'),('ChatCompletionVisionRequest','chat_vision')]:
  enum=s.get(name,{}).get('properties',{}).get('model',{}).get('enum',[]) or []
  for mid in enum:
   if isinstance(mid,str): out.setdefault(mid,{'id':mid,'routes':[],'source':OPENAPI_URL})['routes'].append(route)
 return out

def price(v):
 v=v.strip()
 if v.lower()=='free': return 0.0
 m=re.search(r'\$\s*([0-9]+(?:\.[0-9]+)?)',v); return float(m.group(1)) if m else None

def pricing_snapshot(raw_html):
 p=html.Tables(); p.feed(raw_html); models={}; tools={}; pricing_table_found=False
 for table in p.tables:
  if not table: continue
  hdr=[x.lower() for x in table[0]]
  if hdr and hdr[0]=='model' and 'input' in hdr and 'output' in hdr:
   pricing_table_found=True
   im,om=hdr.index('input'),hdr.index('output'); cm=hdr.index('cached input') if 'cached input' in hdr else None; sm=hdr.index('cached input storage') if 'cached input storage' in hdr else None
   for row in table[1:]:
    if len(row)<=max(im,om): raise RuntimeError('Malformed Z.AI pricing row: expected Model, Input and Output cells')
    mid=row[0].lower(); iv=row[im] if im<len(row) else ''; ov=row[om] if om<len(row) else ''; cv=row[cm] if cm is not None and cm<len(row) else ''; sv=row[sm] if sm is not None and sm<len(row) else ''
    models[mid]={'display_name':row[0],'input_usd_per_m_tokens':price(iv),'cached_input_usd_per_m_tokens':price(cv),'cached_input_storage_display':sv or None,'output_usd_per_m_tokens':price(ov),'zero_token_price':iv.lower()=='free' and ov.lower()=='free','source':PRICING_URL}
  elif hdr and hdr[0]=='tool' and 'cost' in hdr:
   ci=hdr.index('cost')
   for row in table[1:]:
    if len(row)>ci: tools[row[0]]={'display_cost':row[ci],'source':PRICING_URL}
 # An empty/paid-only pricing table is valid; an unrecognized page is not.
 if not pricing_table_found: raise RuntimeError('Z.AI pricing table not found; cannot verify current free pricing')
 return {'models':models,'built_in_tools':tools,'source':PRICING_URL,'refreshed_at':now()}

def blank_limits(): return {'rpm':None,'rph':None,'rpd':None,'tpm':None,'tpd':None,'qps':None,'concurrency':None,'source':None,'scope':'account_specific_console'}
def resets(l): return {'metrics':{f:{'window':{'rpm':'minute','rph':'hour','rpd':'day','tpm':'minute','tpd':'day'}.get(f),'fixed_reset_clock':None,'fixed_reset_timezone':None} for f in ('rpm','rph','rpd','tpm','tpd') if l.get(f) is not None},'runtime_reset_source':'error code 1308 may include next_flush_time'}
def extract_limits(payload,models,source):
 aliases={'rpm':('rpm','RPM','requests_per_minute','requestsPerMinute'),'rph':('rph','RPH','requests_per_hour','requestsPerHour'),'rpd':('rpd','RPD','requests_per_day','requestsPerDay'),'tpm':('tpm','TPM','tokens_per_minute','tokensPerMinute'),'tpd':('tpd','TPD','tokens_per_day','tokensPerDay'),'qps':('qps','QPS','requests_per_second','requestsPerSecond'),'concurrency':('concurrency','concurrent_requests','concurrentRequests')}
 out={}
 for n in walk(payload):
  if not isinstance(n,dict): continue
  m=next((n.get(k) for k in ('model','model_id','modelId','model_name','modelName','name','id') if isinstance(n.get(k),str)),None)
  if not m or m.lower() not in models: continue
  r={'model_id':m.lower(),'source':source}; hit=False
  for f,ks in aliases.items():
   raw=next((n[k] for k in ks if k in n),None); x=num(raw)
   if x is not None: r[f]=x; hit=True
  if hit: out[r['model_id']]=r
 return list(out.values())

def scrape_rate_limits(models,profile,headed,dump_net,dump_text):
 try: from playwright.sync_api import sync_playwright
 except ImportError as e: raise RuntimeError('Install playwright: pip install playwright && playwright install chromium') from e
 captures=[]; profile.mkdir(parents=True,exist_ok=True)
 with sync_playwright() as p:
  ctx=p.chromium.launch_persistent_context(user_data_dir=str(profile),headless=not headed,viewport={'width':1440,'height':1200}); page=ctx.pages[0] if ctx.pages else ctx.new_page()
  def onresp(resp):
   try:
    if 'json' not in (resp.headers.get('content-type') or '').lower(): return
    payload=resp.json(); lim=extract_limits(payload,models,'zai_console_network:'+resp.url)
    if lim: captures.append({'url':resp.url,'limits':lim,'payload':payload})
   except Exception: pass
  page.on('response',onresp); page.goto(RATE_URL,wait_until='domcontentloaded',timeout=90000)
  if any(x in page.url.lower() for x in ('login','auth','signin')):
   if not headed: ctx.close(); raise RuntimeError('Login required; rerun once with --headed.')
   page.wait_for_url(re.compile(r'https://z\.ai/manage-apikey/rate-limits.*'),timeout=300000)
  try: page.wait_for_load_state('networkidle',timeout=90000)
  except Exception: pass
  page.wait_for_timeout(2000); body=page.locator('body').inner_text(timeout=30000)
  if dump_text: dump_text.write_text(body, encoding='utf-8')
  merged={}
  for c in captures:
   for x in c['limits']: merged[x['model_id']]=x
  low=body.lower()
  for mid in models:
   if mid in merged: continue
   pos=low.find(mid)
   if pos<0: continue
   seg=body[max(0,pos-250):pos+1600]; r={'model_id':mid,'source':'zai_console_dom'}; hit=False
   for f in RATE_FIELDS:
    pat=(r'\b'+f.upper()+r'\b\s*[:：]?\s*([\d,.]+[kKmMbB]?)') if f!='concurrency' else r'(?:Concurrency|Concurrent Requests?)\s*[:：]?\s*([\d,.]+[kKmMbB]?)'
    mm=re.search(pat,seg,re.I)
    if mm and num(mm.group(1)) is not None: r[f]=num(mm.group(1)); hit=True
   if hit: merged[mid]=r
  if dump_net: dump_net.write_text(json.dumps(captures,indent=2,ensure_ascii=False), encoding='utf-8')
  meta={'source':RATE_URL,'scraped_at':now(),'network_responses_with_limits':len(captures),'models_with_exact_limits':len(merged)}; ctx.close(); return list(merged.values()),meta,captures

def merge_limits(records,items):
 unmatched=[]
 for x in items:
  m=x.get('model_id')
  if m not in records: unmatched.append(x); continue
  l=records[m]['rate_limits']
  for f in RATE_FIELDS:
   if x.get(f) is not None: l[f]=x[f]
  l['source']=x.get('source'); l['observed_at']=now(); records[m]['reset_semantics']=resets(l)
 return unmatched

def preserve(records,old):
 by={x.get('id'):x for x in old.get('free_models',[]) if isinstance(x,dict) and x.get('id')}
 for m,r in records.items():
  p=by.get(m)
  if not p: continue
  ol=p.get('rate_limits') or {}; nl=r['rate_limits']
  for f in RATE_FIELDS:
   if nl.get(f) is None and ol.get(f) is not None: nl[f]=ol[f]
  if not nl.get('source') and ol.get('source'): nl['source']=ol['source']; nl['observed_at']=ol.get('observed_at'); r['reset_semantics']=resets(nl)
  for k in ('observed_runtime_headers','observed_rate_limit_errors','user_notes'):
   if p.get(k) is not None:r[k]=p[k]

def record(mid,cat,price_rec,tools=None):
 meta=META.get(mid,{}); routes=list(cat.get('routes',[]))
 if not routes and meta:
  routes=['chat_vision'] if (meta.get('capabilities') or {}).get('vision') else ['chat_text']
 if not routes: routes=['pricing_only_unknown_route']
 ws=(tools or {}).get('Web Search') or {}
 # Z.AI docs only show json_object; client-side schema validation, no native enforcement.
 rc = route_contract(
  protocol="openai_chat",
  json_object=capability("documented", wire="response_format.json_object", enforcement="json_syntax",
                         source="https://docs.z.ai/guides/llm/glm-4.7"),
  json_schema=capability("unsupported", wire="response_format.json_schema",
                         source="https://docs.z.ai/guides/llm/glm-4.7"),
 )
 r={'id':mid,'routes':routes,'free':True,'free_status':'official_pricing_input_and_output_free','pricing':price_rec,'context_window_tokens':meta.get('context_window_tokens'),'max_output_tokens':meta.get('max_output_tokens'),'modalities':{'input':meta.get('input_modalities'),'output':meta.get('output_modalities')},'capabilities':meta.get('capabilities',{}),'route_contract':rc,'guide_url':meta.get('guide_url'),'rate_limits':blank_limits(),'reset_semantics':resets(blank_limits()),'optional_costs':{'built_in_tools_may_still_cost':True,'web_search':{'current_display_price':ws.get('display_cost') or '$0.01 / use','source':ws.get('source') or PRICING_URL}},'finish_reason_taxonomy':{'normal':('stop','tool_calls'),'abnormal':('length','sensitive','model_context_window_exceeded','network_error'),'source':'https://docs.z.ai/openapi.json','note':'sensitive=content_flagged; network_error=inference_error; model_context_window_exceeded=history_too_long'},'thinking_controls':{'clear_thinking_default':True,'clear_thinking_description':'true=strip prior reasoning_content; false=retain for Preserved Thinking','do_sample_default':True,'do_sample_description':'false=temperature/top_p ignored; true=sampling enabled','reasoning_content_field':'present in OpenAPI response schema; controls model hidden chain-of-thought output'},'observed_runtime_headers':None,'observed_rate_limit_errors':[],'litellm':{'provider':'openai_compatible','model':'openai/'+mid,'api_base':API_BASE,'api_key_env':'ZAI_API_KEY'}}
 if not cat: r['pricing_confirmed_free']=True
 return r

def probe(mid,key):
 return probe_headers(CHAT_URL, mid, key, note='Captured verbatim; undocumented header semantics are not inferred.')

def parse_error(path):
 t=path.read_text(encoding='utf-8',errors='replace'); o={'source_file':path.name,'parsed_at':now(),'raw_excerpt':t[:2500]}; m=re.search(r'(?:(?:"code"\s*:\s*"?)|(?:code\s*[=:]\s*))(13(?:03|04|05|08))',t,re.I)
 if m:o['zai_error_code']=int(m.group(1))
 r=re.search(r'(?:next_flush_time|reset(?:s)?\s+at)["\s:=]+([^",}\n]+)',t,re.I)
 if r:o['reset_time_raw']=r.group(1).strip()
 o['documented_interpretation']={1303:'high-frequency usage',1304:'daily call limit reached',1305:'API rate limit',1308:'usage limit reached; next_flush_time may be supplied'}.get(o.get('zai_error_code')); return o

def yml(data):
 def emit(rs):
  out=[]
  for r in rs:
   m=r['id']; l=r['rate_limits']; out += [f'  - model_name: {json.dumps(m)}','    litellm_params:',f'      model: {json.dumps("openai/"+m)}',f'      api_base: {json.dumps(API_BASE)}','      api_key: os.environ/ZAI_API_KEY']
   if l.get('rpm') is not None: out.append(f'      rpm: {int(l["rpm"])}')
   if l.get('tpm') is not None: out.append(f'      tpm: {int(l["tpm"])}')
   if l.get('rpd') is not None: out.append(f'    # Z.AI RPD: {int(l["rpd"])}; fixed reset timezone not publicly documented.')
   out.append('    # Token inference is $0; optional built-in tools such as Web Search may still be billed.'); out.append('')
  return out
 recs=data.get('free_models',[])
 if not recs: return 'model_list: []\n'
 text=[r for r in recs if not (r.get('capabilities') or {}).get('vision')]; vision=[r for r in recs if (r.get('capabilities') or {}).get('vision')]
 lines=['model_list:','  # --- text-only $0 models ---']
 if text: lines += emit(text)
 if vision: lines += ['  # --- vision / multimodal: chat_vision route, separate from the text-only group ---']+emit(vision)
 return '\n'.join(lines).rstrip()+'\n'

def main():
 a=argparse.ArgumentParser(); a.add_argument('--json',type=Path,default=DEFAULT_JSON); a.add_argument('--no-openapi-refresh',action='store_true'); a.add_argument('--no-pricing-refresh',action='store_true'); a.add_argument('--scrape-rate-limits',action='store_true'); a.add_argument('--headed',action='store_true'); a.add_argument('--profile-dir',type=Path,default=PROFILE); a.add_argument('--dump-rate-network',type=Path); a.add_argument('--dump-rate-text',type=Path); a.add_argument('--probe-headers'); a.add_argument('--rate-limit-response',type=Path); a.add_argument('--print-litellm',action='store_true'); a.add_argument('--write-litellm',type=Path); args=a.parse_args(); old=load(args.json); raw_source_responses=dict(old.get('raw_source_responses') or {})
 if args.no_openapi_refresh:
  raw=raw_source_responses.get('openapi',{}); cat=openapi_catalog(raw['body']) if raw.get('body') else old.get('openapi_catalog',{})
 else:
  spec=http.http_json(OPENAPI_URL); raw_source_responses['openapi']={'url':OPENAPI_URL,'fetched_at':now(),'body':spec}; cat=openapi_catalog(spec)
 if args.no_pricing_refresh:
  raw=raw_source_responses.get('pricing_page',{}); ps=pricing_snapshot(raw['body']) if raw.get('body') else old.get('pricing_snapshot',{})
 else:
  pricing_html=http.http_text(PRICING_URL); raw_source_responses['pricing_page']={'url':PRICING_URL,'fetched_at':now(),'body':pricing_html}; ps=pricing_snapshot(pricing_html)
 pm=ps.get('models',{}); free={m for m,p in pm.items() if p.get('zero_token_price') is True}; records={m:record(m,cat.get(m,{}),pm[m],ps.get('built_in_tools')) for m in free}; preserve(records,old)
 meta=None; unmatched=[]
 if args.scrape_rate_limits:
  exact,meta,raw_captures=scrape_rate_limits(set(cat)|set(records),args.profile_dir,args.headed,args.dump_rate_network,args.dump_rate_text); unmatched=merge_limits(records,exact); raw_source_responses['rate_limits']=raw_captures
 err=parse_error(args.rate_limit_response) if args.rate_limit_response else None; pr=None
 if args.probe_headers:
  key=os.getenv('ZAI_API_KEY'); m=args.probe_headers.lower()
  if not key: raise SystemExit('--probe-headers requires ZAI_API_KEY')
  if m not in records: raise SystemExit(f'{m} is not currently zero-priced')
  pr=probe(m,key); records[m]['observed_runtime_headers']=pr
 prev={x.get('id') for x in old.get('free_models',[]) if isinstance(x,dict)}; cur=set(records)
 data={'schema_version':'2.0','verified_on':dt.datetime.now(dt.timezone.utc).date().isoformat(),'last_refresh_utc':now(),'purpose':'Z.AI zero-priced general API models + account-specific rate limits for LiteLLM','provider':{'name':'Z.AI','general_api_base':API_BASE,'chat_completions_url':CHAT_URL,'api_key_env':'ZAI_API_KEY','openai_compatible':True,'coding_plan_endpoint_intentionally_excluded':'https://api.z.ai/api/coding/paas/v4'},'free_semantics':{'rule':'Input == Free AND Output == Free','cached_storage_limited_time_free_is_not_free_inference':True,'generic_monthly_free_credit_usd':None,'optional_paid_tools_can_create_cost':True,'current_paid_tool_examples':ps.get('built_in_tools',{})},'quota_semantics':{'public_numeric_free_model_limits':None,'exact_source':RATE_URL,'daily_reset_clock':None,'daily_reset_timezone':None,'error_codes':{'1303':'high-frequency usage','1304':'daily call limit reached','1305':'API rate limit','1308':'usage limit reached; next_flush_time may be supplied'}},'source_priority':['Signed-in Z.AI Rate Limits page','Official pricing page','Official OpenAPI schema','Official model guides','Optional runtime headers/errors'],'openapi_catalog':cat,'pricing_snapshot':ps,'rate_limits_snapshot':meta,'probe_snapshot':pr,'rate_limit_error_snapshot':err,'raw_source_responses':raw_source_responses,'diagnostics':{'free_pricing_ids_not_in_openapi_catalog':sorted(m for m in free if m not in cat),'unmatched_rate_limit_rows':unmatched,'removed_since_previous_refresh':sorted(x for x in prev if x and x not in cur)},'counts':{'openapi_chat_model_ids':len(cat),'zero_token_price_models':len(records),'free_text_models':sum(not (r.get('capabilities') or {}).get('vision') for r in records.values()),'free_vision_models':sum(bool((r.get('capabilities') or {}).get('vision')) for r in records.values()),'pricing_confirmed_free_not_in_openapi':sum(bool(r.get('pricing_confirmed_free')) for r in records.values()),'models_with_exact_account_limits':sum(bool((r.get('rate_limits') or {}).get('source')) for r in records.values())},'free_models':[records[m] for m in sorted(records)]}
 data['limit_semantics']={
  'throughput':{'rpm':None,'rps':None,'tpm':None},
  'hard_usage_windows':{'rpd':None,'requests_per_month':None,'reset':{'type':None,'timezone':None,'next_reset_at':None,'rule':'No public fixed daily reset clock. Exact per-model RPM/TPM/RPD are account-specific (signed-in z.ai/manage-apikey/rate-limits); error code 1308 may include next_flush_time, captured verbatim when an error file is ingested.'}},
  'credit_allowance':{'usd':None,'window':None,'reset_policy':'No credit window. Only models currently marked Input==Free AND Output==Free qualify for zero-priced token inference; optional built-in tools (e.g. Web Search $0.01/use) remain billed separately.'},
  'capacity_estimates':None,
  'notes':['Free detection requires BOTH Input==Free AND Output==Free; "Cached Input Storage: Limited-time Free" on paid models (e.g. GLM-5.2) does not make inference free.','Glm-4.6v-flash is multimodal (vision) — routed separately from text; only chat models are emitted into the LiteLLM fragment.','Coding Plan endpoint (api.z.ai/api/coding/paas/v4) is intentionally excluded from the general OpenAI-compatible pool.']}
 save(args.json,data); print('Updated:',args.json); print('Free models:',', '.join(sorted(records))); yy=yml(data)
 if args.write_litellm: args.write_litellm.write_text(yy, encoding='utf-8'); print('Wrote:',args.write_litellm)
 if args.print_litellm: print('\n'+yy,end='')
if __name__=='__main__': raise SystemExit(main())