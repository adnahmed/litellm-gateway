#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / 'siliconflow_free_models.json'
DEFAULT_JSON_CN = HERE / 'siliconflow_free_models_cn.json'
DEFAULT_PROFILE = HERE / '.siliconflow-playwright-profile'

REGIONS = {
  'cn': {
    'api_base': 'https://api.siliconflow.cn/v1',
    'pricing_url': 'https://siliconflow.cn/pricing',
    'model_plaza_url': 'https://www.siliconflow.cn/models',
    'rate_limits_url': 'https://api-docs.siliconflow.cn/docs/userguide/faqs/rate-limit-and-upgradation',
    'currency': 'CNY',
    'has_documented_zero_cost_model_tier': True,
  },
  'global': {
    'api_base': 'https://api.siliconflow.com/v1',
    'pricing_url': 'https://siliconflow.com/pricing',
    'model_plaza_url': 'https://www.siliconflow.com/models',
    'rate_limits_url': 'https://api-docs.siliconflow.com/docs/userguide/faqs/rate-limit-and-upgradation',
    'currency': 'USD',
    'has_documented_zero_cost_model_tier': False,
  },
}

# Globals are configured in main() before network access. Defaults keep imports safe.
CURRENT_REGION = 'global'
API_BASE = REGIONS[CURRENT_REGION]['api_base']
MODELS_URL = f'{API_BASE}/models'
PRICING_URL = REGIONS[CURRENT_REGION]['pricing_url']
MODEL_PLAZA_URL = REGIONS[CURRENT_REGION]['model_plaza_url']
RATE_LIMITS_URL = REGIONS[CURRENT_REGION]['rate_limits_url']
_REGION_LOCKED = False

RATE_FIELDS = ('rpm','rph','rpd','tpm','tpd','ipm','ipd')
SUB_TYPES = ('chat','embedding','reranker','text-to-image','image-to-image','speech-to-text','text-to-video')
CATEGORY_GUIDE = {
  'chat': {'metrics':['rpm','tpm'],'rpm_range':[1000,10000],'tpm_range':[50000,5000000]},
  'embedding': {'metrics':['rpm','tpm'],'rpm_range':[2000,10000],'tpm_range':[500000,10000000]},
  'reranker': {'metrics':['rpm','tpm'],'rpm_current_indicator':2000,'tpm_current_indicator':500000},
  'image': {'metrics':['ipm','ipd'],'ipm_current_indicator':2,'ipd_current_indicator':400},
  'multimodal': {'metrics':[], 'note':'No category-wide exact values published.'},
}
CN_PAID_TIERS = {
  'L0': {'min':0,'max_exclusive':50}, 'L1': {'min':50,'max_exclusive':200},
  'L2': {'min':200,'max_exclusive':2000}, 'L3': {'min':2000,'max_exclusive':5000},
  'L4': {'min':5000,'max_exclusive':10000}, 'L5': {'min':10000,'max_exclusive':None},
}

def configure_region(region: str):
    global CURRENT_REGION, API_BASE, MODELS_URL, PRICING_URL, MODEL_PLAZA_URL, RATE_LIMITS_URL, _REGION_LOCKED
    if _REGION_LOCKED and CURRENT_REGION != region:
        raise RuntimeError(
            f'Refusing to switch SiliconFlow region at runtime: already locked to {CURRENT_REGION!r}. '
            'Region modes are immutable; use the region-specific output file.'
        )
    cfg = REGIONS[region]
    CURRENT_REGION = region
    API_BASE = cfg['api_base']
    MODELS_URL = f'{API_BASE}/models'
    PRICING_URL = cfg['pricing_url']
    MODEL_PLAZA_URL = cfg['model_plaza_url']
    RATE_LIMITS_URL = cfg['rate_limits_url']
    _REGION_LOCKED = True

def infer_region(data):
    p = data.get('provider') if isinstance(data,dict) else None
    if isinstance(p,dict):
        explicit = p.get('region')
        if explicit in REGIONS:
            return explicit
        base = str(p.get('api_base') or '')
        if 'siliconflow.cn' in base:
            return 'cn'
        if 'siliconflow.com' in base:
            return 'global'
    return None

now_utc = fs.now_utc
load_json = fs.load_json
save_json = fs.save_json
walk = parse.walk
parse_num = parse.parse_num
first = parse.first


def rows(payload):
    data=payload.get('data') if isinstance(payload,dict) else payload
    if not isinstance(data,list): raise RuntimeError('Unexpected /models response')
    return [x for x in data if isinstance(x,dict) and x.get('id')]

def fetch_catalog(api_key: str, raw: dict[str, Any]):
    raw['models']=[]
    def rec_call(url):
        payload=http.http_json(url,api_key=api_key); raw['models'].append({'url':url,'fetched_at':now_utc(),'body':payload}); return payload
    out={}
    for r in rows(rec_call(MODELS_URL)):
        mid=str(r['id']); out[mid]={'id':mid,'raw':r,'sub_types':[],'types':[]}
    for sub in SUB_TYPES:
        try: rr=rows(rec_call(MODELS_URL+'?'+urllib.parse.urlencode({'sub_type':sub})))
        except Exception as e:
            print(f'Warning: sub_type={sub} failed: {e}',file=sys.stderr); continue
        for r in rr:
            mid=str(r['id']); rec=out.setdefault(mid,{'id':mid,'raw':r,'sub_types':[],'types':[]})
            if sub not in rec['sub_types']: rec['sub_types'].append(sub)
    for typ in ('text','image','audio','video'):
        try: rr=rows(rec_call(MODELS_URL+'?'+urllib.parse.urlencode({'type':typ})))
        except Exception: continue
        for r in rr:
            mid=str(r['id']); rec=out.setdefault(mid,{'id':mid,'raw':r,'sub_types':[],'types':[]})
            if typ not in rec['types']: rec['types'].append(typ)
    return out

def html_text(raw):
    raw=re.sub(r'<script\b[^>]*>.*?</script>',' ',raw,flags=re.I|re.S)
    raw=re.sub(r'<style\b[^>]*>.*?</style>',' ',raw,flags=re.I|re.S)
    raw=re.sub(r'<[^>]+>',' ',raw).replace('&yen;','¥').replace('&nbsp;',' ')
    return re.sub(r'\s+',' ',raw).strip()

def price_map(pricing_html: str, ids: list[str], region: str|None=None):
    region = region or CURRENT_REGION
    text=html_text(pricing_html); occ=[]
    for mid in ids:
        start=0
        while True:
            p=text.find(mid,start)
            if p<0: break
            occ.append((p,mid)); start=p+len(mid)
    occ.sort(); out={}
    for i,(p,mid) in enumerate(occ):
        end=min(occ[i+1][0] if i+1<len(occ) else len(text), p+900)
        seg=text[p:end].strip()
        if region == 'cn':
            free='免费' in seg
        else:
            free=bool(re.search(r'\bFree\b',seg,re.I)) or bool(re.search(r'\$\s*0(?:\.0+)?\b',seg)) or bool(re.search(r'\bprice\b[^0-9]*?\$?\s*0(?:\.0+)?\b',seg,re.I))
        ev={'free':free,'segment':seg[:700],'source':PRICING_URL}
        if mid not in out or (free and not out[mid]['free']): out[mid]=ev
    return out

def route_kind(rec):
    s=set(rec.get('sub_types') or []); t=set(rec.get('types') or [])
    if 'chat' in s:return 'chat'
    if 'embedding' in s:return 'embedding'
    if 'reranker' in s:return 'reranker'
    if 'text-to-image' in s or 'image-to-image' in s:return 'image'
    if 'speech-to-text' in s:return 'speech_to_text'
    if 'text-to-video' in s:return 'video'
    if 'audio' in t:return 'audio_other'
    if 'image' in t:return 'image'
    if 'video' in t:return 'video'
    if 'text' in t:return 'text_other'
    return 'unknown'

def blank_limits():
    if CURRENT_REGION == 'cn':
        return {**{k:None for k in RATE_FIELDS},'source':None,'scope':'account_per_model','fixed_for_free_models':True}
    return {**{k:None for k in RATE_FIELDS},'source':None,'scope':None,'fixed_for_free_models':None}

def reset_semantics(lim):
    windows={}
    for f,w in [('rpm','minute'),('rph','hour'),('rpd','day'),('tpm','minute'),('tpd','day'),('ipm','minute'),('ipd','day')]:
        if lim.get(f) is not None: windows[f]={'window':w,'fixed_reset_clock':None,'fixed_reset_timezone':None}
    return {'metrics':windows,'note':'Window units are documented; fixed daily reset clock/timezone is not publicly documented.'}

def extract_rate_objects(payload, source):
    model_keys=('model','model_id','modelId','model_name','modelName','name','id')
    aliases={
      'rpm':('rpm','RPM','requests_per_minute','requestsPerMinute'),
      'rph':('rph','RPH','requests_per_hour','requestsPerHour'),
      'rpd':('rpd','RPD','requests_per_day','requestsPerDay'),
      'tpm':('tpm','TPM','tokens_per_minute','tokensPerMinute'),
      'tpd':('tpd','TPD','tokens_per_day','tokensPerDay'),
      'ipm':('ipm','IPM','images_per_minute','imagesPerMinute'),
      'ipd':('ipd','IPD','images_per_day','imagesPerDay'),
    }
    found={}
    for node in walk(payload):
        if not isinstance(node,dict):continue
        model=first(node,model_keys)
        if not isinstance(model,str) or '/' not in model:continue
        rec={'model_id':model,'source':source}; hit=False
        for f,keys in aliases.items():
            x=parse_num(first(node,keys))
            if x is not None: rec[f]=x; hit=True
        if hit:found[model]=rec
    return list(found.values())

def dom_rate(body,mid):
    p=body.find(mid)
    if p<0:return None
    seg=body[max(0,p-250):p+1500]; rec={'model_id':mid,'source':'siliconflow_model_plaza_rendered_text'}; hit=False
    for f in RATE_FIELDS:
        m=re.search(rf'\b{f.upper()}\b\s*[:：]?\s*([\d,.]+[kKmMbB]?)',seg,re.I)
        if m:
            x=parse_num(m.group(1))
            if x is not None:rec[f]=x;hit=True
    return rec if hit else None

def scrape_plaza(ids,profile,headed,dump_network,dump_text):
    try: from playwright.sync_api import sync_playwright
    except ImportError as e: raise RuntimeError('Install playwright: pip install playwright && playwright install chromium') from e
    profile.mkdir(parents=True,exist_ok=True); caps=[]
    with sync_playwright() as p:
        ctx=p.chromium.launch_persistent_context(user_data_dir=str(profile),headless=not headed,viewport={'width':1440,'height':1200})
        page=ctx.pages[0] if ctx.pages else ctx.new_page()
        def onresp(resp):
            try:
                if 'json' not in (resp.headers.get('content-type') or '').lower():return
                payload=resp.json(); limits=extract_rate_objects(payload,f'siliconflow_model_plaza_network:{resp.url}')
                if limits:caps.append({'url':resp.url,'limits':limits,'payload':payload if dump_network else None})
            except Exception:pass
        page.on('response',onresp); page.goto(MODEL_PLAZA_URL,wait_until='domcontentloaded',timeout=90000)
        for frac in (0.25,0.5,0.75,1.0):
            page.evaluate(f'window.scrollTo(0, document.body.scrollHeight*{frac})'); page.wait_for_timeout(1200)
        body=page.locator('body').inner_text(timeout=30000)
        if dump_text:dump_text.write_text(body,encoding='utf-8')
        merged={}
        for c in caps:
            for x in c['limits']:
                if x['model_id'] in ids:merged[x['model_id']]=x
        for mid in ids:
            if mid not in merged:
                x=dom_rate(body,mid)
                if x:merged[mid]=x
        if dump_network:dump_network.write_text(json.dumps(caps,indent=2,ensure_ascii=False),encoding='utf-8')
        meta={'source':MODEL_PLAZA_URL,'scraped_at':now_utc(),'network_responses_with_limits':len(caps),'models_with_exact_limits':len(merged)}
        ctx.close()
    return list(merged.values()),meta

def normalize(live,ev):
    kind=route_kind(live); lim=blank_limits(); raw=live.get('raw') or {}
    cn = CURRENT_REGION == 'cn'
    free=None; free_status='unresolved_no_pricing_evidence'
    if isinstance(ev,dict) and ev.get('free') is not None:
      free=bool(ev['free']); free_status='official_pricing_page_free' if free else 'pricing_page_paid'
    rc = route_contract(protocol="openai_chat", json_object=capability("unknown"), json_schema=capability("unsupported", note="SiliconFlow has no chat models in current inventory"), tools=capability("unknown"))
    return {
      'id':live['id'],'object':raw.get('object'),'created':raw.get('created'),'owned_by':raw.get('owned_by'),
      'types':live.get('types') or [],'sub_types':live.get('sub_types') or [],'route_kind':kind,
      'free':free,'free_status':free_status,'pricing_evidence':ev,
      'route_contract':rc,
      'real_name_verification_required_for_free_models':True if cn else None,'rate_limits':lim,
      'category_limit_guide':CATEGORY_GUIDE.get(kind) if cn else None,'reset_semantics':reset_semantics(lim),
      'limit_scope':({'account_level_not_api_key':True,'independent_per_model':True,'free_model_limits_fixed':True} if cn else None),
      'litellm':{'provider':'openai_compatible','model':'openai/'+live['id'],'api_base':API_BASE,'api_key_env':'SILICONFLOW_API_KEY'}
    }

def merge_limits(records,exact):
    unmatched=[]
    for x in exact:
        mid=x.get('model_id')
        if mid not in records:unmatched.append(x);continue
        lim=records[mid]['rate_limits']
        for f in RATE_FIELDS:
            if x.get(f) is not None:lim[f]=x[f]
        lim['source']=x.get('source');lim['observed_at']=now_utc();records[mid]['reset_semantics']=reset_semantics(lim)
    return unmatched

def preserve(records,old):
    prev={x.get('id'):x for x in old.get('free_models',[]) if isinstance(x,dict) and x.get('id')}
    for mid,r in records.items():
        p=prev.get(mid)
        if not p:continue
        pl=p.get('rate_limits') or {}; nl=r.get('rate_limits') or {}
        for f in RATE_FIELDS:
            if nl.get(f) is None and pl.get(f) is not None:nl[f]=pl[f]
        if not nl.get('source') and pl.get('source'):nl['source']=pl['source'];nl['observed_at']=pl.get('observed_at');r['reset_semantics']=reset_semantics(nl)

def litellm_yaml(data):
    lines=['model_list:']
    for r in data.get('free_models',[]):
        if r.get('route_kind')!='chat':continue
        mid=r['id'];lim=r.get('rate_limits') or {}
        lines += [f'  - model_name: {json.dumps(mid)}','    litellm_params:',f'      model: {json.dumps("openai/"+mid)}',f'      api_base: {json.dumps(API_BASE)}','      api_key: os.environ/SILICONFLOW_API_KEY']
        if lim.get('rpm') is not None:lines.append(f"      rpm: {int(lim['rpm'])}")
        if lim.get('tpm') is not None:lines.append(f"      tpm: {int(lim['tpm'])}")
        if lim.get('rpd') is not None:lines.append(f"    # RPD: {int(lim['rpd'])}; reset clock/timezone not publicly documented.")
        lines.append('    # SiliconFlow free quota is account-level, fixed, and independent for this model.')
        lines.append('')
    if len(lines)==1: return 'model_list: []\n'
    return '\n'.join(lines).rstrip()+'\n'

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--json',type=Path,default=None,
                   help='Output JSON path. Defaults to the region-specific file (global: siliconflow_free_models.json, cn: siliconflow_free_models_cn.json).')
    a.add_argument('--no-model-refresh',action='store_true')
    a.add_argument('--no-pricing-refresh',action='store_true')
    a.add_argument('--region',choices=('cn','global'),default=None,
                   help='SiliconFlow product region. Defaults to SILICONFLOW_REGION, then the existing JSON region. Immutable per run.')
    a.add_argument('--allow-region-change',action='store_true',
                   help='Accepted for backwards compatibility. Region mode is immutable at runtime and outputs are region-specific files, so a silent .cn <-> .com switch is not possible.')
    a.add_argument('--scrape-model-plaza',action='store_true')
    a.add_argument('--headed',action='store_true')
    a.add_argument('--profile-dir',type=Path,default=DEFAULT_PROFILE)
    a.add_argument('--dump-plaza-network',type=Path)
    a.add_argument('--dump-plaza-text',type=Path)
    a.add_argument('--print-litellm',action='store_true')
    a.add_argument('--write-litellm',type=Path)
    args=a.parse_args()

    env_region=os.getenv('SILICONFLOW_REGION')
    json_was_default = args.json is None
    if json_was_default:
        # sniff region from the existing global file to pick the right default below
        requested=args.region or (env_region if env_region in REGIONS else None) or infer_region(load_json(DEFAULT_JSON)) or 'global'
        args.json=(DEFAULT_JSON_CN if requested == 'cn' else DEFAULT_JSON)
    old=load_json(args.json)
    old_region=infer_region(old)
    requested=args.region or (env_region if env_region in REGIONS else None) or old_region or 'global'
    raw_source_responses=dict(old.get('raw_source_responses') or {})

    configure_region(requested)
    same_region = old_region in (None, CURRENT_REGION)

    key=os.getenv('SILICONFLOW_API_KEY')
    if not args.no_model_refresh and not key:
        raise SystemExit('SILICONFLOW_API_KEY is required.')

    if args.no_model_refresh:
        cat={x['id']:{'id':x['id'],'raw':{'id':x['id']},'sub_types':x.get('sub_types') or [],'types':x.get('types') or []} for x in old.get('all_models',[]) if isinstance(x,dict) and x.get('id')}
    else:
        cat=fetch_catalog(key,raw_source_responses)
    ids=sorted(cat)

    pricing_status='success'
    if args.no_pricing_refresh:
        pm=old.get('pricing_evidence_by_model') or {}
        pricing_status='preserved_no_refresh'
    else:
        # A failed live fetch/parse must fail before saving, not reuse old free
        # prices under a successful refresh. Cached evidence is opt-in above.
        pricing_html=http.http_text(PRICING_URL)
        if not html_text(pricing_html):
            raise RuntimeError('SiliconFlow pricing page is empty; cannot verify current free pricing')
        raw_source_responses['pricing_page']={'url':PRICING_URL,'fetched_at':now_utc(),'body':pricing_html}
        pm=price_map(pricing_html,ids,CURRENT_REGION)
        if ids and not pm:
            pricing_status='no_matching_catalog_entries'
            print('Warning: no current catalog entries matched the pricing page; eligibility is unverified. No cached free models were restored.',file=sys.stderr)

    all_records=[normalize(cat[mid],pm.get(mid)) for mid in ids]
    records={r['id']:r for r in all_records if r['free']}

    # An ended free offering is a valid result, not a reason to resurrect it.
    # Preserve cached records only for an explicitly requested no-pricing-refresh.
    if (not records and old.get('free_models') and same_region
            and pricing_status == 'preserved_no_refresh'):
        records={x['id']:x for x in old['free_models'] if isinstance(x,dict) and x.get('id') in cat}

    if same_region:
        preserve(records,old)

    meta=None;unmatched=[]
    if args.scrape_model_plaza:
        exact,meta=scrape_plaza(ids,args.profile_dir,args.headed,args.dump_plaza_network,args.dump_plaza_text)
        unmatched=merge_limits(records,exact)

    prev={x.get('id') for x in old.get('free_models',[]) if isinstance(x,dict)}
    cur=set(records)
    cfg=REGIONS[CURRENT_REGION]

    if CURRENT_REGION == 'cn':
        free_semantics={
          'zero_cost':True,
          'real_name_verification_required':True,
          'rate_limits_fixed_for_free_models':True,
          'rate_limit_scope':'account',
          'limits_are_independent_per_model':True,
        }
        paid_usage_tiers={
          'currency':'CNY',
          'thresholds':CN_PAID_TIERS,
          'calculation':'Use the higher tier implied by previous calendar-month spend or current month-to-date spend.',
          'free_models_unaffected':True,
        }
        category_guide=CATEGORY_GUIDE
    else:
        free_semantics={
          'zero_cost':False,
          'permanent_zero_cost_model_tier_publicly_documented':False,
          'introductory_credit_usd':1,
          'note':'Global .com pricing is pay-as-you-go with introductory credits; do not import China .cn free-model semantics.',
        }
        paid_usage_tiers={
          'currency':'USD',
          'thresholds':None,
          'calculation':'Global .com service is pay-as-you-go; China L0-L5 CNY thresholds are intentionally not applied.',
          'free_models_unaffected':None,
        }
        category_guide=None

    data={
      'schema_version':'1.1',
      'verified_on':dt.datetime.now(dt.timezone.utc).date().isoformat(),
      'last_refresh_utc':now_utc(),
      'purpose':'SiliconFlow zero-cost model inventory, fixed per-model free quotas, and LiteLLM routing metadata',
      'provider':{
        'name':'SiliconFlow','region':CURRENT_REGION,'region_locked':True,
        'api_base':API_BASE,'models_url':MODELS_URL,'pricing_url':PRICING_URL,
        'model_plaza_url':MODEL_PLAZA_URL,'rate_limits_url':RATE_LIMITS_URL,
        'api_key_env':'SILICONFLOW_API_KEY','openai_compatible':True
      },
      'free_semantics':free_semantics,
      'quota_semantics':{
        'supported_metrics':list(RATE_FIELDS) if CURRENT_REGION=='cn' else [],
        'daily_reset_clock':None,'daily_reset_timezone':None,
        'status':('window units documented; fixed daily reset clock/timezone not publicly documented' if CURRENT_REGION=='cn' else 'global product quota semantics kept separate from China free-model limits')
      },
      'paid_usage_tiers':paid_usage_tiers,
      'category_limit_guide':category_guide,
      'source_priority':['Authenticated GET /v1/models','Region-matched official pricing page for zero-cost status','Model Plaza network/DOM for exact free-model quotas','Region-matched official Rate Limits guide'],
      'pricing_evidence_by_model':pm,
      'pricing_refresh_status':pricing_status,
      'model_plaza_snapshot':meta,
      'diagnostics':{
        'unmatched_model_plaza_rate_objects':unmatched,
        'removed_since_previous_refresh':sorted(x for x in prev if x and x not in cur),
        'previous_region':old_region,
        'region_changed':bool(old_region and old_region != CURRENT_REGION),
      },
      'counts':{
        'live_models':len(cat),'current_free_models':len(records),
        'free_chat_models':sum(r.get('route_kind')=='chat' for r in records.values()),
        'free_embedding_models':sum(r.get('route_kind')=='embedding' for r in records.values()),
        'free_reranker_models':sum(r.get('route_kind')=='reranker' for r in records.values()),
        'free_image_models':sum(r.get('route_kind')=='image' for r in records.values())
      },
      'all_models':all_records,
      'free_models':[records[m] for m in sorted(records)]
    }

    if CURRENT_REGION == 'cn':
        data['limit_semantics']={
          'throughput':{'rpm':None,'rps':None,'tpm':None},
          'hard_usage_windows':{'rpd':None,'requests_per_month':None,'reset':{'type':'day_and_hour_metrics','timezone':None,'next_reset_at':None,'rule':'RPM/RPH/RPD/TPM/TPD/IPM/IPD are supported; per-model values are fixed (see Model Plaza / rate_limits). Daily reset clock/timezone NOT publicly documented.'}},
          'credit_allowance':{'usd':None,'window':None,'reset_policy':'China .cn free models cost zero after real-name verification; free-model limits are fixed and not tied to paid spend tiers.'},
          'capacity_estimates':None,
          'notes':['Limits are account-level but INDEPENDENT per model — one model exhausting its quota does not consume another\'s.','Category ranges are guidance, not exact values; exact per-model numbers come from Model Plaza extraction.'],
        }
    else:
        data['limit_semantics']={
          'throughput':{'rpm':None,'rps':None,'tpm':None},
          'hard_usage_windows':{'rpd':None,'requests_per_month':None,'reset':{'type':None,'timezone':None,'next_reset_at':None,'rule':'Do not import China .cn free-model reset/rate semantics into the global .com product.'}},
          'credit_allowance':{'usd':1,'window':'introductory','reset_policy':'Global .com publicly advertises $1 introductory credit, not the China permanent zero-cost free-model pool.'},
          'capacity_estimates':None,
          'notes':['Global and China SiliconFlow products are intentionally treated as separate inventories.'],
        }

    data['raw_source_responses']=raw_source_responses
    save_json(args.json,data)
    print(f'Updated: {args.json}')
    print(f'Region: {CURRENT_REGION} ({API_BASE})')
    print(f'Live models: {len(cat)}')
    print(f'Free models detected: {len(records)}')
    y=litellm_yaml(data)
    if args.write_litellm:
        args.write_litellm.write_text(y,encoding='utf-8');print(f'Wrote: {args.write_litellm}')
    if args.print_litellm:
        print('\n'+y,end='')

if __name__=='__main__':raise SystemExit(main())