#!/usr/bin/env python3
# OpenXLab Intern / 浦语 ChatAPI — free-route inventory + quota metadata for LiteLLM.
# The Intern ChatAPI is the LLM-facing service under the OpenXLab 浦源 platform:
# OpenAI-compatible at {api_base}, including authenticated GET /models and /chat/completions.
# Public default quota is 30 requests/minute/user with higher limits on request; the docs
# error -20053 on frequency (req/min or token/min) overflow but publish no universal TPM.
# Billing: public docs confirm access/models/auth but publish no universal price schedule.
# A completed refresh must carry an account-confirmed entitlement (free or paid), never
# billing_mode=unknown. Entitlement is resolved in priority order: --billing-mode flag,
# then an authenticated account/plan source (OPENXLAB_INTERN_ACCOUNT_URL or the default
# candidates) when a token is present, then the previously confirmed mode. If nothing
# resolves, the updater exits non-zero and preserves the last confirmed inventory.
# /models is the candidate catalog only; it never proves zero billing.
# Jsonnet caller convention (per repo README): top-level `limit_semantics` describes the
# converged limit contract for the dashboard (throughput / hard_usage_windows /
# credit_allowance / capacity_estimates / notes). Derived numbers are never presented as
# provider quotas.
from __future__ import annotations
import argparse, datetime as dt, json, os, sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, probe, parse  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402
from common.probe import probe_headers  # noqa: E402

now = fs.now_utc
load = fs.load_json
save = fs.save_json

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / 'openxlab_intern_models.json'
API_BASE = 'https://chat.intern-ai.org.cn/api/v1'
MODELS_URL = API_BASE + '/models'
CHAT_URL = API_BASE + '/chat/completions'
CLAUDE_URL = 'https://chat.intern-ai.org.cn/v1/messages'
CHAT_DOC = 'https://internlm.intern-ai.org.cn/docEn/docs/Chat/'
AUTH_DOC = 'https://internlm.intern-ai.org.cn/docEn/docs/Authentication/'
MODELS_DOC = 'https://internlm.intern-ai.org.cn/docEn/docs/Models/'
RPM = 30
TOKEN_VALIDITY_MONTHS = 6
ACCOUNT_URL_ENV = 'OPENXLAB_INTERN_ACCOUNT_URL'
ACCOUNT_CANDIDATES = [
    API_BASE + '/account',
    API_BASE + '/plan',
    API_BASE + '/billing',
    API_BASE + '/usage',
]
META = {
 'intern-latest': (256000,'intern-s2-preview-397b',True,True,False),
 'internvl3.5-latest': (32000,'internvl3.5-241b-a28b',True,False,False),
 'internvl-latest': (32000,'internvl3.5-241b-a28b',True,False,True),
 'intern-s2-preview-397b': (256000,'intern-s2-preview-397b',True,True,False),
 'intern-s2-preview-35b': (256000,'intern-s2-preview-35b',True,True,False),
 'intern-s2-preview': (256000,'intern-s2-preview-35b',True,True,True),
 'intern-s1-pro': (256000,'intern-s1-pro',True,True,False),
 'intern-s1': (32000,'Intern-S1',True,True,False),
 'intern-s1-mini': (32000,'intern-s1-mini',True,True,False),
 'internvl3.5-241b-a28b': (32000,'internvl3.5-241b-a28b',True,False,False),
}

ENTITLEMENT_SIGNAL_KEYS = {'billing_mode', 'billing', 'plan', 'tier', 'package', 'membership', 'entitlement', 'quota_type', 'is_free', 'free', 'paid', 'is_paid'}
FREE_LABELS = {'free', 'free_tier', 'free-tier', 'freetier', 'free_plan', 'free-plan'}
PAID_LABELS = {'paid', 'paygo', 'pay-as-you-go', 'pro', 'premium', 'enterprise'}

def _truthy(v):
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return v == 1
    if isinstance(v, str): return v.strip().lower() in ('true', '1', 'yes')
    return False

def classify_entitlement(payload):
    signals = []
    def visit(o, prefix=''):
        if isinstance(o, dict):
            for k, v in o.items():
                key = str(k).lower().strip()
                fk = prefix + key
                if key in ENTITLEMENT_SIGNAL_KEYS or fk in ('billing:mode', 'billing:type', 'plan:type', 'plan:name', 'entitlement:type'):
                    signals.append((fk, v))
                if isinstance(v, (dict, list)): visit(v, fk + ':')
        elif isinstance(o, list):
            for x in o: visit(x, prefix)
    visit(payload)
    free = paid = False
    for fk, v in signals:
        if isinstance(v, bool) or (isinstance(v, str) and v.strip().lower() in ('true', '1', 'yes')):
            b = _truthy(v)
            if fk in ('is_free', 'free') or fk.endswith(':is_free') or fk.endswith(':free'): free = free or b
            if fk in ('is_paid', 'paid') or fk.endswith(':is_paid') or fk.endswith(':paid'): paid = paid or b
        elif isinstance(v, str):
            s = v.strip().lower()
            if fk.split(':')[-1] in ('billing_mode', 'billing', 'plan', 'tier', 'package', 'membership', 'entitlement', 'quota_type', 'mode', 'type'):
                if s in FREE_LABELS: free = True
                if s in PAID_LABELS: paid = True
    return free, paid

def resolve_entitlement(key, raw):
    urls = [os.getenv(ACCOUNT_URL_ENV)] if os.getenv(ACCOUNT_URL_ENV) else ACCOUNT_CANDIDATES
    attempts = []
    for url in urls:
        try:
            raw_b, _ = http.http_request(url, api_key=key)
        except Exception as e:
            attempts.append({'url': url, 'status': 'error', 'detail': str(e)[:300]}); continue
        try:
            body = json.loads(raw_b)
        except Exception as e:
            attempts.append({'url': url, 'status': 'unparseable', 'detail': str(e)[:300]}); continue
        raw['account'] = {'url': url, 'fetched_at': now(), 'body': body}
        free, paid = classify_entitlement(body)
        if free or paid:
            attempts.append({'url': url, 'status': 'classified'})
            return {'mode': 'free' if free else 'paid', 'url': url, 'status': 'classified', 'attempts': attempts}
        attempts.append({'url': url, 'status': 'unclassified'})
    return {'mode': None, 'url': None, 'status': 'unresolved', 'attempts': attempts}

def get_models(key, raw=None):
    raw_b,_=http.http_request(MODELS_URL,api_key=key); x=json.loads(raw_b)
    if raw is not None: raw['models']={'url':MODELS_URL,'fetched_at':now(),'body':x}
    rows=x.get('data') if isinstance(x,dict) else x
    if not isinstance(rows,list): raise RuntimeError('Unexpected /models response')
    return [r for r in rows if isinstance(r,dict) and r.get('id')]

def billing(mode, resolved_from='cli_flag'):
    return {
      'mode':mode,
      'permanent_free_tier_confirmed_by_public_docs':False,
      'free_router_eligibility': mode=='free',
      'status':'user/account-confirmed-free' if mode=='free' else 'user/account-confirmed-paid',
      'resolved_from':resolved_from,
      'note':'Entitlement is account-confirmed (free or paid); billing_mode=unknown is never written. Use --billing-mode free only if your account/token confirms zero billing, or resolve via the Intern account/plan source (OPENXLAB_INTERN_ACCOUNT_URL).'
    }

def rates():
    return {'rpm':30,'rpm_scope':'per_user','tpm':None,'rpd':None,'tpd':None,'monthly_requests':None,'monthly_credit':None,
      'derived_capacity':{'requests_per_hour_if_30rpm_sustained':1800,'requests_per_day_if_30rpm_sustained':43200,'requests_per_30d_if_30rpm_sustained':1296000,'is_hard_rpd':False,'is_monthly_quota':False},
      'error_code':{'-20053':'frequency limit exceeded (requests/minute or tokens/minute)'},'source':CHAT_DOC}

def normalize(row, mode, resolved_from='cli_flag'):
    mid=str(row['id']); m=META.get(mid,(None,row.get('ref_model') or mid,None,None,None)); ctx,meta_ref,multi,thinking,legacy=m
    live_ref=row.get('ref_model')
    ref=live_ref or meta_ref or mid
    rc = route_contract(protocol="openai_chat", json_object=capability("unknown"), json_schema=capability("unsupported", note="OpenXLab does not document structured output"), tools=capability("unknown"))
    return {
      'id':mid,'object':row.get('object'),'created':row.get('created'),'owned_by':row.get('owned_by'),'ref_model':ref,'live_ref_model':live_ref,'meta_ref_model':meta_ref if meta_ref!=ref else None,
      'route_contract':rc,
      'moving_alias': bool(mid.endswith('latest') and ref.lower()!=mid.lower()),'legacy':legacy,'available_to_current_key':True,
      'billing':billing(mode,resolved_from),'context_window_tokens':ctx,'max_output_tokens':None,
      'modalities':{'input':['text','image'] if multi else ['text'],'output':['text']},
      'capabilities':{'multimodal':multi,'thinking_mode':thinking,'tools':True,'tool_choice':True,'streaming':True,'built_in_web_search':True if mid=='intern-s1-pro' else None},
      'rate_limits':rates(),'credential':{'env':'OPENXLAB_INTERN_API_KEY','type':'Intern API Token','documented_validity_months':6,'source':AUTH_DOC},
      'observed_runtime_headers':None,
      'litellm':{'provider':'openai_compatible','model':'openai/'+mid,'api_base':API_BASE,'api_key_env':'OPENXLAB_INTERN_API_KEY'},
      'alternative_anthropic_compatible':{'endpoint':CLAUDE_URL,'auth_header':'x-api-key','available':mid.startswith('intern-')},
      'raw_models_api':row
    }

def seed(mode, resolved_from='cli_flag'):
    return {mid:normalize({'id':mid,'object':'model','owned_by':'SH-AILab','ref_model':vals[1]},mode,resolved_from) | {'available_to_current_key':None,'bootstrap_only':True} for mid,vals in META.items()}

def probe(mid,key):
    return probe_headers(CHAT_URL, mid, key)

def yaml(data,pinned_only=True):
    lines=['model_list:']
    for r in data['models']:
        if pinned_only and r.get('moving_alias'): continue
        lines += [f'  - model_name: {json.dumps(r["id"])}','    litellm_params:',f'      model: {json.dumps("openai/"+r["id"])}',f'      api_base: {json.dumps(API_BASE)}','      api_key: os.environ/OPENXLAB_INTERN_API_KEY','      rpm: 30']
        if r.get('context_window_tokens'): lines.append(f'    # Context: {r["context_window_tokens"]}')
        if r.get('ref_model') != r['id']: lines.append(f'    # Alias currently resolves to: {r["ref_model"]}')
        lines += ['    # Public default: 30 RPM per user; no public hard RPD/monthly quota.','    # Billing is account-confirmed (free/paid); strict $0 routing only when billing.mode==free.','']
    return '\n'.join(lines).rstrip()+'\n'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--json',type=Path,default=DEFAULT_JSON); p.add_argument('--no-model-refresh',action='store_true'); p.add_argument('--billing-mode',choices=('free','paid')); p.add_argument('--probe-headers'); p.add_argument('--litellm-pinned-only',action=argparse.BooleanOptionalAction,default=True); p.add_argument('--print-litellm',action='store_true'); p.add_argument('--write-litellm',type=Path); a=p.parse_args()
    old=load(a.json); key=os.getenv('OPENXLAB_INTERN_API_KEY')
    raw_source_responses=dict(old.get('raw_source_responses') or {})
    mode=resolved_from=entitle=None
    if a.billing_mode:
        mode,resolved_from=a.billing_mode,'cli_flag'
    elif not a.no_model_refresh and key:
        entitle=resolve_entitlement(key,raw_source_responses)
        if entitle['mode']: mode,resolved_from=entitle['mode'],'account_source'
    if not mode:
        previous_mode=old.get('account_billing',{}).get('mode')
        if previous_mode in ('free','paid'):
            mode,resolved_from=previous_mode,'prior_confirmed'
        else:
            print('ERROR: account/token entitlement could not be resolved (no --billing-mode, no classifiable account/plan source, previous mode=%r).' % previous_mode,file=sys.stderr)
            print('Preserving last confirmed inventory %s; refusing to write billing_mode=unknown.' % a.json,file=sys.stderr)
            return 1
    if a.no_model_refresh:
        records={r['id']:r for r in old.get('models',[]) if isinstance(r,dict) and r.get('id')} or seed(mode,resolved_from)
        for r in records.values(): r['billing']=billing(mode,resolved_from)
        snap={'status':'preserved_previous_or_seed','billing_mode':mode}
    elif not key:
        records=seed(mode,resolved_from); snap={'status':'bootstrap_no_api_key','source':MODELS_DOC,'billing_mode':mode}
    else:
        live=get_models(key,raw_source_responses); records={str(r['id']):normalize(r,mode,resolved_from) for r in live}; snap={'status':'success','source':MODELS_URL,'models_returned':len(live)}
        prior={r.get('id'):r for r in old.get('models',[]) if isinstance(r,dict)}
        for mid,r in records.items():
            if prior.get(mid,{}).get('observed_runtime_headers') is not None: r['observed_runtime_headers']=prior[mid]['observed_runtime_headers']
    pr=None
    if a.probe_headers:
        if not key: raise SystemExit('--probe-headers requires OPENXLAB_INTERN_API_KEY')
        if a.probe_headers not in records: raise SystemExit('model not in current inventory')
        pr=probe(a.probe_headers,key); records[a.probe_headers]['observed_runtime_headers']=pr
    data={'schema_version':'1.0','verified_on':dt.datetime.now(dt.timezone.utc).date().isoformat(),'last_refresh_utc':now(),'purpose':'OpenXLab Intern/浦语 ChatAPI inventory and quota metadata for LiteLLM','provider':{'name':'OpenXLab Intern / 浦语','parent_platform':'OpenXLab 浦源','api_base':API_BASE,'models_url':MODELS_URL,'chat_url':CHAT_URL,'claude_messages_url':CLAUDE_URL,'api_key_env':'OPENXLAB_INTERN_API_KEY','account_url_env':ACCOUNT_URL_ENV,'account_url':(entitle or {}).get('url'),'openai_compatible_chat':True,'claude_like_api':True},'account_billing':billing(mode,resolved_from),'entitlement_resolution':{'mode':mode,'resolved_from':resolved_from,'resolved_at':now(),'account_url':(entitle or {}).get('url'),'attempts':(entitle or {}).get('attempts') or [],'note':'Entitlement priority: --billing-mode flag, then authenticated account/plan source, then previously confirmed mode. billing_mode=unknown is never written.'},'public_quota':rates(),'credential_semantics':{'type':'Intern API Token','authorization':'Authorization: Bearer <token>','documented_validity_months':6,'generic_openxlab_ak_sk_is_separate':True,'source':AUTH_DOC},'alias_semantics':{'intern-latest':'currently points to intern-s2-preview-397b','internvl3.5-latest':'currently points to internvl3.5-241b-a28b','prefer_pinned_versions_for_reproducible_routing':True},'live_models_snapshot':snap,'probe_snapshot':pr,'source_priority':['Authenticated account/plan source for entitlement (when available)','Authenticated Intern GET /api/v1/models','Official Intern model-list docs','Official Intern Chat docs','Official Intern authentication docs','Optional inference response headers'],'diagnostics':{'billing_confirmation_required_for_strict_zero_cost_router':False,'entitlement_mode':mode},'counts':{'models':len(records),'moving_aliases':sum(1 for r in records.values() if r.get('moving_alias')),'billing_confirmed_free_models':len(records) if mode=='free' else 0},
      'limit_semantics':{'throughput':{'rpm':30,'rps':None,'tpm':None,'rpm_scope':'per_user'},'hard_usage_windows':{'rpd':None,'requests_per_month':None,'error_code_frequency_failure':'-20053'},'credit_allowance':{'usd':None if mode!='free' else 0,'window':None,'reset_policy':'no universal price schedule published; strict-$0 routing only under an account-confirmed free entitlement (billing.mode==free)'},'capacity_estimates':None,'notes':['30 RPM per user is a documented public default; higher limits on request','-20053 fires on exceeding requests/minute OR tokens/minute; no universal numeric TPM published','derived 1800/h = math from 30 RPM sustained, is_hard_rpd false; not an RPD/monthly quota','moving *-latest aliases resolve per live /models ref_model; aliases and pinned IDs are kept separate and pinned IDs are preferred for routing','/models is the candidate catalog, NOT proof of zero billing; entitlement comes from the account/plan source or an explicit --billing-mode','Intern API tokens documented valid 6 months','generic OpenXLab AK/SK (content platform) is separate from this Bearer Intern token']},'raw_source_responses':raw_source_responses,'models':[records[k] for k in sorted(records)]}
    save(a.json,data); print(f'Updated: {a.json}'); print(f'Models: {len(records)}'); print('Public default: 30 RPM/user'); print('Billing mode:',mode,'('+resolved_from+')'); print('API token validity: 6 months')
    y=yaml(data,a.litellm_pinned_only)
    if a.write_litellm: a.write_litellm.write_text(y+'\n',encoding='utf-8'); print('Wrote:',a.write_litellm)
    if a.print_litellm: print('\n'+y,end='')
    return 0

if __name__=='__main__': raise SystemExit(main())