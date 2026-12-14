#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime as dt, json, math, os, re, sys, urllib.parse, urllib.request, urllib.error
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import fs, http, parse  # noqa: E402
from common.contracts import capability, route_contract  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "cloudflare_workers_ai_free_models.json"
CF_API = "https://api.cloudflare.com/client/v4"
PRICING_URL = "https://developers.cloudflare.com/workers-ai/platform/pricing/"
LIMITS_URL = "https://developers.cloudflare.com/workers-ai/platform/limits/"
FREE_NEURONS_FALLBACK = 10000
PAID_REQUIRED_FALLBACK = {
    "@cf/moonshotai/kimi-k2.6","@cf/moonshotai/kimi-k2.7-code",
    "@cf/zai-org/glm-5.2","@cf/zai-org/glm-5.3-flash","@cf/zai-org/glm-5.3",
    "@cf/deepseek-ai/deepseek-v4-flash-0731","@cf/deepseek-ai/deepseek-v4-pro-0813",
}
TASK_RPM = {
    "automatic speech recognition":720,"image classification":3000,"image-to-text":720,
    "object detection":3000,"summarization":1500,"text classification":2000,
    "text embeddings":3000,"text generation":300,"text-to-image":720,"translation":720,
}
MODEL_RPM = {
    "@cf/baai/bge-large-en-v1.5":1500,
    "@hf/thebloke/mistral-7b-instruct-v0.1-awq":400,
    "@cf/microsoft/phi-2":720,"@cf/qwen/qwen1.5-0.5b-chat":1500,
    "@cf/qwen/qwen1.5-1.8b-chat":720,"@cf/qwen/qwen1.5-14b-chat-awq":150,
    "@cf/tinyllama/tinyllama-1.1b-chat-v1.0":720,
    "@cf/runwayml/stable-diffusion-v1-5-img2img":1500,
    "@cf/moonshotai/kimi-k2.6":20,"@cf/moonshotai/kimi-k2.7-code":20,
    "@cf/zai-org/glm-5.2":20,
}
PROFILES = {
    "light_chat":{"input_tokens":1000,"output_tokens":500},
    "normal_chat":{"input_tokens":4000,"output_tokens":1000},
    "agentic_coding":{"input_tokens":16000,"output_tokens":4000},
}

now_utc = fs.now_utc

def next_reset():
    now=dt.datetime.now(dt.timezone.utc)
    d=(now+dt.timedelta(days=1)).date()
    return dt.datetime.combine(d,dt.time.min,tzinfo=dt.timezone.utc).isoformat()

def env(*names):
    for n in names:
        if os.getenv(n): return os.getenv(n)
    return None

def cf_rows(payload):
    if not isinstance(payload,dict): return []
    if payload.get("success") is False:
        raise RuntimeError(str(payload.get("errors")))
    result=payload.get("result")
    if isinstance(result,list): return [x for x in result if isinstance(x,dict)]
    if isinstance(result,dict) and isinstance(result.get("data"),list): return result["data"]
    if isinstance(payload.get("data"),list): return payload["data"]
    return []

def fetch_models(account,token,market=False):
    out=[]; pages=[]; page=1
    while page<=500:
        q={"page":page,"per_page":100,"hide_experimental":"false"}
        if market: q["format"]="openrouter"
        url=f"{CF_API}/accounts/{account}/ai/models/search?"+urllib.parse.urlencode(q)
        payload=http.http_json(url, api_key=token)
        pages.append({"url":url,"page":page,"fetched_at":now_utc(),"payload":payload})
        rows=cf_rows(payload)
        if not rows: break
        out.extend(rows)
        if len(rows)<100: break
        page+=1
    return out,pages

def mid(row):
    for k in ("id","name","model","model_id"):
        v=row.get(k)
        if isinstance(v,str) and v.startswith("@"): return v
    return None

def merge_catalog(native,market):
    out={}
    for r in native:
        m=mid(r)
        if m: out.setdefault(m,{})["native"]=r
    for r in market:
        m=mid(r)
        if m: out.setdefault(m,{})["openrouter_format"]=r
    return out

class Tables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.tables=[]; self.t=self.r=self.c=None
    def handle_starttag(self,tag,attrs):
        if tag=="table": self.t=[]
        elif tag=="tr" and self.t is not None: self.r=[]
        elif tag in ("th","td") and self.r is not None: self.c=[]
        elif tag=="br" and self.c is not None: self.c.append("\n")
    def handle_data(self,d):
        if self.c is not None: self.c.append(d)
    def handle_endtag(self,tag):
        if tag in ("th","td") and self.c is not None:
            self.r.append(re.sub(r"[ \t]+"," ","".join(self.c)).strip()); self.c=None
        elif tag=="tr" and self.r is not None:
            if self.r: self.t.append(self.r)
            self.r=None
        elif tag=="table" and self.t is not None:
            if self.t: self.tables.append(self.t)
            self.t=None

def parse_neurons(s):
    out={"raw":s}
    pats={
      "input_neurons_per_m_tokens":r"([\d,.]+)\s+neurons?\s+per\s+M\s+input\s+tokens",
      "cached_input_neurons_per_m_tokens":r"([\d,.]+)\s+neurons?\s+per\s+M\s+cached\s+input\s+tokens",
      "output_neurons_per_m_tokens":r"([\d,.]+)\s+neurons?\s+per\s+M\s+output\s+tokens",
      "neurons_per_audio_minute":r"([\d,.]+)\s+neurons?\s+per\s+audio\s+minute",
      "neurons_per_1k_characters":r"([\d,.]+)\s+neurons?\s+per\s+1k\s+characters",
    }
    for k,p in pats.items():
        m=re.search(p,s,re.I)
        if m: out[k]=float(m.group(1).replace(",",""))
    return out

def parse_paid_required(plain):
    p=re.search(
        r"[Ss]ome models require a paid billing method[-:.\s,]*"
        r"(?:(?:this applies to|these models)?\s*:?\s*)"
        r"(.*?)(?:\s\.|\.|You can access these models)",
        plain,
    )
    seg=p.group(1) if p else ""
    models=set(re.findall(r"@cf/[A-Za-z0-9._/-]+",seg))
    if not models:
        i=plain.lower().find("paid billing method")
        if i<0: return set()
        models=set(re.findall(r"@cf/[A-Za-z0-9._/-]+",plain[i:i+6000]))
    return models

def pricing_snapshot(raw):
    html=http.http_text(PRICING_URL)
    raw["pricing_page"]={"url":PRICING_URL,"fetched_at":now_utc(),"body":html}
    p=Tables(); p.feed(html); models={}
    for table in p.tables:
        if not table: continue
        hdr=[x.lower() for x in table[0]]
        if len(hdr)<3 or "model" not in hdr[0] or not any("neuron" in x for x in hdr): continue
        ni=next(i for i,x in enumerate(hdr) if "neuron" in x)
        for row in table[1:]:
            if not row: continue
            m=re.search(r"@(?:cf|hf)/[A-Za-z0-9._/-]+",row[0])
            if m and ni<len(row):
                models[m.group(0)]={"neuron_pricing":parse_neurons(row[ni]),"source":PRICING_URL}
    plain=re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",html))
    alloc=FREE_NEURONS_FALLBACK
    m=re.search(r"free allocation.{0,120}?([\d,]+)\s+Neurons\s+per\s+day",plain,re.I)
    if m: alloc=int(m.group(1).replace(",",""))
    paid=parse_paid_required(plain) or set(PAID_REQUIRED_FALLBACK)
    return {"free_neurons_per_day":alloc,"paid_billing_required_models":sorted(paid),"per_model":models,"source":PRICING_URL,"refreshed_at":now_utc()}

def parse_rpm_tables(html):
    p=Tables(); p.feed(html)
    task_rpm={}; model_rpm={}
    for table in p.tables:
        if not table: continue
        hdr=[x.lower() for x in table[0]]
        ri=next((i for i,x in enumerate(hdr) if "rpm" in x), None)
        if ri is None: continue
        for row in table[1:]:
            if len(row)<=ri: continue
            num=re.match(r"([\d,]+)",row[ri].replace(" ",""))
            if not num: continue
            v=int(num.group(1).replace(",",""))
            if v<=0: continue
            m=re.search(r"@(?:cf|hf)/[A-Za-z0-9._/-]+",row[0])
            if m: model_rpm[m.group(0)]=v
            else:
                t=norm_task(row[0])
                if t: task_rpm[t]=v
    return task_rpm,model_rpm

def rpm_snapshot(raw,task_rpm,model_rpm):
    html=http.http_text(LIMITS_URL)
    raw["limits_page"]={"url":LIMITS_URL,"fetched_at":now_utc(),"body":html}
    pt,pm=parse_rpm_tables(html)
    return {"task_rpm":{**task_rpm,**pt},"model_rpm":{**model_rpm,**pm},
            "parsed_task_rpm":pt,"parsed_model_rpm":pm,"source":LIMITS_URL,"refreshed_at":now_utc()}

def live_in_catalog(sources):
    return bool(sources.get("native"))

def free_eligible(live,m,paid):
    return live and m not in paid

def task_of(r):
    for k in ("task","task_name","taskName"):
        v=r.get(k)
        if isinstance(v,str): return v
        if isinstance(v,dict):
            for kk in ("name","id","title"):
                if isinstance(v.get(kk),str): return v[kk]
    return None

def norm_task(v):
    if not v:return None
    s=re.sub(r"\s+"," ",v.lower().replace("_"," ").replace("-"," ")).strip()
    aliases={"chat":"text generation","embeddings":"text embeddings","image to text":"image-to-text","text to image":"text-to-image","speech recognition":"automatic speech recognition"}
    return aliases.get(s,s)

def pick(rows,*keys):
    for r in rows:
        for k in keys:
            if r.get(k) is not None:return r[k]
    return None

def capacity(p,daily):
    if not p:return None
    i=p.get("input_neurons_per_m_tokens"); o=p.get("output_neurons_per_m_tokens")
    if i is None or o is None:return None
    profs={}
    for n,x in PROFILES.items():
        neurons=x["input_tokens"]/1e6*i+x["output_tokens"]/1e6*o
        req=math.floor(daily/neurons) if neurons>0 else None
        profs[n]={**x,"estimated_neurons_per_request":round(neurons,6),"estimated_requests_per_day_from_neuron_budget":req,"estimated_requests_per_30d":req*30 if req else None,"is_hard_rpd":False}
    return {"method":"published_neuron_conversion","profiles":profs}

# Cloudflare per-model JSON Mode allowlist.  Not all models support it.
# JSON Mode cannot be used with streaming on Cloudflare Workers AI.
JSON_MODE_ALLOWLIST = frozenset({
    "@cf/meta/llama-3.3-70b-instruct-fp8",
    "@cf/meta/llama-3.1-8b-instruct-fp8",
    "@cf/meta/llama-3.1-8b-instruct",
    "@cf/meta/llama-3.1-70b-instruct-fp8",
    "@cf/meta/llama-3.2-3b-instruct-fp8",
    "@cf/meta/llama-3.2-1b-instruct-fp8",
    "@cf/meta/llama-3.2-11b-vision-instruct-fp8",
    "@cf/meta/llama-3.2-90b-vision-instruct-fp8",
    "@cf/qwen/qwen1.5-14b-chat-awq",
    "@cf/qwen/qwen2.5-coder-7b-instruct",
    "@cf/microsoft/phi-2",
})

def route_contract_cf(mid, supported_params):
    has_json_mode = mid in JSON_MODE_ALLOWLIST or "response_format" in (supported_params or [])
    return route_contract(
        protocol="openai_chat",
        json_object=capability("documented", wire="response_format.json_object", enforcement="json_syntax",
                               streaming=False, source="https://developers.cloudflare.com/workers-ai/",
                               note="JSON Mode not supported with streaming on Cloudflare Workers AI")
                    if has_json_mode else capability("unsupported"),
        json_schema=capability("unsupported", note="Cloudflare Workers AI does not support json_schema response_format"),
        tools=capability("reported", source="https://developers.cloudflare.com/workers-ai/"),
        reasoning={"supported": None, "default": "unknown", "minimum": "unknown",
                   "can_disable": None, "disable_wire": None, "response_fields": [],
                   "shares_completion_budget": None},
    )

def normalize(m,sources,price,daily,paid,task_rpm,model_rpm):
    n=sources.get("native") or {}; o=sources.get("openrouter_format") or {}; rows=[n,o]
    task=norm_task(task_of(n) or task_of(o))
    rpm=model_rpm.get(m,task_rpm.get(task))
    arch=pick(rows,"architecture") or {}
    supported=pick(rows,"supported_parameters","supportedParameters") or []
    if not isinstance(arch,dict):arch={}
    if not isinstance(supported,list):supported=[]
    live=live_in_catalog(sources)
    access=free_eligible(live,m,paid)
    base="https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1"
    return {
      "id":m,"name":pick(rows,"name","display_name"),"description":pick(rows,"description"),
      "task":task,"context_window_tokens":pick(rows,"context_length","context_window","max_context_length"),
      "max_completion_tokens":pick(rows,"max_completion_tokens","max_tokens","max_output_tokens"),
      "architecture":arch,"supported_parameters":supported,
      "live_catalog_model":live,
      "free_plan_access":access,
      "free_plan_access_reason":"included_in_workers_free" if access else ("requires_paid_billing_method" if m in paid else "not_in_live_catalog"),
      "daily_free_budget":{"neurons":daily,"shared_across_models":True,"reset":{"frequency":"daily","clock":"00:00","timezone":"UTC","next_reset_at":next_reset()}},
      "rate_limits":{"rpm":rpm,"rpd":None,"tpm":None,"tpd":None,"source":LIMITS_URL},
      "pricing":price,"capacity_estimates":capacity((price or {}).get("neuron_pricing"),daily),
      "route_contract":route_contract_cf(m, supported),
      "litellm":{
        "recommended":{"provider":"openai","model":f"openai/{m}","api_base":base,"api_key_env":"CLOUDFLARE_API_TOKEN"},
        "native":{"provider":"cloudflare","model":f"cloudflare/{m}","api_key_env":"CLOUDFLARE_API_KEY","account_id_env":"CLOUDFLARE_ACCOUNT_ID"}
      },
      "raw_catalog":sources
    }

def fetch_usage(account,token,raw):
    today=dt.datetime.now(dt.timezone.utc).date().isoformat()
    url=f"{CF_API}/accounts/{account}/billable/usage?"+urllib.parse.urlencode({"from":today,"to":today})
    payload=http.http_json(url, api_key=token); raw["usage"]={"url":url,"fetched_at":now_utc(),"body":payload}; rows=[]
    for r in payload.get("result",[]) if isinstance(payload,dict) else []:
        if isinstance(r,dict) and ("workers ai" in json.dumps(r).lower() or "neuron" in json.dumps(r).lower()): rows.append(r)
    return {"source":url,"retrieved_at":now_utc(),"records":rows,"note":"Alpha/Restricted Cloudflare billing-usage API; may be unavailable to normal tokens."}

def yaml(data,mode):
    lines=["model_list:"]
    for r in data.get("models",[]):
        if not r.get("free_plan_access") or r.get("task")!="text generation":continue
        m=r["id"]; lines += [f"  - model_name: {json.dumps(m)}","    litellm_params:"]
        if mode=="native":
            lines += [f"      model: {json.dumps('cloudflare/'+m)}","      api_key: os.environ/CLOUDFLARE_API_KEY","      account_id: os.environ/CLOUDFLARE_ACCOUNT_ID"]
        else:
            lines += [f"      model: {json.dumps('openai/'+m)}","      api_base: os.environ/CLOUDFLARE_WORKERS_AI_OPENAI_BASE","      api_key: os.environ/CLOUDFLARE_API_TOKEN"]
        rpm=(r.get("rate_limits") or {}).get("rpm")
        if rpm is not None:lines.append(f"      rpm: {int(rpm)}")
        lines.append("    # Shared 10,000 Neurons/day account budget; resets 00:00 UTC.")
        normal=((r.get("capacity_estimates") or {}).get("profiles") or {}).get("normal_chat")
        if normal:lines.append(f"    # ~{normal['estimated_requests_per_day_from_neuron_budget']} requests/day at 4K-in + 1K-out (estimate, not RPD).")
        lines.append("")
    return "\n".join(lines).rstrip()+"\n"


def sanitize_inventory(value, account=None, token=None):
    # Persist catalog evidence, not account-identifying URLs or secrets.
    if isinstance(value, str):
        value = re.sub(r"(?i)(/accounts/)[a-f0-9]{32}(?=/|\\?|$)",
                       r"\\g<1>{ACCOUNT_ID}", value)
        if account:
            value = value.replace(account, "{ACCOUNT_ID}")
        if token:
            value = value.replace(token, "[REDACTED]")
        return value
    if isinstance(value, dict):
        return {key: sanitize_inventory(item, account, token) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_inventory(item, account, token) for item in value]
    return value


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--json",type=Path,default=DEFAULT_JSON); a.add_argument("--no-model-refresh",action="store_true")
    a.add_argument("--no-pricing-refresh",action="store_true"); a.add_argument("--fetch-account-usage",action="store_true")
    a.add_argument("--litellm-mode",choices=("openai-compatible","native"),default="openai-compatible")
    a.add_argument("--print-litellm",action="store_true"); a.add_argument("--write-litellm",type=Path)
    args=a.parse_args(); old=fs.load_json(args.json)
    raw_source_responses=dict(old.get("raw_source_responses") or {})
    account=env("CLOUDFLARE_ACCOUNT_ID","CF_ACCOUNT_ID"); token=env("CLOUDFLARE_API_TOKEN","CLOUDFLARE_API_KEY","CF_API_TOKEN")
    if not args.no_model_refresh and not(account and token): raise SystemExit("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.")
    ps=old.get("pricing_snapshot") if args.no_pricing_refresh else pricing_snapshot(raw_source_responses)
    if not ps: ps={"free_neurons_per_day":10000,"paid_billing_required_models":sorted(PAID_REQUIRED_FALLBACK),"per_model":{}}
    daily=int(ps.get("free_neurons_per_day",10000)); paid=set(ps.get("paid_billing_required_models",[])); prices=ps.get("per_model") or {}
    rp=old.get("rpm_snapshot") if args.no_pricing_refresh else rpm_snapshot(raw_source_responses,TASK_RPM,MODEL_RPM)
    if not rp: rp={"task_rpm":dict(TASK_RPM),"model_rpm":dict(MODEL_RPM)}
    task_rpm=rp.get("task_rpm") or TASK_RPM; model_rpm=rp.get("model_rpm") or MODEL_RPM
    if args.no_model_refresh:
        records={x["id"]:x for x in old.get("models",[]) if isinstance(x,dict) and x.get("id")}
    else:
        native_rows,native_pages=fetch_models(account,token,False)
        market_rows,market_pages=fetch_models(account,token,True)
        raw_source_responses["models_search"]={
          "endpoint":f"{CF_API}/accounts/{{ACCOUNT_ID}}/ai/models/search",
          "native":{"format":"native","fetched_at":now_utc(),"page_count":len(native_pages),"pages":native_pages},
          "openrouter":{"format":"openrouter","fetched_at":now_utc(),"page_count":len(market_pages),"pages":market_pages},
        }
        merged=merge_catalog(native_rows,market_rows)
        records={m:normalize(m,s,prices.get(m),daily,paid,task_rpm,model_rpm) for m,s in merged.items()}
    usage=None
    if args.fetch_account_usage:
        try:usage=fetch_usage(account,token,raw_source_responses)
        except Exception as e:usage={"status":"unavailable_or_unauthorized","error":str(e)}
    data={
      "schema_version":"1.0","verified_on":dt.datetime.now(dt.timezone.utc).date().isoformat(),"last_refresh_utc":now_utc(),
      "purpose":"Cloudflare Workers AI Free-plan inventory and Neuron-derived capacity for LiteLLM",
      "provider":{"name":"Cloudflare Workers AI","api_root":CF_API,"models_api":f"{CF_API}/accounts/{{ACCOUNT_ID}}/ai/models/search","api_token_env":"CLOUDFLARE_API_TOKEN","account_id_env":"CLOUDFLARE_ACCOUNT_ID"},
      "free_allocation":{"neurons_per_day":daily,"scope":"account_shared_across_models","reset":{"frequency":"daily","clock":"00:00","timezone":"UTC","next_reset_at":next_reset()},"hard_rpd":None,"source":PRICING_URL},
      "quota_semantics":{"requests_per_day_estimates_are_derived":True,"rpm_is_separate":True,"daily_budget_unit":"neurons"},
      "request_profiles":PROFILES,"task_rate_limits_rpm":task_rpm,"model_rate_limit_overrides_rpm":model_rpm,"rpm_snapshot":rp,
      "pricing_snapshot":ps,"account_usage_snapshot":usage,
      "raw_source_responses":raw_source_responses,
      "diagnostics":{"paid_billing_required_models":sorted(paid)},
      "counts":{"all_catalog_models":len(records),"free_plan_models":sum(1 for r in records.values() if r.get("free_plan_access")),"free_text_generation_models":sum(1 for r in records.values() if r.get("free_plan_access") and r.get("task")=="text generation")},
      "models":[records[m] for m in sorted(records)]
    }
    data["limit_semantics"]={
      "throughput":{"rpm":"task_model_specific","rps":None,"tpm":None},
      "hard_usage_windows":{"rpd":None,"requests_per_month":None,"reset":{"type":"daily","timezone":"UTC","next_reset_at":None,"rule":"10,000 Neurons/day/account shared across models; resets exactly 00:00 UTC (see free_allocation.reset). RPD itself is none."}},
      "credit_allowance":{"usd":None,"window":"day","reset_policy":"10,000 Neurons/day account allocation on Workers Free; when exhausted, further inference fails (does not become billable)."},
      "capacity_estimates":{"note":"Requests/day are DERIVED from Neurons/request (published per-M input/output neuron costs), not RPD quotas — see capacity_estimates.profiles."},
      "notes":["RPM is separate from the Neuron budget and is task- or model-specific (default text generation 300); values parsed from the live limits page with static fallback for gaps.","Paid-billing-only models are excluded from the free pool (diagnostics.paid_billing_required_models); eligibility is live_catalog_model AND id not in paid list.","Positive neuron_pricing does not by itself mark a model paid — free-eligible models consume the shared free_allocation budget.","Per-request capacity figures are DERIVED estimates from neuron pricing, never RPD quotas."],
    }
    data = sanitize_inventory(data, account, token)
    fs.save_json(args.json,data); print(f"Updated: {args.json}"); print(f"Free allocation: {daily:,} Neurons/day; reset 00:00 UTC")
    y=yaml(data,args.litellm_mode)
    if args.write_litellm:args.write_litellm.write_text(y); print(f"Wrote: {args.write_litellm}")
    if args.print_litellm:print("\n"+y,end="")

if __name__=="__main__": raise SystemExit(main())