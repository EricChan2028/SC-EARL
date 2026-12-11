#!/usr/bin/env python3
"""Instance-grounded event-text LLM gate (reviewer A).

Instead of relation-level bucket prompts, query Qwen once per real event using the
actual announcement title/summary/company/industry. The LLM returns a materiality
confidence in [0,1]. This event-level confidence gates all activated target trades.
This directly tests whether real announcement text improves over the coarse bucket
LLM gate and over structural/proxy gates, while keeping calls bounded (~350).
"""
from __future__ import annotations
import os, sys, json, hashlib, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openai import OpenAI
from scearl.utils import load_config, set_seed, time_splits, ensure_dir, load_json, save_json
from scearl.data import load_market
from scearl.kg import SupplyChainKG
from scearl.agent import PropagationAgent
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.backtest import perf_metrics
from run_experiment import evaluate_actions

SYSTEM = (
    "You are a senior Chinese A-share event-driven equity analyst. Given a real corporate announcement, "
    "estimate whether the event is MATERIAL enough to create tradable spillover through a supply-chain graph "
    "over the next 1-5 trading days. Do NOT predict the trade direction. Return compact JSON only: "
    "{\"materiality_confidence\": float in [0,1], \"rationale\": str}. Use the full 0.00-1.00 range and avoid defaulting to coarse values like 0.3 or 0.8. Score with a rubric: concreteness of announcement, economic scale, firm specificity, supply-chain spillover plausibility, recency/match quality. High confidence means the event is concrete, "
    "economically material, firm-specific, and likely to propagate; low confidence means routine, vague, stale, or weakly matched."
)

def key(s): return hashlib.sha1(s.encode('utf-8')).hexdigest()

def qwen_materiality(client, model, row, cache):
    title=str(row.get('announcement_title','') or '')
    summ=str(row.get('announcement_summary','') or '')
    text=str(row.get('announcement_text','') or '')
    if not (title or summ or text):
        return 0.0, 'no_text'
    payload=(f"company={row.get('company_name','')}; ticker={row.get('ticker','')}; industry={row.get('industry','')}; "
             f"event_type={row.get('etype','')}; sign={row.get('sign','')}; title={title[:220]}; "
             f"summary={summ[:360]}; text={(text or summ or title)[:800]}; match_strategy={row.get('match_strategy','')}; "
             f"text_match_lag={row.get('text_match_lag','')}")
    k=key(payload)
    if k in cache:
        obj=cache[k]; return float(obj.get('materiality_confidence',0)), obj.get('rationale','cached')
    resp=client.chat.completions.create(model=model, messages=[{'role':'system','content':SYSTEM},{'role':'user','content':payload}], temperature=0.0, max_tokens=180)
    out=resp.choices[0].message.content.strip()
    try:
        start,end=out.find('{'),out.rfind('}')+1
        obj=json.loads(out[start:end])
        conf=float(obj.get('materiality_confidence',0.0)); conf=max(0,min(1,conf))
        rat=str(obj.get('rationale',''))[:200]
    except Exception:
        conf,rat=0.0,'parse_error:'+out[:80]
    cache[k]={'materiality_confidence':conf,'rationale':rat}
    if len(cache)%25==0: save_json(cache,'outputs/text_event_gate_v2/qwen_event_cache.json')
    return conf,rat

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='configs/uploaded.yaml')
    args=ap.parse_args(); cfg=load_config(args.config); set_seed(cfg['seed'])
    out=ensure_dir('outputs/text_event_gate_v2')
    keyenv=os.environ.get('DASHSCOPE_API_KEY','')
    if not keyenv: raise RuntimeError('DASHSCOPE_API_KEY required')
    client=OpenAI(api_key=keyenv, base_url=cfg['agent']['api_base']); model=cfg['agent']['model']
    # read full text events directly
    ev=pd.read_csv('data_uploaded/events.csv')
    cache=load_json(f'{out}/qwen_event_cache.json',default={}) or {}
    confs={}
    for i,row in ev.iterrows():
        ident=(str(row['date']), str(row['ticker']).zfill(6), str(row['etype']))
        conf,rat=qwen_materiality(client, model, row, cache)
        confs[ident]=conf
        if (i+1)%50==0: print('queried',i+1,'events cache',len(cache),flush=True)
    save_json(cache,f'{out}/qwen_event_cache.json')
    # Build normal env; replace LLM confidence feature by event-text confidence for gating
    m=load_market(cfg); kg=SupplyChainKG(m,cfg); ag=PropagationAgent(cfg)
    sp=time_splits(m.dates,cfg['data']['train_ratio'],cfg['data']['valid_ratio'])
    tr=EventTradingEnv(m,kg,ag,cfg,sp.train,3,True); te=EventTradingEnv(m,kg,ag,cfg,sp.test,3,True)
    # Fit graph sign on train
    gp_tr=np.array([it.get('graph_potential_obs',it['graph_potential']) for it in tr.stream]); f_tr=np.array([it['fwd'] for it in tr.stream])
    beta=1.0 if (np.sign(gp_tr)*f_tr).mean()>=0 else -1.0
    def event_conf(it):
        ident=(str(pd.Timestamp(it['date']).date()), str(it['source']).zfill(6), str(it['etype']))
        return confs.get(ident,0.0)
    lc_tr=np.array([event_conf(it) for it in tr.stream]); lc_te=np.array([event_conf(it) for it in te.stream])
    gp_te=np.array([it.get('graph_potential_obs',it['graph_potential']) for it in te.stream]); f_te=np.array([it['fwd'] for it in te.stream])
    # threshold selected on train from grid by per-traded Sharpe
    def sharpe(p):
        p=p[p!=0]
        return p.mean()/(p.std()+1e-9)*np.sqrt(252) if len(p)>1 and p.std()>0 else 0.0
    best=(None,-999)
    for thr in [0.2,0.3,0.4,0.5,0.6,0.7,0.8]:
        pos=np.where(lc_tr>=thr,beta*np.sign(gp_tr),0.0); s=sharpe(pos*f_tr)
        if s>best[1]: best=(thr,s)
    thr=best[0]
    results={}
    for name,score in [('EventText-Qwen gate',lc_te),('Structural |phi| gate',np.abs(gp_te))]:
        if name.startswith('Structural'):
            # match text gate selectivity
            frac=float((lc_te>=thr).mean()); k=max(1,int(round(frac*len(score)))); t=np.sort(score)[::-1][min(k,len(score))-1]
            mask=score>=t
        else:
            mask=score>=thr
        acts=np.where(mask,np.where(beta*np.sign(gp_te)>0,1,2),0)
        p,d=evaluate_actions(te,acts); mm=perf_metrics(p,decisions=d,hold_days=3)
        results[name]={k:(float(v) if isinstance(v,(float,np.floating)) else int(v)) for k,v in mm.items()}
    results['_diag']={'threshold':float(thr),'train_sharpe_at_thr':float(best[1]),'test_text_coverage':float(np.mean(lc_te>0)),'n_event_cache':len(cache)}
    save_json(results,f'{out}/event_text_gate_results.json')
    print(json.dumps(results,indent=2,ensure_ascii=False))
    print('[done] ->',f'{out}/event_text_gate_results.json')
if __name__=='__main__': main()
