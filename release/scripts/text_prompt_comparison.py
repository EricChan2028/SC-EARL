#!/usr/bin/env python3
from __future__ import annotations
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scearl.utils import load_config, set_seed, time_splits, ensure_dir, save_json
from scearl.data import load_market
from scearl.kg import SupplyChainKG
from scearl.agent import PropagationAgent
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.policy import baseline_llm_only, baseline_graph_only
from scearl.backtest import perf_metrics
from run_experiment import evaluate_actions
import numpy as np


def run(cfg_path, label):
    cfg=load_config(cfg_path); set_seed(cfg['seed'])
    m=load_market(cfg); kg=SupplyChainKG(m,cfg); ag=PropagationAgent(cfg)
    sp=time_splits(m.dates,cfg['data']['train_ratio'],cfg['data']['valid_ratio'])
    tr=EventTradingEnv(m,kg,ag,cfg,sp.train,3,True)
    te=EventTradingEnv(m,kg,ag,cfg,sp.test,3,True)
    fu=RobustFusionTrader(cfg).fit(tr)
    res={}
    for name, acts in [
        ('SC-EARL', fu.act(te)),
        ('LLMOnly', baseline_llm_only(te)),
        ('GraphOnly', baseline_graph_only(te)),
    ]:
        p,d=evaluate_actions(te,acts); mm=perf_metrics(p,decisions=d,hold_days=3)
        res[name]={k: float(v) if isinstance(v,(float,np.floating)) else int(v) for k,v in mm.items()}
    # diagnostics: abstentions / text coverage
    obs=te.all_obs(); ldir=np.sign(obs[:,4])
    res['_diag']={
        'n_train_decisions': len(tr.stream), 'n_test_decisions': len(te.stream),
        'test_llm_abstain_frac': float((ldir==0).mean()),
        'test_with_title_frac': float(np.mean([bool(it.get('announcement_title','')) for it in te.stream])),
        'cache_size': len(ag._cache),
        'prompt_mode': cfg['agent'].get('prompt_mode','coarse'),
    }
    ag.flush()
    return res

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--coarse',default='configs/uploaded.yaml'); ap.add_argument('--text',default='configs/uploaded_text.yaml')
    args=ap.parse_args(); out=ensure_dir('outputs/text_prompt')
    allres={}
    for label,path in [('coarse',args.coarse),('text',args.text)]:
        print('RUN',label,path,flush=True)
        allres[label]=run(path,label)
        print(json.dumps(allres[label],indent=2),flush=True)
    save_json(allres, os.path.join(out,'text_prompt_comparison.json'))
    print('[done] ->',os.path.join(out,'text_prompt_comparison.json'))
