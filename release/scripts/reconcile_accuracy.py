#!/usr/bin/env python3
"""Reviewer task B: reconcile the LLM-direction 'accuracy' vs its positive Sharpe.

The apparent paradox is a definitional one. The LLM abstains (direction = 0) on
the majority of activated decisions; counting those abstentions as 'wrong'
produces a low all-decision accuracy (~0.24), while the *trading* performance is
computed only on the decisions the LLM actually acts on. This script reports both
quantities side by side so the paper can state them unambiguously.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scearl.agent import PropagationAgent
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.kg import SupplyChainKG
from scearl.policy import baseline_llm_only
from scearl.backtest import perf_metrics
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions


def split_stats(env, name):
    o = env.all_obs()
    fwd = np.array([it["fwd"] for it in env.stream])
    ldir = np.sign(o[:, 4])
    posmap = {0: 0.0, 1: 1.0, 2: -1.0}
    acts = baseline_llm_only(env)
    pos = np.array([posmap[a] for a in acts])
    traded = pos != 0
    pnl, dec = evaluate_actions(env, acts)
    mm = perf_metrics(pnl, decisions=dec, hold_days=3)
    return {
        "split": name,
        "n_activated": int(len(fwd)),
        "frac_abstain": float((ldir == 0).mean()),
        "acc_all_incl_abstain": float((ldir == np.sign(fwd)).mean()),
        "n_traded": int(traded.sum()),
        "acc_on_traded": float((np.sign(pos[traded]) == np.sign(fwd[traded])).mean()) if traded.any() else 0.0,
        "hit_rate_traded": float(mm["hit_rate"]),
        "sharpe": float(mm["sharpe"]),
    }


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/uploaded.yaml")
    args = ap.parse_args(); cfg = load_config(args.config); set_seed(cfg["seed"])
    m = load_market(cfg); kg = SupplyChainKG(m, cfg); ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, 3, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, 3, True)
    rows = [split_stats(tr, "train"), split_stats(te, "test")]
    print(f"{'split':6s} {'nAct':>5s} {'abstain':>8s} {'accAll':>7s} {'nTrd':>5s} {'accTrd':>7s} {'hit':>6s} {'Sharpe':>7s}")
    for r in rows:
        print(f"{r['split']:6s} {r['n_activated']:5d} {r['frac_abstain']:8.3f} "
              f"{r['acc_all_incl_abstain']:7.3f} {r['n_traded']:5d} {r['acc_on_traded']:7.3f} "
              f"{r['hit_rate_traded']:6.3f} {r['sharpe']:7.3f}")
    od = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], "reconcile"))
    save_json(rows, os.path.join(od, "accuracy_reconcile.json"))
    print("\nKey point: low 'all-decision accuracy' is driven by abstentions "
          "(direction=0); trading metrics use only non-abstained decisions.")
    print(f"[done] -> {od}/accuracy_reconcile.json")


if __name__ == "__main__":
    main()
