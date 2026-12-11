#!/usr/bin/env python3
"""Multi-seed runner: reports mean +/- std and a paired Wilcoxon test of
SC-EARL vs each baseline (required statistical rigor for the paper).

Usage:
    python scripts/run_multiseed.py --config configs/default.yaml --seeds 5
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics, propagation_hit_rate
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.kg import SupplyChainKG
from scearl.policy import (baseline_buy_and_hold, baseline_graph_only,
                           baseline_llm_only, baseline_random)
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiment import evaluate_actions, train_ppo  # noqa: E402


def one_run(cfg, use_llm=True):
    set_seed(cfg["seed"])
    market = load_market(cfg)
    kg = SupplyChainKG(market, cfg)
    agent = PropagationAgent(cfg)
    sp = time_splits(market.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    hold = 3
    train_env = EventTradingEnv(market, kg, agent, cfg, sp.train, hold, use_llm)
    test_env = EventTradingEnv(market, kg, agent, cfg, sp.test, hold, use_llm)
    if use_llm and getattr(agent, "provider", "mock") == "mock":
        agent.calibrate(train_env.stream)
        agent._cache = {}
    if train_env.n == 0 or test_env.n == 0:
        return None
    from scearl.fusion_policy import RobustFusionTrader
    fuser = RobustFusionTrader(cfg).fit(train_env)
    a_ppo = fuser.act(test_env)
    out = {}
    main_name = "SC-EARL"
    pnl, dec = evaluate_actions(test_env, a_ppo)
    out[main_name] = (pnl, dec)
    out["GraphOnly"] = evaluate_actions(test_env, baseline_graph_only(test_env))
    out["LLMOnly"] = evaluate_actions(test_env, baseline_llm_only(test_env))
    out["BuyHold"] = evaluate_actions(test_env, baseline_buy_and_hold(test_env))
    out["Random"] = evaluate_actions(test_env, baseline_random(test_env, cfg["seed"]))
    metrics = {}
    daily = {}
    for name, (p, d) in out.items():
        m = perf_metrics(p, decisions=d, hold_days=hold)
        m["propagation_hit_rate"] = propagation_hit_rate(d, market)
        metrics[name] = m
        from scearl.backtest import daily_portfolio_returns
        daily[name] = daily_portfolio_returns(p, d, hold).values
    return metrics, daily


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    base_cfg = load_config(args.config)
    agg = defaultdict(lambda: defaultdict(list))
    daily_main = []
    daily_base = defaultdict(list)
    for s in range(args.seeds):
        cfg = dict(base_cfg)
        cfg = load_config(args.config)
        cfg["seed"] = base_cfg["seed"] + s
        res = one_run(cfg, use_llm=not args.no_llm)
        if res is None:
            print(f"[seed {s}] empty stream, skipped")
            continue
        metrics, daily = res
        for name, m in metrics.items():
            for k, v in m.items():
                agg[name][k].append(v)
        daily_main.append(daily["SC-EARL"])
        for b in ["GraphOnly", "LLMOnly", "BuyHold", "Random"]:
            daily_base[b].append(daily[b])
        print(f"[seed {s}] SC-EARL Sharpe={metrics['SC-EARL']['sharpe']:.3f} "
              f"Hit={metrics['SC-EARL']['hit_rate']:.3f}")

    print("\n==== mean +/- std over seeds ====")
    summary = {}
    for name in agg:
        summary[name] = {}
        for k in agg[name]:
            arr = np.asarray(agg[name][k], dtype=float)
            summary[name][k] = [float(arr.mean()), float(arr.std(ddof=0))]
        print(f"{name:12s} Sharpe={summary[name]['sharpe'][0]:.3f}"
              f"+/-{summary[name]['sharpe'][1]:.3f}  "
              f"Hit={summary[name]['hit_rate'][0]:.3f}"
              f"+/-{summary[name]['hit_rate'][1]:.3f}")

    # paired significance test on pooled daily returns
    try:
        from scipy.stats import wilcoxon
        main_all = np.concatenate(daily_main) if daily_main else np.array([])
        print("\n==== Wilcoxon: SC-EARL vs baseline (pooled daily returns) ====")
        for b, lst in daily_base.items():
            base_all = np.concatenate(lst) if lst else np.array([])
            n = min(len(main_all), len(base_all))
            if n > 10:
                stat, p = wilcoxon(main_all[:n], base_all[:n])
                print(f"  vs {b:10s}: W={stat:.1f}, p={p:.2e}")
    except Exception as e:
        print(f"[wilcoxon skipped] {e}")

    out_dir = ensure_dir(os.path.join(base_cfg["experiment"]["out_dir"], "multiseed"))
    save_json(summary, os.path.join(out_dir, "summary.json"))
    print(f"\n[done] summary -> {out_dir}/summary.json")


if __name__ == "__main__":
    main()
