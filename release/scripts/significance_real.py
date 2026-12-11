#!/usr/bin/env python3
"""Significance testing for a FIXED real dataset.

With real uploaded data there is a single realization, so we assess robustness by
(i) a paired Wilcoxon signed-rank test on per-decision PnL of SC-EARL vs each
baseline, and (ii) a stationary block bootstrap of the test-period PnL to get a
confidence interval on the Sharpe gap. This is the appropriate rigor when the
panel cannot be re-sampled by regenerating data.

Usage:
    python scripts/significance_real.py --config configs/uploaded.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics, propagation_hit_rate
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.gnn_baseline import train_eval_mdgnn
from scearl.kg import SupplyChainKG
from scearl.policy import (baseline_buy_and_hold, baseline_graph_only,
                           baseline_llm_only, baseline_random)
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions


def block_bootstrap_sharpe_gap(pnl_a, pnl_b, n_boot=2000, block=10, seed=0):
    """Stationary block bootstrap CI for Sharpe(a) - Sharpe(b) on aligned PnL."""
    rng = np.random.default_rng(seed)
    n = min(len(pnl_a), len(pnl_b))
    a, b = np.asarray(pnl_a)[:n], np.asarray(pnl_b)[:n]
    def sh(x):
        return x.mean() / (x.std() + 1e-9) * np.sqrt(252)
    gaps = []
    for _ in range(n_boot):
        idx = []
        while len(idx) < n:
            start = rng.integers(0, n)
            idx.extend(range(start, min(start + block, n)))
        idx = np.array(idx[:n])
        gaps.append(sh(a[idx]) - sh(b[idx]))
    gaps = np.array(gaps)
    return float(gaps.mean()), float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/uploaded.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    hold = 3

    market = load_market(cfg)
    kg = SupplyChainKG(market, cfg)
    agent = PropagationAgent(cfg)
    sp = time_splits(market.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    train_env = EventTradingEnv(market, kg, agent, cfg, sp.train, hold, True)
    test_env = EventTradingEnv(market, kg, agent, cfg, sp.test, hold, True)
    if getattr(agent, "provider", "mock") == "mock":
        agent.calibrate(train_env.stream)
        agent._cache = {}

    fuser = RobustFusionTrader(cfg).fit(train_env)
    res = {"SC-EARL": evaluate_actions(test_env, fuser.act(test_env))}
    res["GraphOnly"] = evaluate_actions(test_env, baseline_graph_only(test_env))
    res["LLMOnly"] = evaluate_actions(test_env, baseline_llm_only(test_env))
    res["BuyHold"] = evaluate_actions(test_env, baseline_buy_and_hold(test_env))
    res["Random"] = evaluate_actions(test_env, baseline_random(test_env, cfg["seed"]))
    try:
        res["MDGNN"] = evaluate_actions(test_env, train_eval_mdgnn(market, train_env, test_env, cfg))
    except Exception as e:
        print(f"[gnn skipped] {e}")

    from scipy.stats import wilcoxon
    main_pnl = res["SC-EARL"][0]
    print(f"{'method':12s} {'Sharpe':>8s} {'AnnRet':>8s} {'Hit':>6s} {'traded':>7s}")
    table = {}
    for name, (pnl, dec) in res.items():
        m = perf_metrics(pnl, decisions=dec, hold_days=hold)
        table[name] = m
        print(f"{name:12s} {m['sharpe']:8.3f} {m['ann_return']*100:7.2f}% "
              f"{m['hit_rate']:6.3f} {m.get('n_traded', m['n']):7d}")

    print("\n=== SC-EARL vs baseline: paired Wilcoxon + bootstrap Sharpe-gap 95% CI ===")
    sig = {}
    for name, (pnl, dec) in res.items():
        if name == "SC-EARL":
            continue
        n = min(len(main_pnl), len(pnl))
        a, b = np.asarray(main_pnl)[:n], np.asarray(pnl)[:n]
        diff = a - b
        try:
            stat, p = wilcoxon(diff[diff != 0]) if (diff != 0).any() else (0, 1.0)
        except Exception:
            stat, p = 0, 1.0
        mean_gap, lo, hi = block_bootstrap_sharpe_gap(a, b, seed=cfg["seed"])
        sig[name] = dict(wilcoxon_p=float(p), sharpe_gap=mean_gap, ci=[lo, hi])
        star = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns"))
        print(f"  vs {name:10s} Wilcoxon p={p:.2e} {star:3s} | "
              f"Sharpe gap={mean_gap:+.2f} [95% CI {lo:+.2f}, {hi:+.2f}]")

    out_dir = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], "significance_real"))
    save_json({"metrics": table, "significance": sig}, os.path.join(out_dir, "report.json"))
    agent.flush()
    print(f"\n[done] -> {out_dir}/report.json")


if __name__ == "__main__":
    main()
