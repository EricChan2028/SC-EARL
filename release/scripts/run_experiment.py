#!/usr/bin/env python3
"""End-to-end SC-EARL experiment driver.

Usage:
    python scripts/run_experiment.py --config configs/default.yaml
    python scripts/run_experiment.py --config configs/default.yaml --no-llm   # ablation

Runs: build data+KG -> train PPO on train span -> evaluate on test span ->
compare against rule baselines -> event-study CAR -> dump metrics + figures.
Everything runs on CPU; with provider=mock no network is needed.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scearl.agent import PropagationAgent
from scearl.backtest import event_study_car, perf_metrics, propagation_hit_rate
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.kg import SupplyChainKG
from scearl.policy import (PPOTrader, baseline_buy_and_hold, baseline_graph_only,
                           baseline_llm_only, baseline_random)
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits


def evaluate_actions(env, actions):
    """Replay a fixed action vector through the env to collect pnls + decisions."""
    pnls, decisions = [], []
    env.reset()
    for i in range(env.n):
        _, _, done, info = env.step(int(actions[i]))
        pnls.append(info["pnl"])
        decisions.append(info["decision"])
        if done:
            break
    return np.asarray(pnls), decisions


def train_ppo(env, cfg):
    trader = PPOTrader(env.obs_dim, cfg)
    obs_all = env.all_obs()
    if len(obs_all) == 0:
        return trader
    fwd = np.asarray([it["fwd"] for it in env.stream])
    gp = np.asarray([it.get("graph_potential_obs", it["graph_potential"]) for it in env.stream])
    lam = cfg["rl"]["lambda_path"]
    txn = cfg["rl"]["txn_cost"]
    pos_map = np.array([0.0, 1.0, -1.0])
    rng = np.random.default_rng(cfg["seed"])
    # Volatility-scaled, clipped reward: raw forward returns on real data are too
    # noisy for stable policy gradients, so we standardize by the cross-sectional
    # return scale and clip tails. This is a monotone transform of PnL (same
    # optimal direction) that yields a far better signal-to-noise ratio.
    scale = float(np.std(fwd) + 1e-8)
    fwd_n = np.clip(fwd / scale, -3.0, 3.0)
    for _ in range(cfg["rl"]["total_updates"]):
        idx = rng.choice(len(obs_all), size=min(cfg["rl"]["rollout_len"], len(obs_all)),
                         replace=len(obs_all) < cfg["rl"]["rollout_len"])
        o = obs_all[idx]
        a, logp, _ = trader.act_batch(o)
        pos = pos_map[a]
        gdir = np.sign(gp[idx])
        consistent = (np.sign(pos) == gdir) & (np.sign(pos) == np.sign(fwd[idx])) & (pos != 0)
        reward = pos * fwd_n[idx] - (txn / scale) * np.abs(pos) + lam * np.abs(fwd_n[idx]) * consistent
        trader.update(o, a, reward, logp)
    return trader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-llm", action="store_true", help="ablation: disable LLM agent")
    ap.add_argument("--no-gnn", action="store_true", help="skip the MDGNN baseline")
    ap.add_argument("--use-ppo", action="store_true", help="use PPO instead of robust fusion")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    use_llm = not args.no_llm
    tag = args.tag or ("scearl" if use_llm else "ablation_nollm")
    out_dir = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], tag))

    market = load_market(cfg)
    kg = SupplyChainKG(market, cfg)
    agent = PropagationAgent(cfg)
    print(f"[data] mode={cfg['data']['mode']} stocks={market.n_stocks} "
          f"events={len(market.events)}")
    print(f"[kg] {kg.stats()}")

    sp = time_splits(market.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    hold = 3

    train_env = EventTradingEnv(market, kg, agent, cfg, sp.train, hold, use_llm)
    test_env = EventTradingEnv(market, kg, agent, cfg, sp.test, hold, use_llm)
    # Calibrate the mock LLM agent on the TRAIN stream only (no test leakage), so
    # its per-event-type polarity reflects this dataset rather than a hardcoded
    # synthetic prior. Clear the cache so featurization uses calibrated values.
    if use_llm and getattr(agent, "provider", "mock") == "mock":
        agent.calibrate(train_env.stream)
        agent._cache = {}
    print(f"[env] train decisions={train_env.n}  test decisions={test_env.n}  "
          f"obs_dim={train_env.obs_dim}")

    if train_env.n == 0 or test_env.n == 0:
        print("[warn] empty decision stream; increase events.base_rate or n_stocks.")
        return

    # --- SC-EARL main policy: regime-robust fusion (default) or PPO (ablation) ---
    if args.use_ppo:
        trader = train_ppo(train_env, cfg)
        a_main, _, _ = trader.act_batch(test_env.all_obs(), greedy=True)
        main_name = "SC-EARL (PPO+KG+LLM)" if use_llm else "SC-EARL (PPO+KG, no-LLM)"
    else:
        from scearl.fusion_policy import RobustFusionTrader
        fuser = RobustFusionTrader(cfg).fit(train_env)
        a_main = fuser.act(test_env)
        print(f"[fusion] params: {fuser.p}")
        main_name = "SC-EARL (KG+LLM gate)" if use_llm else "SC-EARL (KG only)"
    pnl_ppo, dec_ppo = evaluate_actions(test_env, a_main)

    # --- baselines on the SAME test stream ---
    results = {}
    results[main_name] = (pnl_ppo, dec_ppo)
    baseline_acts = [
        ("GraphOnly", baseline_graph_only(test_env)),
        ("LLMOnly", baseline_llm_only(test_env)),
        ("BuyHold", baseline_buy_and_hold(test_env)),
        ("Random", baseline_random(test_env, cfg["seed"])),
    ]
    # MDGNN-style relational GNN baseline (cf. Qian et al., AAAI 2024)
    if not args.no_gnn:
        try:
            from scearl.gnn_baseline import train_eval_mdgnn
            a_gnn = train_eval_mdgnn(market, train_env, test_env, cfg)
            baseline_acts.append(("MDGNN", a_gnn))
        except Exception as e:
            print(f"[gnn] skipped ({e})")
    for name, acts in baseline_acts:
        results[name] = evaluate_actions(test_env, acts)

    table = {}
    for name, (pnl, dec) in results.items():
        m = perf_metrics(pnl, decisions=dec, hold_days=hold, rf=cfg["backtest"]["rf_rate"])
        m["propagation_hit_rate"] = propagation_hit_rate(dec, market)
        table[name] = m
        print(f"[{name:28s}] Sharpe={m['sharpe']:.3f} AnnRet={m['ann_return']:.3%} "
              f"MDD={m['max_drawdown']:.3%} Hit={m['hit_rate']:.3f} "
              f"PropHit={m['propagation_hit_rate']:.3f} traded={m.get('n_traded', m['n'])}/{m['n']}")

    # --- event study ---
    car = event_study_car(market, kg, cfg)
    car.to_csv(os.path.join(out_dir, "event_study_car.csv"), index=False)

    save_json(table, os.path.join(out_dir, "metrics.json"))
    agent.flush()

    # --- figures ---
    try:
        from scripts.make_figures import make_all
        make_all(table, car, results, out_dir)
        print(f"[fig] figures written to {out_dir}")
    except Exception as e:
        print(f"[fig] skipped ({e})")

    print(f"[done] results in {out_dir}")


if __name__ == "__main__":
    main()
