#!/usr/bin/env python3
"""AAAI-27 reproducibility appendix experiment (tag: ppodetails).

Part 1 -- PPO seed study: run the free-PPO fusion control (exactly the
train_ppo() path from scripts/run_experiment.py --use-ppo) on the 30-stock
uploaded config with 5 seeds, and report per-seed + mean/std net test Sharpe.
All other pipeline pieces (data, KG, LLM cache, env, reward shaping) are the
paper's defaults; only cfg['seed'] varies, which drives torch/numpy init and
the PPO minibatch sampler.

Part 2 -- edge-source verification: record which branch load_uploaded() takes
for the KG edges (real disclosed supply_chain.csv vs the _edges_proxy lead-lag
fallback), plus an edge relation breakdown, to document that the paper's main
experiments use REAL disclosed edges.

Writes: outputs/aaai_ppodetails/results.json
Never modifies existing files; uses a private LLM cache copy
(outputs/cache_ppodetails/llm_cache.json) per the concurrency rule.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.utils import load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions, train_ppo

OUT_DIR = os.path.join(REPO, "outputs", "aaai_ppodetails")
os.makedirs(OUT_DIR, exist_ok=True)

PRIVATE_CACHE = "outputs/cache_ppodetails/llm_cache.json"
SEEDS = [2026, 2027, 2028, 2029, 2030]
HOLD = 3


def build_stack(cfg):
    """Build market/KG/agent/envs once (deterministic given the uploaded CSVs:
    potential_obs_noise=0.0, spectral clustering seed fixed at 0)."""
    market = load_market(cfg)
    kg = SupplyChainKG(market, cfg)
    agent = PropagationAgent(cfg)
    sp = time_splits(market.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    train_env = EventTradingEnv(market, kg, agent, cfg, sp.train, HOLD, True)
    test_env = EventTradingEnv(market, kg, agent, cfg, sp.test, HOLD, True)
    return market, kg, agent, train_env, test_env


def main():
    cfg = load_config("configs/uploaded.yaml")
    cfg["agent"]["cache_path"] = PRIVATE_CACHE   # NEVER write the shared cache
    set_seed(cfg["seed"])

    market, kg, agent, train_env, test_env = build_stack(cfg)
    n_cache_before = len(agent._cache)
    print(f"[env] train decisions={train_env.n} test decisions={test_env.n} "
          f"obs_dim={train_env.obs_dim} cache_entries={n_cache_before}")

    # ---------------- Part 2: edge-source verification --------------------- #
    sc_path = os.path.join(cfg["data"].get("upload_dir", "data_uploaded"), "supply_chain.csv")
    real_edges_file = os.path.exists(sc_path)
    rel_counts = {}
    for (_s, _d, rel, _w) in market.edges:
        rel_counts[rel] = rel_counts.get(rel, 0) + 1
    weights = np.asarray([e[3] for e in market.edges], dtype=float)
    edge_info = {
        "supply_chain_csv_present": bool(real_edges_file),
        "branch_taken": ("REAL disclosed edges from supply_chain.csv"
                         if real_edges_file else "lead-lag _edges_proxy fallback"),
        "n_edges": len(market.edges),
        "relation_breakdown": rel_counts,
        "weight_min": float(weights.min()) if len(weights) else None,
        "weight_max": float(weights.max()) if len(weights) else None,
        "weight_mean": float(weights.mean()) if len(weights) else None,
        "events_csv_present": os.path.exists(
            os.path.join(cfg["data"].get("upload_dir", "data_uploaded"), "events.csv")),
        "n_events": int(len(market.events)),
        "n_stocks": market.n_stocks if hasattr(market, "n_stocks") else len(market.tickers),
    }
    print(f"[edges] {edge_info}")

    # ---------------- sanity: reproduce the fusion headline ---------------- #
    set_seed(cfg["seed"])
    fuser = RobustFusionTrader(cfg).fit(train_env)
    pnl_f, dec_f = evaluate_actions(test_env, fuser.act(test_env))
    mm_f = perf_metrics(pnl_f, decisions=dec_f, hold_days=HOLD)
    print(f"[fusion sanity] Sharpe={mm_f['sharpe']:.3f} traded={mm_f['n_traded']} "
          f"hit={mm_f['hit_rate']:.3f}")

    # ---------------- Part 1: PPO seed study ------------------------------- #
    test_obs = test_env.all_obs()
    ppo_runs = []
    for sd in SEEDS:
        t0 = time.time()
        cfg["seed"] = sd
        set_seed(sd)
        trader = train_ppo(train_env, cfg)     # exact paper code path
        a, _, _ = trader.act_batch(test_obs, greedy=True)
        pnl, dec = evaluate_actions(test_env, a)
        mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
        # action mix for the appendix
        acts, cnts = np.unique(a, return_counts=True)
        mix = {int(k): int(v) for k, v in zip(acts, cnts)}
        run = dict(seed=sd, sharpe=mm["sharpe"], hit_rate=mm["hit_rate"],
                   n_traded=mm["n_traded"], n=mm["n"], ann_return=mm["ann_return"],
                   max_drawdown=mm["max_drawdown"],
                   action_counts={"flat": mix.get(0, 0), "long": mix.get(1, 0),
                                  "short": mix.get(2, 0)},
                   train_seconds=round(time.time() - t0, 1))
        ppo_runs.append(run)
        print(f"[ppo seed={sd}] Sharpe={mm['sharpe']:.3f} hit={mm['hit_rate']:.3f} "
              f"traded={mm['n_traded']}/{mm['n']} mix={run['action_counts']} "
              f"({run['train_seconds']}s)")

    sharpes = np.asarray([r["sharpe"] for r in ppo_runs])
    hits = np.asarray([r["hit_rate"] for r in ppo_runs])
    summary = dict(
        sharpe_mean=float(sharpes.mean()), sharpe_std=float(sharpes.std(ddof=0)),
        sharpe_std_ddof1=float(sharpes.std(ddof=1)),
        sharpe_min=float(sharpes.min()), sharpe_max=float(sharpes.max()),
        hit_mean=float(hits.mean()), hit_std=float(hits.std(ddof=0)),
        seeds=SEEDS, total_updates_used=cfg["rl"]["total_updates"],
    )
    print(f"[ppo summary] Sharpe mean={summary['sharpe_mean']:.3f} "
          f"+/- {summary['sharpe_std']:.3f} (pop std, n=5), "
          f"range [{summary['sharpe_min']:.3f}, {summary['sharpe_max']:.3f}]")

    # ---------------- exact PPO hyperparameters actually used -------------- #
    rl = load_config("configs/uploaded.yaml")["rl"]
    hp = {
        "algo": rl["algo"],
        "network": "MLP actor-critic, 2 hidden layers, Tanh (scearl/policy.py ActorCritic)",
        "hidden_dim": rl["hidden_dim"],
        "n_actions": 3,
        "optimizer": "Adam",
        "lr": rl["lr"],
        "clip": rl["clip"],
        "epochs_per_update": rl["epochs_per_update"],
        "rollout_len": rl["rollout_len"],
        "total_updates": rl["total_updates"],
        "discount_gamma": rl["gamma"],
        "discount_gamma_note": ("stored in PPOTrader but unused: decisions are "
                                "length-1 episodes, advantage = reward - V(s)"),
        "entropy_coef": 0.003,
        "entropy_coef_note": "policy.py default via getattr(self,'ent_coef',0.003)",
        "value_loss_coef": 0.5,
        "grad_clip_norm": 1.0,
        "advantage": "one-step (reward - V), standardized per minibatch",
        "reward_shaping": ("pos*fwd_n - (txn/scale)*|pos| + lambda*|fwd_n|*consistent; "
                           "fwd_n = clip(fwd/std(fwd), -3, 3)"),
        "lambda_path": rl["lambda_path"],
        "txn_cost": rl["txn_cost"],
        "lr_warm_note": "config key rl.lr_warm=true exists but is never read by code",
        "eval": "greedy argmax over logits on test observations",
        "sampling": "minibatch of min(rollout_len, n_train) drawn per update from the train stream (with replacement iff n_train < rollout_len)",
    }

    out = dict(
        experiment="aaai_ppodetails (E9: PPO seed study + edge-source verification)",
        config="configs/uploaded.yaml (30-stock uploaded A-share subset, 2022-2023)",
        note=("Free-PPO fusion control = scripts/run_experiment.py --use-ppo path; "
              "all Sharpes NET of 10bps one-way cost, hold=3 days. "
              "Fusion sanity row must match paper headline 4.20/452/0.546."),
        fusion_sanity=dict(sharpe=mm_f["sharpe"], n_traded=mm_f["n_traded"],
                           hit_rate=mm_f["hit_rate"]),
        ppo_seed_runs=ppo_runs,
        ppo_summary=summary,
        ppo_hyperparameters=hp,
        edge_source=edge_info,
        new_llm_cache_entries=len(agent._cache) - n_cache_before,
    )
    save_json(out, os.path.join(OUT_DIR, "results.json"))
    print(f"[done] {os.path.join(OUT_DIR, 'results.json')}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
