#!/usr/bin/env python3
"""Component ablations on the real dataset (for the paper's ablation table).

Variants of SC-EARL:
  full           : graph direction + LLM importance gate + conflict de-risking
  no-gate        : trade all events (graph direction only)            -> isolates gate
  no-llm         : graph direction, no LLM at all                      -> isolates LLM
  no-conflict    : gate but no conflict de-risking
  fixed-thr-*     : gate at fixed thresholds (sensitivity)
  hops-k         : k-hop activation depth sensitivity
Also reports the supervised-MLP and PPO fusion (overfitting controls).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import FusionParams, RobustFusionTrader, _positions, _extract
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions, train_ppo


def metric_for_actions(env, acts, hold=3):
    pnl, dec = evaluate_actions(env, acts)
    return perf_metrics(pnl, decisions=dec, hold_days=hold)


def pos_to_actions(pos):
    return np.where(pos > 0, 1, np.where(pos < 0, 2, 0)).astype(int)


def build(cfg, hold=3):
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, hold, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, hold, True)
    if getattr(ag, "provider", "mock") == "mock":
        ag.calibrate(tr.stream); ag._cache = {}
    return m, kg, ag, tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/uploaded.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    hold = 3
    out = {}

    m, kg, ag, tr, te = build(cfg, hold)
    g, ld, lc, rec, fwd, hop = _extract(tr)
    gs = 1.0 if (np.sign(g) * fwd).mean() >= 0 else -1.0

    # full (tuned)
    fuser = RobustFusionTrader(cfg).fit(tr)
    out["SC-EARL (full)"] = metric_for_actions(te, fuser.act(te), hold)

    gt, ldt, lct, rect, fwdt, hopt = _extract(te)

    # no-gate: graph direction only, trade everything
    p = FusionParams(gs, imp_gate=0.0, conflict_cut=1.0)
    out["w/o importance gate"] = metric_for_actions(te, pos_to_actions(_positions(gt, ldt, lct, rect, p)), hold)

    # no-conflict: gate at tuned threshold but no conflict de-risk
    p = FusionParams(gs, imp_gate=fuser.p.imp_gate, conflict_cut=1.0)
    out["w/o conflict de-risk"] = metric_for_actions(te, pos_to_actions(_positions(gt, ldt, lct, rect, p)), hold)

    # no-LLM: graph direction, all events (== GraphOnly)
    out["w/o LLM (graph only)"] = metric_for_actions(te, np.where(gt > 0, 1, 2), hold)

    # gate threshold sensitivity
    for thr in (0.2, 0.3, 0.4, 0.5):
        p = FusionParams(gs, imp_gate=thr, conflict_cut=1.0)
        out[f"gate thr={thr}"] = metric_for_actions(te, pos_to_actions(_positions(gt, ldt, lct, rect, p)), hold)

    # PPO and overfitting control
    trader = train_ppo(tr, cfg)
    a_ppo, _, _ = trader.act_batch(te.all_obs(), greedy=True)
    out["PPO fusion (overfit ctrl)"] = metric_for_actions(te, a_ppo, hold)

    # hop-depth sensitivity (rebuild KG with different max_hops)
    for k in (1, 2, 3):
        cfg2 = load_config(args.config); cfg2["kg"]["max_hops"] = k
        m2, kg2, ag2, tr2, te2 = build(cfg2, hold)
        f2 = RobustFusionTrader(cfg2).fit(tr2)
        out[f"hops={k}"] = metric_for_actions(te2, f2.act(te2), hold)

    print(f"{'variant':28s} {'Sharpe':>8s} {'AnnRet':>8s} {'Hit':>6s} {'traded':>7s}")
    for k, mm in out.items():
        print(f"{k:28s} {mm['sharpe']:8.3f} {mm['ann_return']*100:7.2f}% "
              f"{mm['hit_rate']:6.3f} {mm.get('n_traded', mm['n']):7d}")

    ag.flush()
    od = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], "ablations_real"))
    save_json(out, os.path.join(od, "ablations.json"))
    print(f"[done] -> {od}/ablations.json")


if __name__ == "__main__":
    main()
