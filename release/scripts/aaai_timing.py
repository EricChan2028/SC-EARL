#!/usr/bin/env python3
"""AAAI-27 revision experiment E2 (reviewer Q1): execution-timing robustness.

Question: does the SC-EARL edge survive if positions are entered at the NEXT
trading day's close instead of the event-day close? (We have no intraday/open
prices, so next-day close is the CONSERVATIVE bound: it concedes a full extra
trading day of signal decay, strictly worse than realistic next-open entry.)

Default (same-day) forward return :  fwd         = P[t0+H]   / P[t0]   - 1
Delayed (next-close)  forward return: fwd_delayed = P[t0+1+H] / P[t0+1] - 1
with the SAME holding length H=3; t0 = event-day row index in prices.

Fully consistent delayed world: the fusion policy is RE-FIT on the train stream
with delayed labels and evaluated on the test stream with delayed labels.
Baselines (GraphOnly / LLMOnly) do not use labels, so their actions are
identical in both worlds; only their realized PnL changes.

Runs:
  --mode small : 30-stock paper dataset (configs/uploaded.yaml),
                 SC-EARL / GraphOnly / LLMOnly, same-day vs delayed.
  --mode full  : FULL dataset (configs/aaai_timing_full.yaml; 500 stocks,
                 2018-2025), main split only, SC-EARL / GraphOnly.

All Sharpes net of 10 bps one-way cost (rl.txn_cost=0.001). NOTE on the env's
sample-eligibility guard: _build_decision_stream keeps an event only if
t0 + H + 1 <= len(dates) - 1, which guarantees P[t0+1+H] exists, so the delayed
variant is computed on EXACTLY the same decision stream (no sample change).

Concurrency rule respected: this script NEVER touches the shared cache; it uses
a private copy at outputs/cache_timing/llm_cache.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import ACTION_TO_POS, Decision, EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.policy import baseline_graph_only, baseline_llm_only
from scearl.utils import load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

HOLD = 3
PRIVATE_CACHE = "outputs/cache_timing/llm_cache.json"
OUT_DIR = os.path.join(REPO, "outputs", "aaai_timing")


# --------------------------------------------------------------------------- #
def cache_obs(env):
    """Featurize the stream ONCE and shadow env.all_obs with the cached matrix.
    Valid across the same-day/delayed label swap because observations never
    depend on fwd (features: graph potential, hop, degrees, LLM conf, r5, v5)."""
    obs = env.all_obs()
    env.all_obs = lambda: obs
    return obs


def evaluate_actions_fast(env, actions, obs):
    """Vectorized replica of run_experiment.evaluate_actions (same pnl and
    Decision fields used by perf_metrics); avoids re-featurizing per step.
    Verified to reproduce evaluate_actions exactly on the 30-stock run."""
    fwd = np.asarray([it["fwd"] for it in env.stream], dtype=float)
    pos = np.asarray([ACTION_TO_POS[int(a)] for a in actions], dtype=float)
    pnl = pos * fwd - env.txn * np.abs(pos)
    llm_sc = obs[:, 4]
    decisions = [
        Decision(
            date=it["date"], source=it["source"], target=it["target"],
            etype=it["etype"], hop=it["hop"], graph_potential=it["graph_potential"],
            llm_signed_conf=float(llm_sc[i]), action=int(actions[i]),
            forward_return=float(fwd[i]), reward=float(pnl[i]),
        )
        for i, it in enumerate(env.stream)
    ]
    return pnl, decisions


def apply_delayed_labels(env, market):
    """Overwrite each stream item's 'fwd' with the next-close-entry forward
    return: P[t0+1+H]/P[t0+1] - 1 (entry next close, same holding length H)."""
    date_pos = {d: i for i, d in enumerate(market.dates)}
    P = market.prices
    for it in env.stream:
        t0 = date_pos[it["date"]]
        col = P[it["target"]]
        it["fwd"] = float(col.iloc[t0 + 1 + HOLD] / col.iloc[t0 + 1] - 1.0)


def metrics_of(pnl, dec):
    m = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
    return {k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in m.items()
            if k in ("sharpe", "hit_rate", "n_traded", "n", "ann_return",
                     "max_drawdown", "calmar")}


def fusion_params_dict(p):
    return dict(graph_sign=p.graph_sign, imp_gate=p.imp_gate,
                conflict_cut=p.conflict_cut, conflict_conf=p.conflict_conf,
                mom_tilt=p.mom_tilt)


# --------------------------------------------------------------------------- #
def run(cfg_path: str, include_llm_only: bool, use_fast_eval: bool,
        cross_check_fast: bool = False):
    t_start = time.time()
    cfg = load_config(cfg_path)
    cfg["agent"]["cache_path"] = PRIVATE_CACHE   # never write the shared cache
    set_seed(cfg["seed"])

    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    agent = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])

    tr = EventTradingEnv(m, kg, agent, cfg, sp.train, HOLD, True)
    te = EventTradingEnv(m, kg, agent, cfg, sp.test, HOLD, True)
    print(f"[env] train decisions={tr.n}  test decisions={te.n}  "
          f"({time.time()-t_start:.0f}s)", flush=True)

    obs_tr = cache_obs(tr)
    obs_te = cache_obs(te)
    print(f"[obs] featurized train+test ({time.time()-t_start:.0f}s)", flush=True)

    def evaluate(env, actions, obs):
        if use_fast_eval:
            return evaluate_actions_fast(env, actions, obs)
        return evaluate_actions(env, actions)

    out = {
        "config": cfg_path,
        "universe": {"n_stocks": m.n_stocks, "n_events": int(len(m.events)),
                     "n_edges": len(m.edges), "n_days": int(len(m.dates))},
        "splits": {
            "train": [str(m.dates[sp.train[0]].date()), str(m.dates[sp.train[1]-1].date())],
            "test": [str(m.dates[sp.test[0]].date()), str(m.dates[sp.test[1]-1].date())],
        },
        "stream": {"train": tr.n, "test": te.n},
        "hold_days": HOLD, "txn_cost": cfg["rl"]["txn_cost"],
        "definition": {
            "same_day": "fwd = P[t0+H]/P[t0]-1, entry event-day close",
            "delayed": "fwd = P[t0+1+H]/P[t0+1]-1, entry NEXT trading-day close, same H",
        },
        "results": {},
        "fusion_params": {},
    }

    # snapshot same-day labels (test) for the label-correlation diagnostic
    fwd_same_te = np.asarray([it["fwd"] for it in te.stream], dtype=float)

    # baseline actions are label-free -> identical across worlds
    a_graph = baseline_graph_only(te)
    a_llm = baseline_llm_only(te) if include_llm_only else None

    # ---------------- world 1: same-day entry (paper default) --------------- #
    f_same = RobustFusionTrader(cfg).fit(tr)
    a_scearl_same = f_same.act(te)
    world = {}
    pnl, dec = evaluate(te, a_scearl_same, obs_te)
    if cross_check_fast:
        pnl_f, dec_f = evaluate_actions_fast(te, a_scearl_same, obs_te)
        m_slow, m_fast = metrics_of(pnl, dec), metrics_of(pnl_f, dec_f)
        assert m_slow == m_fast, f"fast-eval mismatch: {m_slow} vs {m_fast}"
        out["fast_eval_crosscheck"] = "PASS (identical metrics vs run_experiment.evaluate_actions)"
        print("[check] fast eval == evaluate_actions:", m_fast, flush=True)
    world["SC-EARL"] = metrics_of(pnl, dec)
    pnl, dec = evaluate(te, a_graph, obs_te)
    world["GraphOnly"] = metrics_of(pnl, dec)
    if include_llm_only:
        pnl, dec = evaluate(te, a_llm, obs_te)
        world["LLMOnly"] = metrics_of(pnl, dec)
    out["results"]["same_day"] = world
    out["fusion_params"]["same_day"] = fusion_params_dict(f_same.p)
    print(f"[same-day] {world} ({time.time()-t_start:.0f}s)", flush=True)

    # ---------------- world 2: delayed entry (next close) ------------------- #
    apply_delayed_labels(tr, m)
    apply_delayed_labels(te, m)
    fwd_del_te = np.asarray([it["fwd"] for it in te.stream], dtype=float)
    out["label_diagnostics"] = {
        "corr_same_vs_delayed_test_fwd": round(float(np.corrcoef(fwd_same_te, fwd_del_te)[0, 1]), 4),
        "overlap_note": "H=3 windows share 2 of 3 days; entry shifted by one close",
    }

    f_del = RobustFusionTrader(cfg).fit(tr)      # re-fit in the delayed world
    a_scearl_del = f_del.act(te)
    world = {}
    pnl, dec = evaluate(te, a_scearl_del, obs_te)
    world["SC-EARL"] = metrics_of(pnl, dec)
    # deployed policy (fit on same-day train labels) but EXECUTED at next close:
    # the most direct "signal formed at event close, filled a day late" test.
    pnl, dec = evaluate(te, a_scearl_same, obs_te)
    world["SC-EARL (same-day-fit policy, delayed fill)"] = metrics_of(pnl, dec)
    pnl, dec = evaluate(te, a_graph, obs_te)
    world["GraphOnly"] = metrics_of(pnl, dec)
    if include_llm_only:
        pnl, dec = evaluate(te, a_llm, obs_te)
        world["LLMOnly"] = metrics_of(pnl, dec)
    out["results"]["delayed"] = world
    out["fusion_params"]["delayed"] = fusion_params_dict(f_del.p)

    # ---- day-1 capture decomposition for the deployed policy's trades ------ #
    # day1 = P[t0+1]/P[t0]-1: the move conceded by delaying entry one close.
    date_pos = {d: i for i, d in enumerate(m.dates)}
    day1 = np.asarray([
        float(m.prices[it["target"]].iloc[date_pos[it["date"]] + 1] /
              m.prices[it["target"]].iloc[date_pos[it["date"]]] - 1.0)
        for it in te.stream])
    pos_dep = np.asarray([ACTION_TO_POS[int(a)] for a in a_scearl_same])
    tr_mask = pos_dep != 0
    def _bps(x):
        return dict(mean_bps=round(float(x.mean()) * 1e4, 2),
                    se_bps=round(float(x.std(ddof=0) / np.sqrt(max(1, len(x)))) * 1e4, 2),
                    n=int(len(x)))
    out["deployed_policy_per_trade_gross"] = {
        "same_day_fwd": _bps((pos_dep * fwd_same_te)[tr_mask]),
        "delayed_fwd": _bps((pos_dep * fwd_del_te)[tr_mask]),
        "day1_move_conceded": _bps((pos_dep * day1)[tr_mask]),
        "note": "gross directional return per traded decision (before 10bps cost), "
                "deployed same-day-fit SC-EARL trade set",
    }
    out["action_agreement_scearl_same_vs_delayed"] = round(
        float((np.asarray(a_scearl_same) == np.asarray(a_scearl_del)).mean()), 4)
    print(f"[delayed ] {world} ({time.time()-t_start:.0f}s)", flush=True)

    agent.flush()   # persists ONLY to the private cache copy
    out["runtime_sec"] = round(time.time() - t_start, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["small", "full"], default="small")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.mode == "small":
        out = run("configs/uploaded.yaml", include_llm_only=True,
                  use_fast_eval=False, cross_check_fast=True)
        path = os.path.join(OUT_DIR, "results_30stock.json")
    else:
        out = run("configs/aaai_timing_full.yaml", include_llm_only=False,
                  use_fast_eval=True, cross_check_fast=False)
        path = os.path.join(OUT_DIR, "results_full.json")
    save_json(out, path)
    print(f"[done] wrote {path}")


if __name__ == "__main__":
    main()
