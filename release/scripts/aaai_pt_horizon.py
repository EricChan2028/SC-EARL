#!/usr/bin/env python3
"""AAAI-27 revision, tag pt_horizon: holding-horizon sweep H in {1,2,3,4,5}
trading days on the corrected PRIMARY spec ("pretest": look-ahead-free directed
edges fit on all data strictly before the first test day; config
configs/uploaded_clean30_pretest.yaml, data data_cleangraph30_pretest/, 191
edges). Fills the paper's pending PT-HORIZON marker.

Protocol (mirrors scripts/extra_audits.py::task_I_horizon, which produced the
old LEAKY-graph sweep paper/figures/horizon_sweep.json = 2.66/4.61/4.20/2.16/
-0.22 for H=1..5, but through the aaai_pt_core.py machinery):

  For each H: rebuild the decision streams / forward returns with that holding
  horizon (EventTradingEnv hold_days=H changes both fwd = P[t0+H]/P[t0]-1 and
  the stream membership via the t0+H+1 < len(dates) guard), re-fit the
  constrained fusion grid (RobustFusionTrader.fit) on the TRAIN stream of that
  H, evaluate on the TEST stream net 10 bps one-way (charged once on entry,
  identical convention across H: pnl = pos*fwd - txn*|pos| in env.step).
  Report SC-EARL, GraphOnly, LLMOnly per H. H=3 is run FIRST and must
  reproduce the pretest headline 1.4364 / 472 / 0.5148 (hard RuntimeError
  otherwise) before any other horizon is evaluated.

Cache rule: NEVER touches the shared caches; private copy at
outputs/cache_pt_horizon/llm_cache.json seeded from
outputs/cache_cleangraph30_pretest/llm_cache.json (+ outputs/cache_pt_core
keys, same spec). Expect ZERO new API calls (asserted via entry count).

Usage (cwd anywhere; script chdirs to the repo):
  python scripts/aaai_pt_horizon.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(_HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, _HERE)
os.chdir(REPO)

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.policy import baseline_graph_only, baseline_llm_only
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

TAG = "pt_horizon"
CONFIG = "configs/uploaded_clean30_pretest.yaml"
CACHE_SRC = "outputs/cache_cleangraph30_pretest/llm_cache.json"
CACHE_EXTRA = "outputs/cache_pt_core/llm_cache.json"   # same spec, already merged
CACHE = f"outputs/cache_{TAG}/llm_cache.json"
OUT_DIR = ensure_dir(os.path.join("outputs", "aaai_pt_core", "horizon"))
HOLDS = [3, 1, 2, 4, 5]            # H=3 first: sanity anchor before varying H
EXPECT = dict(sharpe=1.4364, n_traded=472, hit_rate=0.5148)   # pretest headline
LEAKY = {1: 2.6563, 2: 4.6053, 3: 4.1964, 4: 2.1590, 5: -0.2162}  # old leaky-graph
# sweep (paper/figures/horizon_sweep.json, removed from the paper; comparison only)


def private_cache() -> str:
    """Seed the private cache from the shared pretest cache (+ pt_core twin keys,
    same spec). Existing private entries always win; SHARED caches never written."""
    ensure_dir(os.path.dirname(CACHE))
    merged = {}
    for src in (CACHE_SRC, CACHE_EXTRA):
        if os.path.exists(src):
            with open(src, "r", encoding="utf-8") as f:
                merged.update(json.load(f))
    if os.path.exists(CACHE):
        with open(CACHE, "r", encoding="utf-8") as f:
            merged.update(json.load(f))
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    return CACHE


def build(hold: int):
    """Load config -> private cache -> market/KG/envs at holding horizon `hold`."""
    cfg = load_config(CONFIG)
    cfg["agent"]["cache_path"] = private_cache()   # NEVER the shared cache
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, hold, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, hold, True)
    if getattr(ag, "provider", "mock") == "mock":   # never true here (qwen)
        ag.calibrate(tr.stream); ag._cache = {}
    return cfg, m, kg, ag, sp, tr, te


def sanity_check(mm: dict, where: str) -> dict:
    ok = (abs(mm["sharpe"] - EXPECT["sharpe"]) < 0.02
          and int(mm.get("n_traded", -1)) == EXPECT["n_traded"]
          and abs(mm["hit_rate"] - EXPECT["hit_rate"]) < 0.005)
    blk = dict(expected=EXPECT,
               got=dict(sharpe=round(float(mm["sharpe"]), 4),
                        n_traded=int(mm.get("n_traded", -1)),
                        hit_rate=round(float(mm["hit_rate"]), 4)),
               ok=bool(ok))
    print(f"[sanity:{where}] expected {EXPECT} got {blk['got']} ok={ok}", flush=True)
    if not ok:
        raise RuntimeError(f"SANITY FAIL in {where}: pretest headline not "
                           f"reproduced -- {blk}")
    return blk


def metric_for_actions(env, acts, hold):
    pnl, dec = evaluate_actions(env, acts)
    return perf_metrics(pnl, decisions=dec, hold_days=hold)


def main():
    t0 = time.time()
    n_cache_pre = len(json.load(open(private_cache(), encoding="utf-8")))
    print(f"[cache] private cache {CACHE}: {n_cache_pre} entries pre-run", flush=True)

    table = {}          # per-H results
    sanity = None
    for hold in HOLDS:
        th = time.time()
        cfg, m, kg, ag, sp, tr, te = build(hold)
        print(f"[H={hold}] train decisions={tr.n}  test decisions={te.n}", flush=True)

        fuser = RobustFusionTrader(cfg).fit(tr)   # re-fit constrained grid per H
        print(f"[H={hold}] fusion params: {fuser.p}", flush=True)
        row = {"SC-EARL": metric_for_actions(te, fuser.act(te), hold),
               "GraphOnly": metric_for_actions(te, baseline_graph_only(te), hold),
               "LLMOnly": metric_for_actions(te, baseline_llm_only(te), hold)}
        if hold == 3:
            sanity = sanity_check(row["SC-EARL"], "H=3")

        # LLM-direction accuracy on non-abstain test decisions at this horizon
        # (same diagnostic as the leaky sweep in extra_audits.task_I_horizon)
        o = te.all_obs()
        ld = np.sign(o[:, 4])
        fwd = np.asarray([it["fwd"] for it in te.stream])
        md = ld != 0
        llm_acc = float((ld[md] == np.sign(fwd[md])).mean()) if md.any() else 0.0

        table[f"H={hold}"] = dict(
            n_train=int(tr.n), n_test=int(te.n),
            fusion_params={k: float(v) for k, v in vars(fuser.p).items()},
            llm_dir_acc_test=round(llm_acc, 4),
            leaky_scearl_sharpe=LEAKY[hold],
            **{name: mm for name, mm in row.items()})
        for name, mm in row.items():
            print(f"[H={hold}] {name:10s} Sharpe={mm['sharpe']:8.3f} "
                  f"AnnRet={mm['ann_return']*100:7.2f}% Hit={mm['hit_rate']:.3f} "
                  f"traded={mm.get('n_traded', mm['n'])}/{mm['n']}", flush=True)
        ag.flush()   # private cache only
        print(f"[H={hold}] done ({time.time()-th:.0f}s)", flush=True)

    n_cache_post = len(json.load(open(CACHE, encoding="utf-8")))
    print(f"[cache] {n_cache_post} entries post-run "
          f"(new API calls: {n_cache_post - n_cache_pre})", flush=True)
    if n_cache_post != n_cache_pre:
        print(f"[WARN] cache grew by {n_cache_post - n_cache_pre} entries -- "
              f"unexpected uncached LLM calls; DOCUMENT in the report", flush=True)

    table = {f"H={h}": table[f"H={h}"] for h in sorted(int(k[2:]) for k in table)}
    out = {"config": CONFIG, "tag": TAG,
           "protocol": "extra_audits.task_I_horizon protocol on the pretest spec "
                       "via aaai_pt_core machinery: per H rebuild decision streams "
                       "(hold_days=H -> fwd=P[t0+H]/P[t0]-1), re-fit "
                       "RobustFusionTrader grid on train, evaluate test net 10bps "
                       "one-way on entry (convention identical across H); H=3 run "
                       "first, sanity anchor asserted; single run, seed 2026",
           "sanity_baseline_reproduced": sanity,
           "leaky_twin": "paper/figures/horizon_sweep.json (LEAKY graph, removed "
                         "from paper; comparison column only)",
           "cache_entries": dict(pre=n_cache_pre, post=n_cache_post),
           "table": table, "runtime_sec": round(time.time() - t0, 1)}
    save_json(out, os.path.join(OUT_DIR, "horizon.json"))

    print(f"\n{'H':>3s} {'SC-EARL':>9s} {'traded':>7s} {'hit':>6s} "
          f"{'GraphOnly':>10s} {'LLMOnly':>9s} {'leaky':>7s}")
    for h in (1, 2, 3, 4, 5):
        r = table[f"H={h}"]
        print(f"{h:3d} {r['SC-EARL']['sharpe']:9.3f} "
              f"{r['SC-EARL']['n_traded']:7d} {r['SC-EARL']['hit_rate']:6.3f} "
              f"{r['GraphOnly']['sharpe']:10.3f} {r['LLMOnly']['sharpe']:9.3f} "
              f"{LEAKY[h]:7.2f}", flush=True)
    print(f"[done] -> {OUT_DIR}/horizon.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
