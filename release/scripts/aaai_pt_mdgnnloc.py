#!/usr/bin/env python3
"""AAAI-27 revision, tag pt_mdgnnloc: EVENT-LOCALIZED MDGNN on the corrected
PRIMARY ("pretest") 30-stock spec -- fills the paper's PT-MDGNNLOC marker.

The paper (sec:mdgnn) claims that a fair, event-localized MDGNN variant --
the same RGCN encoder but operating on the activated event neighbourhood, with
the activating event's signed propagation potential broadcast over the
activated subgraph plus an event-type one-hot as extra node features -- does
NOT rescue the plain MDGNN baseline. On the LEAKY graph this variant scored
-1.32 (outputs/mdgnn_loc.log, outputs/REVISION_RESULTS.md section E; the plain
MDGNN was -2.77 in the leaky headline run / -1.20 in section E's own re-run).
Plain MDGNN on the pretest spec is -4.074
(outputs/aaai_pt_core/significance/report.json). This script re-runs the
localized variant on the pretest spec.

Protocol:
  * Implementation reused VERBATIM: scearl.gnn_baseline.train_eval_mdgnn_localized
    (the original reviewer-Q7 function that produced the leaky -1.32). Only the
    config / cache / output paths differ from the original run.
  * Config configs/uploaded_clean30_pretest.yaml, hold H=3, net 10 bps one-way,
    seed 2026, identical decision stream and evaluate_actions/perf_metrics
    pipeline as every other pretest battery.
  * Sanity anchor enforced BEFORE the variant: SC-EARL (RobustFusionTrader,
    re-fit from scratch) must reproduce net Sharpe 1.4364 / 472 traded /
    hit 0.5148. Hard RuntimeError otherwise.
  * Plain-MDGNN pretest number is QUOTED from
    outputs/aaai_pt_core/significance/report.json (not re-run), asserted to be
    the documented -4.074.

Cache rule: NEVER touches the shared caches; private copy at
outputs/cache_pt_mdgnnloc/llm_cache.json seeded from
outputs/cache_cleangraph30_pretest/llm_cache.json (+ outputs/cache_pt_core
keys, same spec). Expect 0 new API calls.

Output: outputs/aaai_pt_core/mdgnn_localized/mdgnn_localized.json

Usage (cwd anywhere; script chdirs to the repo):
  python scripts/aaai_pt_mdgnnloc.py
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
from scearl.gnn_baseline import train_eval_mdgnn_localized
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

TAG = "pt_mdgnnloc"
CONFIG = "configs/uploaded_clean30_pretest.yaml"
CACHE_SRC = "outputs/cache_cleangraph30_pretest/llm_cache.json"
CACHE_EXTRA = "outputs/cache_pt_core/llm_cache.json"   # same spec, already merged
CACHE = f"outputs/cache_{TAG}/llm_cache.json"
OUT_DIR = os.path.join("outputs", "aaai_pt_core", "mdgnn_localized")
PLAIN_MDGNN_SRC = "outputs/aaai_pt_core/significance/report.json"
HOLD = 3
EXPECT = dict(sharpe=1.4364, n_traded=472, hit_rate=0.5148)   # pretest headline
EXPECT_PLAIN_MDGNN = -4.074                                   # quoted, asserted


def private_cache() -> str:
    """Seed the private cache from the shared pretest cache (+ pt_core twin
    keys, same spec). Existing private entries win; SHARED caches never
    written."""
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
    print(f"[cache] private cache {CACHE}: {len(merged)} entries", flush=True)
    return CACHE


def build():
    """Load config -> private cache -> market/KG/envs (aaai_pt_core pattern)."""
    cfg = load_config(CONFIG)
    cfg["agent"]["cache_path"] = private_cache()   # NEVER the shared cache
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, HOLD, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, HOLD, True)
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


def main():
    t0 = time.time()
    out_dir = ensure_dir(OUT_DIR)
    cache_size_before = os.path.getsize(CACHE) if os.path.exists(CACHE) else -1

    cfg, m, kg, ag, sp, tr, te = build()
    print(f"[env] train decisions={tr.n}  test decisions={te.n}", flush=True)

    # ---- sanity anchor: reproduce the SC-EARL pretest headline first -------
    fuser = RobustFusionTrader(cfg).fit(tr)
    print(f"[fusion] params: {fuser.p}", flush=True)
    pnl_sc, dec_sc = evaluate_actions(te, fuser.act(te))
    mm_sc = perf_metrics(pnl_sc, decisions=dec_sc, hold_days=HOLD)
    sanity = sanity_check(mm_sc, "mdgnn_localized")

    # ---- quote plain MDGNN (pretest) from the pt_core significance run -----
    with open(PLAIN_MDGNN_SRC, "r", encoding="utf-8") as f:
        plain = json.load(f)["metrics"]["MDGNN"]
    assert abs(plain["sharpe"] - EXPECT_PLAIN_MDGNN) < 0.001, \
        f"plain-MDGNN quote drifted: {plain['sharpe']} vs {EXPECT_PLAIN_MDGNN}"
    print(f"[quote] plain MDGNN (pretest, {PLAIN_MDGNN_SRC}): "
          f"Sharpe={plain['sharpe']:.4f} hit={plain['hit_rate']:.4f} "
          f"traded={plain['n_traded']}", flush=True)

    # ---- the variant: event-localized MDGNN, original function VERBATIM ----
    t1 = time.time()
    acts = train_eval_mdgnn_localized(m, tr, te, cfg, kg)
    train_time = time.time() - t1
    print(f"[mdgnn-loc] train+eval done in {train_time:.0f}s", flush=True)

    pnl, dec = evaluate_actions(te, acts)
    mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
    mix = {str(k): int(v) for k, v in zip(*np.unique(acts, return_counts=True))}
    print(f"[mdgnn-loc] Sharpe={mm['sharpe']:.4f} AnnRet={mm['ann_return']:.2%} "
          f"hit={mm['hit_rate']:.4f} traded={mm.get('n_traded', mm['n'])}/{mm['n']} "
          f"maxDD={mm['max_drawdown']:.2%} mix(hold/long/short)={mix}", flush=True)

    # ---- 3-row comparison ---------------------------------------------------
    print(f"\n{'model':28s} {'Sharpe':>8s} {'Hit':>7s} {'traded':>7s}")
    for name, r in (("MDGNN (plain, quoted)", plain),
                    ("MDGNN-localized (this run)", mm),
                    ("SC-EARL (sanity)", mm_sc)):
        print(f"{name:28s} {r['sharpe']:8.3f} {r['hit_rate']:7.3f} "
              f"{r.get('n_traded', r['n']):7d}", flush=True)

    ag.flush()   # private cache only
    cache_size_after = os.path.getsize(CACHE)
    print(f"[cache] byte size before={cache_size_before} after={cache_size_after} "
          f"(unchanged={cache_size_before == cache_size_after})", flush=True)

    save_json({
        "config": CONFIG,
        "protocol": ("scearl.gnn_baseline.train_eval_mdgnn_localized reused "
                     "VERBATIM (the reviewer-Q7 function behind the leaky-graph "
                     "-1.32, outputs/mdgnn_loc.log); pretest spec, identical "
                     "decision stream, hold=3, net 10bps, seed 2026; plain "
                     "MDGNN quoted from outputs/aaai_pt_core/significance/"
                     "report.json, not re-run"),
        "sanity_baseline_reproduced": sanity,
        "fusion_params": vars(fuser.p),
        "metrics": {
            "MDGNN (pretest, quoted)": plain,
            "MDGNN-localized (pretest)": mm,
            "SC-EARL (pretest, sanity)": mm_sc,
        },
        "action_mix_localized": mix,
        "leaky_graph_twins": {
            "MDGNN-localized": -1.321,   # outputs/mdgnn_loc.log
            "MDGNN (leaky headline, significance_real)": -2.772,
            "MDGNN (REVISION_RESULTS.md sec E same-run twin)": -1.20,
            "note": ("REVISION_RESULTS.md section E lists plain MDGNN -1.20 "
                     "from its own re-run; the paper's leaky headline plain "
                     "MDGNN is -2.77 (outputs/significance_real/report.json)"),
        },
        "localized_train_eval_sec": round(train_time, 1),
        "runtime_sec": round(time.time() - t0, 1),
    }, os.path.join(out_dir, "mdgnn_localized.json"))
    print(f"[done] -> {out_dir}/mdgnn_localized.json ({time.time()-t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
