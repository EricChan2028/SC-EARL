#!/usr/bin/env python3
"""AAAI-27 revision, tag pt_regimediag: recompute the Regime-Stability
diagnostics (paper fig_regime + surrounding text) on the corrected PRIMARY
pretest spec (configs/uploaded_clean30_pretest.yaml, data
data_cleangraph30_pretest/, 191 edges).

The paper currently quotes LEAKY-graph numbers:
  graph polarity directional accuracy 0.513 train / 0.522 test;
  LLM all-decision accuracy 0.186 / 0.242 (abstains ~60%);
  778 traded test decisions, traded accuracy 0.555;
  "LLM-direction strategy: negative train Sharpe, positive test Sharpe".

This script recomputes, on the pretest train (5368) / test (2179) streams:
  (1) graph-polarity directional accuracy, calibrated beta*sign(phi)
      convention (beta = train sign of mean(sign(gp)*fwd), exactly the
      RobustFusionTrader.fit statistic).  Accuracy is reported over decisions
      with nonzero direction AND nonzero fwd (this is what the historical
      0.513/0.522 were: the gross hit rate of the trade-everything GraphOnly
      policy, which excludes zero-PnL decisions), plus the all-decision
      variant for transparency.
  (2) LLM direction accuracy replicating scripts/reconcile_accuracy.py
      split_stats() verbatim: all-decision accuracy counting abstentions as
      errors, abstention fraction, traded-only accuracy/counts, and the
      pipeline (daily-portfolio, net 10bps) Sharpe/hit of the LLMOnly policy.
  (3) LLM-direction strategy per-decision Sharpe train vs test, gross and
      net (mean/std*sqrt(252), the fusion_policy._sharpe convention), over
      all decisions and over traded decisions, plus the daily-portfolio
      Sharpe gross/net -- to verify/refute "negative train Sharpe, positive
      test Sharpe".  The same numbers for the calibrated graph-direction
      strategy are included for the figure narrative.
  (4) a single clearly-keyed JSON with everything fig_regime needs.

Sanity anchor: the run re-fits RobustFusionTrader on the train stream and must
reproduce the pretest headline (net Sharpe 1.4364, 472 traded, hit 0.5148)
before any diagnostic is reported.  Hard RuntimeError otherwise (pattern of
scripts/aaai_pt_core.py).

Cache rule: NEVER touches shared caches; private copy at
outputs/cache_pt_regimediag/llm_cache.json seeded from
outputs/cache_cleangraph30_pretest/llm_cache.json (+ outputs/cache_pt_core
keys).  Expect zero new API calls.

Usage:
  python scripts/aaai_pt_regimediag.py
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
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from scearl.policy import baseline_llm_only
from run_experiment import evaluate_actions

TAG = "pt_regimediag"
CONFIG = "configs/uploaded_clean30_pretest.yaml"
CACHE_SRC = "outputs/cache_cleangraph30_pretest/llm_cache.json"
CACHE_EXTRA = "outputs/cache_pt_core/llm_cache.json"   # same spec, superset
CACHE = f"outputs/cache_{TAG}/llm_cache.json"
OUT_DIR = ensure_dir(os.path.join("outputs", "aaai_pt_core", "regime_diag"))
HOLD = 3
EXPECT = dict(sharpe=1.4364, n_traded=472, hit_rate=0.5148)   # pretest headline
EXPECT_N = dict(train=5368, test=2179)


def private_cache() -> str:
    """Seed the private cache from the shared pretest cache (+ pt_core keys).
    Existing private entries win; SHARED caches are never written."""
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


def build():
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


def _sharpe_pd(pnl) -> float:
    """Per-decision Sharpe, fusion_policy._sharpe convention."""
    pnl = np.asarray(pnl, dtype=float)
    if len(pnl) == 0 or pnl.std() == 0:
        return 0.0
    return float(pnl.mean() / (pnl.std() + 1e-9) * np.sqrt(252))


def stream_signals(env):
    gp = np.asarray([it.get("graph_potential_obs", it["graph_potential"])
                     for it in env.stream], dtype=float)
    fwd = np.asarray([it["fwd"] for it in env.stream], dtype=float)
    return gp, fwd


def graph_stats(env, name, beta, txn):
    """(1) calibrated graph-polarity directional accuracy + strategy Sharpe."""
    gp, fwd = stream_signals(env)
    d = beta * np.sign(gp)                       # calibrated beta*sign(phi)
    nz = (d != 0) & (fwd != 0)                   # nonzero-direction & nonzero-fwd
    acc_nz = float((d[nz] == np.sign(fwd[nz])).mean()) if nz.any() else 0.0
    acc_all = float((d == np.sign(fwd)).mean())
    # trade-everything graph strategy (== GraphOnly when beta=+1)
    pnl_gross = d * fwd
    pnl_net = d * fwd - txn * np.abs(d)
    acts = np.where(d > 0, 1, np.where(d < 0, 2, 0)).astype(int)
    pnl_env, dec = evaluate_actions(env, acts)
    assert np.allclose(pnl_env, pnl_net, atol=1e-12), "graph pnl mismatch"
    mm_net = perf_metrics(pnl_net, decisions=dec, hold_days=HOLD)
    mm_gross = perf_metrics(pnl_gross, decisions=dec, hold_days=HOLD)
    out = dict(
        split=name,
        n_decisions=int(len(fwd)),
        beta=float(beta),
        directional_edge_mean_sign_gp_times_fwd=float((np.sign(gp) * fwd).mean()),
        n_nonzero=int(nz.sum()),
        n_dir_zero=int((d == 0).sum()),
        n_fwd_zero=int((fwd == 0).sum()),
        acc_nonzero_fwd=acc_nz,                  # the paper's 0.513/0.522 analogue
        acc_all_decisions=acc_all,
        strategy=dict(
            per_decision_sharpe_gross=_sharpe_pd(pnl_gross),
            per_decision_sharpe_net=_sharpe_pd(pnl_net),
            daily_portfolio_sharpe_gross=float(mm_gross["sharpe"]),
            daily_portfolio_sharpe_net=float(mm_net["sharpe"]),
            hit_rate_net=float(mm_net["hit_rate"]),
            n_traded_net=int(mm_net["n_traded"]),
        ),
    )
    print(f"[graph:{name}] n={out['n_decisions']} beta={beta:+.0f} "
          f"acc(nonzero fwd)={acc_nz:.4f} acc(all)={acc_all:.4f} "
          f"edge={out['directional_edge_mean_sign_gp_times_fwd']:+.5f} "
          f"pdSharpe g/n={out['strategy']['per_decision_sharpe_gross']:+.3f}/"
          f"{out['strategy']['per_decision_sharpe_net']:+.3f} "
          f"dailySharpe g/n={out['strategy']['daily_portfolio_sharpe_gross']:+.3f}/"
          f"{out['strategy']['daily_portfolio_sharpe_net']:+.3f}", flush=True)
    return out


def llm_stats(env, name, txn):
    """(2)+(3) reconcile_accuracy.split_stats() replicated verbatim, extended
    with per-decision gross/net Sharpe of the LLM-direction strategy."""
    o = env.all_obs()
    fwd = np.array([it["fwd"] for it in env.stream])
    ldir = np.sign(o[:, 4])                       # sign(llm_dir * llm_conf)
    posmap = {0: 0.0, 1: 1.0, 2: -1.0}
    acts = baseline_llm_only(env)
    pos = np.array([posmap[a] for a in acts])
    traded = pos != 0
    pnl, dec = evaluate_actions(env, acts)        # net of 10bps (env convention)
    mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
    pnl_gross = pos * fwd
    pnl_net = pos * fwd - txn * np.abs(pos)
    assert np.allclose(pnl_net, pnl, atol=1e-12), "llm pnl mismatch"
    mm_gross = perf_metrics(pnl_gross, decisions=dec, hold_days=HOLD)
    out = dict(
        split=name,
        n_decisions=int(len(fwd)),
        frac_abstain=float((ldir == 0).mean()),
        acc_all_incl_abstain=float((ldir == np.sign(fwd)).mean()),
        n_traded=int(traded.sum()),
        acc_on_traded=float((np.sign(pos[traded]) == np.sign(fwd[traded])).mean())
                      if traded.any() else 0.0,
        hit_rate_traded_net=float(mm["hit_rate"]),
        strategy=dict(
            per_decision_sharpe_gross_all=_sharpe_pd(pnl_gross),
            per_decision_sharpe_net_all=_sharpe_pd(pnl_net),
            per_decision_sharpe_gross_traded=_sharpe_pd(pnl_gross[traded]),
            per_decision_sharpe_net_traded=_sharpe_pd(pnl_net[traded]),
            daily_portfolio_sharpe_gross=float(mm_gross["sharpe"]),
            daily_portfolio_sharpe_net=float(mm["sharpe"]),
            mean_gross_bps_per_trade=float(pnl_gross[traded].mean() * 1e4)
                                     if traded.any() else 0.0,
            mean_net_bps_per_trade=float(pnl_net[traded].mean() * 1e4)
                                   if traded.any() else 0.0,
        ),
    )
    print(f"[llm:{name}] n={out['n_decisions']} abstain={out['frac_abstain']:.4f} "
          f"accAll={out['acc_all_incl_abstain']:.4f} nTrd={out['n_traded']} "
          f"accTrd={out['acc_on_traded']:.4f} hitNet={out['hit_rate_traded_net']:.4f} "
          f"pdSharpe(all) g/n={out['strategy']['per_decision_sharpe_gross_all']:+.3f}/"
          f"{out['strategy']['per_decision_sharpe_net_all']:+.3f} "
          f"pdSharpe(trd) g/n={out['strategy']['per_decision_sharpe_gross_traded']:+.3f}/"
          f"{out['strategy']['per_decision_sharpe_net_traded']:+.3f} "
          f"dailySharpe g/n={out['strategy']['daily_portfolio_sharpe_gross']:+.3f}/"
          f"{out['strategy']['daily_portfolio_sharpe_net']:+.3f}", flush=True)
    return out


def main():
    t0 = time.time()
    cfg, m, kg, ag, sp, tr, te = build()
    txn = float(cfg["rl"]["txn_cost"])
    n_cache_before = len(ag._cache)
    print(f"[env] train decisions={tr.n}  test decisions={te.n}  "
          f"cache entries={n_cache_before}", flush=True)
    if tr.n != EXPECT_N["train"] or te.n != EXPECT_N["test"]:
        raise RuntimeError(f"stream size mismatch: got {tr.n}/{te.n}, "
                           f"expected {EXPECT_N}")

    # sanity anchor: refit the fusion, must reproduce the pretest headline
    fuser = RobustFusionTrader(cfg).fit(tr)
    print(f"[fusion] params: {fuser.p}", flush=True)
    pnl_head, dec_head = evaluate_actions(te, fuser.act(te))
    mm_head = perf_metrics(pnl_head, decisions=dec_head, hold_days=HOLD)
    sanity = sanity_check(mm_head, "regime_diag")

    # (1) calibrated graph polarity (beta fit on TRAIN, applied to both splits)
    gp_tr, fwd_tr = stream_signals(tr)
    beta = 1.0 if (np.sign(gp_tr) * fwd_tr).mean() >= 0 else -1.0
    graph = {name: graph_stats(env, name, beta, txn)
             for name, env in (("train", tr), ("test", te))}
    # test-window beta (sign-stability check, aaai_pt_polarity beta_stat style)
    gp_te, fwd_te = stream_signals(te)
    beta_te = 1.0 if (np.sign(gp_te) * fwd_te).mean() >= 0 else -1.0
    graph["beta_train"] = float(beta)
    graph["beta_test_recomputed"] = float(beta_te)
    graph["beta_sign_stable"] = bool(beta == beta_te)

    # (2)+(3) LLM direction diagnostics
    llm = {name: llm_stats(env, name, txn)
           for name, env in (("train", tr), ("test", te))}

    n_cache_after = len(ag._cache)
    ag.flush()   # private cache only

    # (4) figure-ready block
    figure = dict(
        graph_polarity_directional_acc=dict(
            train=round(graph["train"]["acc_nonzero_fwd"], 4),
            test=round(graph["test"]["acc_nonzero_fwd"], 4)),
        llm_all_decision_acc=dict(
            train=round(llm["train"]["acc_all_incl_abstain"], 4),
            test=round(llm["test"]["acc_all_incl_abstain"], 4)),
        llm_abstain_frac=dict(
            train=round(llm["train"]["frac_abstain"], 4),
            test=round(llm["test"]["frac_abstain"], 4)),
        llm_traded_acc=dict(
            train=round(llm["train"]["acc_on_traded"], 4),
            test=round(llm["test"]["acc_on_traded"], 4)),
        llm_n_traded=dict(
            train=llm["train"]["n_traded"], test=llm["test"]["n_traded"]),
        llm_per_decision_sharpe_net_all=dict(
            train=round(llm["train"]["strategy"]["per_decision_sharpe_net_all"], 4),
            test=round(llm["test"]["strategy"]["per_decision_sharpe_net_all"], 4)),
        llm_daily_portfolio_sharpe_net=dict(
            train=round(llm["train"]["strategy"]["daily_portfolio_sharpe_net"], 4),
            test=round(llm["test"]["strategy"]["daily_portfolio_sharpe_net"], 4)),
    )

    payload = dict(
        config=CONFIG,
        tag=TAG,
        protocol=("scripts/reconcile_accuracy.py split_stats() replicated on the "
                  "pretest primary spec; graph accuracy = calibrated "
                  "beta*sign(graph_potential_obs) vs sign(fwd) over decisions "
                  "with nonzero direction and nonzero fwd (the historical "
                  "0.513/0.522 convention = gross GraphOnly hit rate); LLM "
                  "abstentions counted as errors in the all-decision accuracy; "
                  "per-decision Sharpe = mean/std*sqrt(252) "
                  "(fusion_policy._sharpe); daily-portfolio Sharpe = "
                  "perf_metrics(hold=3); net = 10bps one-way; seed 2026"),
        old_leaky_numbers_in_paper=dict(
            graph_polarity_acc=dict(train=0.513, test=0.522),
            llm_all_decision_acc=dict(train=0.186, test=0.242),
            llm_abstain_frac="~0.60",
            llm_n_traded_test=778,
            llm_traded_acc_test=0.555,
            llm_sharpe_claim="negative train Sharpe, positive test Sharpe"),
        sanity_baseline_reproduced=sanity,
        fusion_params=vars(fuser.p),
        n_decisions=dict(train=int(tr.n), test=int(te.n)),
        graph_polarity=graph,
        llm_direction=llm,
        figure=figure,
        llm_cache=dict(entries_before=n_cache_before,
                       entries_after=n_cache_after,
                       new_api_calls=n_cache_after - n_cache_before),
        runtime_sec=round(time.time() - t0, 1),
    )
    save_json(payload, os.path.join(OUT_DIR, "regime_diag.json"))
    print(f"[cache] entries {n_cache_before} -> {n_cache_after} "
          f"(new API calls: {n_cache_after - n_cache_before})", flush=True)
    print(f"[done] -> {OUT_DIR}/regime_diag.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
