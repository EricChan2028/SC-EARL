#!/usr/bin/env python3
"""AAAI-27 revision, tag pt_core: the missing CORE experiment battery on the
corrected PRIMARY spec ("pretest": look-ahead-free directed edges fit on all
data strictly before the first test day; config
configs/uploaded_clean30_pretest.yaml, data data_cleangraph30_pretest/, 191
directed+industry edges).

Parts (each writes its own JSON under outputs/aaai_pt_core/<part>/):

  significance : paired Wilcoxon on per-decision PnL + stationary block
                 bootstrap 95% CI on the Sharpe gap, SC-EARL vs GraphOnly /
                 LLMOnly / BuyHold / Random / MDGNN, main split.
                 Byte-adapted from scripts/significance_real.py (whose
                 outputs/aaai_cleangraph30/significance_real/report.json is the
                 strict-train twin); only config + PRIVATE cache change.
  ablations    : the paper's ablation grid re-run on the pretest config,
                 mirroring scripts/ablations_real.py: full / w-o importance
                 gate / w-o conflict de-risk / w-o LLM / gate thr sweep / PPO
                 fusion (overfit ctrl) / hops 1-3, PLUS decay-gamma sweep and
                 the preevent-magnitude variant (magnitude_mode="preevent").
  timing       : same-day-close vs next-day-close (delayed fill) bracket,
                 reusing scripts/aaai_timing.py::run() VERBATIM as
                 scripts/aaai_cleangraph30_timing.py did (strict-train twin =
                 outputs/aaai_cleangraph30/timing_clean.json).
  legs         : long-only / short-only / both decomposition of the main-split
                 SC-EARL actions + cost stress 0 / 10 / 30 bps one-way
                 (pattern of aaai_fullscale.py::stage_legs_costs, but through
                 the ORIGINAL evaluate_actions/perf_metrics pipeline).
  ppo          : PPO fusion (run_experiment.train_ppo, 600 updates) across
                 5 seeds -> variance of the free-RL overfitting control.

Sanity anchor enforced in every part that builds the main split: SC-EARL
(RobustFusionTrader, seed 2026) must reproduce net Sharpe 1.4364 / 472 traded
/ hit 0.5148 (outputs/aaai_cleangraph30/aaai_cleangraph30_pretest/main/
metrics.json). Hard RuntimeError otherwise.

Cache rule: NEVER touches the shared cache; private copy at
outputs/cache_pt_core/llm_cache.json seeded from
outputs/cache_cleangraph30_pretest/llm_cache.json.

Usage (cwd anywhere; script chdirs to the repo):
  python scripts/aaai_pt_core.py --part significance
  ... --part ablations | timing | legs | ppo | all
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(_HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, _HERE)
os.chdir(REPO)

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics, propagation_hit_rate
from scearl.data import load_market
from scearl.env import ACTION_TO_POS, EventTradingEnv
from scearl.fusion_policy import (FusionParams, RobustFusionTrader, _extract,
                                  _positions)
from scearl.kg import SupplyChainKG
from scearl.policy import (baseline_buy_and_hold, baseline_graph_only,
                           baseline_llm_only, baseline_random)
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions, train_ppo

TAG = "pt_core"
CONFIG = "configs/uploaded_clean30_pretest.yaml"
CACHE_SRC = "outputs/cache_cleangraph30_pretest/llm_cache.json"
CACHE_EXTRA = "outputs/cache_pt_structure/llm_cache.json"  # gamma-sweep twin, same spec
CACHE = f"outputs/cache_{TAG}/llm_cache.json"
OUT_ROOT = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))
HOLD = 3
EXPECT = dict(sharpe=1.4364, n_traded=472, hit_rate=0.5148)   # pretest headline


# --------------------------------------------------------------------------- #
def private_cache() -> str:
    """Seed the private cache from the shared pretest cache (+ any extra keys
    the pt_structure twin already resolved on this same spec). Existing private
    entries always win; the SHARED caches are never written."""
    ensure_dir(os.path.dirname(CACHE))
    merged = {}
    for src in ("data_frozen_reasoner/qwen-plus.json", CACHE_SRC, CACHE_EXTRA):
        if os.path.exists(src):
            with open(src, "r", encoding="utf-8") as f:
                merged.update(json.load(f))
    if os.path.exists(CACHE):
        with open(CACHE, "r", encoding="utf-8") as f:
            merged.update(json.load(f))
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    return CACHE


def build(cfg_mut=None, hold=HOLD):
    """Load config -> private cache -> optional mutation -> market/KG/envs."""
    cfg = load_config(CONFIG)
    cfg["agent"]["cache_path"] = private_cache()   # NEVER the shared cache
    if cfg_mut:
        cfg_mut(cfg)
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


def metric_for_actions(env, acts, hold=HOLD):
    pnl, dec = evaluate_actions(env, acts)
    return perf_metrics(pnl, decisions=dec, hold_days=hold)


def pos_to_actions(pos):
    return np.where(pos > 0, 1, np.where(pos < 0, 2, 0)).astype(int)


# --------------------------------------------------------------------------- #
# (a) significance -- adapted verbatim from scripts/significance_real.py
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


def part_significance():
    t0 = time.time()
    out_dir = ensure_dir(os.path.join(OUT_ROOT, "significance"))
    cfg, m, kg, ag, sp, tr, te = build()
    print(f"[env] train decisions={tr.n}  test decisions={te.n}", flush=True)

    fuser = RobustFusionTrader(cfg).fit(tr)
    print(f"[fusion] params: {fuser.p}", flush=True)
    res = {"SC-EARL": evaluate_actions(te, fuser.act(te))}
    res["GraphOnly"] = evaluate_actions(te, baseline_graph_only(te))
    res["LLMOnly"] = evaluate_actions(te, baseline_llm_only(te))
    res["BuyHold"] = evaluate_actions(te, baseline_buy_and_hold(te))
    res["Random"] = evaluate_actions(te, baseline_random(te, cfg["seed"]))
    try:
        from scearl.gnn_baseline import train_eval_mdgnn
        res["MDGNN"] = evaluate_actions(te, train_eval_mdgnn(m, tr, te, cfg))
    except Exception as e:
        print(f"[gnn skipped] {e}", flush=True)

    from scipy.stats import wilcoxon
    main_pnl = res["SC-EARL"][0]
    print(f"{'method':12s} {'Sharpe':>8s} {'AnnRet':>8s} {'Hit':>6s} {'traded':>7s}")
    table = {}
    for name, (pnl, dec) in res.items():
        mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
        table[name] = mm
        print(f"{name:12s} {mm['sharpe']:8.3f} {mm['ann_return']*100:7.2f}% "
              f"{mm['hit_rate']:6.3f} {mm.get('n_traded', mm['n']):7d}", flush=True)
    sanity = sanity_check(table["SC-EARL"], "significance")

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
              f"Sharpe gap={mean_gap:+.2f} [95% CI {lo:+.2f}, {hi:+.2f}]", flush=True)

    save_json({"config": CONFIG, "protocol": "scripts/significance_real.py adapted; "
               "paired Wilcoxon on per-decision PnL + stationary block bootstrap "
               "(2000 resamples, block 10) on the Sharpe gap; main split, net 10bps",
               "sanity_baseline_reproduced": sanity,
               "metrics": table, "significance": sig,
               "runtime_sec": round(time.time() - t0, 1)},
              os.path.join(out_dir, "report.json"))
    ag.flush()   # private cache only
    print(f"[done] -> {out_dir}/report.json ({time.time()-t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
# (b) ablations -- mirrors scripts/ablations_real.py + gamma + preevent
def part_ablations():
    t0 = time.time()
    out_dir = ensure_dir(os.path.join(OUT_ROOT, "ablations"))
    out = {}

    cfg, m, kg, ag, sp, tr, te = build()
    g, ld, lc, rec, fwd, hop = _extract(tr)
    gs = 1.0 if (np.sign(g) * fwd).mean() >= 0 else -1.0

    fuser = RobustFusionTrader(cfg).fit(tr)
    out["SC-EARL (full)"] = metric_for_actions(te, fuser.act(te))
    sanity = sanity_check(out["SC-EARL (full)"], "ablations")
    fusion_params = vars(fuser.p)

    gt, ldt, lct, rect, fwdt, hopt = _extract(te)

    # no-gate: graph direction only, trade everything
    p = FusionParams(gs, imp_gate=0.0, conflict_cut=1.0)
    out["w/o importance gate"] = metric_for_actions(
        te, pos_to_actions(_positions(gt, ldt, lct, rect, p)))

    # no-conflict: gate at tuned threshold but no conflict de-risk
    p = FusionParams(gs, imp_gate=fuser.p.imp_gate, conflict_cut=1.0)
    out["w/o conflict de-risk"] = metric_for_actions(
        te, pos_to_actions(_positions(gt, ldt, lct, rect, p)))

    # no-LLM: graph direction, all events (== GraphOnly)
    out["w/o LLM (graph only)"] = metric_for_actions(te, np.where(gt > 0, 1, 2))

    # gate threshold sensitivity
    for thr in (0.2, 0.3, 0.4, 0.5):
        p = FusionParams(gs, imp_gate=thr, conflict_cut=1.0)
        out[f"gate thr={thr}"] = metric_for_actions(
            te, pos_to_actions(_positions(gt, ldt, lct, rect, p)))

    # PPO free fusion (overfitting control), paper seed
    trader = train_ppo(tr, cfg)
    a_ppo, _, _ = trader.act_batch(te.all_obs(), greedy=True)
    out["PPO fusion (overfit ctrl)"] = metric_for_actions(te, a_ppo)

    # hop-depth sensitivity (rebuild KG with different max_hops)
    for k in (1, 2, 3):
        def mut(c, k=k):
            c["kg"]["max_hops"] = k
        cfg2, m2, kg2, ag2, sp2, tr2, te2 = build(mut)
        f2 = RobustFusionTrader(cfg2).fit(tr2)
        out[f"hops={k}"] = metric_for_actions(te2, f2.act(te2))
        ag2.flush()

    # decay-gamma sensitivity (theta=0, so stream membership is unchanged; the
    # pt_structure twin showed action-level invariance -- re-verified here)
    for gmm in (0.4, 0.5, 0.6, 0.7, 0.8):
        def mut(c, gmm=gmm):
            c["kg"]["decay_gamma"] = gmm
        cfg2, m2, kg2, ag2, sp2, tr2, te2 = build(mut)
        f2 = RobustFusionTrader(cfg2).fit(tr2)
        out[f"decay gamma={gmm}"] = metric_for_actions(te2, f2.act(te2))
        ag2.flush()

    # preevent event magnitude (kills the event-day-|return| magnitude channel)
    def mut_pe(c):
        c["data"]["magnitude_mode"] = "preevent"
    cfg3, m3, kg3, ag3, sp3, tr3, te3 = build(mut_pe)
    f3 = RobustFusionTrader(cfg3).fit(tr3)
    out["preevent magnitude (SC-EARL)"] = metric_for_actions(te3, f3.act(te3))
    out["preevent magnitude (GraphOnly)"] = metric_for_actions(
        te3, baseline_graph_only(te3))
    out["preevent magnitude (LLMOnly)"] = metric_for_actions(
        te3, baseline_llm_only(te3))
    pe_params = vars(f3.p)
    ag3.flush()

    print(f"\n{'variant':32s} {'Sharpe':>8s} {'AnnRet':>8s} {'Hit':>6s} {'traded':>7s}")
    for k, mm in out.items():
        print(f"{k:32s} {mm['sharpe']:8.3f} {mm['ann_return']*100:7.2f}% "
              f"{mm['hit_rate']:6.3f} {mm.get('n_traded', mm['n']):7d}", flush=True)

    ag.flush()
    save_json({"config": CONFIG, "protocol": "scripts/ablations_real.py grid + "
               "decay-gamma sweep + preevent-magnitude variant; pretest spec; "
               "net 10bps; leaky-graph twin = outputs/ablations_real/ablations.json",
               "sanity_baseline_reproduced": sanity,
               "fusion_params_full": fusion_params,
               "fusion_params_preevent": pe_params,
               "table": out, "runtime_sec": round(time.time() - t0, 1)},
              os.path.join(out_dir, "ablations.json"))
    print(f"[done] -> {out_dir}/ablations.json ({time.time()-t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
# (c) timing -- reuse aaai_timing.run() verbatim (as the cleangraph30 twin did)
def part_timing():
    t0 = time.time()
    out_dir = ensure_dir(os.path.join(OUT_ROOT, "timing"))
    import aaai_timing as T
    T.PRIVATE_CACHE = private_cache()   # never the shared cache
    out = T.run(CONFIG, include_llm_only=True, use_fast_eval=False,
                cross_check_fast=True)
    got = out["results"]["same_day"]["SC-EARL"]
    sanity = sanity_check(got, "timing/same_day")
    out["sanity_baseline_reproduced"] = sanity
    out["note"] = ("PRETEST graph (data_cleangraph30_pretest); strict-train twin "
                   "= outputs/aaai_cleangraph30/timing_clean.json; leaky-graph "
                   "twin = outputs/aaai_timing/results_30stock.json")
    save_json(out, os.path.join(out_dir, "timing_pretest.json"))
    print(f"[done] -> {out_dir}/timing_pretest.json ({time.time()-t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
# (d) legs + cost stress on the main-split SC-EARL actions
def part_legs():
    t0 = time.time()
    out_dir = ensure_dir(os.path.join(OUT_ROOT, "legs_costs"))
    cfg, m, kg, ag, sp, tr, te = build()
    fuser = RobustFusionTrader(cfg).fit(tr)
    acts = fuser.act(te)
    pnl, dec = evaluate_actions(te, acts)          # net of env txn = 10 bps
    mm_head = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
    sanity = sanity_check(mm_head, "legs_costs")

    fwd = np.asarray([it["fwd"] for it in te.stream], dtype=float)
    pos = np.asarray([ACTION_TO_POS[int(a)] for a in acts], dtype=float)
    # cross-check the env's pnl against the manual formula at 10 bps
    manual = pos * fwd - cfg["rl"]["txn_cost"] * np.abs(pos)
    assert np.allclose(manual, pnl, atol=1e-12), "manual pnl mismatch"

    legs = {}
    for label, msk in (("long_only", acts == 1), ("short_only", acts == 2),
                       ("both", acts != 0)):
        if msk.sum() == 0:
            legs[label] = {"n_traded": 0}
            continue
        sub_pnl = pnl[msk]
        sub_dec = [d for d, keep in zip(dec, msk) if keep]
        mmm = perf_metrics(sub_pnl, decisions=sub_dec, hold_days=HOLD)
        mmm["mean_net_bps_per_trade"] = float(sub_pnl.mean() * 1e4)
        mmm["mean_gross_bps_per_trade"] = float(
            (pos[msk] * fwd[msk]).mean() * 1e4)
        legs[label] = mmm
        print(f"[legs] {label:10s}: n={mmm['n_traded']:5d} "
              f"Sharpe={mmm['sharpe']:7.3f} AnnRet={mmm['ann_return']:8.3%} "
              f"Hit={mmm['hit_rate']:.3f} net={mmm['mean_net_bps_per_trade']:+.1f} "
              f"gross={mmm['mean_gross_bps_per_trade']:+.1f} bps", flush=True)

    costs = {}
    for label, c in (("gross_0bps", 0.0), ("net_10bps", 0.001), ("net_30bps", 0.003)):
        pnl_c = pos * fwd - c * np.abs(pos)
        mmm = perf_metrics(pnl_c, decisions=dec, hold_days=HOLD)
        traded = pnl_c[pos != 0]
        mmm["mean_net_bps_per_trade"] = float(traded.mean() * 1e4) if len(traded) else 0.0
        costs[label] = mmm
        print(f"[cost] {label:10s}: Sharpe={mmm['sharpe']:7.3f} "
              f"AnnRet={mmm['ann_return']:8.3%} Hit={mmm['hit_rate']:.3f} "
              f"mean={mmm['mean_net_bps_per_trade']:+.1f} bps/trade", flush=True)
    assert abs(costs["net_10bps"]["sharpe"] - mm_head["sharpe"]) < 1e-9

    ag.flush()
    save_json({"config": CONFIG, "protocol": "SC-EARL main-split test actions "
               "held fixed; legs = daily-portfolio metrics of the traded subset "
               "(pattern of aaai_fullscale.py::stage_legs_costs, via the original "
               "evaluate_actions/perf_metrics pipeline); costs one-way",
               "sanity_baseline_reproduced": sanity,
               "fusion_params": vars(fuser.p),
               "headline_net10bps": mm_head, "legs": legs, "cost_stress": costs,
               "runtime_sec": round(time.time() - t0, 1)},
              os.path.join(out_dir, "legs_costs.json"))
    print(f"[done] -> {out_dir}/legs_costs.json ({time.time()-t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
# (e) PPO fusion across seeds (free-RL overfitting control variance)
def part_ppo():
    t0 = time.time()
    out_dir = ensure_dir(os.path.join(OUT_ROOT, "ppo_seeds"))
    cfg, m, kg, ag, sp, tr, te = build()
    # anchor: robust fusion headline must reproduce before the seed study
    fuser = RobustFusionTrader(cfg).fit(tr)
    sanity = sanity_check(metric_for_actions(te, fuser.act(te)), "ppo_seeds")

    seeds = [2026, 1, 2, 3, 4]
    rows = {}
    for sd in seeds:
        ts = time.time()
        cfg_s = json.loads(json.dumps(cfg))   # deep copy incl. cache path
        cfg_s["seed"] = sd
        set_seed(sd)                          # torch/np init for PPOTrader
        trader = train_ppo(tr, cfg_s)
        a_ppo, _, _ = trader.act_batch(te.all_obs(), greedy=True)
        mmm = metric_for_actions(te, a_ppo)
        act_mix = {str(k): int(v) for k, v in
                   zip(*np.unique(a_ppo, return_counts=True))}
        rows[str(sd)] = dict(**mmm, action_mix=act_mix,
                             runtime_sec=round(time.time() - ts, 1))
        print(f"[ppo seed={sd:5d}] Sharpe={mmm['sharpe']:7.3f} "
              f"AnnRet={mmm['ann_return']:8.3%} Hit={mmm['hit_rate']:.3f} "
              f"traded={mmm.get('n_traded', mmm['n'])}/{mmm['n']} "
              f"mix={act_mix} ({rows[str(sd)]['runtime_sec']}s)", flush=True)

    sh = np.array([rows[str(s)]["sharpe"] for s in seeds])
    summary = dict(seeds=seeds, sharpe_mean=round(float(sh.mean()), 4),
                   sharpe_std=round(float(sh.std(ddof=0)), 4),
                   sharpe_min=round(float(sh.min()), 4),
                   sharpe_max=round(float(sh.max()), 4),
                   per_seed_sharpe=[round(float(x), 4) for x in sh])
    print(f"[ppo] Sharpe mean={summary['sharpe_mean']} "
          f"+- {summary['sharpe_std']} (min {summary['sharpe_min']}, "
          f"max {summary['sharpe_max']})", flush=True)

    ag.flush()
    save_json({"config": CONFIG, "protocol": "run_experiment.train_ppo (600 "
               "updates, rollout 1024, lambda_path 0.3) refit per seed on the "
               "pretest train stream; greedy eval on the main test split, net "
               "10 bps; robust-fusion headline re-verified first",
               "sanity_baseline_reproduced": sanity,
               "per_seed": rows, "summary": summary,
               "runtime_sec": round(time.time() - t0, 1)},
              os.path.join(out_dir, "ppo_seeds.json"))
    print(f"[done] -> {out_dir}/ppo_seeds.json ({time.time()-t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all",
                    choices=["all", "significance", "ablations", "timing",
                             "legs", "ppo"])
    args = ap.parse_args()
    parts = {"significance": part_significance, "ablations": part_ablations,
             "timing": part_timing, "legs": part_legs, "ppo": part_ppo}
    todo = list(parts) if args.part == "all" else [args.part]
    for name in todo:
        print("=" * 70)
        print(f"[pt_core] part: {name}")
        parts[name]()


if __name__ == "__main__":
    main()
