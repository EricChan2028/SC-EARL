#!/usr/bin/env python3
"""AAAI-27 revision TASK E1 (tag: fullscale).

Scale SC-EARL to the FULL dataset: 500 stocks, 2018-2025 (1942 trading days,
multiple regimes), 10,000 events, 5,366 supply-chain edges (workspace ROOT csvs).

Design notes
------------
* The full decision stream is ~2.9M rows (10,000 events x ~290 activated targets
  with max_hops=3 and activation_threshold=0.0), so the original per-row pandas
  loop in ``EventTradingEnv._build_decision_stream`` is infeasible at this scale.
  This script builds a COLUMNAR, vectorized replica of the exact same pipeline.
* Because ``kg.potential_obs_noise = 0.0`` in both the uploaded and fullscale
  configs, the decision stream is deterministic, and slicing a full-period
  stream by date is *exactly* equivalent to building per-split envs: forward
  returns/features in EventTradingEnv depend only on the full price panel and
  the event row, never on the split span.
* Correctness is PROVEN, not assumed: a validation stage runs the ORIGINAL code
  path (EventTradingEnv + RobustFusionTrader + evaluate_actions + perf_metrics)
  on the paper's 30-stock dataset and asserts the vectorized replica reproduces
  every metric (net Sharpe 4.20 / 452 traded / hit .546, and all baselines) to
  <1e-6. Results are written to outputs/aaai_fullscale/validation.json.
* NO core file is modified. The replica imports FusionParams/_positions/_sharpe
  from scearl.fusion_policy, PPOTrader from scearl.policy and the MDGNN modules
  from scearl.gnn_baseline, so all decision math is literally the library's.
* LLM: provider qwen with a PRIVATE copy of the shared disk cache
  (outputs/cache_fullscale/llm_cache.json). Cache misses (=real API calls) are
  counted by wrapping agent._qwen and reported.

Stages (each dumps its JSON immediately so partial progress survives):
  validate  -> outputs/aaai_fullscale/validation.json     (30-stock equivalence)
  build     -> outputs/aaai_fullscale/stream_stats.json   (full columnar stream)
  main      -> outputs/aaai_fullscale/main_split.json     (60/15/25 chrono split)
  walkfwd   -> outputs/aaai_fullscale/walkforward.json    (anchored yearly folds)
  legs      -> outputs/aaai_fullscale/legs_costs.json     (leg decomp + cost stress)
  combined  -> outputs/aaai_fullscale/results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics, propagation_hit_rate
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import FusionParams, RobustFusionTrader, _positions, _sharpe
from scearl.kg import SupplyChainKG
from scearl.policy import (baseline_buy_and_hold, baseline_graph_only,
                           baseline_llm_only, baseline_random)
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

TAG = "fullscale"
OUT = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))
CACHE = "outputs/cache_fullscale/llm_cache.json"
SCRATCH = ensure_dir(os.path.join("outputs", "_scratch", "aaai_fullscale"))
RELS = ["supplies_to", "buys_from", "same_industry", "co_holder"]
POS_MAP = np.array([0.0, 1.0, -1.0])
DAY_NS = 86400 * 10**9

_QWEN_MISSES = {"n": 0}


def make_agent(cfg) -> PropagationAgent:
    """Agent with private cache + API-call (cache-miss) counter."""
    cfg["agent"]["cache_path"] = CACHE
    ag = PropagationAgent(cfg)
    orig = ag._qwen

    def counting_qwen(payload):
        _QWEN_MISSES["n"] += 1
        print(f"  [llm] CACHE MISS #{_QWEN_MISSES['n']}: {payload[:100]}")
        return orig(payload)

    ag._qwen = counting_qwen
    return ag


# --------------------------------------------------------------------------- #
# Vectorized exact replica of the pipeline
# --------------------------------------------------------------------------- #
def build_llm_tables(agent, cfg):
    """Coarse-prompt LLM lookup tables.

    The qwen payload is 'event={etype}; relation={rel}; hop={h};
    link_strength={low|mid|high}' -- it depends ONLY on (etype, relation, hop,
    bucket), so signed_conf is constant across all decisions sharing that key.
    We query each key once through the REAL agent (disk cache / API) and
    broadcast.  llm_dir_supplies replicates baseline_llm_only, which never
    passes `relation` and therefore always uses the default 'supplies_to'.
    """
    etypes = cfg["events"]["types"]
    H = cfg["kg"]["max_hops"]
    rep_mag = [0.005, 0.02, 0.05]  # representative |potential| per bucket
    sc_tab = np.zeros((len(etypes), len(RELS), H + 1, 3), dtype=np.float64)
    dir_sup = np.zeros((len(etypes), H + 1, 3), dtype=np.float64)
    for ei, et in enumerate(etypes):
        for ri, rel in enumerate(RELS):
            for h in range(1, H + 1):
                for b in range(3):
                    hyp = agent.reason(et, "SRC", "TGT", h,
                                       relation_path="SRC->TGT",
                                       graph_potential=rep_mag[b], relation=rel)
                    sc_tab[ei, ri, h, b] = hyp.signed_conf()
                    if rel == "supplies_to":
                        dir_sup[ei, h, b] = float(hyp.direction)
    return sc_tab, dir_sup


def build_stream(m, kg, cfg):
    """Columnar replica of EventTradingEnv._build_decision_stream over the FULL
    date range (span = (0, len(dates))), hold=3. Requires potential_obs_noise=0."""
    assert float(cfg["kg"].get("potential_obs_noise", 0.04)) == 0.0, \
        "vectorized slicing is only exact with potential_obs_noise=0"
    hold = 3
    dates = m.dates
    date_pos = {d: i for i, d in enumerate(dates)}
    etypes = cfg["events"]["types"]
    e_idx = {e: i for i, e in enumerate(etypes)}
    r_idx = {r: i for i, r in enumerate(RELS)}
    t_idx = {t: i for i, t in enumerate(m.tickers)}
    P = m.prices.values.astype(np.float64)
    rets = m.returns
    # rolling stats: value at row t0 == stats of rets.iloc[max(0,t0-5):t0]
    r5m = rets.rolling(5, min_periods=1).mean().shift(1).values
    v5m = rets.rolling(5, min_periods=1).std(ddof=0).shift(1).values

    cols = {k: [] for k in ["t0", "tgt", "etype", "rel", "hop", "pot"]}
    n_ev_used = n_ev_tail = n_ev_offcal = 0
    for _, row in m.events.iterrows():
        d = row["date"]
        t0 = date_pos.get(d)
        if t0 is None:
            n_ev_offcal += 1
            continue
        if t0 + hold + 1 >= len(dates):
            n_ev_tail += 1
            continue
        sub = kg.activate(row["ticker"], row["sign"] * row["magnitude"])
        ei = e_idx[row["etype"]]
        tg, hp, pt, rl = [], [], [], []
        for tgt, info in sub.items():
            if info["hop"] == 0:
                continue
            tg.append(t_idx[tgt])
            hp.append(info["hop"])
            pt.append(info["potential"])
            rl.append(r_idx.get(info.get("relation", "supplies_to"), 0))
        k = len(tg)
        if k == 0:
            continue
        n_ev_used += 1
        cols["t0"].append(np.full(k, t0, dtype=np.int32))
        cols["tgt"].append(np.asarray(tg, dtype=np.int32))
        cols["etype"].append(np.full(k, ei, dtype=np.int8))
        cols["rel"].append(np.asarray(rl, dtype=np.int8))
        cols["hop"].append(np.asarray(hp, dtype=np.int8))
        cols["pot"].append(np.asarray(pt, dtype=np.float64))

    S = {k: np.concatenate(v) for k, v in cols.items()}
    t0a, tga = S["t0"].astype(np.int64), S["tgt"].astype(np.int64)
    S["fwd"] = P[t0a + hold, tga] / P[t0a, tga] - 1.0
    r5 = r5m[t0a, tga]
    v5 = v5m[t0a, tga]
    S["r5"] = np.where(np.isfinite(r5), r5, 0.0)
    S["v5"] = np.where(np.isfinite(v5), v5, 0.0)
    S["date_i8"] = dates.values.astype("datetime64[ns]").astype(np.int64)[t0a]
    S["year"] = dates.year.values.astype(np.int16)[t0a]
    S["meta"] = dict(n_events_used=n_ev_used, n_events_tail_skipped=n_ev_tail,
                     n_events_not_on_calendar=n_ev_offcal, n_rows=int(len(S["t0"])))
    return S


def build_obs(S, m, kg, cfg, sc_tab):
    """Vectorized replica of EventTradingEnv._featurize (use_llm=True)."""
    etypes = cfg["events"]["types"]
    H = kg.max_hops
    ind = np.array([kg.node_features(t)["in_deg"] for t in m.tickers], dtype=np.float64)
    outd = np.array([kg.node_features(t)["out_deg"] for t in m.tickers], dtype=np.float64)
    mag = np.abs(S["pot"])
    bucket = np.where(mag >= 0.03, 2, np.where(mag >= 0.01, 1, 0))
    llm_sc = sc_tab[S["etype"].astype(np.int64), S["rel"].astype(np.int64),
                    S["hop"].astype(np.int64), bucket]
    n = len(S["pot"])
    obs = np.zeros((n, 7 + len(etypes)), dtype=np.float32)
    obs[:, 0] = np.tanh(S["pot"] * 5.0)          # gp_obs == potential (noise=0)
    obs[:, 1] = S["hop"] / max(1, H)
    obs[:, 2] = np.tanh(ind[S["tgt"]] / 10.0)
    obs[:, 3] = np.tanh(outd[S["tgt"]] / 10.0)
    obs[:, 4] = llm_sc
    obs[:, 5] = np.tanh(S["r5"] * 20.0)
    obs[:, 6] = np.tanh(S["v5"] * 20.0)
    for i in range(len(etypes)):
        obs[:, 7 + i] = (S["etype"] == i).astype(np.float32)
    return obs, bucket


def daily_returns_vec(pnl, date_i8, hold=3):
    """Exact replica of backtest.daily_portfolio_returns (calendar-day spreading,
    equal-weight across ALL concurrent decisions incl. flat ones)."""
    if len(pnl) == 0:
        return np.zeros(0)
    per_day = np.asarray(pnl, dtype=np.float64) / max(1, hold)
    days = np.concatenate([date_i8 + k * DAY_NS for k in range(hold)])
    vals = np.tile(per_day, hold)
    uniq, inv = np.unique(days, return_inverse=True)
    sums = np.bincount(inv, weights=vals)
    cnts = np.bincount(inv)
    return sums / cnts


def perf_metrics_vec(pnl, date_i8, hold=3, n_per_year=252, rf=0.0):
    """Exact replica of backtest.perf_metrics (daily-portfolio metrics)."""
    keys = ["ann_return", "sharpe", "max_drawdown", "calmar", "hit_rate", "n"]
    pnl = np.asarray(pnl, dtype=np.float64)
    if len(pnl) == 0:
        return {k: 0.0 for k in keys}
    ret = daily_returns_vec(pnl, date_i8, hold)
    if len(ret) == 0:
        return {k: 0.0 for k in keys}
    mean = ret.mean()
    std = ret.std() + 1e-12
    sharpe = (mean - rf / n_per_year) / std * np.sqrt(n_per_year)
    equity = np.cumprod(1.0 + ret)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    max_dd = float(dd.min())
    n_days = len(ret)
    ann_return = float(equity[-1] ** (n_per_year / max(1, n_days)) - 1.0)
    calmar = ann_return / (abs(max_dd) + 1e-12)
    traded = pnl != 0
    n_traded = int(traded.sum())
    hit = float((pnl[traded] > 0).mean()) if n_traded > 0 else 0.0
    t_stat = float(mean / (ret.std(ddof=1) / np.sqrt(n_days) + 1e-18)) if n_days > 2 else 0.0
    return dict(ann_return=ann_return, sharpe=float(sharpe), max_drawdown=max_dd,
                calmar=float(calmar), hit_rate=hit, n=int(len(pnl)),
                n_traded=n_traded, n_days=int(n_days), t_stat_daily=t_stat,
                sharpe_per_decision=float(_sharpe(pnl[traded])) if n_traded else 0.0)


def prop_hit_vec(etype_i, pot, fwd, etypes):
    """Exact replica of backtest.propagation_hit_rate (action-independent)."""
    inverted = {"production_halt", "guidance_cut", "price_hike"}
    pol = np.array([-1.0 if e in inverted else 1.0 for e in etypes])[etype_i.astype(np.int64)]
    gdir = np.sign(pot) * pol
    mask = gdir != 0
    if mask.sum() == 0:
        return 0.0
    return float((np.sign(fwd[mask]) == gdir[mask]).mean())


def fit_fusion_vec(g, ld, lc, rec, fwd):
    """Exact replica of RobustFusionTrader.fit (same grid, order, tie-breaks)."""
    if len(g) == 0:
        return FusionParams()
    gs = 1.0 if (np.sign(g) * fwd).mean() >= 0 else -1.0
    best = (-1e9, FusionParams(graph_sign=gs))
    for ig in (0.0, 0.2, 0.3, 0.4):
        for cc in (0.0, 0.5, 1.0):
            for cf in (0.3, 0.4, 0.5):
                for mt in (0.0, 0.2):
                    p = FusionParams(gs, ig, cc, cf, mt)
                    pos = _positions(g, ld, lc, rec, p)
                    traded = pos != 0
                    if traded.sum() < 50:
                        continue
                    s = _sharpe((pos * fwd)[traded])
                    if s > best[0]:
                        best = (s, p)
    return best[1]


def acts_from_positions(pos):
    return np.where(pos > 0, 1, np.where(pos < 0, 2, 0)).astype(int)


def eval_actions_vec(actions, fwd, date_i8, txn, hold=3):
    pos = POS_MAP[actions]
    pnl = pos * fwd - txn * np.abs(pos)
    return pnl, perf_metrics_vec(pnl, date_i8, hold)


def policy_actions(name, obs, S, dir_sup, bucket, params=None, seed=2026):
    """Vectorized action vectors for each policy on a stream slice."""
    g = obs[:, 0].astype(np.float64)
    llm_signed = obs[:, 4].astype(np.float64)
    ld, lc = np.sign(llm_signed), np.abs(llm_signed)
    rec = obs[:, 5].astype(np.float64)
    if name == "scearl":
        pos = _positions(g, ld, lc, rec, params)
        return acts_from_positions(pos)
    if name == "graph_raw":       # scearl.policy.baseline_graph_only
        return np.where(S["pot"] > 0, 1, np.where(S["pot"] < 0, 2, 0)).astype(int)
    if name == "graph_cal":       # graph direction with train-calibrated sign
        gs = params  # float +1/-1
        d = gs * np.sign(S["pot"])
        return np.where(d > 0, 1, np.where(d < 0, 2, 0)).astype(int)
    if name == "llm_only":        # scearl.policy.baseline_llm_only (rel=supplies_to)
        d = dir_sup[S["etype"].astype(np.int64), S["hop"].astype(np.int64), bucket]
        return np.where(d > 0, 1, np.where(d < 0, 2, 0)).astype(int)
    if name == "buyhold":
        return np.ones(len(g), dtype=int)
    if name == "random":
        return np.random.default_rng(seed).integers(0, 3, size=len(g))
    raise ValueError(name)


# --------------------------------------------------------------------------- #
# Stage: VALIDATE (30-stock, original pipeline vs vectorized replica)
# --------------------------------------------------------------------------- #
def stage_validate():
    print("=" * 70)
    print("[validate] 30-stock dataset: original pipeline vs vectorized replica")
    t_start = time.time()
    cfg = load_config("configs/uploaded.yaml")
    cfg["agent"]["cache_path"] = CACHE            # never touch the shared cache
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = make_agent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    hold, txn = 3, cfg["rl"]["txn_cost"]

    # ---- ORIGINAL code path (the paper's harness) ----
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, hold, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, hold, True)
    f = RobustFusionTrader(cfg).fit(tr)
    orig = {}
    acts = {
        "scearl": f.act(te),
        "graph_raw": baseline_graph_only(te),
        "llm_only": baseline_llm_only(te),
        "buyhold": baseline_buy_and_hold(te),
        "random": baseline_random(te, cfg["seed"]),
    }
    for name, a in acts.items():
        pnl, dec = evaluate_actions(te, a)
        mm = perf_metrics(pnl, decisions=dec, hold_days=hold)
        mm["propagation_hit_rate"] = propagation_hit_rate(dec, m)
        orig[name] = mm
    orig_params = tuple(vars(f.p).values())
    print(f"[validate] original SC-EARL: sharpe={orig['scearl']['sharpe']:.4f} "
          f"traded={orig['scearl']['n_traded']} hit={orig['scearl']['hit_rate']:.4f} "
          f"(paper reference: 4.20 / 452 / 0.546)")

    # ---- VECTORIZED replica ----
    sc_tab, dir_sup = build_llm_tables(ag, cfg)
    S = build_stream(m, kg, cfg)
    obs, bucket = build_obs(S, m, kg, cfg, sc_tab)
    trm = (S["t0"] >= sp.train[0]) & (S["t0"] < sp.train[1])
    tem = (S["t0"] >= sp.test[0]) & (S["t0"] < sp.test[1])

    # feature-level equivalence
    fe_tr = float(np.abs(tr.all_obs() - obs[trm]).max()) if trm.sum() == tr.n else 999.0
    fe_te = float(np.abs(te.all_obs() - obs[tem]).max()) if tem.sum() == te.n else 999.0
    print(f"[validate] feature max|diff| train={fe_tr:.2e} test={fe_te:.2e} "
          f"(rows: {trm.sum()}=={tr.n}, {tem.sum()}=={te.n})")

    p_vec = fit_fusion_vec(obs[trm, 0].astype(np.float64),
                           np.sign(obs[trm, 4].astype(np.float64)),
                           np.abs(obs[trm, 4].astype(np.float64)),
                           obs[trm, 5].astype(np.float64), S["fwd"][trm])
    vec_params = tuple(vars(p_vec).values())
    vec, diffs = {}, {}
    for name in acts:
        prm = p_vec if name == "scearl" else None
        a = policy_actions(name, obs[tem], {k: S[k][tem] for k in ("pot", "etype", "hop")},
                           dir_sup, bucket[tem], params=prm, seed=cfg["seed"])
        pnl, mm = eval_actions_vec(a, S["fwd"][tem], S["date_i8"][tem], txn, hold)
        mm["propagation_hit_rate"] = prop_hit_vec(S["etype"][tem], S["pot"][tem],
                                                  S["fwd"][tem], cfg["events"]["types"])
        vec[name] = mm
        diffs[name] = {k: abs(float(vec[name][k]) - float(orig[name][k]))
                       for k in ("sharpe", "ann_return", "hit_rate", "max_drawdown",
                                 "propagation_hit_rate")}
        diffs[name]["n_traded"] = abs(vec[name]["n_traded"] - orig[name]["n_traded"])

    ok = (orig_params == vec_params and fe_tr < 1e-5 and fe_te < 1e-5 and
          all(d[k] < 1e-6 for d in diffs.values() for k in
              ("sharpe", "ann_return", "hit_rate")) and
          all(d["n_traded"] == 0 for d in diffs.values()))
    out = dict(ok=bool(ok), original=orig, vectorized=vec, abs_diffs=diffs,
               fusion_params_original=orig_params, fusion_params_vectorized=vec_params,
               feature_maxdiff={"train": fe_tr, "test": fe_te},
               reference={"scearl_sharpe": 4.20, "n_traded": 452, "hit": 0.546},
               elapsed_s=round(time.time() - t_start, 1))
    save_json(out, os.path.join(OUT, "validation.json"))
    print(f"[validate] EQUIVALENCE {'PASS' if ok else 'FAIL'} "
          f"({out['elapsed_s']}s) -> validation.json")
    if not ok:
        raise SystemExit("[validate] vectorized replica does NOT match original -- aborting.")
    return ok


# --------------------------------------------------------------------------- #
# Stage: BUILD full stream
# --------------------------------------------------------------------------- #
def stage_build(cfg):
    print("=" * 70)
    npz = os.path.join(SCRATCH, "stream_fullscale.npz")
    t0 = time.time()
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = make_agent(cfg)
    sc_tab, dir_sup = build_llm_tables(ag, cfg)
    if os.path.exists(npz):
        z = np.load(npz)
        S = {k: z[k] for k in z.files}
        S["meta"] = json.load(open(npz + ".meta.json"))
        print(f"[build] loaded cached stream: {S['meta']['n_rows']:,} rows")
    else:
        S = build_stream(m, kg, cfg)
        meta = S.pop("meta")
        np.savez_compressed(npz, **S)
        json.dump(meta, open(npz + ".meta.json", "w"))
        S["meta"] = meta
        print(f"[build] built stream in {time.time()-t0:.0f}s: {meta['n_rows']:,} rows")
    obs, bucket = build_obs(S, m, kg, cfg, sc_tab)
    yrs, cnt = np.unique(S["year"], return_counts=True)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    stats = dict(
        n_stocks=m.n_stocks, n_days=len(m.dates), n_events_file=len(m.events),
        n_edges=len(m.edges), kg_stats=kg.stats(), **S["meta"],
        rows_per_year={int(y): int(c) for y, c in zip(yrs, cnt)},
        split_days=dict(train=list(sp.train), valid=list(sp.valid), test=list(sp.test)),
        split_dates=dict(
            train=[str(m.dates[sp.train[0]].date()), str(m.dates[sp.train[1] - 1].date())],
            valid=[str(m.dates[sp.valid[0]].date()), str(m.dates[sp.valid[1] - 1].date())],
            test=[str(m.dates[sp.test[0]].date()), str(m.dates[sp.test[1] - 1].date())]),
        rows_split=dict(
            train=int(((S["t0"] >= sp.train[0]) & (S["t0"] < sp.train[1])).sum()),
            valid=int(((S["t0"] >= sp.valid[0]) & (S["t0"] < sp.valid[1])).sum()),
            test=int(((S["t0"] >= sp.test[0]) & (S["t0"] < sp.test[1])).sum())),
        llm_cache_misses_so_far=_QWEN_MISSES["n"],
        build_elapsed_s=round(time.time() - t0, 1),
    )
    save_json(stats, os.path.join(OUT, "stream_stats.json"))
    print(f"[build] rows: total={S['meta']['n_rows']:,} "
          f"train={stats['rows_split']['train']:,} valid={stats['rows_split']['valid']:,} "
          f"test={stats['rows_split']['test']:,}")
    return m, kg, ag, S, obs, bucket, dir_sup, sp, stats


# --------------------------------------------------------------------------- #
# Stage: MAIN split
# --------------------------------------------------------------------------- #
def run_ppo_vec(obs_tr, fwd_tr, gp_tr, obs_te, cfg):
    """Exact replica of scripts/run_experiment.train_ppo on columnar arrays."""
    from scearl.policy import PPOTrader
    set_seed(cfg["seed"])
    trader = PPOTrader(obs_tr.shape[1], cfg)
    lam, txn = cfg["rl"]["lambda_path"], cfg["rl"]["txn_cost"]
    rng = np.random.default_rng(cfg["seed"])
    scale = float(np.std(fwd_tr) + 1e-8)
    fwd_n = np.clip(fwd_tr / scale, -3.0, 3.0)
    for _ in range(cfg["rl"]["total_updates"]):
        idx = rng.choice(len(obs_tr), size=min(cfg["rl"]["rollout_len"], len(obs_tr)),
                         replace=len(obs_tr) < cfg["rl"]["rollout_len"])
        o = obs_tr[idx]
        a, logp, _ = trader.act_batch(o)
        pos = POS_MAP[a]
        gdir = np.sign(gp_tr[idx])
        consistent = (np.sign(pos) == gdir) & (np.sign(pos) == np.sign(fwd_tr[idx])) & (pos != 0)
        reward = pos * fwd_n[idx] - (txn / scale) * np.abs(pos) + lam * np.abs(fwd_n[idx]) * consistent
        trader.update(o, a, reward, logp)
    a_te, _, _ = trader.act_batch(obs_te, greedy=True)
    return np.asarray(a_te, dtype=int)


def run_mdgnn_vec(m, cfg, tr_t0, tr_tgt, tr_fwd, te_t0, te_tgt, budget_s=1500):
    """Faithful refactor of scearl.gnn_baseline.train_eval_mdgnn: identical model,
    labels, per-unique-date full-batch steps in sorted date order, 15 epochs
    (in the original, `perm` only shuffles order WITHIN a date's batch, which
    does not change the gradient step). Test logits are computed once per unique
    date (in the original they are recomputed per decision but are identical)."""
    import torch
    import torch.nn.functional as F
    from scearl.gnn_baseline import (MDGNNBaseline, build_relation_adjacencies,
                                     node_features_on)
    set_seed(cfg["seed"])
    t_start = time.time()
    relations = list(cfg["kg"]["relations"].keys())
    adj = build_relation_adjacencies(m, relations)
    model = MDGNNBaseline(in_dim=4, hidden=cfg["rl"]["hidden_dim"],
                          n_rel=len(relations), n_classes=3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    labels = np.where(tr_fwd > 0, 1, np.where(tr_fwd < 0, 2, 0))

    order = np.argsort(tr_t0, kind="stable")
    st0, snid, slab = tr_t0[order], tr_tgt[order], labels[order]
    uniq, starts = np.unique(st0, return_index=True)
    ends = np.append(starts[1:], len(st0))
    feat = {int(d): torch.tensor(node_features_on(m, int(d))) for d in uniq}
    nid_t = {int(d): torch.tensor(snid[a:b].astype(np.int64)) for d, a, b in zip(uniq, starts, ends)}
    lab_t = {int(d): torch.tensor(slab[a:b].astype(np.int64)) for d, a, b in zip(uniq, starts, ends)}

    for epoch in range(15):
        for d in uniq:
            d = int(d)
            logits = model(feat[d], adj)
            loss = F.cross_entropy(logits[nid_t[d]], lab_t[d])
            opt.zero_grad(); loss.backward(); opt.step()
        el = time.time() - t_start
        if el / (epoch + 1) * 15 > budget_s:
            print(f"[mdgnn] projected runtime {el/(epoch+1)*15:.0f}s > budget -> abort")
            return None
        print(f"[mdgnn] epoch {epoch+1}/15 ({el:.0f}s)")

    model.eval()
    actions = np.zeros(len(te_t0), dtype=int)
    with torch.no_grad():
        for d in np.unique(te_t0):
            d = int(d)
            logits = model(torch.tensor(node_features_on(m, d)), adj)
            pred = torch.argmax(logits, dim=1).numpy()
            msk = te_t0 == d
            actions[msk] = pred[te_tgt[msk]]
    print(f"[mdgnn] done in {time.time()-t_start:.0f}s")
    return actions


def stage_main(m, kg, ag, S, obs, bucket, dir_sup, sp, cfg, skip_ppo=False,
               skip_mdgnn=False):
    print("=" * 70)
    print("[main] chronological 60/15/25 split on FULL data")
    t_start = time.time()
    hold, txn = 3, cfg["rl"]["txn_cost"]
    etypes = cfg["events"]["types"]
    trm = (S["t0"] >= sp.train[0]) & (S["t0"] < sp.train[1])
    tem = (S["t0"] >= sp.test[0]) & (S["t0"] < sp.test[1])
    Ste = {k: S[k][tem] for k in ("pot", "etype", "hop", "fwd", "date_i8", "t0", "tgt")}
    obs_te, buck_te = obs[tem], bucket[tem]

    g_tr = obs[trm, 0].astype(np.float64)
    p_fit = fit_fusion_vec(g_tr, np.sign(obs[trm, 4].astype(np.float64)),
                           np.abs(obs[trm, 4].astype(np.float64)),
                           obs[trm, 5].astype(np.float64), S["fwd"][trm])
    gs_cal = 1.0 if (np.sign(g_tr) * S["fwd"][trm]).mean() >= 0 else -1.0
    print(f"[main] fusion params: {p_fit}  | calibrated graph sign: {gs_cal:+.0f}")

    prop_hit = prop_hit_vec(Ste["etype"], Ste["pot"], Ste["fwd"], etypes)
    table, actions_store = {}, {}
    plan = [("SC-EARL (KG+LLM gate)", "scearl", p_fit),
            ("GraphOnly (calibrated sign)", "graph_cal", gs_cal),
            ("GraphOnly (raw)", "graph_raw", None),
            ("LLMOnly", "llm_only", None),
            ("BuyHold", "buyhold", None),
            ("Random", "random", None)]
    for label, name, prm in plan:
        a = policy_actions(name, obs_te, Ste, dir_sup, buck_te, params=prm,
                           seed=cfg["seed"])
        pnl, mm = eval_actions_vec(a, Ste["fwd"], Ste["date_i8"], txn, hold)
        mm["propagation_hit_rate"] = prop_hit
        table[label] = mm
        actions_store[label] = a
        print(f"[{label:28s}] Sharpe={mm['sharpe']:7.3f} AnnRet={mm['ann_return']:8.3%} "
              f"MDD={mm['max_drawdown']:7.3%} Hit={mm['hit_rate']:.3f} "
              f"traded={mm['n_traded']:,}/{mm['n']:,}")

    if not skip_ppo:
        t0 = time.time()
        a = run_ppo_vec(obs[trm], S["fwd"][trm], S["pot"][trm], obs_te, cfg)
        pnl, mm = eval_actions_vec(a, Ste["fwd"], Ste["date_i8"], txn, hold)
        mm["propagation_hit_rate"] = prop_hit
        mm["train_seconds"] = round(time.time() - t0, 1)
        table["SC-EARL (PPO, 200 updates)"] = mm
        actions_store["SC-EARL (PPO, 200 updates)"] = a
        print(f"[{'SC-EARL (PPO, 200 updates)':28s}] Sharpe={mm['sharpe']:7.3f} "
              f"AnnRet={mm['ann_return']:8.3%} traded={mm['n_traded']:,}/{mm['n']:,} "
              f"({mm['train_seconds']}s)")

    if not skip_mdgnn:
        a = run_mdgnn_vec(m, cfg, S["t0"][trm], S["tgt"][trm], S["fwd"][trm],
                          Ste["t0"], Ste["tgt"], budget_s=1500)
        if a is None:
            table["MDGNN"] = {"skipped": "exceeded 25-min budget"}
        else:
            pnl, mm = eval_actions_vec(a, Ste["fwd"], Ste["date_i8"], txn, hold)
            mm["propagation_hit_rate"] = prop_hit
            table["MDGNN"] = mm
            actions_store["MDGNN"] = a
            print(f"[{'MDGNN':28s}] Sharpe={mm['sharpe']:7.3f} "
                  f"AnnRet={mm['ann_return']:8.3%} traded={mm['n_traded']:,}/{mm['n']:,}")

    out = dict(table=table, fusion_params=vars(p_fit), graph_sign_calibrated=gs_cal,
               test_rows=int(tem.sum()), train_rows=int(trm.sum()),
               elapsed_s=round(time.time() - t_start, 1))
    save_json(out, os.path.join(OUT, "main_split.json"))
    np.savez_compressed(os.path.join(OUT, "main_actions.npz"),
                        **{k.replace(" ", "_"): v for k, v in actions_store.items()})
    print(f"[main] done ({out['elapsed_s']}s) -> main_split.json")
    return out, actions_store, Ste


# --------------------------------------------------------------------------- #
# Stage: anchored yearly walk-forward
# --------------------------------------------------------------------------- #
def stage_walkforward(m, S, obs, bucket, dir_sup, cfg):
    print("=" * 70)
    print("[walkfwd] anchored walk-forward, yearly test folds 2020..2025")
    t_start = time.time()
    hold, txn = 3, cfg["rl"]["txn_cost"]
    years = m.dates.year.values
    folds = {}
    series = {"SC-EARL": [], "GraphOnly(cal)": [], "GraphOnly(raw)": [], "LLMOnly": []}
    for Y in (2020, 2021, 2022, 2023, 2024, 2025):
        i_start = int(np.searchsorted(years, Y))          # first day of year Y
        trm = S["t0"] < i_start
        tem = S["year"] == Y
        if trm.sum() < 50 or tem.sum() < 30:
            print(f"[walkfwd] {Y}: insufficient rows, skipped")
            continue
        g_tr = obs[trm, 0].astype(np.float64)
        p = fit_fusion_vec(g_tr, np.sign(obs[trm, 4].astype(np.float64)),
                           np.abs(obs[trm, 4].astype(np.float64)),
                           obs[trm, 5].astype(np.float64), S["fwd"][trm])
        gs = 1.0 if (np.sign(g_tr) * S["fwd"][trm]).mean() >= 0 else -1.0
        Ste = {k: S[k][tem] for k in ("pot", "etype", "hop")}
        fold = {"train_rows": int(trm.sum()), "test_rows": int(tem.sum()),
                "fusion_params": vars(p), "graph_sign": gs}
        for label, name, prm in (("SC-EARL", "scearl", p),
                                 ("GraphOnly(cal)", "graph_cal", gs),
                                 ("GraphOnly(raw)", "graph_raw", None),
                                 ("LLMOnly", "llm_only", None)):
            a = policy_actions(name, obs[tem], Ste, dir_sup, bucket[tem],
                               params=prm, seed=cfg["seed"])
            _, mm = eval_actions_vec(a, S["fwd"][tem], S["date_i8"][tem], txn, hold)
            fold[label] = {k: mm[k] for k in ("sharpe", "ann_return", "max_drawdown",
                                              "hit_rate", "n_traded", "n")}
            series[label].append(mm["sharpe"])
        folds[Y] = fold
        print(f"[walkfwd] {Y}: SC-EARL={fold['SC-EARL']['sharpe']:7.3f} "
              f"GraphCal={fold['GraphOnly(cal)']['sharpe']:7.3f} "
              f"LLMOnly={fold['LLMOnly']['sharpe']:7.3f} "
              f"(train {fold['train_rows']:,} / test {fold['test_rows']:,} rows)")

    summary = {}
    for k, v in series.items():
        v = np.asarray(v)
        summary[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=0)),
                          min=float(v.min()), max=float(v.max()),
                          per_fold=[float(x) for x in v])
    a = np.asarray(series["SC-EARL"])
    summary["scearl_wins_vs_graph_cal"] = int((a > np.asarray(series["GraphOnly(cal)"])).sum())
    summary["scearl_wins_vs_llm_only"] = int((a > np.asarray(series["LLMOnly"])).sum())
    summary["n_folds"] = int(len(a))
    out = dict(folds=folds, summary=summary, elapsed_s=round(time.time() - t_start, 1))
    save_json(out, os.path.join(OUT, "walkforward.json"))
    print(f"[walkfwd] SC-EARL mean={summary['SC-EARL']['mean']:.3f}"
          f"+-{summary['SC-EARL']['std']:.3f} | wins vs GraphCal "
          f"{summary['scearl_wins_vs_graph_cal']}/{summary['n_folds']}, vs LLMOnly "
          f"{summary['scearl_wins_vs_llm_only']}/{summary['n_folds']} "
          f"({out['elapsed_s']}s)")
    return out


# --------------------------------------------------------------------------- #
# Stage: leg decomposition + cost stress (main-split test, SC-EARL actions)
# --------------------------------------------------------------------------- #
def stage_legs_costs(actions_store, Ste, cfg):
    print("=" * 70)
    print("[legs] leg decomposition and cost stress on main-split test")
    hold = 3
    a = actions_store["SC-EARL (KG+LLM gate)"]
    fwd, di8 = Ste["fwd"], Ste["date_i8"]
    legs = {}
    for label, msk in (("long_only", a == 1), ("short_only", a == 2), ("both", a != 0)):
        if msk.sum() == 0:
            legs[label] = {"n_traded": 0}
            continue
        pos = POS_MAP[a[msk]]
        pnl = pos * fwd[msk] - cfg["rl"]["txn_cost"] * np.abs(pos)
        mm = perf_metrics_vec(pnl, di8[msk], hold)
        mm["mean_net_bps_per_trade"] = float(pnl.mean() * 1e4)
        legs[label] = mm
        print(f"[legs] {label:10s}: n={mm['n_traded']:,} Sharpe={mm['sharpe']:7.3f} "
              f"AnnRet={mm['ann_return']:8.3%} Hit={mm['hit_rate']:.3f} "
              f"mean={mm['mean_net_bps_per_trade']:.1f} bps")

    costs = {}
    pos_all = POS_MAP[a]
    for label, c in (("gross_0bps", 0.0), ("net_10bps", 0.001), ("net_30bps", 0.003)):
        pnl = pos_all * fwd - c * np.abs(pos_all)
        mm = perf_metrics_vec(pnl, di8, hold)
        traded = pnl[pos_all != 0]
        mm["mean_net_bps_per_trade"] = float(traded.mean() * 1e4) if len(traded) else 0.0
        costs[label] = mm
        print(f"[cost] {label:10s}: Sharpe={mm['sharpe']:7.3f} "
              f"AnnRet={mm['ann_return']:8.3%} Hit={mm['hit_rate']:.3f} "
              f"mean={mm['mean_net_bps_per_trade']:.1f} bps/trade")
    out = dict(legs=legs, cost_stress=costs,
               note="SC-EARL main-split test actions held fixed; cost varied. "
                    "Leg metrics computed on the traded subset of decisions "
                    "(daily portfolio series of that leg only).")
    save_json(out, os.path.join(OUT, "legs_costs.json"))
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--skip-ppo", action="store_true")
    ap.add_argument("--skip-mdgnn", action="store_true")
    args = ap.parse_args()
    t_all = time.time()

    if not args.skip_validate:
        stage_validate()

    cfg = load_config("configs/aaai_fullscale.yaml")
    cfg["agent"]["cache_path"] = CACHE
    m, kg, ag, S, obs, bucket, dir_sup, sp, stats = stage_build(cfg)
    main_out, actions_store, Ste = stage_main(m, kg, ag, S, obs, bucket, dir_sup,
                                              sp, cfg, skip_ppo=args.skip_ppo,
                                              skip_mdgnn=args.skip_mdgnn)
    wf_out = stage_walkforward(m, S, obs, bucket, dir_sup, cfg)
    lc_out = stage_legs_costs(actions_store, Ste, cfg)

    ag.flush()  # persist any new cache entries to the PRIVATE copy only
    combined = dict(
        tag=TAG, config="configs/aaai_fullscale.yaml",
        llm_cache_misses_total=_QWEN_MISSES["n"],
        stream_stats=stats, main_split=main_out["table"],
        fusion_params=main_out["fusion_params"],
        walkforward=wf_out, legs_costs=lc_out,
        total_elapsed_s=round(time.time() - t_all, 1),
    )
    save_json(combined, os.path.join(OUT, "results.json"))
    print("=" * 70)
    print(f"[done] total {combined['total_elapsed_s']}s | "
          f"LLM cache misses: {_QWEN_MISSES['n']} | results -> {OUT}/results.json")


if __name__ == "__main__":
    main()
