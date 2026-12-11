#!/usr/bin/env python3
"""Leakage audit for the selective L2-logistic direction baseline.

The earlier "matched-selectivity" diagnostic ranks *all test scores* and keeps
the top k, where k is SC-EARL's realized test trade count.  It does not inspect
test labels, but it still uses the future test score distribution to set the
selection threshold.  This script evaluates deployable alternatives:

1. ``validation_fixed`` (main splits): fit one scalar |score| threshold on the
   validation split so that the logistic matches SC-EARL's validation
   selectivity, then freeze it for test.
2. ``train_fixed`` (all evaluations): fit the scalar threshold on the training
   score distribution so that it matches SC-EARL's training selectivity.
3. ``train_tail_fixed`` (walk-forward): calibrate on the chronological final
   20% of the fold-training stream, then freeze for the next test year/window.

For provenance only, ``test_topk_diagnostic`` reproduces the former
test-ranked matched-capacity row.  The deployable rows never inspect test
scores while choosing a threshold and never inspect test returns/labels.

The audit covers:
  * 30-stock pretest main split and five anchored walk-forward folds;
  * 500-stock pretest main split and six yearly walk-forward folds.

It is cache-only: any LLM cache miss raises.  Outputs:
  outputs/aaai_selective_logistic_threshold_audit/results.json
  outputs/aaai_selective_logistic_threshold_audit/run.log
"""
from __future__ import annotations

import dataclasses
import gc
import json
import os
import shutil
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import aaai_fullscale as af  # noqa: E402
from aaai_cleangraph30_build import directed_edges_from_cc, leadlag_cc  # noqa: E402
from aaai_pt_baselines import (acts_matched, features as pt_features,  # noqa: E402
                               per_dec_sharpe, stream_arrays)
from aaai_pt_gatewf import same_industry_edges  # noqa: E402
from run_experiment import evaluate_actions  # noqa: E402
from scearl.agent import PropagationAgent  # noqa: E402
from scearl.backtest import perf_metrics  # noqa: E402
from scearl.data import load_market  # noqa: E402
from scearl.env import EventTradingEnv  # noqa: E402
from scearl.fusion_policy import RobustFusionTrader  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.uploaded import _load_edges  # noqa: E402
from scearl.utils import (ensure_dir, load_config, save_json,  # noqa: E402
                          set_seed, time_splits)

TAG = "selective_logistic_threshold_audit"
OUT = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))
CACHE = os.path.join("outputs", f"cache_{TAG}", "llm_cache.json")
CACHE_SRCS = (
    "data_frozen_reasoner/qwen-plus.json",
    "outputs/cache_cleangraph30_pretest/llm_cache.json",
    "outputs/cache_pt_core/llm_cache.json",
    "outputs/cache_fullscale_pretest/llm_cache.json",
)
HOLD = 3
TXN = 0.001
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
FOLD_YEARS = (2020, 2021, 2022, 2023, 2024, 2025)


def prepare_private_cache() -> int:
    """Merge known caches into a private audit cache and return entry count."""
    ensure_dir(os.path.dirname(CACHE))
    merged = {}
    for src in CACHE_SRCS:
        if os.path.exists(src):
            with open(src, "r", encoding="utf-8") as fh:
                merged.update(json.load(fh))
    if os.path.exists(CACHE):
        with open(CACHE, "r", encoding="utf-8") as fh:
            merged.update(json.load(fh))
    with open(CACHE, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, ensure_ascii=False)
    return len(merged)


def offline_agent(cfg: dict) -> PropagationAgent:
    """Create a private, cache-only agent; every cache miss is fatal."""
    cfg["agent"]["cache_path"] = CACHE
    PropagationAgent._init_qwen = lambda self: None
    agent = PropagationAgent(cfg)

    def no_api(payload):
        raise RuntimeError(
            "LLM cache miss in threshold audit; API access is forbidden: "
            + payload[:100]
        )

    agent._qwen = no_api
    return agent


def fit_logistic(Xtr, ytr, dates, seed):
    """Nested expanding-time CV over C, followed by a full-train refit."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    dates = np.asarray(dates).astype("datetime64[ns]").astype(np.int64)
    order = np.argsort(dates, kind="stable")
    bounds = np.linspace(0, len(Xtr), 6).astype(int)
    folds = []
    for i in range(1, 5):
        trn, val = order[:bounds[i]], order[bounds[i]:bounds[i + 1]]
        if len(trn) >= 30 and len(val) >= 15:
            folds.append((trn, val))
    best_c, best_auc = None, -np.inf
    for C in C_GRID:
        aucs = []
        for trn, val in folds:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C, penalty="l2", max_iter=2000,
                                   random_state=seed),
            )
            model.fit(Xtr[trn], ytr[trn])
            if len(np.unique(ytr[val])) < 2:
                continue
            aucs.append(roc_auc_score(ytr[val],
                                      model.predict_proba(Xtr[val])[:, 1]))
        auc = float(np.mean(aucs)) if aucs else 0.5
        if auc > best_auc:
            best_c, best_auc = C, auc
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=best_c, penalty="l2", max_iter=2000,
                           random_state=seed),
    )
    model.fit(Xtr, ytr)
    return model, {"C": best_c, "inner_cv_auc": round(best_auc, 6),
                   "n_train": int(len(ytr)),
                   "class_balance": round(float(np.mean(ytr)), 6)}


def score(model, X):
    return model.predict_proba(X)[:, 1] - 0.5


def calibrate_threshold(cal_scores, target_actions):
    """Fit a scalar |score| threshold to a target calibration selectivity.

    If the k-th boundary is tied, choose whichever deployable scalar threshold
    (include the tied stratum or exclude it) is closer to the target count.
    """
    s = np.abs(np.asarray(cal_scores, dtype=float))
    a = np.asarray(target_actions)
    n = len(s)
    k = int(np.count_nonzero(a))
    if n == 0 or k == 0:
        return {"tau": float("inf"), "target_n": k, "cal_n": n,
                "selected_n": 0, "target_frac": 0.0,
                "selected_frac": 0.0, "boundary_tie": False}
    if k >= n:
        return {"tau": 0.0, "target_n": k, "cal_n": n,
                "selected_n": n, "target_frac": 1.0,
                "selected_frac": 1.0, "boundary_tie": False}
    vals = np.sort(s)[::-1]
    hi, lo = float(vals[k - 1]), float(vals[k])
    tied = bool(np.isclose(hi, lo, rtol=0.0, atol=1e-15))
    if not tied:
        tau = (hi + lo) / 2.0
    else:
        tau_include = hi
        n_include = int((s >= tau_include).sum())
        tau_exclude = float(np.nextafter(hi, np.inf))
        n_exclude = int((s >= tau_exclude).sum())
        tau = tau_include if abs(n_include - k) <= abs(n_exclude - k) else tau_exclude
    n_sel = int((s >= tau).sum())
    return {"tau": tau, "target_n": k, "cal_n": n,
            "selected_n": n_sel, "target_frac": k / n,
            "selected_frac": n_sel / n, "boundary_tie": tied,
            "boundary_hi": hi, "boundary_lo": lo}


def fixed_actions(scores, calibration):
    s = np.asarray(scores, dtype=float)
    mask = np.abs(s) >= float(calibration["tau"])
    out = np.zeros(len(s), dtype=int)
    out[mask & (s > 0)] = 1
    out[mask & (s < 0)] = 2
    return out


def metric_summary(pnl, decisions=None):
    pnl = np.asarray(pnl, dtype=float)
    mm = perf_metrics(pnl, decisions=decisions, hold_days=HOLD)
    traded = pnl != 0
    return {
        "pm_sharpe_net": round(float(mm["sharpe"]), 6),
        "ann_return_net": round(float(mm["ann_return"]), 8),
        "max_drawdown_net": round(float(mm["max_drawdown"]), 8),
        "hit_net": round(float(mm["hit_rate"]), 6),
        "per_dec_sharpe_net": round(per_dec_sharpe(pnl), 6),
        "mean_net_bps_per_trade": (
            round(float(pnl[traded].mean() * 1e4), 4) if traded.any() else 0.0
        ),
        "n_traded": int(mm["n_traded"]),
        "n": int(mm["n"]),
    }


def metrics_env(env, actions):
    pnl, decisions = evaluate_actions(env, actions)
    return metric_summary(pnl, decisions)


def metrics_vec(actions, fwd, dates):
    pos = np.choose(np.asarray(actions, dtype=int), [0.0, 1.0, -1.0])
    pnl = pos * np.asarray(fwd) - TXN * np.abs(pos)
    mm = af.perf_metrics_vec(pnl, np.asarray(dates), HOLD)
    traded = pnl != 0
    return {
        "pm_sharpe_net": round(float(mm["sharpe"]), 6),
        "ann_return_net": round(float(mm["ann_return"]), 8),
        "max_drawdown_net": round(float(mm["max_drawdown"]), 8),
        "hit_net": round(float(mm["hit_rate"]), 6),
        "per_dec_sharpe_net": round(per_dec_sharpe(pnl), 6),
        "mean_net_bps_per_trade": (
            round(float(pnl[traded].mean() * 1e4), 4) if traded.any() else 0.0
        ),
        "n_traded": int(mm["n_traded"]),
        "n": int(mm["n"]),
    }


def summarize_folds(folds, row):
    values = np.asarray(
        [x["rows"][row]["pm_sharpe_net"] for x in folds], dtype=float
    )
    per_dec = np.asarray(
        [x["rows"][row]["per_dec_sharpe_net"] for x in folds], dtype=float
    )
    return {
        "pm_net_per_fold": [round(float(x), 6) for x in values],
        "pm_net_mean": round(float(values.mean()), 6),
        "pm_net_std": round(float(values.std(ddof=0)), 6),
        "pm_n_positive": int((values > 0).sum()),
        "per_dec_net_per_fold": [round(float(x), 6) for x in per_dec],
        "per_dec_net_mean": round(float(per_dec.mean()), 6),
        "n_folds": int(len(folds)),
    }


def run_30_main(agent):
    cfg = load_config("configs/uploaded_clean30_pretest.yaml")
    cfg["agent"]["cache_path"] = CACHE
    set_seed(cfg["seed"])
    market = load_market(cfg)
    kg = SupplyChainKG(market, cfg)
    split = time_splits(market.dates, cfg["data"]["train_ratio"],
                        cfg["data"]["valid_ratio"])
    train = EventTradingEnv(market, kg, agent, cfg, split.train, HOLD, True)
    valid = EventTradingEnv(market, kg, agent, cfg, split.valid, HOLD, True)
    test = EventTradingEnv(market, kg, agent, cfg, split.test, HOLD, True)
    fuser = RobustFusionTrader(cfg).fit(train)
    a_sc_tr, a_sc_va, a_sc_te = fuser.act(train), fuser.act(valid), fuser.act(test)
    Xtr, Xva, Xte = pt_features(train), pt_features(valid), pt_features(test)
    _, fwd_tr, dates_tr = stream_arrays(train)
    model, model_info = fit_logistic(Xtr, (fwd_tr > 0).astype(int),
                                     dates_tr, cfg["seed"])
    s_tr, s_va, s_te = score(model, Xtr), score(model, Xva), score(model, Xte)
    c_val = calibrate_threshold(s_va, a_sc_va)
    c_train = calibrate_threshold(s_tr, a_sc_tr)
    rows = {
        "SC-EARL": metrics_env(test, a_sc_te),
        "Logistic validation-fixed": metrics_env(test, fixed_actions(s_te, c_val)),
        "Logistic train-fixed": metrics_env(test, fixed_actions(s_te, c_train)),
        "Logistic test-topk diagnostic": metrics_env(
            test, acts_matched(s_te, int(np.count_nonzero(a_sc_te)))
        ),
        "Logistic all decisions": metrics_env(
            test, np.where(s_te > 0, 1, np.where(s_te < 0, 2, 0)).astype(int)
        ),
    }
    sanity = (abs(rows["SC-EARL"]["pm_sharpe_net"] - 1.4364) < 0.02
              and rows["SC-EARL"]["n_traded"] == 472)
    if not sanity:
        raise RuntimeError(f"30-stock main sanity failed: {rows['SC-EARL']}")
    print("[30 main]", json.dumps(rows, indent=2), flush=True)
    return {
        "split_dates": {
            "train": [str(market.dates[split.train[0]].date()),
                      str(market.dates[split.train[1] - 1].date())],
            "valid": [str(market.dates[split.valid[0]].date()),
                      str(market.dates[split.valid[1] - 1].date())],
            "test": [str(market.dates[split.test[0]].date()),
                     str(market.dates[split.test[1] - 1].date())],
        },
        "n_rows": {"train": train.n, "valid": valid.n, "test": test.n},
        "fusion_params": vars(fuser.p),
        "model": model_info,
        "calibration": {"validation_fixed": c_val, "train_fixed": c_train},
        "rows": rows,
        "sanity_ok": sanity,
    }, market


def run_30_walkforward(market, agent):
    cfg = load_config("configs/uploaded_clean30_pretest.yaml")
    cfg["agent"]["cache_path"] = CACHE
    ref = json.load(open("outputs/aaai_cleangraph30/walkforward_clean.json",
                         encoding="utf-8"))
    ref_folds = [x for x in ref["clean"] if not x.get("skipped")]
    industry = same_industry_edges()
    cols, total = list(market.prices.columns), len(market.dates)
    folds = []
    for idx, frac in enumerate(np.linspace(0.45, 0.78, 5)):
        i_tr, i_te = int(total * frac), min(total, int(total * (frac + 0.18)))
        if i_tr != ref_folds[idx]["i_tr"] or i_te != ref_folds[idx]["i_te"]:
            raise RuntimeError("30-stock walk-forward bounds drifted")
        returns = market.prices.iloc[:i_tr].pct_change().dropna()
        edges = [(a, b, rel, round(w, 6)) for a, b, rel, w in
                 directed_edges_from_cc(leadlag_cc(returns), cols,
                                        topk=6, min_w=0.05)]
        mk = dataclasses.replace(market, edges=edges + industry)
        kg = SupplyChainKG(mk, cfg)
        train = EventTradingEnv(mk, kg, agent, cfg, (0, i_tr), HOLD, True)
        test = EventTradingEnv(mk, kg, agent, cfg, (i_tr, i_te), HOLD, True)
        fuser = RobustFusionTrader(cfg).fit(train)
        a_sc_tr, a_sc_te = fuser.act(train), fuser.act(test)
        Xtr, Xte = pt_features(train), pt_features(test)
        _, fwd_tr, dates_tr = stream_arrays(train)
        model, info = fit_logistic(Xtr, (fwd_tr > 0).astype(int),
                                   dates_tr, cfg["seed"])
        s_tr, s_te = score(model, Xtr), score(model, Xte)
        order = np.argsort(np.asarray(dates_tr), kind="stable")
        tail = order[int(0.8 * len(order)):]
        c_train = calibrate_threshold(s_tr, a_sc_tr)
        c_tail = calibrate_threshold(s_tr[tail], a_sc_tr[tail])
        rows = {
            "SC-EARL": metrics_env(test, a_sc_te),
            "Logistic train-fixed": metrics_env(test, fixed_actions(s_te, c_train)),
            "Logistic train-tail-fixed": metrics_env(test, fixed_actions(s_te, c_tail)),
            "Logistic test-topk diagnostic": metrics_env(
                test, acts_matched(s_te, int(np.count_nonzero(a_sc_te)))
            ),
        }
        expected = ref_folds[idx]["sc_earl"]
        ok = (abs(rows["SC-EARL"]["pm_sharpe_net"]
                  - expected["sharpe"]) < 0.02
              and rows["SC-EARL"]["n_traded"] == expected["n_traded"])
        if not ok:
            raise RuntimeError(f"30-stock fold {idx} sanity failed")
        folds.append({
            "fold": idx,
            "train_end": str(market.dates[i_tr - 1].date()),
            "test_span": [str(market.dates[i_tr].date()),
                          str(market.dates[i_te - 1].date())],
            "n_rows": {"train": train.n, "test": test.n},
            "n_directed_edges": len(edges),
            "model": info,
            "calibration": {"train_fixed": c_train,
                            "train_tail_fixed": c_tail},
            "rows": rows,
            "sanity_ok": ok,
        })
        print(f"[30 wf {idx}] "
              f"SC={rows['SC-EARL']['pm_sharpe_net']:+.3f} "
              f"train-fixed={rows['Logistic train-fixed']['pm_sharpe_net']:+.3f} "
              f"tail-fixed={rows['Logistic train-tail-fixed']['pm_sharpe_net']:+.3f} "
              f"test-topk={rows['Logistic test-topk diagnostic']['pm_sharpe_net']:+.3f}",
              flush=True)
    return {
        "folds": folds,
        "summary": {
            row: summarize_folds(folds, row)
            for row in ("SC-EARL", "Logistic train-fixed",
                        "Logistic train-tail-fixed",
                        "Logistic test-topk diagnostic")
        },
    }


def vector_features(obs, potential):
    keep = [i for i in range(obs.shape[1]) if i != 4]
    return np.c_[obs[:, keep].astype(np.float64),
                 np.abs(np.tanh(potential * 5.0)), np.sign(potential)]


def vector_sc_actions(obs, S, bucket, dir_sup, params, seed):
    stream = {k: S[k] for k in ("pot", "etype", "hop")}
    return af.policy_actions("scearl", obs, stream, dir_sup, bucket,
                             params=params, seed=seed)


def fit_sc_vec(obs, fwd):
    return af.fit_fusion_vec(
        obs[:, 0].astype(np.float64),
        np.sign(obs[:, 4].astype(np.float64)),
        np.abs(obs[:, 4].astype(np.float64)),
        obs[:, 5].astype(np.float64),
        fwd,
    )


def load_npz(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def run_500_main(agent):
    cfg = load_config("configs/aaai_fullscale_clean.yaml")
    cfg["agent"]["cache_path"] = CACHE
    cfg["data"]["upload_dir"] = "data_cleanfull"
    set_seed(cfg["seed"])
    market = load_market(cfg)
    edges = [e for e in _load_edges("data_cleanfull/supply_chain_pretest.csv")
             if e[0] in market.tickers and e[1] in market.tickers]
    mp = replace(market, edges=edges)
    kg = SupplyChainKG(mp, cfg)
    sc_table, dir_sup = af.build_llm_tables(agent, cfg)
    S = load_npz("outputs/aaai_fullscale_pretest/streams/stream_pretest.npz")
    obs, bucket = af.build_obs(S, mp, kg, cfg, sc_table)
    split = time_splits(mp.dates, cfg["data"]["train_ratio"],
                        cfg["data"]["valid_ratio"])
    masks = {
        "train": (S["t0"] >= split.train[0]) & (S["t0"] < split.train[1]),
        "valid": (S["t0"] >= split.valid[0]) & (S["t0"] < split.valid[1]),
        "test": (S["t0"] >= split.test[0]) & (S["t0"] < split.test[1]),
    }
    tr, va, te = masks["train"], masks["valid"], masks["test"]
    params = fit_sc_vec(obs[tr], S["fwd"][tr])
    a_sc_tr = vector_sc_actions(obs[tr], {k: S[k][tr] for k in S},
                                bucket[tr], dir_sup, params, cfg["seed"])
    a_sc_va = vector_sc_actions(obs[va], {k: S[k][va] for k in S},
                                bucket[va], dir_sup, params, cfg["seed"])
    a_sc_te = vector_sc_actions(obs[te], {k: S[k][te] for k in S},
                                bucket[te], dir_sup, params, cfg["seed"])
    Xtr = vector_features(obs[tr], S["pot"][tr])
    model, info = fit_logistic(Xtr, (S["fwd"][tr] > 0).astype(int),
                               S["date_i8"][tr].astype("datetime64[ns]"),
                               cfg["seed"])
    s_tr = score(model, Xtr)
    s_va = score(model, vector_features(obs[va], S["pot"][va]))
    s_te = score(model, vector_features(obs[te], S["pot"][te]))
    c_val = calibrate_threshold(s_va, a_sc_va)
    c_train = calibrate_threshold(s_tr, a_sc_tr)
    rows = {
        "SC-EARL": metrics_vec(a_sc_te, S["fwd"][te], S["date_i8"][te]),
        "Logistic validation-fixed": metrics_vec(
            fixed_actions(s_te, c_val), S["fwd"][te], S["date_i8"][te]),
        "Logistic train-fixed": metrics_vec(
            fixed_actions(s_te, c_train), S["fwd"][te], S["date_i8"][te]),
        "Logistic test-topk diagnostic": metrics_vec(
            acts_matched(s_te, int(np.count_nonzero(a_sc_te))),
            S["fwd"][te], S["date_i8"][te]),
        "Logistic all decisions": metrics_vec(
            np.where(s_te > 0, 1, np.where(s_te < 0, 2, 0)).astype(int),
            S["fwd"][te], S["date_i8"][te]),
    }
    ok = (abs(rows["SC-EARL"]["pm_sharpe_net"] - 0.98436) < 0.02
          and rows["SC-EARL"]["n_traded"] == 25578
          and abs(rows["Logistic test-topk diagnostic"]["pm_sharpe_net"]
                  - 1.753) < 0.03)
    if not ok:
        raise RuntimeError(f"500-stock main sanity failed: {rows}")
    print("[500 main]", json.dumps(rows, indent=2), flush=True)
    result = {
        "split_dates": {
            "train": [str(mp.dates[split.train[0]].date()),
                      str(mp.dates[split.train[1] - 1].date())],
            "valid": [str(mp.dates[split.valid[0]].date()),
                      str(mp.dates[split.valid[1] - 1].date())],
            "test": [str(mp.dates[split.test[0]].date()),
                     str(mp.dates[split.test[1] - 1].date())],
        },
        "n_rows": {k: int(v.sum()) for k, v in masks.items()},
        "fusion_params": vars(params),
        "model": info,
        "calibration": {"validation_fixed": c_val, "train_fixed": c_train},
        "rows": rows,
        "sanity_ok": ok,
    }
    del obs, S, Xtr, s_tr, s_va, s_te, model
    gc.collect()
    return result, market, cfg, sc_table, dir_sup


def run_500_walkforward(market, cfg, sc_table, dir_sup):
    ref = json.load(open("outputs/aaai_fullscale_clean/walkforward.json",
                         encoding="utf-8"))["folds"]
    years = market.dates.year.values
    folds = []
    for year in FOLD_YEARS:
        t0 = time.time()
        edges = [e for e in _load_edges(
            f"data_cleanfull/supply_chain_fold{year}.csv")
                 if e[0] in market.tickers and e[1] in market.tickers]
        events = market.events[
            market.events["date"] < pd.Timestamp(f"{year + 1}-01-01")]
        my = replace(market, edges=edges, events=events.reset_index(drop=True))
        kg = SupplyChainKG(my, cfg)
        S = load_npz(
            f"outputs/aaai_fullscale_clean/streams/stream_fold{year}.npz")
        obs, bucket = af.build_obs(S, my, kg, cfg, sc_table)
        i_start = int(np.searchsorted(years, year))
        tr, te = S["t0"] < i_start, S["year"] == year
        params = fit_sc_vec(obs[tr], S["fwd"][tr])
        a_sc_tr = vector_sc_actions(obs[tr], {k: S[k][tr] for k in S},
                                    bucket[tr], dir_sup, params, cfg["seed"])
        a_sc_te = vector_sc_actions(obs[te], {k: S[k][te] for k in S},
                                    bucket[te], dir_sup, params, cfg["seed"])
        Xtr = vector_features(obs[tr], S["pot"][tr])
        model, info = fit_logistic(
            Xtr, (S["fwd"][tr] > 0).astype(int),
            S["date_i8"][tr].astype("datetime64[ns]"), cfg["seed"])
        s_tr = score(model, Xtr)
        s_te = score(model, vector_features(obs[te], S["pot"][te]))
        order = np.argsort(S["date_i8"][tr], kind="stable")
        tail = order[int(0.8 * len(order)):]
        c_train = calibrate_threshold(s_tr, a_sc_tr)
        c_tail = calibrate_threshold(s_tr[tail], a_sc_tr[tail])
        rows = {
            "SC-EARL": metrics_vec(a_sc_te, S["fwd"][te], S["date_i8"][te]),
            "Logistic train-fixed": metrics_vec(
                fixed_actions(s_te, c_train), S["fwd"][te], S["date_i8"][te]),
            "Logistic train-tail-fixed": metrics_vec(
                fixed_actions(s_te, c_tail), S["fwd"][te], S["date_i8"][te]),
            "Logistic test-topk diagnostic": metrics_vec(
                acts_matched(s_te, int(np.count_nonzero(a_sc_te))),
                S["fwd"][te], S["date_i8"][te]),
        }
        expected = ref[str(year)]["SC-EARL"]
        ok = (abs(rows["SC-EARL"]["pm_sharpe_net"]
                  - expected["sharpe"]) < 0.02
              and rows["SC-EARL"]["n_traded"] == expected["n_traded"])
        if not ok:
            raise RuntimeError(f"500-stock fold {year} sanity failed")
        folds.append({
            "year": year,
            "n_rows": {"train": int(tr.sum()), "test": int(te.sum())},
            "n_edges": len(edges),
            "model": info,
            "calibration": {"train_fixed": c_train,
                            "train_tail_fixed": c_tail},
            "rows": rows,
            "sanity_ok": ok,
        })
        print(f"[500 wf {year}] "
              f"SC={rows['SC-EARL']['pm_sharpe_net']:+.3f} "
              f"train-fixed={rows['Logistic train-fixed']['pm_sharpe_net']:+.3f} "
              f"tail-fixed={rows['Logistic train-tail-fixed']['pm_sharpe_net']:+.3f} "
              f"test-topk={rows['Logistic test-topk diagnostic']['pm_sharpe_net']:+.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        del S, obs, bucket, Xtr, model, s_tr, s_te
        gc.collect()
    return {
        "folds": folds,
        "summary": {
            row: summarize_folds(folds, row)
            for row in ("SC-EARL", "Logistic train-fixed",
                        "Logistic train-tail-fixed",
                        "Logistic test-topk diagnostic")
        },
    }


def main():
    started = time.time()
    cache_before = prepare_private_cache()
    cfg_agent = load_config("configs/uploaded_clean30_pretest.yaml")
    agent = offline_agent(cfg_agent)
    print(f"[cache] private entries={cache_before}; API disabled", flush=True)

    main30, market30 = run_30_main(agent)
    wf30 = run_30_walkforward(market30, agent)
    main500, market500, cfg500, sc_table, dir_sup = run_500_main(agent)
    wf500 = run_500_walkforward(market500, cfg500, sc_table, dir_sup)

    agent.flush()
    with open(CACHE, "r", encoding="utf-8") as fh:
        cache_after = len(json.load(fh))
    if cache_after != cache_before:
        raise RuntimeError(
            f"cache changed ({cache_before}->{cache_after}); unexpected miss")

    out = {
        "tag": TAG,
        "question": (
            "Does the matched L2-logistic baseline survive when its selectivity "
            "is implemented as a validation/train-calibrated fixed score "
            "threshold rather than a top-k ranking over the full test window?"
        ),
        "protocol": {
            "validation_fixed": (
                "fit logistic on train; choose one |score| threshold on the "
                "validation split to match SC-EARL validation selectivity; "
                "freeze it before test"),
            "train_fixed": (
                "fit logistic on train; choose one |score| threshold on the "
                "training split to match SC-EARL training selectivity; freeze "
                "it before test"),
            "train_tail_fixed": (
                "walk-forward only: choose the fixed threshold on the final "
                "20% of the chronological fold-training score stream"),
            "test_topk_diagnostic": (
                "non-deployable matched-capacity diagnostic retained only to "
                "reproduce prior reports; it ranks the complete test score "
                "distribution"),
            "test_labels_used_for_threshold": False,
            "test_scores_used_for_deployable_thresholds": False,
            "txn_cost_one_way": TXN,
            "hold_days": HOLD,
            "seed": 2026,
        },
        "thirty_stock": {"main": main30, "walkforward": wf30},
        "five_hundred_stock": {"main": main500, "walkforward": wf500},
        "cache": {"path": CACHE, "entries_before": cache_before,
                  "entries_after": cache_after, "new_api_calls": 0},
        "elapsed_seconds": round(time.time() - started, 2),
    }
    save_json(out, os.path.join(OUT, "results.json"))
    print(f"[done] {os.path.join(OUT, 'results.json')} "
          f"elapsed={out['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
