#!/usr/bin/env python3
"""AAAI-27 revision, tag pt_baselines: strong, well-regularized SIMPLE baselines
re-run on the corrected PRIMARY spec ("pretest": look-ahead-free directed edges
fit on all data strictly before the first test day; config
configs/uploaded_clean30_pretest.yaml, data data_cleangraph30_pretest/).

Adapted from scripts/aaai_simplebaselines.py (TASK E7, leaky-graph original);
that script is left untouched. Only the config path, cache path, output dir and
reference numbers change -- the methodology is byte-identical.

All baselines consume the SAME decision stream and the SAME state features as
SC-EARL (phi_obs, hop, degrees, r5, v5, etype one-hot; plus |phi| and sign(phi);
the LLM signed-confidence column is EXCLUDED -- these are non-LLM learners), and
are evaluated net of 10 bps one-way cost on the IDENTICAL test stream via the
same evaluate_actions + perf_metrics pipeline as the headline numbers.

Baselines:
  (a) L2-regularized logistic regression (direction classifier, sign of fwd),
      C selected by inner time-series CV on train; two trading modes:
      all-decisions and top-|prob-0.5| matched to SC-EARL's traded count.
  (b) Ridge regression on continuous fwd; same two modes (score = prediction).
  (c) HistGradientBoostingClassifier with early stopping, hyperparameters by
      inner time-series CV; same two modes.
  (d) Regime-switching baseline: 2-state market-volatility regime (rolling
      20-day cross-sectional mean |return|, median split fit on train;
      hmmlearn NOT installed in this env, so the vol-median rule is used).
      Per-regime graph-direction beta calibrated on train; trade on test ONLY
      in regimes profitable on train.

References recomputed in-run for sanity: SC-EARL (pretest headline must be
1.436 / 472 / 0.515) and GraphOnly (-2.585). MDGNN -4.074 cited from
outputs/aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json.

Usage (cwd = sckg_trade, DASHSCOPE_API_KEY exported):
  python scripts/aaai_pt_baselines.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.chdir(REPO)

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.policy import baseline_graph_only
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

TAG = "pt_baselines"
CONFIG = "configs/uploaded_clean30_pretest.yaml"
CACHE_SRC = "outputs/cache_cleangraph30_pretest/llm_cache.json"
HOLD = 3


# --------------------------------------------------------------------------- #
def private_cache(cfg):
    """NEVER write to the shared LLM cache: copy it into a private path."""
    dst_dir = ensure_dir(f"outputs/cache_{TAG}")
    dst = os.path.join(dst_dir, "llm_cache.json")
    if not os.path.exists(dst):
        if os.path.exists(CACHE_SRC):
            shutil.copyfile(CACHE_SRC, dst)
        else:
            shutil.copyfile("data_frozen_reasoner/qwen-plus.json", dst)
    cfg["agent"]["cache_path"] = dst
    return cfg


def stream_arrays(env):
    gp = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in env.stream])
    fwd = np.array([it["fwd"] for it in env.stream])
    dates = np.array([np.datetime64(it["date"]) for it in env.stream])
    return gp, fwd, dates


def features(env):
    """SC-EARL state features minus the LLM column, plus |phi| and sign(phi)."""
    o = env.all_obs()
    keep = [i for i in range(o.shape[1]) if i != 4]   # drop llm_signed_conf
    X = o[:, keep]
    gp, _, _ = stream_arrays(env)
    X = np.c_[X, np.abs(np.tanh(gp * 5.0)), np.sign(gp)]
    return X


FEATURE_NAMES = (["tanh(phi_obs*5)", "hop_norm", "tanh(in_deg/10)", "tanh(out_deg/10)",
                  "tanh(r5*20)", "tanh(v5*20)"]
                 + [f"etype={e}" for e in ["major_contract", "production_halt", "price_hike",
                                            "capacity_expansion", "guidance_cut"]]
                 + ["|tanh(phi_obs*5)|", "sign(phi_obs)"])


def acts_all(score):
    """Trade every decision in the direction of the score (0 -> flat)."""
    return np.where(score > 0, 1, np.where(score < 0, 2, 0)).astype(int)


def acts_matched(score, k):
    """Trade only the top-k decisions by |score|, in the direction of the score."""
    a = np.zeros(len(score), dtype=int)
    k = min(k, len(score))
    order = np.argsort(-np.abs(score), kind="stable")[:k]
    a[order] = np.where(score[order] > 0, 1, 2)
    # score exactly 0 in the top-k stays flat
    a[order[score[order] == 0]] = 0
    return a


def per_dec_sharpe(pnl):
    p = np.asarray(pnl)
    p = p[p != 0]
    if len(p) < 2 or p.std() == 0:
        return 0.0
    return float(p.mean() / (p.std() + 1e-9) * np.sqrt(252))


def ts_folds(n, dates, n_splits=4):
    """Expanding-window time-series folds over the chronologically ordered
    decision stream (order enforced via stable argsort on dates)."""
    order = np.argsort(dates, kind="stable")
    bounds = np.linspace(0, n, n_splits + 2).astype(int)
    folds = []
    for i in range(1, n_splits + 1):
        trn = order[: bounds[i]]
        val = order[bounds[i]: bounds[i + 1]]
        if len(trn) >= 30 and len(val) >= 15:
            folds.append((trn, val))
    return folds


# --------------------------------------------------------------------------- #
def main():
    cfg = private_cache(load_config(CONFIG))
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, HOLD, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, HOLD, True)
    print(f"[env] train decisions={tr.n}  test decisions={te.n}")

    def metrics_for(actions):
        pnl, dec = evaluate_actions(te, actions)
        mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
        mm["per_dec_sharpe"] = per_dec_sharpe(pnl)
        return mm, pnl

    results = {}   # name -> metrics dict

    # ---------------- references recomputed in-run ---------------- #
    fuser = RobustFusionTrader(cfg).fit(tr)
    mm_scearl, _ = metrics_for(fuser.act(te))
    results["SC-EARL (KG+LLM gate) [in-run ref]"] = mm_scearl
    n_match = int(mm_scearl["n_traded"])
    print(f"[sanity] SC-EARL Sharpe={mm_scearl['sharpe']:.3f} traded={n_match} "
          f"hit={mm_scearl['hit_rate']:.3f}  (pretest headline: 1.436 / 472 / 0.515)")
    print(f"[sanity] fusion params: {getattr(fuser, 'p', 'n/a')}")

    mm_graph, _ = metrics_for(baseline_graph_only(te))
    results["GraphOnly [in-run ref]"] = mm_graph

    # ---------------- shared design matrices ---------------- #
    Xtr, Xte = features(tr), features(te)
    gp_tr, fwd_tr, d_tr = stream_arrays(tr)
    gp_te, fwd_te, d_te = stream_arrays(te)
    ytr = (fwd_tr > 0).astype(int)
    folds = ts_folds(len(Xtr), d_tr, n_splits=4)
    chosen = {}

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # ---------------- (a) L2 logistic ---------------- #
    def cv_score_clf(make_model):
        aucs = []
        for trn, val in folds:
            mdl = make_model()
            mdl.fit(Xtr[trn], ytr[trn])
            p = mdl.predict_proba(Xtr[val])[:, 1]
            if len(np.unique(ytr[val])) < 2:
                continue
            aucs.append(roc_auc_score(ytr[val], p))
        return float(np.mean(aucs)) if aucs else 0.5

    best_c, best_auc = None, -np.inf
    for C in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        auc = cv_score_clf(lambda C=C: make_pipeline(
            StandardScaler(), LogisticRegression(C=C, penalty="l2", max_iter=2000)))
        if auc > best_auc:
            best_auc, best_c = auc, C
    logi = make_pipeline(StandardScaler(),
                         LogisticRegression(C=best_c, penalty="l2", max_iter=2000))
    logi.fit(Xtr, ytr)
    score_logi = logi.predict_proba(Xte)[:, 1] - 0.5
    chosen["logistic"] = {"C": best_c, "inner_cv_auc": round(best_auc, 4),
                          "test_frac_long": float((score_logi > 0).mean())}
    results["Logistic-L2 (all decisions)"], _ = metrics_for(acts_all(score_logi))
    results["Logistic-L2 (top-|score| matched)"], _ = metrics_for(acts_matched(score_logi, n_match))

    # ---------------- (b) Ridge on continuous fwd ---------------- #
    best_a, best_mse = None, np.inf
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        mses = []
        for trn, val in folds:
            mdl = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            mdl.fit(Xtr[trn], fwd_tr[trn])
            mses.append(float(np.mean((mdl.predict(Xtr[val]) - fwd_tr[val]) ** 2)))
        mse = float(np.mean(mses))
        if mse < best_mse:
            best_mse, best_a = mse, alpha
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=best_a))
    ridge.fit(Xtr, fwd_tr)
    score_ridge = ridge.predict(Xte)
    chosen["ridge"] = {"alpha": best_a, "inner_cv_mse": best_mse,
                       "test_frac_long": float((score_ridge > 0).mean())}
    results["Ridge (all decisions)"], _ = metrics_for(acts_all(score_ridge))
    results["Ridge (top-|score| matched)"], _ = metrics_for(acts_matched(score_ridge, n_match))

    # ---------------- (c) HistGradientBoosting ---------------- #
    seed = cfg["seed"]
    best_hp, best_auc_h = None, -np.inf
    for lr in (0.05, 0.1):
        for leaves in (7, 15, 31):
            auc = cv_score_clf(lambda lr=lr, lv=leaves: HistGradientBoostingClassifier(
                learning_rate=lr, max_leaf_nodes=lv, max_iter=500,
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                l2_regularization=1.0, random_state=seed))
            if auc > best_auc_h:
                best_auc_h, best_hp = auc, (lr, leaves)
    hgb = HistGradientBoostingClassifier(
        learning_rate=best_hp[0], max_leaf_nodes=best_hp[1], max_iter=500,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
        l2_regularization=1.0, random_state=seed)
    hgb.fit(Xtr, ytr)
    score_hgb = hgb.predict_proba(Xte)[:, 1] - 0.5
    chosen["hgb"] = {"learning_rate": best_hp[0], "max_leaf_nodes": best_hp[1],
                     "n_iter_fitted": int(hgb.n_iter_), "inner_cv_auc": round(best_auc_h, 4),
                     "test_frac_long": float((score_hgb > 0).mean())}
    results["HistGB (all decisions)"], _ = metrics_for(acts_all(score_hgb))
    results["HistGB (top-|score| matched)"], _ = metrics_for(acts_matched(score_hgb, n_match))

    # ---------------- (d) regime-switching graph baseline ---------------- #
    # hmmlearn is not installed in this environment (verified) -> vol-median rule.
    xvol = m.returns.abs().mean(axis=1)                # cross-sectional mean |ret| per day
    roll = xvol.rolling(20, min_periods=5).mean()      # rolling 20d market-vol proxy
    tr_dates = m.dates[sp.train[0]:sp.train[1]]
    thr = float(roll.loc[roll.index.isin(tr_dates)].median())
    regime = (roll > thr).astype(int)                  # 1 = high-vol, 0 = low-vol

    def regime_of(dates64):
        idx = m.dates
        out = np.zeros(len(dates64), dtype=int)
        rmap = {np.datetime64(d): int(regime.loc[d]) if not np.isnan(roll.loc[d]) else 0
                for d in idx}
        for i, d in enumerate(dates64):
            out[i] = rmap.get(d, 0)
        return out

    reg_tr, reg_te = regime_of(d_tr), regime_of(d_te)
    txn = cfg["rl"]["txn_cost"]
    regime_info = {"rule": "rolling 20d cross-sectional mean |return|, median split (train)",
                   "threshold": thr, "hmmlearn_available": False}
    acts_reg = np.zeros(te.n, dtype=int)
    for r, rname in [(0, "low-vol"), (1, "high-vol")]:
        msk = reg_tr == r
        if msk.sum() < 30:
            beta_r, prof = 1.0, False
            mean_net = 0.0
            sd = 0.0
        else:
            beta_r = 1.0 if float((np.sign(gp_tr[msk]) * fwd_tr[msk]).mean()) >= 0 else -1.0
            pnl_r = beta_r * np.sign(gp_tr[msk]) * fwd_tr[msk] - txn * (np.sign(gp_tr[msk]) != 0)
            mean_net = float(pnl_r.mean())
            sd = per_dec_sharpe(pnl_r)
            prof = mean_net > 0
        regime_info[rname] = {"beta": beta_r, "train_n": int(msk.sum()),
                              "train_mean_net_pnl": mean_net,
                              "train_per_dec_sharpe": sd, "selected": bool(prof),
                              "test_n": int((reg_te == r).sum())}
        if prof:
            sel = (reg_te == r) & (np.sign(gp_te) != 0)
            acts_reg[sel] = np.where(beta_r * np.sign(gp_te[sel]) > 0, 1, 2)
    results["Regime-switch graph (vol-median)"], _ = metrics_for(acts_reg)

    # ---------------- table + outputs ---------------- #
    refs = {"SC-EARL (pretest headline)": {"sharpe": 1.436, "hit_rate": 0.515, "n_traded": 472},
            "MDGNN (pretest headline)": {"sharpe": -4.074},
            "GraphOnly (pretest headline)": {"sharpe": -2.585},
            "LLMOnly (pretest headline)": {"sharpe": 1.733, "n_traded": 776},
            "ORIGINAL leaky-graph numbers (comparison only, docs/EXP_simplebaselines.md)":
                {"SC-EARL": 4.20, "Logistic-L2 matched": 3.80, "HistGB all": -2.91,
                 "MDGNN": -2.77, "GraphOnly": -0.98}}

    hdr = f"{'method':42s} {'netSharpe':>10s} {'AnnRet':>9s} {'hit':>6s} {'traded':>7s} {'perDecSh':>9s}"
    lines = [hdr]
    for nm, mm in results.items():
        lines.append(f"{nm:42s} {mm['sharpe']:10.2f} {mm['ann_return']:9.2%} "
                     f"{mm['hit_rate']:6.3f} {mm['n_traded']:7d} {mm['per_dec_sharpe']:9.2f}")
    print("\n".join(lines))
    print("\n[regimes]", json.dumps(regime_info, indent=2, default=str))
    print("[hyperparams]", json.dumps(chosen, indent=2))

    out = dict(tag=TAG, config=CONFIG, hold_days=HOLD,
               txn_cost_one_way=cfg["rl"]["txn_cost"],
               n_train_decisions=tr.n, n_test_decisions=te.n,
               matched_trade_count=n_match, feature_names=FEATURE_NAMES,
               note=("All learners use SC-EARL state features WITHOUT the LLM column "
                     "plus |phi| and sign(phi); evaluated net of 10bps via the identical "
                     "evaluate_actions/perf_metrics pipeline on the same test stream. "
                     "Pretest spec: look-ahead-free directed edges fit strictly before "
                     "the first test day."),
               hyperparams=chosen, regime_baseline=regime_info,
               results={k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv)
                            for kk, vv in v.items()} for k, v in results.items()},
               paper_references=refs)
    od = ensure_dir(f"outputs/aaai_{TAG}")
    save_json(out, os.path.join(od, "results.json"))
    with open(os.path.join(od, "table.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    ag.flush()
    print(f"[done] -> {od}/results.json")


if __name__ == "__main__":
    main()
