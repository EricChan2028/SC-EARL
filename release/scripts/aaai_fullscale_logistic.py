#!/usr/bin/env python3
"""AAAI-27 revision (tag: fullscale_logistic).

FULL-SCALE (500 stocks, 2018-2025) stress test of the matched-selectivity L2
LOGISTIC DIRECTION model -- the strongest simple baseline on the 30-stock
pretest spec (pm-net 1.96 vs SC-EARL 1.44 on the main split; walk-forward
per-dec net mean +1.26 vs +0.12, pm convention 3.31 vs 0.24; see
outputs/aaai_pt_baselines/results.json and outputs/aaai_pt_gatewf/gatewf.json).
QUESTION: does the logistic ALSO collapse at 500 stocks (as LLMOnly did:
+1.73 at 30 stocks -> -0.02 at 500), or does it survive?

Protocol (mirrors the existing machinery EXACTLY; nothing new invented):
  * Decision stream / spec: scripts/aaai_fullscale_pretest.py -- pretest-edge
    graph (directed lead-lag edges fit on returns <= 2023-12-28), 60/15/25
    chrono split, test 2023-12-29..2025-12-31, hold=3, net 10 bps one-way,
    seed 2026. Stream loaded READ-ONLY from the committed cache
    outputs/aaai_fullscale_pretest/streams/stream_pretest.npz.
  * Logistic: scripts/aaai_pt_baselines.py -- SAME state features as SC-EARL
    minus the LLM column, plus |tanh(phi*5)| and sign(phi) (identical
    information set to the fusion: structural features from the SAME pretest
    edges + prices; no look-ahead); expanding time-series inner CV on TRAIN
    ONLY over C in {1e-3..10} (AUC selection); top-|score| selection at
    matched selectivity = SC-EARL's traded count on the same test stream;
    both conventions (per-decision Sharpe and evaluate_actions->perf_metrics
    daily-portfolio Sharpe), gross and net.
  * SANITY ANCHOR (hard RuntimeError on failure): the refit SC-EARL must
    reproduce the committed full-scale pretest headline 0.9844 / 25,578
    traded / hit 0.4876 (outputs/aaai_fullscale_pretest/results.json).
  * Stage 2: per-calendar-year breakdown of the test window (2024, 2025).
  * Stage 3: the 6 anchored yearly walk-forward folds 2020..2025 with
    PER-FOLD pretest edges exactly as scripts/aaai_fullscale_clean.py
    (fold streams loaded READ-ONLY from outputs/aaai_fullscale_clean/streams/;
    per-fold SC-EARL refit must reproduce the quoted numbers in
    outputs/aaai_fullscale_clean/walkforward.json); logistic refit per fold
    on fold-train rows only, matched to the fold's SC-EARL traded count.

LLM: 100%% cache-hit enforced. Private cache copy seeded from
outputs/cache_fullscale_pretest/llm_cache.json; if DASHSCOPE_API_KEY is not
set, the qwen client is not initialized and ANY cache miss raises
(new_api_calls must be 0, asserted at the end).

Usage (cwd anywhere; script chdirs to the repo):
  python scripts/aaai_fullscale_logistic.py \
      2>&1 | tee outputs/aaai_fullscale_logistic/run.log
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import pandas as pd  # noqa: E402

import aaai_fullscale as af  # noqa: E402  (validated vectorized machinery)
from aaai_pt_baselines import (FEATURE_NAMES, acts_matched,  # noqa: E402
                               per_dec_sharpe)
from scearl.agent import PropagationAgent  # noqa: E402
from scearl.data import load_market  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.uploaded import _load_edges  # noqa: E402
from scearl.utils import (ensure_dir, load_config, save_json,  # noqa: E402
                          set_seed, time_splits)

TAG = "fullscale_logistic"
OUT = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))
CACHE = f"outputs/cache_{TAG}/llm_cache.json"
CACHE_SRC = "outputs/cache_fullscale_pretest/llm_cache.json"
CFG_PATH = "configs/aaai_fullscale_clean.yaml"
DATA = "data_cleanfull"
PRETEST_EDGES = os.path.join(DATA, "supply_chain_pretest.csv")
STREAM_MAIN = "outputs/aaai_fullscale_pretest/streams/stream_pretest.npz"
STREAM_FOLD = "outputs/aaai_fullscale_clean/streams/stream_fold{Y}.npz"
WF_REF = "outputs/aaai_fullscale_clean/walkforward.json"
HOLD = 3
FOLD_YEARS = (2020, 2021, 2022, 2023, 2024, 2025)
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
EXPECT_MAIN = dict(sharpe=0.9843604744786157, n_traded=25578,
                   hit_rate=0.4876065368676206)


# --------------------------------------------------------------------------- #
def offline_agent(cfg) -> PropagationAgent:
    """Agent on the PRIVATE cache copy. If DASHSCOPE_API_KEY is absent the qwen
    client is never initialized, and ANY cache miss raises loudly -- this run
    must be 100% cache-hit."""
    ensure_dir(os.path.dirname(CACHE))
    if not os.path.exists(CACHE):
        if os.path.exists(CACHE_SRC):
            shutil.copyfile(CACHE_SRC, CACHE)
            print(f"[cache] private copy seeded from {CACHE_SRC}")
        else:
            shutil.copyfile("data_frozen_reasoner/qwen-plus.json", CACHE)
            print("[cache] private copy seeded from released frozen table")
    cfg["agent"]["cache_path"] = CACHE
    if not os.environ.get("DASHSCOPE_API_KEY"):
        PropagationAgent._init_qwen = lambda self: None  # offline, cache-only
        print("[cache] DASHSCOPE_API_KEY absent -> offline cache-only agent")
    ag = PropagationAgent(cfg)

    def no_api(payload):
        raise RuntimeError(f"LLM CACHE MISS (API call attempted) -- run must be "
                           f"100% cache-hit: {payload[:120]}")

    ag._qwen = no_api
    return ag


def load_stream(npz_path):
    """Load a generated columnar stream.

    The anonymous package omits these large derived arrays. Run
    ``aaai_fullscale_pretest.py`` and ``aaai_fullscale_clean.py`` first.
    """
    if not os.path.exists(npz_path):
        raise RuntimeError(f"missing committed stream cache: {npz_path}")
    z = np.load(npz_path)
    S = {k: z[k] for k in z.files}
    S["meta"] = json.load(open(npz_path + ".meta.json"))
    print(f"[stream] loaded {npz_path}: {S['meta']['n_rows']:,} rows")
    return S


def dirmodel_features(obs, pot):
    """EXACT aaai_pt_baselines.features on columnar arrays: all SC-EARL state
    features minus the LLM column (index 4), plus |tanh(phi*5)| and sign(phi).
    (obs[:,0]=tanh(pot*5) and gp_obs==pot because potential_obs_noise=0, so
    |tanh(pot*5)| / sign(pot) are byte-identical to the 30-stock construction.)"""
    keep = [i for i in range(obs.shape[1]) if i != 4]
    return np.c_[obs[:, keep].astype(np.float64),
                 np.abs(np.tanh(pot * 5.0)), np.sign(pot)]


def ts_folds_cols(n, date_i8, n_splits=4):
    """EXACT aaai_pt_baselines.ts_folds (expanding-window time-series folds),
    on int64 dates (same ordering as datetime64)."""
    order = np.argsort(date_i8, kind="stable")
    bounds = np.linspace(0, n, n_splits + 2).astype(int)
    folds = []
    for i in range(1, n_splits + 1):
        trn = order[: bounds[i]]
        val = order[bounds[i]: bounds[i + 1]]
        if len(trn) >= 30 and len(val) >= 15:
            folds.append((trn, val))
    return folds


def fit_dir_logistic(Xtr, ytr, d_tr_i8, seed):
    """EXACT aaai_pt_baselines L2-logistic direction model: expanding
    time-series inner CV over C (AUC selection) on TRAIN ONLY, refit on all
    train rows. Returns (model_or_None, info). Degenerate fits are flagged."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    info = dict(class_balance=float(ytr.mean()), n_train=int(len(ytr)))
    if len(np.unique(ytr)) < 2:
        info["degenerate"] = "single class in train -> fallback sign(phi)"
        print(f"[logistic] DEGENERATE: {info['degenerate']}")
        return None, info
    folds = ts_folds_cols(len(Xtr), d_tr_i8, n_splits=4)
    best_c, best_auc = None, -np.inf
    for C in C_GRID:
        t0 = time.time()
        aucs = []
        for trn, val in folds:
            mdl = make_pipeline(StandardScaler(),
                                LogisticRegression(C=C, penalty="l2",
                                                   max_iter=2000))
            mdl.fit(Xtr[trn], ytr[trn])
            if len(np.unique(ytr[val])) < 2:
                continue
            p = mdl.predict_proba(Xtr[val])[:, 1]
            aucs.append(roc_auc_score(ytr[val], p))
        auc = float(np.mean(aucs)) if aucs else 0.5
        print(f"    [cv] C={C:g}: inner AUC={auc:.4f} ({time.time()-t0:.0f}s)",
              flush=True)
        if auc > best_auc:
            best_auc, best_c = auc, C
    t0 = time.time()
    mdl = make_pipeline(StandardScaler(),
                        LogisticRegression(C=best_c, penalty="l2",
                                           max_iter=2000))
    mdl.fit(Xtr, ytr)
    info.update(C=best_c, inner_cv_auc=round(best_auc, 4),
                refit_seconds=round(time.time() - t0, 1))
    return mdl, info


def score_on(mdl, Xte, pot_te, info):
    """Test scores; fall back to sign(phi) on degenerate fits (flagged)."""
    if mdl is None:
        return np.sign(pot_te).astype(np.float64)
    s = mdl.predict_proba(Xte)[:, 1] - 0.5
    if float(np.std(s)) < 1e-12:
        info["degenerate"] = "constant test score -> fallback sign(phi)"
        print(f"[logistic] DEGENERATE: {info['degenerate']}")
        return np.sign(pot_te).astype(np.float64)
    info["test_frac_long"] = float((s > 0).mean())
    return s


def both_conventions(a, fwd, date_i8):
    """Both Sharpe conventions, gross and net.
    pm  : eval_actions_vec -> perf_metrics_vec (daily-portfolio, the paper's
          walkforward/pt_baselines convention); net=10bps one-way, gross=0.
    per-dec: per-decision Sharpe over traded decisions (pt_baselines helper)."""
    pnl_n, mm_n = af.eval_actions_vec(a, fwd, date_i8, 0.001, HOLD)
    pnl_g, mm_g = af.eval_actions_vec(a, fwd, date_i8, 0.0, HOLD)
    traded = pnl_n != 0
    return dict(
        pm_sharpe_net=round(float(mm_n["sharpe"]), 4),
        pm_sharpe_gross=round(float(mm_g["sharpe"]), 4),
        ann_return_net=round(float(mm_n["ann_return"]), 6),
        max_drawdown_net=round(float(mm_n["max_drawdown"]), 6),
        hit_net=round(float(mm_n["hit_rate"]), 4),
        hit_gross=round(float(mm_g["hit_rate"]), 4),
        per_dec_sharpe_net=round(per_dec_sharpe(pnl_n), 4),
        per_dec_sharpe_gross=round(per_dec_sharpe(pnl_g), 4),
        mean_net_bps_per_trade=(round(float(pnl_n[traded].mean() * 1e4), 2)
                                if traded.any() else 0.0),
        n_traded=int(mm_n["n_traded"]), n=int(mm_n["n"]),
    )


def fit_scearl(obs_tr, fwd_tr):
    """SC-EARL fusion fit on train rows (validated vectorized replica)."""
    g = obs_tr[:, 0].astype(np.float64)
    return af.fit_fusion_vec(g, np.sign(obs_tr[:, 4].astype(np.float64)),
                             np.abs(obs_tr[:, 4].astype(np.float64)),
                             obs_tr[:, 5].astype(np.float64), fwd_tr)


def scearl_actions(obs_te, Ste, dir_sup, bucket_te, p, seed):
    return af.policy_actions("scearl", obs_te, Ste, dir_sup, bucket_te,
                             params=p, seed=seed)


# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    cfg = load_config(CFG_PATH)
    set_seed(cfg["seed"])
    seed = cfg["seed"]
    ag = offline_agent(cfg)
    with open(CACHE, "r", encoding="utf-8") as f:
        cache_n0 = len(json.load(f))

    # ---- market with the committed PRETEST graph (aaai_fullscale_pretest) -- #
    cfg["data"]["upload_dir"] = DATA
    m = load_market(cfg)
    edges = [e for e in _load_edges(PRETEST_EDGES)
             if e[0] in m.tickers and e[1] in m.tickers]
    m_pre = replace(m, edges=edges)
    kg = SupplyChainKG(m_pre, cfg)
    sc_tab, dir_sup = af.build_llm_tables(ag, cfg)

    S = load_stream(STREAM_MAIN)
    obs, bucket = af.build_obs(S, m_pre, kg, cfg, sc_tab)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"],
                     cfg["data"]["valid_ratio"])
    trm = (S["t0"] >= sp.train[0]) & (S["t0"] < sp.train[1])
    tem = (S["t0"] >= sp.test[0]) & (S["t0"] < sp.test[1])
    Ste = {k: S[k][tem] for k in ("pot", "etype", "hop")}
    fwd_te, di8_te, yr_te = S["fwd"][tem], S["date_i8"][tem], S["year"][tem]
    print(f"[main] rows train={int(trm.sum()):,} test={int(tem.sum()):,}")

    # ---- SANITY ANCHOR: reproduce the committed pretest headline ----------- #
    p_fit = fit_scearl(obs[trm], S["fwd"][trm])
    a_sc = scearl_actions(obs[tem], Ste, dir_sup, bucket[tem], p_fit, seed)
    sc_row = both_conventions(a_sc, fwd_te, di8_te)
    got = dict(sharpe=sc_row["pm_sharpe_net"], n_traded=sc_row["n_traded"],
               hit_rate=sc_row["hit_net"])
    ok = (abs(got["sharpe"] - EXPECT_MAIN["sharpe"]) < 0.02
          and got["n_traded"] == EXPECT_MAIN["n_traded"]
          and abs(got["hit_rate"] - EXPECT_MAIN["hit_rate"]) < 0.005)
    sanity = dict(expected={k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in EXPECT_MAIN.items()},
                  got=got, fusion_params=vars(p_fit), ok=bool(ok))
    print(f"[sanity:main] expected {sanity['expected']} got {got} ok={ok}",
          flush=True)
    if not ok:
        raise RuntimeError(f"SANITY FAIL: pretest headline not reproduced: {sanity}")

    n_match = got["n_traded"]
    matched_frac = n_match / int(tem.sum())
    print(f"[main] matched selectivity: k={n_match:,} "
          f"({matched_frac:.4%} of {int(tem.sum()):,} test decisions)")

    # ---- L2 logistic direction model (pt_baselines protocol, TRAIN only) --- #
    X_tr = dirmodel_features(obs[trm], S["pot"][trm])
    X_te = dirmodel_features(obs[tem], S["pot"][tem])
    ytr = (S["fwd"][trm] > 0).astype(int)
    mdl, info = fit_dir_logistic(X_tr, ytr, S["date_i8"][trm], seed)
    score = score_on(mdl, X_te, S["pot"][tem], info)
    print(f"[logistic] {json.dumps(info)}", flush=True)

    a_match = acts_matched(score, n_match)
    a_all = np.where(score > 0, 1, np.where(score < 0, 2, 0)).astype(int)
    rows = {"SC-EARL (KG+LLM gate) [in-run anchor]": sc_row,
            "Logistic-L2 (top-|score| matched)": both_conventions(a_match, fwd_te, di8_te),
            "Logistic-L2 (all decisions)": both_conventions(a_all, fwd_te, di8_te)}
    for nm, r in rows.items():
        print(f"[{nm:40s}] pm net={r['pm_sharpe_net']:+7.3f} "
              f"gross={r['pm_sharpe_gross']:+7.3f} perDec net={r['per_dec_sharpe_net']:+7.3f} "
              f"gross={r['per_dec_sharpe_gross']:+7.3f} hit={r['hit_net']:.3f} "
              f"traded={r['n_traded']:,} mean={r['mean_net_bps_per_trade']:+.1f}bps",
              flush=True)

    # ---- per-calendar-year breakdown of the test window -------------------- #
    per_year = {}
    for Y in sorted(np.unique(yr_te)):
        msk = yr_te == Y
        per_year[int(Y)] = dict(
            n_rows=int(msk.sum()),
            partial_year=bool(Y == 2023),  # test starts 2023-12-29
            **{"SC-EARL": both_conventions(a_sc[msk], fwd_te[msk], di8_te[msk]),
               "Logistic-L2 (matched)": both_conventions(a_match[msk], fwd_te[msk], di8_te[msk])})
        r_s = per_year[int(Y)]["SC-EARL"]
        r_l = per_year[int(Y)]["Logistic-L2 (matched)"]
        print(f"[year {Y}] SC-EARL pm net={r_s['pm_sharpe_net']:+7.3f} "
              f"(traded {r_s['n_traded']:,}) | Logistic pm net={r_l['pm_sharpe_net']:+7.3f} "
              f"gross={r_l['pm_sharpe_gross']:+7.3f} perDec net={r_l['per_dec_sharpe_net']:+7.3f} "
              f"hit={r_l['hit_net']:.3f} (traded {r_l['n_traded']:,})", flush=True)

    del X_tr, X_te, obs, S
    gc.collect()

    # ---- walk-forward: 6 yearly folds, PER-FOLD pretest edges -------------- #
    with open(WF_REF, "r", encoding="utf-8") as f:
        wf_ref = json.load(f)["folds"]
    years_cal = m.dates.year.values
    wf_folds = []
    wf_series = {"SC-EARL": [], "Logistic-L2 (matched)": []}
    wf_perdec = {"SC-EARL": [], "Logistic-L2 (matched)": []}
    for Y in FOLD_YEARS:
        tk = time.time()
        # fold market: EXACT aaai_fullscale_clean.fold_market
        epath = os.path.join(DATA, f"supply_chain_fold{Y}.csv")
        edges_Y = [e for e in _load_edges(epath)
                   if e[0] in m.tickers and e[1] in m.tickers]
        ev = m.events[m.events["date"] < pd.Timestamp(f"{Y + 1}-01-01")]
        mY = replace(m, edges=edges_Y, events=ev.reset_index(drop=True))
        kgY = SupplyChainKG(mY, cfg)
        SY = load_stream(STREAM_FOLD.format(Y=Y))
        obsY, bucketY = af.build_obs(SY, mY, kgY, cfg, sc_tab)
        i_start = int(np.searchsorted(years_cal, Y))
        trmY = SY["t0"] < i_start
        temY = SY["year"] == Y
        SteY = {k: SY[k][temY] for k in ("pot", "etype", "hop")}
        fwdY, di8Y = SY["fwd"][temY], SY["date_i8"][temY]

        # per-fold SANITY ANCHOR vs the quoted walkforward.json numbers
        pY = fit_scearl(obsY[trmY], SY["fwd"][trmY])
        aY_sc = scearl_actions(obsY[temY], SteY, dir_sup, bucketY[temY], pY, seed)
        scY = both_conventions(aY_sc, fwdY, di8Y)
        ref = wf_ref[str(Y)]["SC-EARL"]
        okY = (abs(scY["pm_sharpe_net"] - ref["sharpe"]) < 0.02
               and scY["n_traded"] == ref["n_traded"])
        print(f"[wf {Y}] SC-EARL refit pm net={scY['pm_sharpe_net']:+7.3f} "
              f"traded={scY['n_traded']:,} | quoted {ref['sharpe']:+7.3f} / "
              f"{ref['n_traded']:,} ok={okY}", flush=True)
        if not okY:
            raise RuntimeError(f"SANITY FAIL fold {Y}: {scY} != quoted {ref}")

        kY = scY["n_traded"]
        XtrY = dirmodel_features(obsY[trmY], SY["pot"][trmY])
        XteY = dirmodel_features(obsY[temY], SY["pot"][temY])
        ytrY = (SY["fwd"][trmY] > 0).astype(int)
        mdlY, infoY = fit_dir_logistic(XtrY, ytrY, SY["date_i8"][trmY], seed)
        scoreY = score_on(mdlY, XteY, SY["pot"][temY], infoY)
        aY_lg = acts_matched(scoreY, kY)
        lgY = both_conventions(aY_lg, fwdY, di8Y)
        print(f"[wf {Y}] Logistic  pm net={lgY['pm_sharpe_net']:+7.3f} "
              f"gross={lgY['pm_sharpe_gross']:+7.3f} perDec net="
              f"{lgY['per_dec_sharpe_net']:+7.3f} hit={lgY['hit_net']:.3f} "
              f"traded={lgY['n_traded']:,} C={infoY.get('C')} "
              f"auc={infoY.get('inner_cv_auc')} ({time.time()-tk:.0f}s)",
              flush=True)

        wf_series["SC-EARL"].append(scY["pm_sharpe_net"])
        wf_series["Logistic-L2 (matched)"].append(lgY["pm_sharpe_net"])
        wf_perdec["SC-EARL"].append(scY["per_dec_sharpe_net"])
        wf_perdec["Logistic-L2 (matched)"].append(lgY["per_dec_sharpe_net"])
        wf_folds.append(dict(
            year=Y, train_rows=int(trmY.sum()), test_rows=int(temY.sum()),
            n_directed_edges=len(edges_Y), matched_k=kY,
            matched_frac=round(kY / int(temY.sum()), 6),
            fusion_params=vars(pY), logistic=infoY,
            sanity_quoted=ref, sanity_ok=bool(okY),
            scearl=scY, logistic_matched=lgY,
            quoted_graphonly_cal=wf_ref[str(Y)]["GraphOnly(cal)"]["sharpe"],
            quoted_llmonly=wf_ref[str(Y)]["LLMOnly"]["sharpe"],
        ))
        del SY, obsY, bucketY, XtrY, XteY, mdlY
        gc.collect()

    lg = np.asarray(wf_series["Logistic-L2 (matched)"])
    sc = np.asarray(wf_series["SC-EARL"])
    wf_summary = dict(
        pm_net=dict(
            logistic=dict(per_fold=[round(x, 4) for x in lg],
                          mean=round(float(lg.mean()), 4),
                          std=round(float(lg.std(ddof=0)), 4),
                          n_pos=int((lg > 0).sum())),
            scearl=dict(per_fold=[round(x, 4) for x in sc],
                        mean=round(float(sc.mean()), 4),
                        std=round(float(sc.std(ddof=0)), 4),
                        n_pos=int((sc > 0).sum())),
            logistic_wins_vs_scearl=int((lg > sc).sum())),
        per_dec_net=dict(
            logistic=dict(per_fold=wf_perdec["Logistic-L2 (matched)"],
                          mean=round(float(np.mean(wf_perdec["Logistic-L2 (matched)"])), 4)),
            scearl=dict(per_fold=wf_perdec["SC-EARL"],
                        mean=round(float(np.mean(wf_perdec["SC-EARL"])), 4))),
        n_folds=len(wf_folds))
    print(f"\n[wf summary] Logistic pm net mean={wf_summary['pm_net']['logistic']['mean']:+.3f}"
          f"+-{wf_summary['pm_net']['logistic']['std']:.3f} nPos="
          f"{wf_summary['pm_net']['logistic']['n_pos']}/{len(wf_folds)} | "
          f"SC-EARL {wf_summary['pm_net']['scearl']['mean']:+.3f}"
          f"+-{wf_summary['pm_net']['scearl']['std']:.3f} | logistic wins "
          f"{wf_summary['pm_net']['logistic_wins_vs_scearl']}/{len(wf_folds)}",
          flush=True)

    # ---- cache bookkeeping: MUST be zero new API calls --------------------- #
    ag.flush()
    with open(CACHE, "r", encoding="utf-8") as f:
        cache_n1 = len(json.load(f))
    new_calls = cache_n1 - cache_n0
    print(f"[cache] entries before={cache_n0} after={cache_n1} "
          f"new_api_calls={new_calls}", flush=True)
    assert new_calls == 0, f"expected 100% cache-hit, got {new_calls} new calls"

    out = dict(
        tag=TAG, config=CFG_PATH, seed=seed, hold_days=HOLD,
        txn_cost_one_way=0.001,
        question=("does the matched-selectivity L2 logistic direction model "
                  "(30-stock winner: pm-net 1.96 vs SC-EARL 1.44) survive at "
                  "500 stocks, or collapse like LLMOnly (+1.73 -> -0.02)?"),
        protocol=dict(
            stream="outputs/aaai_fullscale_pretest/streams/stream_pretest.npz "
                   "(READ-ONLY; pretest edges <= 2023-12-28; test 2023-12-29.."
                   "2025-12-31; hold=3; net 10bps; seed 2026)",
            features="aaai_pt_baselines.features: SC-EARL state features minus "
                     "the LLM column, plus |tanh(phi*5)| and sign(phi) -- same "
                     "information set as the fusion (pretest-edge structural "
                     "features + prices), no look-ahead",
            fit="expanding time-series inner CV over C in {1e-3..10} (AUC) on "
                "TRAIN rows only; refit on all train rows",
            selectivity="top-|score| matched to SC-EARL's traded count on the "
                        "same test stream (main: 25,578; per-fold: fold SC-EARL "
                        "traded count)",
            conventions="pm = eval_actions_vec -> perf_metrics_vec daily-"
                        "portfolio Sharpe (paper convention); per_dec = per-"
                        "decision Sharpe over traded decisions; both gross "
                        "(0bps) and net (10bps one-way)",
            walkforward="6 anchored yearly folds 2020..2025, PER-FOLD pretest "
                        "edges (aaai_fullscale_clean protocol, streams READ-"
                        "ONLY), logistic refit per fold on fold-train only"),
        sanity_main_split=sanity,
        matched_fraction_main=round(matched_frac, 6),
        matched_k_main=n_match,
        n_train_rows=int(trm.sum()), n_test_rows=int(tem.sum()),
        feature_names=FEATURE_NAMES,
        logistic_fit_main=info,
        main_split=rows,
        per_year=per_year,
        walkforward=dict(folds=wf_folds, summary=wf_summary,
                         reference=WF_REF),
        anchors_30stock=dict(
            source="outputs/aaai_pt_baselines/results.json, "
                   "outputs/aaai_pt_gatewf/gatewf.json",
            main_pm_net=dict(logistic_matched=1.9554, scearl=1.4364),
            gatewf_per_dec_net_mean=dict(logistic=1.2604, scearl_twin=0.123),
            gatewf_pm_net_mean=dict(logistic=3.3101, scearl=0.2361)),
        anchors_fullscale=dict(
            source="outputs/aaai_fullscale_pretest/results.json",
            scearl=0.9844, llmonly=-0.0152, graphonly=-1.8937,
            mdgnn=-3.0031, buyhold=1.7383),
        cache=dict(path=CACHE, entries_before=cache_n0,
                   entries_after=cache_n1, new_api_calls=new_calls),
        runtime_sec=round(time.time() - t_all, 1),
    )
    save_json(out, os.path.join(OUT, "results.json"))
    print(f"[done] total {out['runtime_sec']}s -> {OUT}/results.json", flush=True)


if __name__ == "__main__":
    main()
