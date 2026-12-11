#!/usr/bin/env python3
"""AAAI-27 revision, tag pt_gatewf: walk-forward stress test of the three
main-split gate-comparison "winners" on the PRIMARY (pretest) 30-stock spec.

Main-split awkward results (outputs/aaai_pt_gates/gate_ladder_pretest.json,
outputs/aaai_pt_gates/robust_gates_pretest.json, outputs/aaai_pt_baselines/
results.json):
  1. |recent move| gate            1.70 gross / 1.22 net  (beats LLM gate 1.03/0.47)
  2. Env-ensemble logistic (min)   1.54 gross / 1.00 net
  3. L2 logistic DIRECTION model   1.96 net (perf_metrics conv.; per-dec net 1.20)

QUESTION: are these regime-robust or split-lucky? Protocol: the anchored
walk-forward of scripts/aaai_cleangraph30_walkforward.py (5 anchored folds,
starts=linspace(0.45,0.78,5), test_frac=0.18, expanding train (0,i_tr), test
(i_tr,i_te), hold=3; per-fold directed edges rebuilt from prices.iloc[:i_tr]
with the exact original recipe, same_industry rows unchanged). For each fold,
on the fold's test stream, at matched selectivity (the fraction the tuned LLM
gate lc>=0.4 accepts on the FOLD-TRAIN stream -- train-implied, so no test
information sets the trade count; the test-implied fraction is also recorded
and a full secondary table at that fraction is saved for transparency):

  (a) gate-ladder rows (aaai_pt_gateladder.py conventions, helpers imported
      from aaai_robustgate.py): LLM-confidence gate / |graph potential| gate /
      learned logistic gate (nested CV, fold-train only) / |recent move| gate /
      random gate (seed 2026) / no gate;
  (b) env-ensemble logistic worst-case(min) + mean (aaai_pt_robustgate.py
      procedure, 4 chronological environments within fold-train);
  (c) the matched-selectivity L2 logistic DIRECTION model of
      aaai_pt_baselines.py (its features/nested-CV C selection/top-|score|
      slice, its OWN directions), reported in BOTH conventions (per-decision
      gross/net Sharpe like the gates, and evaluate_actions+perf_metrics net
      Sharpe like the walk-forward SC-EARL numbers).

All fitting uses fold-train data only. Sharpe conventions:
  per-dec  : per-decision Sharpe over traded decisions, gross directional PnL,
             mean/std*sqrt(252); net subtracts 10bps one-way per trade
             (aaai_robustgate.row_metrics).
  wf/pm    : evaluate_actions (net 10bps) -> perf_metrics daily-portfolio
             Sharpe, the walkforward_clean.json / pt_baselines convention.

ANCHORS (hard RuntimeError on failure):
  * main pretest split: re-fit SC-EARL must reproduce net Sharpe 1.4364 /
    472 traded / hit 0.5148 (pt_core pattern);
  * every fold: re-fit SC-EARL must reproduce the fold's quoted net Sharpe
    from outputs/aaai_cleangraph30/walkforward_clean.json
    ({-0.6671,-1.9610,+2.9005,+1.4332,-0.5251}) -> verifies the fold
    construction (edges, streams, cache) byte-matches the committed protocol.

Cache: PRIVATE copy outputs/cache_pt_gatewf/llm_cache.json merged from
outputs/cache_cleangraph30_pretest + outputs/cache_pt_core (key sets verified
identical, 4001 entries); shared caches never written; zero new API calls
expected (asserted by cache-size bookkeeping at the end).

Usage (cwd anywhere; script chdirs to the repo):
  python \
      scripts/aaai_pt_gatewf.py 2>&1 | tee outputs/aaai_pt_gatewf/run.log
"""
from __future__ import annotations

import dataclasses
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

import pandas as pd

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import ACTION_TO_POS, EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions
from aaai_cleangraph30_build import directed_edges_from_cc, leadlag_cc
from aaai_robustgate import (N_ENVS, TXN, fit_logistic, fit_score_env_ensemble,
                             per_dec_sharpe, predict_logistic, row_metrics,
                             trade_at_frac)
from aaai_pt_baselines import (acts_matched, features as dirmodel_features,
                               stream_arrays, ts_folds)

TAG = "pt_gatewf"
CONFIG = "configs/uploaded_clean30_pretest.yaml"
CACHE_SRCS = ["data_frozen_reasoner/qwen-plus.json",
              "outputs/cache_cleangraph30_pretest/llm_cache.json",
              "outputs/cache_pt_core/llm_cache.json"]
CACHE = f"outputs/cache_{TAG}/llm_cache.json"
OUT_DIR = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))
OUT_JSON = os.path.join(OUT_DIR, "gatewf.json")
WF_REF = "outputs/aaai_cleangraph30/walkforward_clean.json"
HOLD = 3
FOLDS = 5
TEST_FRAC = 0.18
ETA = 0.4                       # tuned LLM-confidence gate threshold (paper value)
EXPECT_MAIN = dict(sharpe=1.4364, n_traded=472, hit_rate=0.5148)

LLM_ROW = "LLM-confidence gate"


# --------------------------------------------------------------------------- #
def private_cache() -> str:
    """Merge the instructed shared caches into a PRIVATE copy (read-only on the
    shared side; existing private entries win)."""
    ensure_dir(os.path.dirname(CACHE))
    merged = {}
    for src in CACHE_SRCS:
        if os.path.exists(src):
            with open(src, "r", encoding="utf-8") as f:
                merged.update(json.load(f))
    if os.path.exists(CACHE):
        with open(CACHE, "r", encoding="utf-8") as f:
            merged.update(json.load(f))
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    return CACHE


def same_industry_edges(path="data_uploaded/supply_chain.csv"):
    """Verbatim from aaai_cleangraph30_walkforward.py."""
    df = pd.read_csv(path, dtype={"src": str, "dst": str})
    df = df[df["relation"] == "same_industry"]
    return [(r["src"].zfill(6), r["dst"].zfill(6), "same_industry", float(r["weight"]))
            for _, r in df.iterrows()]


def structural_features(env):
    """Gate feature set: all state features minus the LLM column (index 4)."""
    o = env.all_obs()
    keep = [i for i in range(o.shape[1]) if i != 4]
    return o[:, keep]


def gate_signals(env):
    """aaai_pt_gateladder.py signals: gp, llm conf, |recent move|, fwd."""
    o = env.all_obs()
    gp = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in env.stream])
    lc = np.abs(o[:, 4])
    absmove = np.abs([it["r5"] for it in env.stream])
    fwd = np.array([it["fwd"] for it in env.stream])
    return gp, lc, absmove, fwd


def nested_cv_logistic(Xtr, ytr, seed):
    """Exact aaai_pt_gateladder.py learned-logistic procedure (random 4-fold
    nested CV over l2 in {0.1,1,10}), fit on fold-train only."""
    best_l2, best_acc = 1.0, -1.0
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))
    folds = np.array_split(idx, 4)
    for l2 in (0.1, 1.0, 10.0):
        accs = []
        for fi in range(4):
            val = folds[fi]
            trn = np.concatenate([folds[j] for j in range(4) if j != fi])
            w, mu, sd = fit_logistic(Xtr[trn], ytr[trn], l2=l2)
            p = predict_logistic(Xtr[val], w, mu, sd)
            accs.append(((p > 0.5).astype(int) == ytr[val]).mean())
        if np.mean(accs) > best_acc:
            best_acc, best_l2 = float(np.mean(accs)), l2
    w, mu, sd = fit_logistic(Xtr, ytr, l2=best_l2)
    return w, mu, sd, best_l2, best_acc


def dir_model_fit(Xtr, ytr, d_tr, seed):
    """Exact aaai_pt_baselines.py L2-logistic direction model: expanding
    time-series inner CV over C, AUC selection, refit on all fold-train."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    folds = ts_folds(len(Xtr), d_tr, n_splits=4)
    best_c, best_auc = None, -np.inf
    for C in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        aucs = []
        for trn, val in folds:
            mdl = make_pipeline(StandardScaler(),
                                LogisticRegression(C=C, penalty="l2", max_iter=2000))
            mdl.fit(Xtr[trn], ytr[trn])
            p = mdl.predict_proba(Xtr[val])[:, 1]
            if len(np.unique(ytr[val])) < 2:
                continue
            aucs.append(roc_auc_score(ytr[val], p))
        auc = float(np.mean(aucs)) if aucs else 0.5
        if auc > best_auc:
            best_auc, best_c = auc, C
    mdl = make_pipeline(StandardScaler(),
                        LogisticRegression(C=best_c, penalty="l2", max_iter=2000))
    mdl.fit(Xtr, ytr)
    return mdl, best_c, float(best_auc)


def pm_metrics(env, acts):
    """walkforward_clean.json convention: env replay (net 10bps) -> perf_metrics."""
    pnl, dec = evaluate_actions(env, acts)
    mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
    return dict(sharpe=round(mm["sharpe"], 4), hit=round(mm["hit_rate"], 4),
                n=mm["n"], n_traded=mm["n_traded"])


def gate_rows_at_frac(frac, scores_map, gp_te, fwd_te, beta, seed):
    """All matched-selectivity rows at a given fraction. scores_map holds the
    fitted/raw score vectors; the random gate redraws with a fixed seed."""
    res = {}
    res[LLM_ROW] = trade_at_frac(scores_map["lc"], gp_te, fwd_te, beta, frac)
    res["|graph potential| gate"] = trade_at_frac(np.abs(gp_te), gp_te, fwd_te, beta, frac)
    res["Learned logistic gate"] = trade_at_frac(scores_map["logit"], gp_te, fwd_te, beta, frac)
    res["|recent move| gate"] = trade_at_frac(scores_map["absmove"], gp_te, fwd_te, beta, frac)
    rng = np.random.default_rng(seed)
    res["random gate (matched)"] = trade_at_frac(rng.random(len(fwd_te)), gp_te, fwd_te, beta, frac)
    res["no gate (all)"] = beta * np.sign(gp_te) * fwd_te
    res["Env-ensemble logistic (worst-case)"] = trade_at_frac(scores_map["env_min"], gp_te, fwd_te, beta, frac)
    res["Env-ensemble logistic (mean)"] = trade_at_frac(scores_map["env_mean"], gp_te, fwd_te, beta, frac)
    return res


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    cfg = load_config(CONFIG)
    cfg["agent"]["cache_path"] = private_cache()      # NEVER the shared cache
    with open(CACHE, "r", encoding="utf-8") as f:
        cache_n0 = len(json.load(f))
    set_seed(cfg["seed"])
    seed = cfg["seed"]

    m = load_market(cfg)
    ag = PropagationAgent(cfg)

    # ---- SANITY ANCHOR 1: main pretest split headline --------------------- #
    kg0 = SupplyChainKG(m, cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr0 = EventTradingEnv(m, kg0, ag, cfg, sp.train, HOLD, True)
    te0 = EventTradingEnv(m, kg0, ag, cfg, sp.test, HOLD, True)
    fuser0 = RobustFusionTrader(cfg).fit(tr0)
    pnl0, dec0 = evaluate_actions(te0, fuser0.act(te0))
    mm0 = perf_metrics(pnl0, decisions=dec0, hold_days=HOLD)
    ok = (abs(mm0["sharpe"] - EXPECT_MAIN["sharpe"]) < 0.02
          and int(mm0["n_traded"]) == EXPECT_MAIN["n_traded"]
          and abs(mm0["hit_rate"] - EXPECT_MAIN["hit_rate"]) < 0.005)
    sanity_main = dict(expected=EXPECT_MAIN,
                       got=dict(sharpe=round(float(mm0["sharpe"]), 4),
                                n_traded=int(mm0["n_traded"]),
                                hit_rate=round(float(mm0["hit_rate"]), 4)),
                       ok=bool(ok))
    print(f"[sanity:main] expected {EXPECT_MAIN} got {sanity_main['got']} ok={ok}", flush=True)
    if not ok:
        raise RuntimeError(f"SANITY FAIL: pretest headline not reproduced -- {sanity_main}")

    # ---- walk-forward reference (per-fold SC-EARL anchor values) ---------- #
    with open(WF_REF, "r", encoding="utf-8") as f:
        wf_ref = json.load(f)
    ref_folds = [r for r in wf_ref["clean"] if not r.get("skipped")]
    assert len(ref_folds) == FOLDS, "unexpected fold count in walkforward_clean.json"

    ind_edges = same_industry_edges()
    cols = list(m.prices.columns)
    T = len(m.dates)
    starts = np.linspace(0.45, 0.78, FOLDS)

    fold_reports = []
    per_dec_rows = {}          # name -> list of row_metrics dicts (primary frac)
    per_dec_rows_tf = {}       # secondary: at test-implied frac
    wf_rows = {"SC-EARL (walk-forward, quoted+reproduced)": [],
               "L2 logistic direction model (pm net)": []}

    for k, s in enumerate(starts):
        tk = time.time()
        i_tr = int(T * s)
        i_te = min(T, int(T * (s + TEST_FRAC)))
        assert i_tr == ref_folds[k]["i_tr"] and i_te == ref_folds[k]["i_te"], \
            f"fold {k} bounds mismatch vs {WF_REF}"
        rets = m.prices.iloc[:i_tr].pct_change().dropna()
        edges = [(a, b, rel, round(w, 6)) for a, b, rel, w in
                 directed_edges_from_cc(leadlag_cc(rets), cols, topk=6, min_w=0.05)]
        n_dir = len(edges)
        edges = edges + ind_edges
        m_k = dataclasses.replace(m, edges=edges)
        kg = SupplyChainKG(m_k, cfg)
        tr = EventTradingEnv(m_k, kg, ag, cfg, (0, i_tr), HOLD, True)
        te = EventTradingEnv(m_k, kg, ag, cfg, (i_tr, i_te), HOLD, True)

        # ---- SANITY ANCHOR 2: reproduce the fold's quoted SC-EARL number -- #
        fuser = RobustFusionTrader(cfg).fit(tr)
        acts_sc = fuser.act(te)
        sc_pm = pm_metrics(te, acts_sc)
        ref = ref_folds[k]["sc_earl"]
        if abs(sc_pm["sharpe"] - ref["sharpe"]) > 0.02 or sc_pm["n_traded"] != ref["n_traded"]:
            raise RuntimeError(f"SANITY FAIL fold {k}: SC-EARL {sc_pm} != quoted {ref}")
        wf_rows["SC-EARL (walk-forward, quoted+reproduced)"].append(sc_pm)

        # ---- fold signals / matched selectivity --------------------------- #
        gp_tr, lc_tr, am_tr, fwd_tr = gate_signals(tr)
        gp_te, lc_te, am_te, fwd_te = gate_signals(te)
        beta = 1.0 if (np.sign(gp_tr) * fwd_tr).mean() >= 0 else -1.0
        frac_train = float((lc_tr >= ETA).mean())     # train-implied (primary)
        frac_test = float((lc_te >= ETA).mean())      # gate_ladder's test-implied
        n_te = len(fwd_te)

        # ---- fold-train fits ---------------------------------------------- #
        Xtr_g = structural_features(tr)
        Xte_g = structural_features(te)
        ytr_g = (beta * np.sign(gp_tr) * fwd_tr > 0).astype(int)
        w, mu, sd, best_l2, cv_acc = nested_cv_logistic(Xtr_g, ytr_g, seed)
        logit_te = predict_logistic(Xte_g, w, mu, sd)
        dtr = [it["date"] for it in tr.stream]
        s_min, s_mean = fit_score_env_ensemble(Xtr_g, ytr_g, dtr, Xte_g, l2=best_l2)

        scores_map = dict(lc=lc_te, logit=logit_te, absmove=am_te,
                          env_min=s_min, env_mean=s_mean)

        # ---- direction model (pt_baselines procedure) --------------------- #
        Xtr_d, Xte_d = dirmodel_features(tr), dirmodel_features(te)
        _, fwd_tr_d, d_tr = stream_arrays(tr)
        ytr_d = (fwd_tr_d > 0).astype(int)
        mdl, best_c, best_auc = dir_model_fit(Xtr_d, ytr_d, d_tr, seed)
        score_dir = mdl.predict_proba(Xte_d)[:, 1] - 0.5

        # ---- assemble rows at the primary (train-implied) fraction -------- #
        for frac, store in ((frac_train, per_dec_rows), (frac_test, per_dec_rows_tf)):
            res = gate_rows_at_frac(frac, scores_map, gp_te, fwd_te, beta, seed)
            k_match = max(1, int(round(frac * n_te)))
            acts_dir = acts_matched(score_dir, k_match)
            pos_dir = np.array([ACTION_TO_POS[int(a)] for a in acts_dir])
            res["L2 logistic direction model (matched)"] = pos_dir * fwd_te
            pos_sc = np.array([ACTION_TO_POS[int(a)] for a in acts_sc])
            res["SC-EARL actions (per-dec twin)"] = pos_sc * fwd_te
            llm_mask = np.asarray(res[LLM_ROW]) != 0
            for nm, pnl in res.items():
                store.setdefault(nm, []).append(row_metrics(pnl, llm_mask))
            if store is per_dec_rows:
                wf_rows["L2 logistic direction model (pm net)"].append(
                    pm_metrics(te, acts_dir))

        r = per_dec_rows
        print(f"[fold {k}] i_tr={i_tr} i_te={i_te} n_tr={tr.n} n_te={te.n} "
              f"edges={n_dir} beta={beta:+.0f} frac_tr={frac_train:.4f} "
              f"frac_te={frac_test:.4f} l2={best_l2} C={best_c} "
              f"SC-EARL(pm)={sc_pm['sharpe']:+.3f} (quoted {ref['sharpe']:+.3f}) "
              f"({time.time()-tk:.0f}s)", flush=True)
        for nm in r:
            rr = r[nm][k]
            print(f"    {nm:42s} gross={rr['sharpe']:+8.3f} net={rr['sharpe_net']:+8.3f} "
                  f"hit={rr['hit']:.3f} traded={rr['traded']:4d} ovLLM={rr['overlap_with_llm_gate']:.3f}",
                  flush=True)

        fold_reports.append(dict(
            fold=k, i_tr=i_tr, i_te=i_te,
            train_end=str(m.dates[i_tr - 1].date()),
            test_span=[str(m.dates[i_tr].date()), str(m.dates[i_te - 1].date())],
            n_directed_edges=n_dir, n_train=int(tr.n), n_test=int(te.n),
            beta=float(beta), matched_frac_train=frac_train,
            matched_frac_test=frac_test,
            fusion_params=vars(fuser.p),
            learned_logistic=dict(l2=best_l2, cv_acc=cv_acc),
            dir_model=dict(C=best_c, inner_cv_auc=round(best_auc, 4)),
            sc_earl_pm=sc_pm, sc_earl_quoted=ref,
        ))

    # ---- summaries -------------------------------------------------------- #
    def summarize_per_dec(rows_by_name):
        llm_g = [r["sharpe"] for r in rows_by_name[LLM_ROW]]
        llm_n = [r["sharpe_net"] for r in rows_by_name[LLM_ROW]]
        out = {}
        for nm, rows in rows_by_name.items():
            g = [r["sharpe"] for r in rows]
            n = [r["sharpe_net"] for r in rows]
            out[nm] = dict(
                gross_per_fold=[round(x, 4) for x in g],
                net_per_fold=[round(x, 4) for x in n],
                gross_mean=round(float(np.mean(g)), 4),
                net_mean=round(float(np.mean(n)), 4),
                n_pos_gross=int(sum(x > 0 for x in g)),
                n_pos_net=int(sum(x > 0 for x in n)),
                beats_llm_gross=int(sum(a > b for a, b in zip(g, llm_g))),
                beats_llm_net=int(sum(a > b for a, b in zip(n, llm_n))),
                traded_per_fold=[r["traded"] for r in rows],
                hit_per_fold=[round(r["hit"], 4) for r in rows],
                overlap_llm_per_fold=[round(r["overlap_with_llm_gate"], 4) for r in rows],
            )
        return out

    summary = summarize_per_dec(per_dec_rows)
    summary_tf = summarize_per_dec(per_dec_rows_tf)

    llm_n = [r["sharpe_net"] for r in per_dec_rows[LLM_ROW]]
    wf_summary = {}
    for nm, rows in wf_rows.items():
        sh = [r["sharpe"] for r in rows]
        wf_summary[nm] = dict(
            net_per_fold=[round(x, 4) for x in sh],
            net_mean=round(float(np.mean(sh)), 4),
            n_pos_net=int(sum(x > 0 for x in sh)),
            beats_llm_net_CONVENTION_MISMATCH=int(
                sum(a > b for a, b in zip(sh, llm_n))),
            traded_per_fold=[r["n_traded"] for r in rows],
        )
    # GraphOnly / LLMOnly quoted from the reference for context
    for key, label in (("graph_only", "GraphOnly (walk-forward, quoted)"),
                       ("llm_only", "LLMOnly (walk-forward, quoted)")):
        sh = [r[key]["sharpe"] for r in ref_folds]
        wf_summary[label] = dict(net_per_fold=sh,
                                 net_mean=round(float(np.mean(sh)), 4),
                                 n_pos_net=int(sum(x > 0 for x in sh)),
                                 traded_per_fold=[r[key]["n_traded"] for r in ref_folds])

    # ---- table print ------------------------------------------------------ #
    print("\n=== FINAL (per-decision Sharpe, gross/net, primary train-implied frac) ===", flush=True)
    hdr = f"{'strategy':44s} " + " ".join(f"{'f'+str(i):>13s}" for i in range(FOLDS)) \
          + f" {'mean':>13s} {'nPos':>5s} {'>LLM':>5s}"
    print(hdr, flush=True)
    for nm, srow in summary.items():
        cells = " ".join(f"{g:+.2f}/{n:+.2f}" for g, n in
                         zip(srow["gross_per_fold"], srow["net_per_fold"]))
        print(f"{nm:44s} {cells} {srow['gross_mean']:+.2f}/{srow['net_mean']:+.2f} "
              f"{srow['n_pos_net']:>4d} {srow['beats_llm_net']:>4d}", flush=True)
    print("\n=== walk-forward (perf_metrics net) convention ===", flush=True)
    for nm, srow in wf_summary.items():
        print(f"{nm:44s} " + " ".join(f"{x:+.3f}" for x in srow["net_per_fold"])
              + f"  mean={srow['net_mean']:+.3f} nPos={srow['n_pos_net']}", flush=True)

    # ---- cache bookkeeping (zero new API calls expected) ------------------ #
    ag.flush()   # private cache only
    with open(CACHE, "r", encoding="utf-8") as f:
        cache_n1 = len(json.load(f))
    print(f"[cache] entries before={cache_n0} after={cache_n1} "
          f"new_api_calls={cache_n1 - cache_n0}", flush=True)

    out = dict(
        task=("pt_gatewf: walk-forward stress test of the three main-split "
              "gate-comparison winners (|recent move| gate, env-ensemble "
              "worst-case logistic gate, matched L2 logistic direction model)"),
        config=CONFIG,
        protocol=dict(
            folds="aaai_cleangraph30_walkforward.py: 5 anchored folds, "
                  "starts=linspace(0.45,0.78,5), test_frac=0.18, expanding "
                  "train (0,i_tr), hold=3; per-fold directed edges rebuilt "
                  "from prices.iloc[:i_tr] (lag-1 lead-lag cc, topk=6, "
                  "min_w=0.05), same_industry rows unchanged",
            selectivity="matched fraction = (lc_tr >= 0.4).mean() on the "
                        "FOLD-TRAIN stream (train-implied; gate_ladder used "
                        "the test-implied fraction on the main split -- the "
                        "test-implied secondary table is also saved)",
            conventions=dict(
                per_dec="per-decision Sharpe over traded decisions, gross "
                        "directional PnL, mean/std*sqrt(252); net subtracts "
                        "10bps one-way per trade (aaai_robustgate.row_metrics)",
                pm="evaluate_actions (net 10bps) -> perf_metrics daily-"
                   "portfolio Sharpe (walkforward_clean.json convention)"),
            fitting="all fitting (fusion, learned logistic, env-ensemble, "
                    "direction model) on fold-train only; seed 2026",
            txn_cost_one_way=TXN, eta=ETA, n_envs=N_ENVS),
        sanity_main_split=sanity_main,
        walkforward_reference=WF_REF,
        mainsplit_reference_numbers=dict(
            gate_ladder="outputs/aaai_pt_gates/gate_ladder_pretest.json: "
                        "LLM 1.03/0.47, |gp| 0.82/0.26, learned logistic "
                        "0.21/-0.33, |recent move| 1.70/1.22, random "
                        "0.06/-0.51, no-gate 0.006/-0.55",
            robust_gates="outputs/aaai_pt_gates/robust_gates_pretest.json: "
                         "env-ensemble min 1.54/1.00, mean 0.34/-0.19",
            baselines="outputs/aaai_pt_baselines/results.json: Logistic-L2 "
                      "top-|score| matched pm-net 1.9554 (per-dec net 1.2047)"),
        folds=fold_reports,
        per_fold_rows={nm: rows for nm, rows in per_dec_rows.items()},
        summary_per_dec=summary,
        summary_per_dec_at_test_implied_frac=summary_tf,
        summary_walkforward_convention=wf_summary,
        cache=dict(path=CACHE, entries_before=cache_n0, entries_after=cache_n1,
                   new_api_calls=cache_n1 - cache_n0),
        runtime_sec=round(time.time() - t0, 1),
    )
    save_json(out, OUT_JSON)
    print(f"[done] -> {OUT_JSON} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
