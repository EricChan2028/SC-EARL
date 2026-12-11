#!/usr/bin/env python3
"""AAAI-27 cleangraph30 step 5: walk-forward with PER-FOLD point-in-time graphs.

Same anchored walk-forward protocol as scripts/walkforward.py (5 folds,
starts = linspace(0.45, 0.78, 5), test_frac = 0.18, expanding train (0, i_tr),
test (i_tr, i_te), hold=3, RobustFusionTrader fit on the fold's train stream),
with ONE change per the graph-leakage fix:

  CLEAN arm  : for EACH fold, the directed supplies_to/buys_from edges are
               rebuilt with the exact original recipe (lag-1 lead-lag cc on
               pct_change().dropna() returns, topk=6, min weight 0.05,
               weight=|cc| rounded to 6 dp) using ONLY prices up to the fold's
               train end (prices.iloc[:i_tr]). same_industry rows unchanged.
  ORIG arm   : the original full-sample supply_chain.csv graph (leaky), same
               folds, for side-by-side comparison.

Reports per-fold Sharpe (net of 10bps, perf_metrics convention as
walkforward.py) for SC-EARL / GraphOnly / LLMOnly in both arms.

Output: outputs/aaai_cleangraph30/walkforward_clean.json
Run from sckg_trade/ with DASHSCOPE_API_KEY exported:
    python scripts/aaai_cleangraph30_walkforward.py
"""
from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pandas as pd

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
from scearl.policy import baseline_graph_only, baseline_llm_only
from scearl.utils import load_config, save_json, set_seed
from run_experiment import evaluate_actions
from aaai_cleangraph30_build import leadlag_cc, directed_edges_from_cc

CFG_CLEAN = "configs/uploaded_clean30.yaml"
CFG_ORIG = "configs/cleangraph30_orig.yaml"
OUT = "outputs/aaai_cleangraph30/walkforward_clean.json"
HOLD = 3
FOLDS = 5
TEST_FRAC = 0.18


def same_industry_edges(path="data_uploaded/supply_chain.csv"):
    df = pd.read_csv(path, dtype={"src": str, "dst": str})
    df = df[df["relation"] == "same_industry"]
    return [(r["src"].zfill(6), r["dst"].zfill(6), "same_industry", float(r["weight"]))
            for _, r in df.iterrows()]


def fold_metrics(pnl, dec):
    m = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
    return dict(sharpe=round(m["sharpe"], 4), hit=round(m["hit_rate"], 4),
                n=m["n"], n_traded=m["n_traded"])


def run_arm(cfg, m, edges_for_fold, ag, label):
    """edges_for_fold: callable i_tr -> edge list for that fold's graph."""
    T = len(m.dates)
    starts = np.linspace(0.45, 0.78, FOLDS)
    rows = []
    for k, s in enumerate(starts):
        i_tr = int(T * s)
        i_te = min(T, int(T * (s + TEST_FRAC)))
        edges = edges_for_fold(i_tr)
        m_k = dataclasses.replace(m, edges=edges)
        kg = SupplyChainKG(m_k, cfg)
        tr = EventTradingEnv(m_k, kg, ag, cfg, (0, i_tr), HOLD, True)
        te = EventTradingEnv(m_k, kg, ag, cfg, (i_tr, i_te), HOLD, True)
        if getattr(ag, "provider", "mock") == "mock":
            ag.calibrate(tr.stream); ag._cache = {}
        if tr.n < 50 or te.n < 30:
            rows.append(dict(fold=k, skipped=True))
            continue
        fuser = RobustFusionTrader(cfg).fit(tr)
        pnl, dec = evaluate_actions(te, fuser.act(te))
        r = dict(fold=k, i_tr=i_tr, i_te=i_te,
                 train_end=str(m.dates[i_tr - 1].date()),
                 test_span=[str(m.dates[i_tr].date()), str(m.dates[i_te - 1].date())],
                 n_directed_edges=sum(1 for e in edges if e[2] != "same_industry"),
                 sc_earl=fold_metrics(pnl, dec))
        pnl, dec = evaluate_actions(te, baseline_graph_only(te))
        r["graph_only"] = fold_metrics(pnl, dec)
        pnl, dec = evaluate_actions(te, baseline_llm_only(te))
        r["llm_only"] = fold_metrics(pnl, dec)
        rows.append(r)
        print(f"[{label} fold {k}] train_end={r['train_end']} "
              f"SC-EARL={r['sc_earl']['sharpe']:.3f} Graph={r['graph_only']['sharpe']:.3f} "
              f"LLM={r['llm_only']['sharpe']:.3f} edges={r['n_directed_edges']}", flush=True)
    return rows


def summarize(rows):
    ok = [r for r in rows if not r.get("skipped")]
    s = np.array([r["sc_earl"]["sharpe"] for r in ok])
    g = np.array([r["graph_only"]["sharpe"] for r in ok])
    l = np.array([r["llm_only"]["sharpe"] for r in ok])
    return dict(
        n_folds=len(ok),
        scearl_mean=round(float(s.mean()), 4), graph_mean=round(float(g.mean()), 4),
        llm_mean=round(float(l.mean()), 4),
        scearl_beats_graph=f"{int((s > g).sum())}/{len(ok)}",
        scearl_beats_llm=f"{int((s > l).sum())}/{len(ok)}",
        mean_gap_vs_graph=round(float((s - g).mean()), 4),
    )


def main():
    out = {"protocol": "walkforward.py protocol: 5 anchored folds, "
                       "starts=linspace(0.45,0.78,5), test_frac=0.18, hold=3, "
                       "RobustFusionTrader refit per fold, net 10bps",
           "clean_recipe": "per-fold directed edges rebuilt from prices.iloc[:i_tr] "
                           "(pct_change().dropna(), lag-1 cc, topk=6, min_w=0.05)"}

    # ---- CLEAN arm: per-fold point-in-time graphs ------------------------- #
    cfg_c = load_config(CFG_CLEAN)
    set_seed(cfg_c["seed"])
    m_c = load_market(cfg_c)
    ag = PropagationAgent(cfg_c)
    ind_edges = same_industry_edges()
    cols = list(m_c.prices.columns)

    def clean_edges(i_tr):
        rets = m_c.prices.iloc[:i_tr].pct_change().dropna()
        cc = leadlag_cc(rets)
        d = [(a, b, rel, round(w, 6))
             for a, b, rel, w in directed_edges_from_cc(cc, cols, topk=6, min_w=0.05)]
        return d + ind_edges

    out["clean"] = run_arm(cfg_c, m_c, clean_edges, ag, "clean")
    out["clean_summary"] = summarize(out["clean"])

    # ---- ORIG arm: static full-sample graph (leaky), same folds ----------- #
    cfg_o = load_config(CFG_ORIG)
    set_seed(cfg_o["seed"])
    m_o = load_market(cfg_o)
    orig_edges = list(m_o.edges)
    out["orig"] = run_arm(cfg_o, m_o, lambda i_tr: orig_edges, ag, "orig")
    out["orig_summary"] = summarize(out["orig"])

    ag.flush()
    save_json(out, OUT)
    print("[clean summary]", out["clean_summary"])
    print("[orig  summary]", out["orig_summary"])
    print(f"[done] -> {OUT}")


if __name__ == "__main__":
    main()
