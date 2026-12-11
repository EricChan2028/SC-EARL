#!/usr/bin/env python3
"""Sensitivity check for tag pt_baselines (pretest spec): is the
matched-selectivity logistic result delicate to the L2 strength C or to the
matched trade count k? Adapted from scripts/aaai_simplebaselines_sens.py;
reads the CV-chosen C and matched count from outputs/aaai_pt_baselines/
results.json (run the main script first).
Writes outputs/aaai_pt_baselines/sensitivity.json.
"""
from __future__ import annotations

import json
import os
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
from scearl.kg import SupplyChainKG
from scearl.utils import load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions
from aaai_pt_baselines import (CONFIG, acts_matched, features, private_cache,
                               stream_arrays)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    with open("outputs/aaai_pt_baselines/results.json", encoding="utf-8") as fh:
        res = json.load(fh)
    C_star = float(res["hyperparams"]["logistic"]["C"])
    n_match = int(res["matched_trade_count"])

    cfg = private_cache(load_config(CONFIG))
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, 3, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, 3, True)

    Xtr, Xte = features(tr), features(te)
    _, fwd_tr, _ = stream_arrays(tr)
    ytr = (fwd_tr > 0).astype(int)

    def net_sharpe(actions):
        pnl, dec = evaluate_actions(te, actions)
        mm = perf_metrics(pnl, decisions=dec, hold_days=3)
        return round(mm["sharpe"], 2), round(mm["hit_rate"], 3), int(mm["n_traded"])

    out = {"config": CONFIG, "chosen_C": C_star, "matched_k": n_match,
           f"by_C_at_k{n_match}": {}, f"by_k_at_C{C_star:g}": {}}
    for C in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        mdl = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, penalty="l2", max_iter=2000))
        mdl.fit(Xtr, ytr)
        score = mdl.predict_proba(Xte)[:, 1] - 0.5
        s, h, n = net_sharpe(acts_matched(score, n_match))
        out[f"by_C_at_k{n_match}"][str(C)] = {"net_sharpe": s, "hit": h, "traded": n}

    mdl = make_pipeline(StandardScaler(),
                        LogisticRegression(C=C_star, penalty="l2", max_iter=2000))
    mdl.fit(Xtr, ytr)
    score = mdl.predict_proba(Xte)[:, 1] - 0.5
    for k in (200, 300, n_match, 600, 900):
        s, h, n = net_sharpe(acts_matched(score, k))
        out[f"by_k_at_C{C_star:g}"][str(k)] = {"net_sharpe": s, "hit": h, "traded": n}

    save_json(out, "outputs/aaai_pt_baselines/sensitivity.json")
    print(json.dumps(out, indent=2))
    ag.flush()


if __name__ == "__main__":
    main()
