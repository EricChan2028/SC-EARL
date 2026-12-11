#!/usr/bin/env python3
"""Diagnostics for tag pt_baselines (pretest spec): what does the
matched-selectivity L2 logistic actually trade? Coefficients, agreement with
graph direction, etype/hop composition, and overlap with SC-EARL's traded set.
Adapted from scripts/aaai_simplebaselines_diag.py; reads the CV-chosen C and
matched trade count from outputs/aaai_pt_baselines/results.json (run the main
script first). Writes outputs/aaai_pt_baselines/diagnostics.json.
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
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.utils import load_config, save_json, set_seed, time_splits
from aaai_pt_baselines import (CONFIG, FEATURE_NAMES, acts_matched, features,
                               private_cache, stream_arrays)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    with open("outputs/aaai_pt_baselines/results.json", encoding="utf-8") as fh:
        res = json.load(fh)
    C = float(res["hyperparams"]["logistic"]["C"])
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
    gp_tr, fwd_tr, _ = stream_arrays(tr)
    gp_te, fwd_te, _ = stream_arrays(te)
    ytr = (fwd_tr > 0).astype(int)

    logi = make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, penalty="l2", max_iter=2000))
    logi.fit(Xtr, ytr)
    score = logi.predict_proba(Xte)[:, 1] - 0.5
    coefs = dict(zip(FEATURE_NAMES, [round(float(c), 4)
                                     for c in logi.named_steps["logisticregression"].coef_[0]]))

    a_logi = acts_matched(score, n_match)
    pos_logi = np.where(a_logi == 1, 1.0, np.where(a_logi == 2, -1.0, 0.0))

    fuser = RobustFusionTrader(cfg).fit(tr)
    a_sce = fuser.act(te)
    pos_sce = np.where(a_sce == 1, 1.0, np.where(a_sce == 2, -1.0, 0.0))

    traded = pos_logi != 0
    gsign = np.sign(gp_te)
    # per-etype composition + direction vs graph
    comp = {}
    for i, it in enumerate(te.stream):
        if not traded[i]:
            continue
        et = it["etype"]
        c = comp.setdefault(et, {"n": 0, "long": 0, "with_graph": 0, "hit": 0})
        c["n"] += 1
        c["long"] += int(pos_logi[i] > 0)
        c["with_graph"] += int(pos_logi[i] == gsign[i])
        c["hit"] += int(pos_logi[i] * fwd_te[i] > 0)
    for et, c in comp.items():
        c["frac_with_graph"] = round(c["with_graph"] / c["n"], 3)
        c["hit_rate"] = round(c["hit"] / c["n"], 3)

    hops = np.array([it["hop"] for it in te.stream])
    both = traded & (pos_sce != 0)
    out = {
        "config": CONFIG,
        "logistic_C": C,
        "logistic_coefficients_standardized": coefs,
        "matched_traded": int(traded.sum()),
        "agree_with_sign_phi": float((pos_logi[traded] == gsign[traded]).mean()),
        "long_fraction": float((pos_logi[traded] > 0).mean()),
        "hop_distribution_traded": {int(h): int(((hops == h) & traded).sum())
                                    for h in np.unique(hops)},
        "etype_composition_traded": comp,
        "overlap_with_scearl_trades": int(both.sum()),
        "scearl_traded": int((pos_sce != 0).sum()),
        "direction_agreement_on_overlap": float((pos_logi[both] == pos_sce[both]).mean())
        if both.sum() else None,
    }
    save_json(out, "outputs/aaai_pt_baselines/diagnostics.json")
    print(json.dumps(out, indent=2))
    ag.flush()


if __name__ == "__main__":
    main()
