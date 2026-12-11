#!/usr/bin/env python3
"""Walk-forward evaluation (reviewer W1): multiple anchored train->test windows
over the available sample, reporting the DISTRIBUTION of out-of-sample
per-decision Sharpe for SC-EARL vs GraphOnly across folds. With ~2 years of data
this yields several overlapping regime sub-periods; it is a partial response to
the single-split critique, honestly scoped by the data on hand.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scearl.agent import PropagationAgent
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.policy import baseline_graph_only
from scearl.utils import ensure_dir, load_config, save_json, set_seed
from run_experiment import evaluate_actions
from scearl.backtest import perf_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/uploaded.yaml")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config); set_seed(cfg["seed"]); hold = 3
    m = load_market(cfg); kg = SupplyChainKG(m, cfg); ag = PropagationAgent(cfg)
    T = len(m.dates)
    # anchored walk-forward: expanding train, rolling test blocks
    test_frac = 0.18
    starts = np.linspace(0.45, 0.78, args.folds)
    rows = {"SC-EARL": [], "GraphOnly": []}
    for k, s in enumerate(starts):
        i_tr = int(T * s)
        i_te = min(T, int(T * (s + test_frac)))
        tr = EventTradingEnv(m, kg, ag, cfg, (0, i_tr), hold, True)
        te = EventTradingEnv(m, kg, ag, cfg, (i_tr, i_te), hold, True)
        if getattr(ag, "provider", "mock") == "mock":
            ag.calibrate(tr.stream); ag._cache = {}
        if tr.n < 50 or te.n < 30:
            continue
        fuser = RobustFusionTrader(cfg).fit(tr)
        pnl_s, dec_s = evaluate_actions(te, fuser.act(te))
        pnl_g, dec_g = evaluate_actions(te, baseline_graph_only(te))
        ss = perf_metrics(pnl_s, decisions=dec_s, hold_days=hold)["sharpe"]
        sg = perf_metrics(pnl_g, decisions=dec_g, hold_days=hold)["sharpe"]
        rows["SC-EARL"].append(ss); rows["GraphOnly"].append(sg)
        print(f"fold {k}: train[0,{i_tr}] test[{i_tr},{i_te}]  SC-EARL Sharpe={ss:.3f}  GraphOnly={sg:.3f}")

    for nm, v in rows.items():
        v = np.array(v)
        if len(v):
            print(f"{nm:10s} mean={v.mean():.3f} std={v.std():.3f} min={v.min():.3f} max={v.max():.3f} wins>graph={'-'}")
    # win rate of SC-EARL over GraphOnly across folds
    a = np.array(rows["SC-EARL"]); b = np.array(rows["GraphOnly"])
    n = min(len(a), len(b))
    if n:
        print(f"SC-EARL beats GraphOnly in {int((a[:n] > b[:n]).sum())}/{n} folds; "
              f"mean gap={float((a[:n]-b[:n]).mean()):.3f}")
    od = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], "walkforward"))
    save_json({k: list(map(float, v)) for k, v in rows.items()}, os.path.join(od, "walkforward.json"))
    ag.flush()
    print(f"[done] -> {od}/walkforward.json")


if __name__ == "__main__":
    main()
