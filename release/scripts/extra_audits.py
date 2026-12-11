#!/usr/bin/env python3
"""Reviewer tasks G (calibration), H (long/short + friction), I (horizon sweep)."""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scearl.agent import PropagationAgent
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader, _extract
from scearl.kg import SupplyChainKG
from scearl.backtest import perf_metrics
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

OK = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]


def build(cfg, hold):
    set_seed(cfg["seed"])
    m = load_market(cfg); kg = SupplyChainKG(m, cfg); ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, hold, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, hold, True)
    return m, kg, ag, tr, te


def task_G_calibration(cfg, out):
    """Reliability diagram + ECE: does LLM confidence predict correctness of the
    LLM's own directional call?"""
    m, kg, ag, tr, te = build(cfg, 3)
    o = te.all_obs()
    conf = np.abs(o[:, 4]); ldir = np.sign(o[:, 4])
    fwd = np.array([it["fwd"] for it in te.stream])
    mask = ldir != 0
    conf, ldir, fwd = conf[mask], ldir[mask], fwd[mask]
    correct = (ldir == np.sign(fwd)).astype(float)
    bins = np.linspace(0, 1, 6)
    xs, accs, ns = [], [], []
    ece = 0.0
    for i in range(len(bins) - 1):
        b = (conf >= bins[i]) & (conf < bins[i + 1] + (1e-9 if i == len(bins) - 2 else 0))
        if b.sum() == 0:
            continue
        acc = correct[b].mean(); cf = conf[b].mean()
        xs.append(cf); accs.append(acc); ns.append(int(b.sum()))
        ece += b.mean() * abs(acc - cf)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect calibration")
    ax.plot(xs, accs, "-o", color=OK[0], lw=1.8, label="LLM confidence")
    ax.set_xlabel("LLM reported confidence"); ax.set_ylabel("Empirical correctness")
    ax.set_title(f"Reliability diagram (ECE={ece:.3f})"); ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(f"{out}/fig_calibration.pdf"); fig.savefig(f"{out}/fig_calibration.png", dpi=150); plt.close(fig)
    save_json({"ece": float(ece), "bins": list(zip(xs, accs, ns))}, f"{out}/calibration.json")
    print(f"[G] ECE={ece:.3f}; reliability diagram saved")
    return ece


def task_H_longshort(cfg, out):
    """Long-only / short-only / both, and a higher-friction stress."""
    rows = {}
    for hold in [3]:
        for cost, tag in [(0.001, "10bps"), (0.003, "30bps")]:
            c = load_config(args.config); c["seed"] = cfg["seed"]; c["rl"]["txn_cost"] = cost
            m, kg, ag, tr, te = build(c, hold)
            fu = RobustFusionTrader(c).fit(tr)
            acts = fu.act(te)
            for leg in ["both", "long", "short"]:
                a = acts.copy()
                if leg == "long":
                    a = np.where(a == 1, 1, 0)
                elif leg == "short":
                    a = np.where(a == 2, 2, 0)
                pnl, dec = evaluate_actions(te, a)
                mm = perf_metrics(pnl, decisions=dec, hold_days=hold)
                rows[f"{leg}_{tag}"] = dict(sharpe=mm["sharpe"], ann=mm["ann_return"],
                                            hit=mm["hit_rate"], traded=mm.get("n_traded", mm["n"]))
    print("[H] leg/friction results:")
    for k, v in rows.items():
        print(f"   {k:14s} Sharpe={v['sharpe']:7.3f} AnnRet={v['ann']*100:7.2f}% traded={v['traded']}")
    save_json(rows, f"{out}/longshort_friction.json")
    return rows


def task_I_horizon(cfg, out):
    """Holding horizon sweep H in {1..5}; also LLM-direction stability per H."""
    rows = {}
    for hold in [1, 2, 3, 4, 5]:
        c = load_config(args.config); c["seed"] = cfg["seed"]
        m, kg, ag, tr, te = build(c, hold)
        fu = RobustFusionTrader(c).fit(tr)
        pnl, dec = evaluate_actions(te, fu.act(te)); mm = perf_metrics(pnl, decisions=dec, hold_days=hold)
        # LLM-direction accuracy on traded (non-abstain) decisions at this horizon
        o = te.all_obs(); ld = np.sign(o[:, 4]); fwd = np.array([it["fwd"] for it in te.stream])
        md = ld != 0
        llm_acc = float((ld[md] == np.sign(fwd[md])).mean()) if md.any() else 0.0
        rows[f"H={hold}"] = dict(sharpe=mm["sharpe"], ann=mm["ann_return"], traded=mm.get("n_traded", mm["n"]),
                                 llm_dir_acc=llm_acc)
    print("[I] horizon sweep:")
    for k, v in rows.items():
        print(f"   {k}: SC-EARL Sharpe={v['sharpe']:7.3f}  LLM-dir acc(traded)={v['llm_dir_acc']:.3f}")
    save_json(rows, f"{out}/horizon_sweep.json")
    # figure
    Hs = [1, 2, 3, 4, 5]; sh = [rows[f"H={h}"]["sharpe"] for h in Hs]; la = [rows[f"H={h}"]["llm_dir_acc"] for h in Hs]
    fig, ax = plt.subplots(figsize=(4.4, 3.4)); ax2 = ax.twinx()
    ax.plot(Hs, sh, "-o", color=OK[0], lw=1.8, label="SC-EARL Sharpe")
    ax2.plot(Hs, la, "-s", color=OK[1], lw=1.5, label="LLM-dir acc (traded)")
    ax2.axhline(0.5, color="grey", ls="--", lw=.8)
    ax.set_xlabel("Holding horizon $H$ (days)"); ax.set_ylabel("Sharpe", color=OK[0])
    ax2.set_ylabel("LLM-direction accuracy", color=OK[1]); ax.set_title("Horizon sensitivity"); ax2.grid(False)
    fig.tight_layout(); fig.savefig(f"{out}/fig_horizon.pdf"); fig.savefig(f"{out}/fig_horizon.png", dpi=150); plt.close(fig)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/uploaded.yaml")
    args = ap.parse_args(); cfg = load_config(args.config)
    out = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], "audits"))
    fig_out = ensure_dir("paper/figures")
    # write figures into paper/figures too
    task_G_calibration(cfg, fig_out)
    task_H_longshort(cfg, out)
    task_I_horizon(cfg, fig_out)
    # copy json summaries
    import shutil
    for f in ["calibration.json"]:
        if os.path.exists(os.path.join(fig_out, f)):
            shutil.copy(os.path.join(fig_out, f), os.path.join(out, f))
    print("[done] audits ->", out)
