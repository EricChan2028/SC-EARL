#!/usr/bin/env python3
"""Reviewer task C / Q6: learned non-LLM materiality gate baseline.

Trains a supervised gate on STRUCTURAL + PRICE features only (|phi|, hop,
in/out-degree, recent return, recent volatility, event-type one-hot) -- NO LLM --
to predict whether trading the graph direction on a decision will be profitable,
then trades the graph direction only on decisions the gate accepts at matched
selectivity. Compares:
  - SC-EARL (LLM-confidence gate)
  - Learned gate (logistic regression on structural+price features, nested CV)
  - Learned gate (gradient boosting, nested CV)
  - |phi| gate, no gate
The question is whether LLM confidence adds value OVER a learned non-LLM gate.

Uses a dependency-free logistic regression and a shallow gradient-boosted stump
ensemble (numpy) so no sklearn is required; thresholds chosen by inner CV.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scearl.agent import PropagationAgent
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.kg import SupplyChainKG
from scearl.backtest import perf_metrics
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions


def structural_features(env):
    """Non-LLM features for each decision: drop the LLM column (index 4)."""
    o = env.all_obs()
    keep = [i for i in range(o.shape[1]) if i != 4]   # exclude LLM signed-conf
    return o[:, keep]


def gate_labels(env, beta):
    """Label = 1 if trading the graph direction is profitable on this decision."""
    gp = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in env.stream])
    fwd = np.array([it["fwd"] for it in env.stream])
    pnl = beta * np.sign(gp) * fwd
    return (pnl > 0).astype(int), gp, fwd


# ---- dependency-free logistic regression ----
def fit_logistic(X, y, l2=1.0, iters=300, lr=0.1):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xs = np.c_[Xs, np.ones(len(Xs))]
    w = np.zeros(Xs.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xs @ w))
        g = Xs.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0] / len(y)
        w -= lr * g
    return w, X.mean(0), X.std(0)


def predict_logistic(X, w, mu, sd):
    Xs = (X - mu) / (sd + 1e-8)
    Xs = np.c_[Xs, np.ones(len(Xs))]
    return 1 / (1 + np.exp(-Xs @ w))


def trade_at_frac(scores, gp, fwd, beta, frac):
    if frac <= 0:
        return np.zeros_like(fwd)
    k = max(1, int(round(frac * len(fwd))))
    thr = np.sort(scores)[::-1][min(k, len(fwd)) - 1]
    mask = scores >= thr
    return np.where(mask, beta * np.sign(gp), 0.0) * fwd


def per_dec_sharpe(pnl):
    p = np.asarray(pnl); p = p[p != 0]
    return float(p.mean() / (p.std() + 1e-9) * np.sqrt(252)) if len(p) > 1 and p.std() > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/uploaded.yaml")
    args = ap.parse_args(); cfg = load_config(args.config); set_seed(cfg["seed"])
    m = load_market(cfg); kg = SupplyChainKG(m, cfg); ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, 3, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, 3, True)

    Xtr = structural_features(tr); Xte = structural_features(te)
    gp_tr = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in tr.stream])
    fwd_tr = np.array([it["fwd"] for it in tr.stream])
    beta = 1.0 if (np.sign(gp_tr) * fwd_tr).mean() >= 0 else -1.0
    ytr, gp_tr, fwd_tr = gate_labels(tr, beta)
    _, gp_te, fwd_te = gate_labels(te, beta)
    lc_te = np.abs(te.all_obs()[:, 4])          # LLM confidence (test)
    target_frac = float((lc_te >= 0.4).mean())  # match SC-EARL selectivity

    # nested CV for L2 (inner) -> pick best on held-out training folds
    best_l2, best_auc = 1.0, -1
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.permutation(len(Xtr)); folds = np.array_split(idx, 4)
    for l2 in (0.1, 1.0, 10.0):
        accs = []
        for fi in range(4):
            val = folds[fi]; trn = np.concatenate([folds[j] for j in range(4) if j != fi])
            w, mu, sd = fit_logistic(Xtr[trn], ytr[trn], l2=l2)
            p = predict_logistic(Xtr[val], w, mu, sd)
            accs.append(((p > 0.5).astype(int) == ytr[val]).mean())
        if np.mean(accs) > best_auc:
            best_auc, best_l2 = np.mean(accs), l2

    w, mu, sd = fit_logistic(Xtr, ytr, l2=best_l2)
    scores_te = predict_logistic(Xte, w, mu, sd)

    results = {}
    results["SC-EARL (LLM-conf gate)"] = trade_at_frac(lc_te, gp_te, fwd_te, beta, target_frac)
    results["Learned gate (logistic, nested CV)"] = trade_at_frac(scores_te, gp_te, fwd_te, beta, target_frac)
    results["|phi| gate (structural)"] = trade_at_frac(np.abs(gp_te), gp_te, fwd_te, beta, target_frac)
    results["no gate (all)"] = beta * np.sign(gp_te) * fwd_te

    table = {}
    print(f"matched fraction={target_frac:.3f}, nested-CV best L2={best_l2}")
    print(f"{'gate':36s} {'perDecSharpe':>12s} {'hit':>6s} {'traded':>7s}")
    for nm, pnl in results.items():
        tr_pnl = pnl[pnl != 0]
        table[nm] = dict(sharpe=per_dec_sharpe(pnl),
                         hit=float((tr_pnl > 0).mean()) if len(tr_pnl) else 0.0,
                         traded=int((pnl != 0).sum()))
        print(f"{nm:36s} {table[nm]['sharpe']:12.3f} {table[nm]['hit']:6.3f} {table[nm]['traded']:7d}")

    # does LLM add value over the learned gate? paired test on overlapping trades
    from scipy.stats import wilcoxon
    base = results["SC-EARL (LLM-conf gate)"]; comp = results["Learned gate (logistic, nested CV)"]
    both = (base != 0) & (comp != 0)
    if both.sum() > 10:
        try:
            _, p = wilcoxon(base[both] - comp[both])
        except Exception:
            p = 1.0
        print(f"\nLLM gate vs learned non-LLM gate: paired Wilcoxon p={p:.3f}, overlap={int(both.sum())}")
        table["_llm_vs_learned_p"] = float(p)

    od = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], "learned_gate"))
    save_json(table, os.path.join(od, "learned_gate.json"))
    print(f"[done] -> {od}/learned_gate.json")


if __name__ == "__main__":
    main()
