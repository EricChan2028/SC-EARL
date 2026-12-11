#!/usr/bin/env python3
"""AAAI-27 pretest-spec gate robustness (tag: pt_gates).

Gate table on the PRE-TEST-WINDOW clean graph (configs/uploaded_clean30_pretest.yaml,
directed edges fit on all data strictly before the first test day 2023-07-06).
Exact aaai_robustgate.py conventions (helpers imported from that module, no edits
there): per-decision Sharpe over traded decisions on the gross directional PnL
beta*sign(gp)*fwd, matched trade counts = the fraction the tuned LLM gate
(lc>=0.4) accepts on test; sharpe_net subtracts 10bps one-way per trade.

Rows: LLM-confidence gate / |phi| structural gate / no gate / plain logistic
(nested CV) plus the robustgate extras (env-ensemble logistic, GBM, IRM,
Group-DRO over 5 seeds). Twins:
  original (leaky) graph : outputs/aaai_robustgate/robust_gates.json
  strict-train graph     : outputs/aaai_cleangraph30/robust_gates_clean.json

Output: outputs/aaai_pt_gates/robust_gates_pretest.json
Run from sckg_trade/ with DASHSCOPE_API_KEY exported.
"""
from __future__ import annotations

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
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits

from aaai_robustgate import (N_ENVS, SEEDS, env_assignment, fit_logistic,
                             fit_score_env_ensemble, fit_score_gbm,
                             fit_score_torch_cv, per_dec_sharpe,
                             predict_logistic, row_metrics, trade_at_frac)

CFG = "configs/uploaded_clean30_pretest.yaml"
CACHE = "outputs/cache_pt_gates/llm_cache.json"          # private copy, never shared
OUT = "outputs/aaai_pt_gates/robust_gates_pretest.json"


def structural_features(env):
    o = env.all_obs()
    keep = [i for i in range(o.shape[1]) if i != 4]
    return o[:, keep]


def gate_labels(env, beta):
    gp = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in env.stream])
    fwd = np.array([it["fwd"] for it in env.stream])
    pnl = beta * np.sign(gp) * fwd
    return (pnl > 0).astype(int), gp, fwd


def main():
    cfg = load_config(CFG)
    cfg["agent"]["cache_path"] = CACHE
    set_seed(cfg["seed"])
    m = load_market(cfg); kg = SupplyChainKG(m, cfg); ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, 3, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, 3, True)
    print(f"[env] train decisions={tr.n} test decisions={te.n}", flush=True)

    Xtr = structural_features(tr); Xte = structural_features(te)
    dtr = [it["date"] for it in tr.stream]
    gp_tr = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in tr.stream])
    fwd_tr = np.array([it["fwd"] for it in tr.stream])
    beta = 1.0 if (np.sign(gp_tr) * fwd_tr).mean() >= 0 else -1.0
    ytr, gp_tr, fwd_tr = gate_labels(tr, beta)
    _, gp_te, fwd_te = gate_labels(te, beta)
    lc_te = np.abs(te.all_obs()[:, 4])
    target_frac = float((lc_te >= 0.4).mean())
    llm_mask = trade_at_frac(lc_te, gp_te, fwd_te, beta, target_frac) != 0
    envs_tr = env_assignment(dtr, N_ENVS)
    env_sizes = [int((envs_tr == e).sum()) for e in range(N_ENVS)]
    env_rates = [float(ytr[envs_tr == e].mean()) for e in range(N_ENVS)]
    print(f"[setup] beta={beta} matched_frac={target_frac:.4f} "
          f"label_rate={ytr.mean():.3f} env_sizes={env_sizes} env_label_rates="
          + str([round(r, 3) for r in env_rates]), flush=True)

    results, meta = {}, {}
    results["LLM-confidence gate (SC-EARL)"] = trade_at_frac(lc_te, gp_te, fwd_te, beta, target_frac)
    results["|phi| gate (structural)"] = trade_at_frac(np.abs(gp_te), gp_te, fwd_te, beta, target_frac)
    results["no gate (all)"] = beta * np.sign(gp_te) * fwd_te
    # plain logistic with the ORIGINAL random-fold nested CV (reproduction)
    best_l2, best_acc = 1.0, -1.0
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.permutation(len(Xtr)); folds = np.array_split(idx, 4)
    for l2 in (0.1, 1.0, 10.0):
        accs = []
        for fi in range(4):
            val = folds[fi]; trn = np.concatenate([folds[j] for j in range(4) if j != fi])
            w, mu, sd = fit_logistic(Xtr[trn], ytr[trn], l2=l2)
            p = predict_logistic(Xtr[val], w, mu, sd)
            accs.append(((p > 0.5).astype(int) == ytr[val]).mean())
        if np.mean(accs) > best_acc:
            best_acc, best_l2 = float(np.mean(accs)), l2
    w, mu, sd = fit_logistic(Xtr, ytr, l2=best_l2)
    results["Plain logistic gate (nested CV)"] = trade_at_frac(
        predict_logistic(Xte, w, mu, sd), gp_te, fwd_te, beta, target_frac)
    meta["plain_logistic"] = dict(l2=best_l2, cv_acc=best_acc)

    s_min, s_mean = fit_score_env_ensemble(Xtr, ytr, dtr, Xte, l2=best_l2)
    results["Env-ensemble logistic (min/worst-case)"] = trade_at_frac(s_min, gp_te, fwd_te, beta, target_frac)
    results["Env-ensemble logistic (mean)"] = trade_at_frac(s_mean, gp_te, fwd_te, beta, target_frac)
    meta["env_ensemble"] = dict(l2=best_l2, n_envs=N_ENVS,
                                env_sizes=env_sizes, env_label_rates=env_rates)

    multi = {"GBM gate (HistGB, early stop, ts-CV)": [],
             "IRM gate (IRMv1, 4 time envs)": [],
             "Group-DRO gate (4 time envs)": []}
    meta["per_seed_hp"] = {k: [] for k in multi}
    for seed in SEEDS:
        sc, hp = fit_score_gbm(Xtr, ytr, dtr, Xte, seed)
        multi["GBM gate (HistGB, early stop, ts-CV)"].append(
            trade_at_frac(sc, gp_te, fwd_te, beta, target_frac))
        meta["per_seed_hp"]["GBM gate (HistGB, early stop, ts-CV)"].append(hp)
        sc, hp = fit_score_torch_cv(Xtr, ytr, dtr, Xte, seed, "irm")
        multi["IRM gate (IRMv1, 4 time envs)"].append(
            trade_at_frac(sc, gp_te, fwd_te, beta, target_frac))
        meta["per_seed_hp"]["IRM gate (IRMv1, 4 time envs)"].append(hp)
        sc, hp = fit_score_torch_cv(Xtr, ytr, dtr, Xte, seed, "dro")
        multi["Group-DRO gate (4 time envs)"].append(
            trade_at_frac(sc, gp_te, fwd_te, beta, target_frac))
        meta["per_seed_hp"]["Group-DRO gate (4 time envs)"].append(hp)
        print(f"[seeds] done seed={seed}", flush=True)

    table = {}
    for nm, pnl in results.items():
        table[nm] = row_metrics(pnl, llm_mask)
    for nm, pnls in multi.items():
        rows = [row_metrics(p, llm_mask) for p in pnls]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg["traded"] = int(round(agg["traded"]))
        agg["sharpe_std_across_seeds"] = float(np.std([r["sharpe"] for r in rows]))
        agg["sharpe_per_seed"] = [round(r["sharpe"], 4) for r in rows]
        table[nm] = agg
        results[nm] = pnls[0]

    hdr = f"{'gate':44s} {'Sharpe':>8s} {'netShrp':>8s} {'hit':>6s} {'traded':>6s} {'ovLLM':>6s}"
    print("\n" + hdr, flush=True)
    for nm, r in table.items():
        print(f"{nm:44s} {r['sharpe']:8.3f} {r['sharpe_net']:8.3f} {r['hit']:6.3f} "
              f"{r['traded']:6d} {r['overlap_with_llm_gate']:6.3f}", flush=True)

    base = results["LLM-confidence gate (SC-EARL)"]
    tests = {}
    B = 5000
    rng_b = np.random.default_rng(cfg["seed"])
    n_te2 = len(base)
    boot_ix = rng_b.integers(0, n_te2, size=(B, n_te2))
    base_s = np.array([per_dec_sharpe(base[ix]) for ix in boot_ix])
    for nm, pnl in results.items():
        if nm == "LLM-confidence gate (SC-EARL)":
            continue
        pnl = np.asarray(pnl)
        comp_s = np.array([per_dec_sharpe(pnl[ix]) for ix in boot_ix])
        diff = base_s - comp_s
        both = (pnl != 0) & (base != 0)
        tests[nm] = dict(
            p_boot_one_sided=float((diff <= 0).mean()),
            sharpe_gap_mean=float(diff.mean()),
            sharpe_gap_ci95=[float(np.percentile(diff, 2.5)),
                             float(np.percentile(diff, 97.5))],
            n_overlap_trades=int(both.sum()),
        )
    for nm, t in tests.items():
        print(f"  vs {nm:42s} gap={t['sharpe_gap_mean']:+.2f} "
              f"CI95=[{t['sharpe_gap_ci95'][0]:+.2f},{t['sharpe_gap_ci95'][1]:+.2f}] "
              f"p={t['p_boot_one_sided']:.4f}", flush=True)

    out = dict(
        task="pt_gates gate table (aaai_robustgate.py conventions, PRETEST graph)",
        config=CFG, n_train=int(tr.n), n_test=int(te.n),
        beta=float(beta), matched_fraction=target_frac,
        label_base_rate_train=float(ytr.mean()),
        sharpe_convention=("per-decision Sharpe over traded decisions, gross "
                           "directional PnL beta*sign(gp)*fwd, mean/std*sqrt(252); "
                           "sharpe_net subtracts 10bps one-way per traded decision"),
        original_graph_twin="outputs/aaai_robustgate/robust_gates.json",
        strict_train_twin="outputs/aaai_cleangraph30/robust_gates_clean.json",
        seeds=SEEDS, n_envs=N_ENVS, table=table, bootstrap_vs_llm=tests, meta=meta,
    )
    ensure_dir(os.path.dirname(OUT))
    save_json(out, OUT)
    ag.flush()
    print(f"\n[done] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
