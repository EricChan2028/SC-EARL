#!/usr/bin/env python3
"""AAAI-27 pretest-spec gate ladder for the figure panel (tag: pt_gates).

Adaptation of scripts/gate_comparison.py to configs/uploaded_clean30_pretest.yaml
with two additions:
  1. a "Learned logistic gate" row (plain nested-CV logistic on structural+price
     features, exact aaai_robustgate.py reproduction procedure) so the ladder
     matches the paper's figure panel: LLM conf / |phi| / learned logistic /
     |recent move| / random / no gate, all at matched selectivity (~470 trades);
  2. paired bootstrap (B=5000) of the per-decision Sharpe gap vs the LLM gate
     (the Wilcoxon of gate_comparison.py is degenerate: all gates trade the same
     direction, so overlapping PnLs are identical), and gross+net Sharpe per row
     via aaai_robustgate.row_metrics.

Also computes the llmfamily-style confidence-ordering check for qwen-plus on
this stream: trade the train-calibrated graph direction on every test decision,
split the stream into low/high LLM-confidence halves (stable argsort), compare
per-decision Sharpe (net of 10bps, as in scripts/aaai_llmfamily.py; gross also
reported).

Output: outputs/aaai_pt_gates/gate_ladder_pretest.json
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

from aaai_robustgate import (fit_logistic, per_dec_sharpe, predict_logistic,
                             row_metrics, trade_at_frac, TXN)

CFG = "configs/uploaded_clean30_pretest.yaml"
CACHE = "outputs/cache_pt_gates/llm_cache.json"      # private copy, never shared
OUT = "outputs/aaai_pt_gates/gate_ladder_pretest.json"
ETA = 0.4            # tuned LLM-confidence gate threshold (paper value)


def structural_features(env):
    o = env.all_obs()
    keep = [i for i in range(o.shape[1]) if i != 4]
    return o[:, keep]


def main():
    cfg = load_config(CFG)
    cfg["agent"]["cache_path"] = CACHE
    set_seed(cfg["seed"])
    hold = 3
    m = load_market(cfg); kg = SupplyChainKG(m, cfg); ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, hold, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, hold, True)
    print(f"[env] train decisions={tr.n} test decisions={te.n}", flush=True)

    def signals(env):
        o = env.all_obs()
        gp = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in env.stream])
        lc = np.abs(o[:, 4])                                # llm confidence
        absmove = np.abs([it["r5"] for it in env.stream])   # recent abnormal move proxy
        fwd = np.array([it["fwd"] for it in env.stream])
        return gp, lc, absmove, fwd

    gp_tr, lc_tr, am_tr, f_tr = signals(tr)
    gp_te, lc_te, am_te, f_te = signals(te)
    beta = 1.0 if (np.sign(gp_tr) * f_tr).mean() >= 0 else -1.0

    llm_mask_te = lc_te >= ETA
    target_frac = float(llm_mask_te.mean())
    print(f"[setup] beta={beta} matched_frac={target_frac:.4f} "
          f"(~{int(round(target_frac * len(f_te)))} of {len(f_te)})", flush=True)

    # learned logistic gate: exact aaai_robustgate.py plain-logistic reproduction
    Xtr = structural_features(tr); Xte = structural_features(te)
    ytr = (beta * np.sign(gp_tr) * f_tr > 0).astype(int)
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
    logit_score_te = predict_logistic(Xte, w, mu, sd)

    results = {}
    results["LLM-confidence gate (ours)"] = trade_at_frac(lc_te, gp_te, f_te, beta, target_frac)
    results["|graph potential| gate"] = trade_at_frac(np.abs(gp_te), gp_te, f_te, beta, target_frac)
    results["Learned logistic gate"] = trade_at_frac(logit_score_te, gp_te, f_te, beta, target_frac)
    results["|recent move| gate"] = trade_at_frac(am_te, gp_te, f_te, beta, target_frac)
    rng2 = np.random.default_rng(cfg["seed"])
    results["random gate (matched)"] = trade_at_frac(rng2.random(len(f_te)), gp_te, f_te, beta, target_frac)
    results["no gate (all)"] = beta * np.sign(gp_te) * f_te

    llm_mask = np.asarray(results["LLM-confidence gate (ours)"]) != 0
    table = {}
    hdr = f"{'gate':32s} {'Sharpe':>8s} {'netShrp':>8s} {'hit':>6s} {'meanPnL':>9s} {'traded':>6s} {'ovLLM':>6s}"
    print("\n" + hdr, flush=True)
    for nm, pnl in results.items():
        table[nm] = row_metrics(pnl, llm_mask)
        r = table[nm]
        print(f"{nm:32s} {r['sharpe']:8.3f} {r['sharpe_net']:8.3f} {r['hit']:6.3f} "
              f"{r['mean_pnl']:9.5f} {r['traded']:6d} {r['overlap_with_llm_gate']:6.3f}", flush=True)
    table["_meta_learned_logistic"] = dict(l2=best_l2, cv_acc=best_acc)

    # paired bootstrap of the per-decision Sharpe gap vs the LLM gate (B=5000)
    base = np.asarray(results["LLM-confidence gate (ours)"])
    tests = {}
    B = 5000
    rng_b = np.random.default_rng(cfg["seed"])
    n_te = len(base)
    boot_ix = rng_b.integers(0, n_te, size=(B, n_te))
    base_s = np.array([per_dec_sharpe(base[ix]) for ix in boot_ix])
    for nm, pnl in results.items():
        if nm == "LLM-confidence gate (ours)":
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
        print(f"  vs {nm:30s} gap={tests[nm]['sharpe_gap_mean']:+.2f} "
              f"CI95=[{tests[nm]['sharpe_gap_ci95'][0]:+.2f},{tests[nm]['sharpe_gap_ci95'][1]:+.2f}] "
              f"p={tests[nm]['p_boot_one_sided']:.4f} overlap={tests[nm]['n_overlap_trades']}", flush=True)

    # ---- llmfamily-style confidence-ordering check (qwen-plus, this stream) ----
    pos_graph = beta * np.sign(gp_te)
    pnl_graph_net = pos_graph * f_te - TXN * np.abs(pos_graph)   # net, llmfamily conv.
    pnl_graph_gross = pos_graph * f_te
    order = np.argsort(lc_te, kind="stable")
    n_half = len(order) // 2
    lo_idx, hi_idx = order[:n_half], order[n_half:]
    conf_half = dict(
        n_half=int(n_half),
        conf_boundary=float(lc_te[order[n_half]]),
        low_half_sharpe_net=per_dec_sharpe(pnl_graph_net[lo_idx]),
        high_half_sharpe_net=per_dec_sharpe(pnl_graph_net[hi_idx]),
        low_half_sharpe_gross=per_dec_sharpe(pnl_graph_gross[lo_idx]),
        high_half_sharpe_gross=per_dec_sharpe(pnl_graph_gross[hi_idx]),
        low_half_mean_conf=float(lc_te[lo_idx].mean()),
        high_half_mean_conf=float(lc_te[hi_idx].mean()),
    )
    conf_half["gap_net"] = conf_half["high_half_sharpe_net"] - conf_half["low_half_sharpe_net"]
    conf_half["gap_gross"] = conf_half["high_half_sharpe_gross"] - conf_half["low_half_sharpe_gross"]
    print(f"\n[conf-half] net: low={conf_half['low_half_sharpe_net']:+.2f} "
          f"high={conf_half['high_half_sharpe_net']:+.2f} gap={conf_half['gap_net']:+.2f} | "
          f"gross: low={conf_half['low_half_sharpe_gross']:+.2f} "
          f"high={conf_half['high_half_sharpe_gross']:+.2f} gap={conf_half['gap_gross']:+.2f}", flush=True)

    out = dict(
        task="pt_gates gate ladder (gate_comparison.py rows + learned logistic, PRETEST graph)",
        config=CFG, n_train=int(tr.n), n_test=int(te.n),
        beta=float(beta), eta=ETA, matched_fraction=target_frac,
        sharpe_convention=("per-decision Sharpe over traded decisions, gross "
                           "directional PnL beta*sign(gp)*fwd, mean/std*sqrt(252); "
                           "sharpe_net subtracts 10bps one-way per traded decision"),
        original_twin="outputs/gate_comparison/gate_comparison.json",
        table=table, bootstrap_vs_llm=tests, conf_half_split=conf_half,
    )
    ensure_dir(os.path.dirname(OUT))
    save_json(out, OUT)
    ag.flush()
    print(f"\n[done] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
