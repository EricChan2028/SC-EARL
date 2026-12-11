#!/usr/bin/env python3
"""AAAI-27 revision, TASK E3 (reviewer Q2b): post-hoc calibration of the LLM
confidence and its effect on the SC-EARL confidence gate.

Pipeline (30-stock uploaded config, hold=3, net of 10bps one-way cost):
 1. Build train/test decision streams exactly as the headline harness does.
 2. TRAIN: collect (kappa=|llm signed conf|, correct=1[sign(llm_dir)==sign(fwd)])
    for decisions with llm_dir != 0.
 3. Fit Platt scaling (LogisticRegression on kappa) and isotonic regression
    (IsotonicRegression), TRAIN only.
 4. ECE (15 equal-width bins) on TEST for raw / Platt / isotonic.
 5. Re-run the SC-EARL constrained fusion policy with the calibrated kappa as
    the gate signal.  Grid logic is copied verbatim from
    scearl.fusion_policy.RobustFusionTrader.fit; the gate/conflict threshold
    grids are mapped through the (monotone) calibration function so the grid
    covers the same region of the calibrated scale.  Net test Sharpe / hit /
    traded reported for raw vs Platt vs isotonic gates.
 6. Spearman rank correlation raw kappa vs calibrated kappa (monotonicity =>
    threshold gating invariant up to threshold remapping).

Creates ONLY new files; core modules are imported, never edited.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import (FusionParams, RobustFusionTrader, _extract,
                                  _positions, _sharpe)
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr

TAG = "calibration"
OUT = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))

# ------------------------------------------------------------------ helpers

def ece_15(prob, correct, n_bins=15):
    """Expected Calibration Error with equal-width bins on [0,1]."""
    prob = np.asarray(prob, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(prob)
    bins = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (prob >= lo) & (prob < hi) if b < n_bins - 1 else (prob >= lo) & (prob <= hi)
        nb = int(m.sum())
        if nb == 0:
            bins.append(dict(bin=b, lo=lo, hi=hi, n=0, conf=None, acc=None))
            continue
        conf = float(prob[m].mean())
        acc = float(correct[m].mean())
        ece += (nb / n) * abs(acc - conf)
        bins.append(dict(bin=b, lo=lo, hi=hi, n=nb, conf=conf, acc=acc))
    return float(ece), bins


def brier(prob, correct):
    prob = np.asarray(prob, dtype=float)
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((prob - correct) ** 2))


def fit_fusion_grid(g, ld, kappa, rec, fwd, ig_grid, cf_grid):
    """Verbatim copy of RobustFusionTrader.fit grid logic (scearl/fusion_policy.py)
    with the imp_gate / conflict_conf grids passed in, so calibrated (rescaled)
    gate signals can be tuned over the equivalent grid on their own scale."""
    gs = 1.0 if (np.sign(g) * fwd).mean() >= 0 else -1.0
    best = (-1e9, FusionParams(graph_sign=gs))
    for ig in ig_grid:
        for cc in (0.0, 0.5, 1.0):
            for cf in cf_grid:
                for mt in (0.0, 0.2):
                    p = FusionParams(gs, ig, cc, cf, mt)
                    pos = _positions(g, ld, kappa, rec, p)
                    traded = pos != 0
                    if traded.sum() < 50:
                        continue
                    pnl = (pos * fwd)[traded]
                    s = _sharpe(pnl)
                    if s > best[0]:
                        best = (s, p)
    return best[1]


def actions_from_positions(pos):
    return np.where(pos > 0, 1, np.where(pos < 0, 2, 0)).astype(int)


def main():
    cfg = load_config("configs/uploaded.yaml")
    # CONCURRENCY: private LLM cache (copy of the shared one); never write shared.
    cfg["agent"]["cache_path"] = f"outputs/cache_{TAG}/llm_cache.json"
    set_seed(cfg["seed"])

    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    hold = 3
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, hold, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, hold, True)
    print(f"[env] train decisions={tr.n} test decisions={te.n}")

    g_tr, ld_tr, lc_tr, rec_tr, fwd_tr, hop_tr = _extract(tr)
    g_te, ld_te, lc_te, rec_te, fwd_te, hop_te = _extract(te)

    # ---------------- (1) calibration pairs -------------------------------
    m_tr = ld_tr != 0
    m_te = ld_te != 0
    k_tr = lc_tr[m_tr]
    y_tr = (np.sign(ld_tr[m_tr]) == np.sign(fwd_tr[m_tr])).astype(int)
    k_te = lc_te[m_te]
    y_te = (np.sign(ld_te[m_te]) == np.sign(fwd_te[m_te])).astype(int)
    print(f"[pairs] train n={len(k_tr)} base_acc={y_tr.mean():.4f} | "
          f"test n={len(k_te)} base_acc={y_te.mean():.4f}")

    # ---------------- (2) fit calibrators on TRAIN ------------------------
    # Platt scaling = unregularized logistic MLE on the single score.
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt.fit(k_tr.reshape(-1, 1), y_tr)
    platt_fn = lambda k: platt.predict_proba(np.asarray(k, dtype=float).reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    iso.fit(k_tr, y_tr)
    iso_fn = lambda k: iso.predict(np.asarray(k, dtype=float))
    print(f"[platt] coef={platt.coef_[0][0]:+.4f} intercept={platt.intercept_[0]:+.4f}")

    # ---------------- (3) ECE on TEST --------------------------------------
    cal_maps = {"raw": lambda k: np.asarray(k, dtype=float),
                "platt": platt_fn, "isotonic": iso_fn}
    ece_tbl = {}
    for name, fn in cal_maps.items():
        p_te = np.clip(fn(k_te), 0.0, 1.0)
        e, bins = ece_15(p_te, y_te)
        ece_tbl[name] = dict(ece=e, brier=brier(p_te, y_te),
                             mean_conf=float(np.mean(p_te)),
                             test_acc=float(np.mean(y_te)), bins=bins)
        print(f"[ece:test] {name:9s} ECE={e:.4f} Brier={ece_tbl[name]['brier']:.4f} "
              f"mean_conf={ece_tbl[name]['mean_conf']:.4f} acc={y_te.mean():.4f}")
    # also train-side ECE for completeness
    ece_train = {}
    for name, fn in cal_maps.items():
        p_tr_ = np.clip(fn(k_tr), 0.0, 1.0)
        e, _ = ece_15(p_tr_, y_tr)
        ece_train[name] = dict(ece=e, brier=brier(p_tr_, y_tr))

    # ---------------- (4) gate re-run: raw vs platt vs isotonic ------------
    # 4a. exact headline reproduction (sanity anchor)
    fuser = RobustFusionTrader(cfg).fit(tr)
    pnl0, dec0 = evaluate_actions(te, fuser.act(te))
    mm0 = perf_metrics(pnl0, decisions=dec0, hold_days=hold)
    print(f"[anchor] headline RobustFusionTrader: sharpe={mm0['sharpe']:.3f} "
          f"hit={mm0['hit_rate']:.3f} traded={mm0['n_traded']} params={fuser.p}")

    IG_RAW = (0.0, 0.2, 0.3, 0.4)
    CF_RAW = (0.3, 0.4, 0.5)
    policy_tbl = {}
    kappa_variants = {}
    for name, fn in cal_maps.items():
        kap_tr = np.clip(fn(lc_tr), 0.0, 1.0)   # transform |obs col 4| magnitude
        kap_te = np.clip(fn(lc_te), 0.0, 1.0)
        kappa_variants[name] = (kap_tr, kap_te)
        if name == "raw":
            ig_grid, cf_grid = IG_RAW, CF_RAW
        else:
            # same coarse grid, remapped through the monotone calibrator so each
            # grid point selects (up to ties) the same train subset as its raw twin
            ig_grid = tuple(float(v) for v in np.clip(fn(np.array(IG_RAW)), 0.0, 1.0))
            cf_grid = tuple(float(v) for v in np.clip(fn(np.array(CF_RAW)), 0.0, 1.0))
        p = fit_fusion_grid(g_tr, ld_tr, kap_tr, rec_tr, fwd_tr, ig_grid, cf_grid)
        pos_te = _positions(g_te, ld_te, kap_te, rec_te, p)
        pnl, dec = evaluate_actions(te, actions_from_positions(pos_te))
        mm = perf_metrics(pnl, decisions=dec, hold_days=hold)
        policy_tbl[name] = dict(
            sharpe=float(mm["sharpe"]), hit_rate=float(mm["hit_rate"]),
            n_traded=int(mm["n_traded"]), ann_return=float(mm["ann_return"]),
            max_drawdown=float(mm["max_drawdown"]),
            params=dict(graph_sign=p.graph_sign, imp_gate=p.imp_gate,
                        conflict_cut=p.conflict_cut, conflict_conf=p.conflict_conf,
                        mom_tilt=p.mom_tilt),
            ig_grid=list(ig_grid), cf_grid=list(cf_grid),
        )
        print(f"[policy] {name:9s} sharpe={mm['sharpe']:.3f} hit={mm['hit_rate']:.3f} "
              f"traded={mm['n_traded']} params={p}")

    # overlap of traded sets vs raw (quantifies tie effects for isotonic)
    raw_pos = _positions(g_te, ld_te, kappa_variants["raw"][1], rec_te,
                         FusionParams(**{k: policy_tbl["raw"]["params"][k]
                                         for k in policy_tbl["raw"]["params"]}))
    raw_traded = raw_pos != 0
    overlap = {}
    for name in ("platt", "isotonic"):
        p = FusionParams(**policy_tbl[name]["params"])
        pos = _positions(g_te, ld_te, kappa_variants[name][1], rec_te, p)
        t = pos != 0
        overlap[name] = dict(
            jaccard=float((t & raw_traded).sum() / max(1, (t | raw_traded).sum())),
            identical_positions=bool(np.array_equal(pos, raw_pos)))
    print(f"[overlap] {overlap}")

    # ---------------- (5) Spearman raw kappa vs calibrated -----------------
    spear = {}
    for name in ("platt", "isotonic"):
        r_te, _ = spearmanr(k_te, cal_maps[name](k_te))
        r_tr, _ = spearmanr(k_tr, cal_maps[name](k_tr))
        spear[name] = dict(test=float(r_te), train=float(r_tr))
        print(f"[spearman] raw vs {name}: test={r_te:.6f} train={r_tr:.6f}")

    # isotonic step structure (how much tying happens)
    iso_out_tr = iso_fn(k_tr)
    iso_levels = int(len(np.unique(np.round(iso_out_tr, 10))))
    kappa_levels = int(len(np.unique(np.round(k_tr, 10))))

    out = dict(
        tag=TAG, config="configs/uploaded.yaml", hold_days=hold,
        txn_cost=cfg["rl"]["txn_cost"],
        n_train_decisions=int(tr.n), n_test_decisions=int(te.n),
        n_calib_pairs_train=int(len(k_tr)), n_calib_pairs_test=int(len(k_te)),
        train_base_acc=float(y_tr.mean()), test_base_acc=float(y_te.mean()),
        platt=dict(coef=float(platt.coef_[0][0]), intercept=float(platt.intercept_[0])),
        isotonic=dict(n_unique_kappa_train=kappa_levels, n_iso_levels_train=iso_levels),
        ece_test=ece_tbl, ece_train=ece_train,
        headline_anchor=dict(sharpe=float(mm0["sharpe"]), hit_rate=float(mm0["hit_rate"]),
                             n_traded=int(mm0["n_traded"])),
        policy=policy_tbl, traded_set_overlap_vs_raw=overlap,
        spearman_raw_vs_calibrated=spear,
    )
    save_json(out, os.path.join(OUT, "results.json"))
    ag.flush()  # private cache only
    print(f"[done] -> {OUT}/results.json")


if __name__ == "__main__":
    main()
