#!/usr/bin/env python3
"""AAAI-27 revision experiment E5 (tag: polarity) -- reviewer Q3.

Addresses the data-snooping critique of (i) hand-specified relation polarities
(supplies_to:+1.0, buys_from:-1.0, same_industry:+0.6, co_holder:+0.4) and
(ii) the train-calibrated direction sign beta.

Studies (30-stock uploaded config; study A optionally repeated on the FULL
500-stock dataset in ROOT):

  A. FULLY DATA-DRIVEN POLARITY. For hop-1 decisions reached via relation r in
     the TRAIN window only, estimate
        pol_hat(r) = sign( mean_i [ sign(shock_i) * sign(fwd_i) ] )
     with strength |mean| (sign-agreement estimator), and a magnitude-weighted
     version  mw(r) = sum(shock*fwd) / sum(|shock*fwd|)  in [-1,1].
     Rebuild the KG with estimated polarities and re-run SC-EARL end to end.

  B. POLARITY PERTURBATION STRESS. Flip / zero each relation's polarity in the
     hand config, re-run end to end, tabulate net test Sharpe.

  C. BETA STABILITY. beta = sign(mean(sign(g)*fwd)) computed on the full train
     window, on each calendar quarter of the train window, and on each of the
     5 anchored walk-forward training windows (same recipe as
     scripts/walkforward.py: starts = linspace(0.45, 0.78, 5) of T).

Never writes to shared caches/configs. Private LLM cache:
outputs/cache_polarity/llm_cache.json. Results accumulate in
outputs/aaai_polarity/results.json.

Usage (cwd = sckg_trade, DASHSCOPE_API_KEY exported):
    python scripts/aaai_polarity.py --study a b c        # 30-stock studies
    python scripts/aaai_polarity.py --study full         # full-dataset study A(+C quarters)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)
os.chdir(_REPO)

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

CACHE = "outputs/cache_polarity/llm_cache.json"
OUT_DIR = ensure_dir("outputs/aaai_polarity")
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")
HOLD = 3
HAND_RELATIONS = {"supplies_to": 1.0, "buys_from": -1.0,
                  "same_industry": 0.6, "co_holder": 0.4}


# --------------------------------------------------------------------------- #
# infrastructure
# --------------------------------------------------------------------------- #
def load_results() -> dict:
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def merge_save(update: dict) -> None:
    res = load_results()
    res.update(update)
    save_json(res, RESULTS_PATH)
    print(f"[save] merged keys {list(update)} -> {RESULTS_PATH}")


def get_cfg(config_path: str) -> dict:
    cfg = load_config(config_path)
    cfg["agent"]["cache_path"] = CACHE   # private copy; NEVER the shared cache
    return cfg


def build_all(cfg):
    set_seed(cfg["seed"])
    m = load_market(cfg)
    agent = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    return m, agent, sp


def run_pipeline(cfg, m, agent, sp, relations=None, label="", fit_fusion=True):
    """Rebuild KG (optionally with overridden relation polarities), rebuild the
    train/test envs, fit the robust fusion policy on train, evaluate on test.
    Returns the net-of-cost test metrics (Sharpe is the paper's headline metric).
    """
    t0 = time.time()
    cfg2 = copy.deepcopy(cfg)
    if relations is not None:
        cfg2["kg"]["relations"] = {k: float(v) for k, v in relations.items()}
    set_seed(cfg2["seed"])
    kg = SupplyChainKG(m, cfg2)
    tr = EventTradingEnv(m, kg, agent, cfg2, sp.train, HOLD, True)
    te = EventTradingEnv(m, kg, agent, cfg2, sp.test, HOLD, True)
    f = RobustFusionTrader(cfg2).fit(tr)
    pnl, dec = evaluate_actions(te, f.act(te))
    mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
    out = dict(
        label=label,
        relations={k: float(v) for k, v in cfg2["kg"]["relations"].items()},
        sharpe=round(mm["sharpe"], 4), ann_return=round(mm["ann_return"], 4),
        max_drawdown=round(mm["max_drawdown"], 4), hit_rate=round(mm["hit_rate"], 4),
        n_test_decisions=int(mm["n"]), n_traded=int(mm["n_traded"]),
        n_train_decisions=int(tr.n),
        fusion_params=dict(graph_sign=f.p.graph_sign, imp_gate=f.p.imp_gate,
                           conflict_cut=f.p.conflict_cut, conflict_conf=f.p.conflict_conf,
                           mom_tilt=f.p.mom_tilt),
        runtime_s=round(time.time() - t0, 1),
    )
    print(f"[run] {label:34s} Sharpe={out['sharpe']:8.3f} traded={out['n_traded']:5d} "
          f"hit={out['hit_rate']:.3f} gs={f.p.graph_sign:+.0f} ({out['runtime_s']}s)")
    return out


# --------------------------------------------------------------------------- #
# Study A: data-driven polarity estimation
# --------------------------------------------------------------------------- #
def hop1_samples(m, kg, cfg, span, hold=HOLD):
    """(relation, own_signed_shock, fwd) for every hop-1 decision in `span`,
    mirroring EventTradingEnv._build_decision_stream exactly (same window
    filter, same skip rule, same first-relation attribution)."""
    dates = m.dates
    lo, hi = span
    win = set(dates[lo:hi])
    date_pos = {d: i for i, d in enumerate(dates)}
    ev = m.events
    ev = ev[ev["date"].isin(win)] if not ev.empty else ev
    rows = []
    for _, row in ev.iterrows():
        t0 = date_pos[row["date"]]
        if t0 + hold + 1 >= len(dates):
            continue
        shock = float(row["sign"] * row["magnitude"])
        sub = kg.activate(row["ticker"], shock)
        for tgt, info in sub.items():
            if info["hop"] != 1:
                continue
            fwd = float(m.prices[tgt].iloc[t0 + hold] / m.prices[tgt].iloc[t0] - 1.0)
            rows.append((info["relation"], shock, fwd, str(row["etype"])))
    return rows


def estimate_polarities(samples, seed=123):
    """Per-relation transmission-polarity estimates with standard errors."""
    by_rel = {}
    for rel, shock, fwd, _ in samples:
        by_rel.setdefault(rel, []).append((shock, fwd))
    rng = np.random.default_rng(seed)
    est = {}
    for rel, arr in sorted(by_rel.items()):
        a = np.asarray(arr, dtype=float)
        shock, fwd = a[:, 0], a[:, 1]
        n = len(a)
        s = np.sign(shock) * np.sign(fwd)          # per-decision sign agreement
        mean = float(s.mean())
        se = float(s.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        prod = shock * fwd                          # magnitude-weighted agreement
        mw = float(prod.sum() / (np.abs(prod).sum() + 1e-12))
        idx = rng.integers(0, n, size=(2000, n))
        bs_num = prod[idx].sum(axis=1)
        bs_den = np.abs(prod)[idx].sum(axis=1) + 1e-12
        mw_se = float((bs_num / bs_den).std(ddof=1))
        est[rel] = dict(
            n=n,
            sign_agree_mean=round(mean, 4), sign_agree_se=round(se, 4),
            t_stat=round(mean / se, 2) if se and np.isfinite(se) and se > 0 else None,
            pol_hat_sign=1.0 if mean >= 0 else -1.0,
            pol_hat=round(mean, 4),                 # sign * |mean| == mean itself
            mw_pol_hat=round(mw, 4), mw_pol_se_boot=round(mw_se, 4),
            hand_value=HAND_RELATIONS.get(rel),
        )
    return est


def relations_from_estimates(est, mode, min_n=10):
    """Build a relations dict for the KG from the train-window estimates.
    Relations with no (or too few) hop-1 train samples get polarity 0.0
    ('no evidence' -> no transmission), which is the fully-data-driven stance."""
    rels = {}
    for r in HAND_RELATIONS:
        e = est.get(r)
        if e is None or e["n"] < min_n:
            rels[r] = 0.0
        elif mode == "estimated":            # sign * estimated agreement strength
            rels[r] = e["pol_hat"]
        elif mode == "sign_only":            # estimated sign, hand magnitude
            rels[r] = e["pol_hat_sign"] * abs(HAND_RELATIONS[r])
        elif mode == "mw":                   # magnitude-weighted estimate
            rels[r] = e["mw_pol_hat"]
        else:
            raise ValueError(mode)
    return rels


def study_a(cfg, m, agent, sp, key_prefix="A_30stock"):
    kg_hand = SupplyChainKG(m, cfg)
    samples = hop1_samples(m, kg_hand, cfg, sp.train)
    est = estimate_polarities(samples)
    print(f"[A] hop-1 train samples: {len(samples)}")
    for r, e in est.items():
        print(f"    {r:14s} n={e['n']:5d} sign_agree={e['sign_agree_mean']:+.4f} "
              f"(se {e['sign_agree_se']:.4f}, t={e['t_stat']}) mw={e['mw_pol_hat']:+.4f} "
              f"(se {e['mw_pol_se_boot']:.4f}) hand={e['hand_value']}")

    runs = {}
    runs["hand_baseline"] = run_pipeline(cfg, m, agent, sp, None, "hand polarities (paper)")
    for mode in ["estimated", "sign_only", "mw"]:
        rels = relations_from_estimates(est, mode)
        runs[mode] = run_pipeline(cfg, m, agent, sp, rels, f"data-driven [{mode}]")
    merge_save({key_prefix: dict(
        n_hop1_train_samples=len(samples),
        estimates=est,
        runs=runs,
    )})
    return est, runs


# --------------------------------------------------------------------------- #
# Study B: polarity perturbation stress
# --------------------------------------------------------------------------- #
def study_b(cfg, m, agent, sp):
    runs = {"hand_baseline": run_pipeline(cfg, m, agent, sp, None, "hand polarities (paper)")}
    for r in HAND_RELATIONS:
        for kind in ["flip", "zero"]:
            rels = dict(cfg["kg"]["relations"])
            rels[r] = -rels[r] if kind == "flip" else 0.0
            runs[f"{r}_{kind}"] = run_pipeline(
                cfg, m, agent, sp, rels, f"{kind} {r} ({rels[r]:+.1f})")
    merge_save({"B_perturbation_30stock": runs})
    return runs


# --------------------------------------------------------------------------- #
# Study C: beta stability
# --------------------------------------------------------------------------- #
def beta_stat(stream):
    """The exact statistic RobustFusionTrader uses for the direction sign:
    gs = +1 if mean(sign(g)*fwd) >= 0 else -1, over ALL decisions of the window
    (g = graph potential observation; potential_obs_noise = 0 in this config,
    and tanh preserves the sign, so sign(g) == sign(graph_potential_obs))."""
    if not stream:
        return None
    g = np.asarray([it.get("graph_potential_obs", it["graph_potential"]) for it in stream])
    fwd = np.asarray([it["fwd"] for it in stream])
    vals = np.sign(g) * fwd
    n = len(vals)
    mean = float(vals.mean())
    se = float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return dict(n=n, mean=mean, se=se, beta=1 if mean >= 0 else -1)


def study_c(cfg, m, agent, sp, key="C_beta_stability_30stock", wf_folds=5):
    kg = SupplyChainKG(m, cfg)
    tr = EventTradingEnv(m, kg, agent, cfg, sp.train, HOLD, True)
    full = beta_stat(tr.stream)
    print(f"[C] full-train beta={full['beta']:+d} mean={full['mean']:+.5f} "
          f"se={full['se']:.5f} n={full['n']}")

    # calendar quarters of the train window
    by_q = {}
    for it in tr.stream:
        by_q.setdefault(str(pd.Period(it["date"], freq="Q")), []).append(it)
    quarters = {}
    for q in sorted(by_q):
        st = beta_stat(by_q[q])
        st["agrees_with_full"] = bool(st["beta"] == full["beta"])
        quarters[q] = st
        print(f"    {q}: beta={st['beta']:+d} mean={st['mean']:+.5f} se={st['se']:.5f} "
              f"n={st['n']} agree={st['agrees_with_full']}")
    q_agree = float(np.mean([v["agrees_with_full"] for v in quarters.values()]))

    # anchored walk-forward training windows (scripts/walkforward.py recipe)
    T = len(m.dates)
    starts = np.linspace(0.45, 0.78, wf_folds)
    wf = {}
    for k, s in enumerate(starts):
        i_tr = int(T * s)
        env_k = EventTradingEnv(m, kg, agent, cfg, (0, i_tr), HOLD, True)
        st = beta_stat(env_k.stream)
        if st is None:
            continue
        st["train_window"] = [0, i_tr]
        st["agrees_with_full"] = bool(st["beta"] == full["beta"])
        wf[f"fold_{k}"] = st
        print(f"    wf fold {k} [0,{i_tr}]: beta={st['beta']:+d} mean={st['mean']:+.5f} "
              f"n={st['n']} agree={st['agrees_with_full']}")
    wf_agree = float(np.mean([v["agrees_with_full"] for v in wf.values()])) if wf else None

    payload = dict(full_train=full, quarters=quarters,
                   quarter_agreement_frac=q_agree,
                   walkforward=wf, walkforward_agreement_frac=wf_agree,
                   note=("Walk-forward windows are anchored/expanding (they overlap and all "
                         "contain the earliest data), so quarter-level agreement is the "
                         "stricter test."))
    merge_save({key: payload})
    return payload


# --------------------------------------------------------------------------- #
# Full-dataset repeat of study A (+ quarter betas)
# --------------------------------------------------------------------------- #
def study_full(max_pipeline_decisions=4_000_000):
    cfg = get_cfg("configs/aaai_polarity_full.yaml")
    m, agent, sp = build_all(cfg)
    print(f"[full] stocks={m.n_stocks} days={len(m.dates)} events={len(m.events)} "
          f"edges={len(m.edges)} train_span={sp.train} test_span={sp.test}")

    kg_hand = SupplyChainKG(m, cfg)
    t0 = time.time()
    samples = hop1_samples(m, kg_hand, cfg, sp.train)
    est = estimate_polarities(samples)
    print(f"[full A] hop-1 train samples={len(samples)} ({time.time()-t0:.0f}s)")
    for r, e in est.items():
        print(f"    {r:14s} n={e['n']:6d} sign_agree={e['sign_agree_mean']:+.4f} "
              f"(se {e['sign_agree_se']:.4f}, t={e['t_stat']}) mw={e['mw_pol_hat']:+.4f}")
    merge_save({"A_full_estimates": dict(n_hop1_train_samples=len(samples), estimates=est)})

    # probe stream size before committing to full end-to-end reruns
    tr_probe = EventTradingEnv(m, kg_hand, agent, cfg, sp.train, HOLD, True)
    te_probe = EventTradingEnv(m, kg_hand, agent, cfg, sp.test, HOLD, True)
    n_total = tr_probe.n + te_probe.n
    print(f"[full] decision stream: train={tr_probe.n} test={te_probe.n}")

    # beta stability by calendar quarter on the full-data train window (bonus C)
    full_beta = beta_stat(tr_probe.stream)
    by_q = {}
    for it in tr_probe.stream:
        by_q.setdefault(str(pd.Period(it["date"], freq="Q")), []).append(it)
    quarters = {}
    for q in sorted(by_q):
        st = beta_stat(by_q[q])
        st["agrees_with_full"] = bool(st["beta"] == full_beta["beta"])
        quarters[q] = st
    q_agree = float(np.mean([v["agrees_with_full"] for v in quarters.values()]))
    print(f"[full C] beta={full_beta['beta']:+d}; quarter agreement "
          f"{q_agree:.2f} over {len(quarters)} quarters")
    merge_save({"C_beta_stability_full": dict(
        full_train=full_beta, quarters=quarters, quarter_agreement_frac=q_agree)})

    # free probe envs before the pipeline reruns (streams are ~GB-scale here)
    import gc
    del tr_probe, te_probe, by_q
    gc.collect()

    if n_total > max_pipeline_decisions:
        print(f"[full] SKIP end-to-end rerun: {n_total} decisions exceeds cap "
              f"{max_pipeline_decisions}")
        merge_save({"A_full_runs": {"skipped": f"decision stream too large ({n_total})"}})
        return

    runs = {}
    runs["hand_baseline"] = run_pipeline(cfg, m, agent, sp, None, "FULL hand polarities")
    rels = relations_from_estimates(est, "estimated")
    runs["estimated"] = run_pipeline(cfg, m, agent, sp, rels, "FULL data-driven [estimated]")
    rels_s = relations_from_estimates(est, "sign_only")
    runs["sign_only"] = run_pipeline(cfg, m, agent, sp, rels_s, "FULL data-driven [sign_only]")
    merge_save({"A_full_runs": runs})
    agent.flush()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", nargs="+", default=["a", "b", "c"],
                    choices=["a", "b", "c", "full"])
    ap.add_argument("--config", default="configs/uploaded.yaml")
    args = ap.parse_args()

    if any(s in args.study for s in ("a", "b", "c")):
        cfg = get_cfg(args.config)
        m, agent, sp = build_all(cfg)
        print(f"[data] stocks={m.n_stocks} events={len(m.events)} "
              f"edges={len(m.edges)} train_span={sp.train} test_span={sp.test}")
        if "a" in args.study:
            study_a(cfg, m, agent, sp)
        if "b" in args.study:
            study_b(cfg, m, agent, sp)
        if "c" in args.study:
            study_c(cfg, m, agent, sp)
        agent.flush()
    if "full" in args.study:
        study_full()
    print("[done]")


if __name__ == "__main__":
    main()
