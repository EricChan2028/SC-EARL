#!/usr/bin/env python3
"""AAAI-27 revision (tag: fullscale_clean).

FULL-SCALE (500 stocks, 2018-2025) SC-EARL evaluation with a CLEAN train-only
supply-chain graph (no graph-construction look-ahead).

Differences vs scripts/aaai_fullscale.py (whose vectorized machinery was proven
bit-identical to the original pipeline in
outputs/aaai_fullscale/validation.json -- validate stage therefore skipped):

  1. Graph: data_cleanfull/supply_chain.csv -- directed supplies_to/buys_from
     edges rebuilt by scripts/aaai_fullscale_clean_edges.py on returns
     <= 2022-10-21 (train window) ONLY; the 1366 real same_industry rows are
     kept verbatim. The ROOT (leaky) construction was reproduced EXACTLY first
     (4000/4000 keys, max weight diff 6.9e-7 = CSV rounding).
  2. Walk-forward is CLEAN PER FOLD: for each anchored fold with test year Y,
     directed edges are rebuilt on returns < Y-01-01
     (data_cleanfull/supply_chain_fold{Y}.csv) and the decision stream is
     rebuilt under that fold's graph. No fold sees post-fold-train edges.
  3. Extra stage: main split with data.magnitude_mode="preevent"
     (event magnitude = trailing 20d vol before the event, killing
     event-day-magnitude look-ahead), same clean graph.

All decision math is imported from aaai_fullscale (itself importing the
library), so numbers are produced by the validated code path.

Outputs -> outputs/aaai_fullscale_clean/{stream_stats.json, main_split.json,
walkforward.json, legs_costs.json, preevent_main.json, results.json};
stream caches -> outputs/aaai_fullscale_clean/streams/*.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import aaai_fullscale as af  # noqa: E402  (validated vectorized machinery)
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.data import load_market  # noqa: E402
from scearl.uploaded import _load_edges, _load_events  # noqa: E402
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits  # noqa: E402

TAG = "fullscale_clean"
OUT = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))
STREAMS = ensure_dir(os.path.join(OUT, "streams"))
CACHE = "outputs/cache_fullscale_clean/llm_cache.json"
DATA = "data_cleanfull"
CFG_PATH = "configs/aaai_fullscale_clean.yaml"
FOLD_YEARS = (2020, 2021, 2022, 2023, 2024, 2025)

# Redirect the imported machinery's globals to THIS tag's private dirs.
af.OUT = OUT
af.CACHE = CACHE
af.SCRATCH = STREAMS


def get_stream(m, kg, cfg, tag):
    """Build (or load cached) columnar decision stream for the given market/KG."""
    npz = os.path.join(STREAMS, f"stream_{tag}.npz")
    if os.path.exists(npz):
        z = np.load(npz)
        S = {k: z[k] for k in z.files}
        S["meta"] = json.load(open(npz + ".meta.json"))
        print(f"[stream:{tag}] loaded cache: {S['meta']['n_rows']:,} rows")
        return S
    t0 = time.time()
    S = af.build_stream(m, kg, cfg)
    meta = S.pop("meta")
    np.savez_compressed(npz, **S)
    json.dump(meta, open(npz + ".meta.json", "w"))
    S["meta"] = meta
    print(f"[stream:{tag}] built in {time.time()-t0:.0f}s: {meta['n_rows']:,} rows")
    return S


def fold_market(m, cfg, year):
    """Market clone with the fold's clean edges and only events usable by the
    fold (train rows: t0 < Y-01-01; test rows: year == Y)."""
    epath = os.path.join(DATA, f"supply_chain_fold{year}.csv")
    edges = [e for e in _load_edges(epath) if e[0] in m.tickers and e[1] in m.tickers]
    ev = m.events[m.events["date"] < pd.Timestamp(f"{year + 1}-01-01")].reset_index(drop=True)
    return replace(m, edges=edges, events=ev), len(edges)


# --------------------------------------------------------------------------- #
def stage_build(cfg):
    print("=" * 70)
    print("[build] CLEAN main graph (directed edges fit on returns <= 2022-10-21)")
    t0 = time.time()
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = af.make_agent(cfg)
    sc_tab, dir_sup = af.build_llm_tables(ag, cfg)
    S = get_stream(m, kg, cfg, "main")
    obs, bucket = af.build_obs(S, m, kg, cfg, sc_tab)
    yrs, cnt = np.unique(S["year"], return_counts=True)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    stats = dict(
        n_stocks=m.n_stocks, n_days=len(m.dates), n_events_file=len(m.events),
        n_edges=len(m.edges), kg_stats=kg.stats(), **S["meta"],
        rows_per_year={int(y): int(c) for y, c in zip(yrs, cnt)},
        split_days=dict(train=list(sp.train), valid=list(sp.valid), test=list(sp.test)),
        split_dates=dict(
            train=[str(m.dates[sp.train[0]].date()), str(m.dates[sp.train[1] - 1].date())],
            valid=[str(m.dates[sp.valid[0]].date()), str(m.dates[sp.valid[1] - 1].date())],
            test=[str(m.dates[sp.test[0]].date()), str(m.dates[sp.test[1] - 1].date())]),
        rows_split=dict(
            train=int(((S["t0"] >= sp.train[0]) & (S["t0"] < sp.train[1])).sum()),
            valid=int(((S["t0"] >= sp.valid[0]) & (S["t0"] < sp.valid[1])).sum()),
            test=int(((S["t0"] >= sp.test[0]) & (S["t0"] < sp.test[1])).sum())),
        llm_cache_misses_so_far=af._QWEN_MISSES["n"],
        build_elapsed_s=round(time.time() - t0, 1),
    )
    save_json(stats, os.path.join(OUT, "stream_stats.json"))
    print(f"[build] rows: total={S['meta']['n_rows']:,} "
          f"train={stats['rows_split']['train']:,} valid={stats['rows_split']['valid']:,} "
          f"test={stats['rows_split']['test']:,}")
    return m, kg, ag, S, obs, bucket, sc_tab, dir_sup, sp, stats


# --------------------------------------------------------------------------- #
def stage_walkforward_clean(m, cfg, sc_tab, dir_sup):
    """Anchored yearly walk-forward with PER-FOLD clean graphs: fold with test
    year Y uses directed edges fit on returns < Y-01-01 for BOTH its train rows
    (t0 < Y-01-01) and its test rows (year == Y). Strictly point-in-time."""
    print("=" * 70)
    print("[walkfwd] anchored walk-forward 2020..2025, per-fold clean graphs")
    t_start = time.time()
    hold, txn = 3, cfg["rl"]["txn_cost"]
    years = m.dates.year.values
    folds = {}
    series = {"SC-EARL": [], "GraphOnly(cal)": [], "GraphOnly(raw)": [], "LLMOnly": []}
    for Y in FOLD_YEARS:
        mY, n_edges = fold_market(m, cfg, Y)
        kgY = SupplyChainKG(mY, cfg)
        S = get_stream(mY, kgY, cfg, f"fold{Y}")
        obs, bucket = af.build_obs(S, mY, kgY, cfg, sc_tab)
        i_start = int(np.searchsorted(years, Y))
        trm = S["t0"] < i_start
        tem = S["year"] == Y
        if trm.sum() < 50 or tem.sum() < 30:
            print(f"[walkfwd] {Y}: insufficient rows, skipped")
            continue
        g_tr = obs[trm, 0].astype(np.float64)
        p = af.fit_fusion_vec(g_tr, np.sign(obs[trm, 4].astype(np.float64)),
                              np.abs(obs[trm, 4].astype(np.float64)),
                              obs[trm, 5].astype(np.float64), S["fwd"][trm])
        gs = 1.0 if (np.sign(g_tr) * S["fwd"][trm]).mean() >= 0 else -1.0
        Ste = {k: S[k][tem] for k in ("pot", "etype", "hop")}
        fold = {"train_rows": int(trm.sum()), "test_rows": int(tem.sum()),
                "n_edges": n_edges, "edge_file": f"supply_chain_fold{Y}.csv",
                "fusion_params": vars(p), "graph_sign": gs}
        for label, name, prm in (("SC-EARL", "scearl", p),
                                 ("GraphOnly(cal)", "graph_cal", gs),
                                 ("GraphOnly(raw)", "graph_raw", None),
                                 ("LLMOnly", "llm_only", None)):
            a = af.policy_actions(name, obs[tem], Ste, dir_sup, bucket[tem],
                                  params=prm, seed=cfg["seed"])
            _, mm = af.eval_actions_vec(a, S["fwd"][tem], S["date_i8"][tem], txn, hold)
            fold[label] = {k: mm[k] for k in ("sharpe", "ann_return", "max_drawdown",
                                              "hit_rate", "n_traded", "n")}
            series[label].append(mm["sharpe"])
        folds[Y] = fold
        print(f"[walkfwd] {Y}: SC-EARL={fold['SC-EARL']['sharpe']:7.3f} "
              f"GraphCal={fold['GraphOnly(cal)']['sharpe']:7.3f} "
              f"LLMOnly={fold['LLMOnly']['sharpe']:7.3f} "
              f"(train {fold['train_rows']:,} / test {fold['test_rows']:,} rows, "
              f"{n_edges} edges)")

    summary = {}
    for k, v in series.items():
        v = np.asarray(v)
        summary[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=0)),
                          min=float(v.min()), max=float(v.max()),
                          per_fold=[float(x) for x in v])
    a = np.asarray(series["SC-EARL"])
    summary["scearl_wins_vs_graph_cal"] = int((a > np.asarray(series["GraphOnly(cal)"])).sum())
    summary["scearl_wins_vs_llm_only"] = int((a > np.asarray(series["LLMOnly"])).sum())
    summary["n_folds"] = int(len(a))
    out = dict(protocol="per-fold clean graphs (directed edges fit on returns "
                        "< first day of test year; same_industry static)",
               folds=folds, summary=summary,
               elapsed_s=round(time.time() - t_start, 1))
    save_json(out, os.path.join(OUT, "walkforward.json"))
    print(f"[walkfwd] SC-EARL mean={summary['SC-EARL']['mean']:.3f}"
          f"+-{summary['SC-EARL']['std']:.3f} | wins vs GraphCal "
          f"{summary['scearl_wins_vs_graph_cal']}/{summary['n_folds']}, vs LLMOnly "
          f"{summary['scearl_wins_vs_llm_only']}/{summary['n_folds']} "
          f"({out['elapsed_s']}s)")
    return out


# --------------------------------------------------------------------------- #
def stage_preevent(m, kg, cfg, sc_tab, dir_sup, sp):
    """Main split repeated with magnitude_mode='preevent' (event magnitude =
    trailing 20d vol * sqrt(3), known strictly before the event day). Same
    clean graph; fusion-family policies only (small variant table)."""
    print("=" * 70)
    print("[preevent] main split with magnitude_mode=preevent (clean graph)")
    t_start = time.time()
    hold, txn = 3, cfg["rl"]["txn_cost"]
    ev = _load_events(os.path.join(DATA, "events.csv"), m.prices, mag_mode="preevent")
    ev = ev[ev["ticker"].isin(m.tickers)].reset_index(drop=True)
    mP = replace(m, events=ev)
    S = get_stream(mP, kg, cfg, "preevent")
    obs, bucket = af.build_obs(S, mP, kg, cfg, sc_tab)
    trm = (S["t0"] >= sp.train[0]) & (S["t0"] < sp.train[1])
    tem = (S["t0"] >= sp.test[0]) & (S["t0"] < sp.test[1])
    Ste = {k: S[k][tem] for k in ("pot", "etype", "hop", "fwd", "date_i8")}
    g_tr = obs[trm, 0].astype(np.float64)
    p = af.fit_fusion_vec(g_tr, np.sign(obs[trm, 4].astype(np.float64)),
                          np.abs(obs[trm, 4].astype(np.float64)),
                          obs[trm, 5].astype(np.float64), S["fwd"][trm])
    gs = 1.0 if (np.sign(g_tr) * S["fwd"][trm]).mean() >= 0 else -1.0
    prop_hit = af.prop_hit_vec(Ste["etype"], Ste["pot"], Ste["fwd"],
                               cfg["events"]["types"])
    table = {}
    for label, name, prm in (("SC-EARL (KG+LLM gate)", "scearl", p),
                             ("GraphOnly (calibrated sign)", "graph_cal", gs),
                             ("GraphOnly (raw)", "graph_raw", None),
                             ("LLMOnly", "llm_only", None),
                             ("BuyHold", "buyhold", None),
                             ("Random", "random", None)):
        a = af.policy_actions(name, obs[tem], Ste, dir_sup, bucket[tem],
                              params=prm, seed=cfg["seed"])
        _, mm = af.eval_actions_vec(a, Ste["fwd"], Ste["date_i8"], txn, hold)
        mm["propagation_hit_rate"] = prop_hit
        table[label] = mm
        print(f"[{label:28s}] Sharpe={mm['sharpe']:7.3f} AnnRet={mm['ann_return']:8.3%} "
              f"Hit={mm['hit_rate']:.3f} traded={mm['n_traded']:,}/{mm['n']:,}")
    out = dict(magnitude_mode="preevent", table=table, fusion_params=vars(p),
               graph_sign_calibrated=gs, train_rows=int(trm.sum()),
               test_rows=int(tem.sum()), elapsed_s=round(time.time() - t_start, 1))
    save_json(out, os.path.join(OUT, "preevent_main.json"))
    print(f"[preevent] done ({out['elapsed_s']}s) -> preevent_main.json")
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ppo", action="store_true")
    ap.add_argument("--skip-mdgnn", action="store_true")
    args = ap.parse_args()
    t_all = time.time()

    cfg = load_config(CFG_PATH)
    cfg["agent"]["cache_path"] = CACHE
    m, kg, ag, S, obs, bucket, sc_tab, dir_sup, sp, stats = stage_build(cfg)
    main_out, actions_store, Ste = af.stage_main(
        m, kg, ag, S, obs, bucket, dir_sup, sp, cfg,
        skip_ppo=args.skip_ppo, skip_mdgnn=args.skip_mdgnn)
    wf_out = stage_walkforward_clean(m, cfg, sc_tab, dir_sup)
    lc_out = af.stage_legs_costs(actions_store, Ste, cfg)
    pe_out = stage_preevent(m, kg, cfg, sc_tab, dir_sup, sp)

    ag.flush()  # persist any new cache entries to the PRIVATE copy only
    edge_drift = json.load(open(os.path.join(OUT, "edge_drift.json")))
    combined = dict(
        tag=TAG, config=CFG_PATH,
        graph="data_cleanfull/supply_chain.csv (directed edges train-window only)",
        llm_cache_misses_total=af._QWEN_MISSES["n"],
        edge_drift_main=edge_drift["main_clean_drift_vs_leaky"],
        stream_stats=stats, main_split=main_out["table"],
        fusion_params=main_out["fusion_params"],
        walkforward=wf_out, legs_costs=lc_out, preevent_main=pe_out,
        leaky_reference=dict(
            source="outputs/aaai_timing/results_full.json (full-window graph)",
            scearl_same_day_sharpe=5.811321, scearl_delayed_sharpe=2.123735,
            graphonly_same_day_sharpe=1.353464, graphonly_delayed_sharpe=-0.180925),
        total_elapsed_s=round(time.time() - t_all, 1),
    )
    save_json(combined, os.path.join(OUT, "results.json"))
    print("=" * 70)
    print(f"[done] total {combined['total_elapsed_s']}s | "
          f"LLM cache misses: {af._QWEN_MISSES['n']} | results -> {OUT}/results.json")


if __name__ == "__main__":
    main()
