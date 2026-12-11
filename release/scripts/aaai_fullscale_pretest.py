#!/usr/bin/env python3
"""AAAI-27 revision (tag: fullscale_pretest).

Full-scale main split with PRE-TEST-WINDOW directed edges: lead-lag edges fit
on ALL returns strictly before the first test date (2023-12-28 cutoff), i.e.
the deployment-realistic spec, consistent with the per-fold protocol of the
clean walk-forward (edges < first day of each test year). Committed a priori
as the paper's primary spec; the strict-train variant (edges <= 2022-10-21,
tag fullscale_clean) is the conservative robustness row.

Reuses the validated machinery of aaai_fullscale / aaai_fullscale_clean.
Outputs -> outputs/aaai_fullscale_pretest/{edge_drift_pretest.json,
main_split.json, legs_costs.json, results.json}. Walk-forward and preevent are
NOT rerun (the fullscale_clean walk-forward is already per-fold pre-test, and
the magnitude result is spec-independent).

Run from anywhere:  python scripts/aaai_fullscale_pretest.py [--skip-mdgnn]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import aaai_fullscale as af  # noqa: E402
import aaai_fullscale_clean_edges as ed  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.data import load_market  # noqa: E402
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits  # noqa: E402

TAG = "fullscale_pretest"
OUT = ensure_dir(os.path.join("outputs", f"aaai_{TAG}"))
STREAMS = ensure_dir(os.path.join(OUT, "streams"))
CACHE = "outputs/cache_fullscale_pretest/llm_cache.json"
DATA = "data_cleanfull"
CFG_PATH = "configs/aaai_fullscale_clean.yaml"

af.OUT = OUT
af.CACHE = CACHE
af.SCRATCH = STREAMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ppo", action="store_true")
    ap.add_argument("--skip-mdgnn", action="store_true")
    args = ap.parse_args()
    t_all = time.time()

    # private cache seeded from the clean run's cache (has all combos so far)
    ensure_dir(os.path.dirname(CACHE))
    if not os.path.exists(CACHE):
        src = "outputs/cache_fullscale_clean/llm_cache.json"
        if os.path.exists(src):
            shutil.copy(src, CACHE)
            print(f"[cache] seeded from {src}")
        else:
            shutil.copy("data_frozen_reasoner/qwen-plus.json", CACHE)
            print("[cache] seeded from released frozen table")

    # ---- build pre-test edges -------------------------------------------- #
    prices = ed.load_prices()
    cfg = load_config(CFG_PATH)
    cfg["agent"]["cache_path"] = CACHE
    sp = time_splits(prices.index, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    pretest_end = prices.index[sp.test[0] - 1]
    print(f"[edges] pre-test cutoff: {pretest_end.date()} "
          f"(first test day {prices.index[sp.test[0]].date()})")
    rets = prices.pct_change().iloc[1:]
    clean = ed.directed_edges(rets[rets.index <= pretest_end])

    root_sc = pd.read_csv(os.path.join("data_fullsample_audit", "supply_chain.csv"),
                          dtype={"src": str, "dst": str})
    root_sc["src"] = root_sc["src"].str.zfill(6)
    root_sc["dst"] = root_sc["dst"].str.zfill(6)
    same_ind = root_sc[root_sc["relation"] == "same_industry"]
    leaky_dir = root_sc[root_sc["relation"].isin(["supplies_to", "buys_from"])]

    epath = os.path.join(DATA, "supply_chain_pretest.csv")
    ed.write_sc(epath, clean, same_ind)
    stats = dict(pretest_end=str(pretest_end.date()),
                 n_return_rows=int((rets.index <= pretest_end).sum()),
                 drift_vs_leaky=ed.drift(leaky_dir, clean))
    save_json(stats, os.path.join(OUT, "edge_drift_pretest.json"))
    print(f"[edges] {len(clean)} directed; jaccard vs leaky "
          f"{stats['drift_vs_leaky']['jaccard_keyed']:.3f}")

    # ---- build market/stream with pretest graph -------------------------- #
    set_seed(cfg["seed"])
    cfg["data"]["upload_dir"] = DATA  # ensure prices/events from clean dir
    m = load_market(cfg)
    # swap edges for pretest set
    from scearl.uploaded import _load_edges
    from dataclasses import replace
    edges = [e for e in _load_edges(epath) if e[0] in m.tickers and e[1] in m.tickers]
    m = replace(m, edges=edges)
    kg = SupplyChainKG(m, cfg)
    ag = af.make_agent(cfg)
    sc_tab, dir_sup = af.build_llm_tables(ag, cfg)

    npz = os.path.join(STREAMS, "stream_pretest.npz")
    if os.path.exists(npz):
        z = np.load(npz)
        S = {k: z[k] for k in z.files}
        S["meta"] = json.load(open(npz + ".meta.json"))
        print(f"[stream] loaded cache: {S['meta']['n_rows']:,} rows")
    else:
        t0 = time.time()
        S = af.build_stream(m, kg, cfg)
        meta = S.pop("meta")
        np.savez_compressed(npz, **S)
        json.dump(meta, open(npz + ".meta.json", "w"))
        S["meta"] = meta
        print(f"[stream] built in {time.time()-t0:.0f}s: {meta['n_rows']:,} rows")

    obs, bucket = af.build_obs(S, m, kg, cfg, sc_tab)
    sp_m = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])

    main_out, actions_store, Ste = af.stage_main(
        m, kg, ag, S, obs, bucket, dir_sup, sp_m, cfg,
        skip_ppo=args.skip_ppo, skip_mdgnn=args.skip_mdgnn)
    lc_out = af.stage_legs_costs(actions_store, Ste, cfg)

    ag.flush()
    combined = dict(
        tag=TAG, config=CFG_PATH, graph=epath,
        pretest_cutoff=str(pretest_end.date()),
        llm_cache_misses_total=af._QWEN_MISSES["n"],
        edge_drift=stats, main_split=main_out["table"],
        fusion_params=main_out["fusion_params"], legs_costs=lc_out,
        total_elapsed_s=round(time.time() - t_all, 1),
    )
    save_json(combined, os.path.join(OUT, "results.json"))
    print(f"[done] total {combined['total_elapsed_s']}s -> {OUT}/results.json")


if __name__ == "__main__":
    main()
