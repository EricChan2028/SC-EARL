#!/usr/bin/env python3
"""AAAI-27 corrective experiment, PRE-TEST-WINDOW edge variant (tag: cleangraph30_pretest).

Rationale (decided a priori, on methodological grounds): the deployment-realistic
graph uses ALL information available strictly before the first test date --
exactly the per-fold protocol the clean walk-forward already follows (edges from
prices.iloc[:i_tr] with i_tr = fold test start). The strict-train-only variant
(edges <= 2023-03-16, tag cleangraph30) is the conservative bound; this script
builds the pre-test variant (edges <= day before first test date, 2023-07-05).
Both are look-ahead-free: no test-period information enters the graph.

Writes data_cleangraph30_pretest/{supply_chain.csv,prices.csv,events.csv},
configs/uploaded_clean30_pretest.yaml, outputs/aaai_cleangraph30_pretest/.
Run from sckg_trade/:  python scripts/aaai_cleangraph30_pretest.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from scearl.utils import load_config, save_json, time_splits
from scearl.uploaded import _load_prices

OUT_DIR = "outputs/aaai_cleangraph30_pretest"
SRC_DIR = "data_uploaded"
DST_DIR = "data_cleangraph30_pretest"


def leadlag_cc(returns: pd.DataFrame, lag: int = 1) -> np.ndarray:
    # exact replica of scripts/aaai_cleangraph30_build.py (dropna convention,
    # byte-exact reproduction of the original file verified there)
    R = returns.values
    src_mat = R[:-lag]
    dst_mat = R[lag:]
    src_z = (src_mat - src_mat.mean(0)) / (src_mat.std(0) + 1e-9)
    dst_z = (dst_mat - dst_mat.mean(0)) / (dst_mat.std(0) + 1e-9)
    cc = (src_z.T @ dst_z) / src_z.shape[0]
    np.fill_diagonal(cc, 0.0)
    return cc


def directed_edges_from_cc(cc: np.ndarray, cols, topk: int = 6, min_w: float = 0.05):
    edges = []
    for i in range(len(cols)):
        order = np.argsort(-np.abs(cc[i]))[:topk]
        for j in order:
            w = float(abs(cc[i, j]))
            if w < min_w:
                continue
            rel = "supplies_to" if cc[i, j] > 0 else "buys_from"
            edges.append((cols[i], cols[j], rel, w))
    return edges


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(DST_DIR, exist_ok=True)
    cfg = load_config("configs/uploaded.yaml")
    prices = _load_prices(os.path.join(SRC_DIR, "prices.csv"), cfg)
    cols = list(prices.columns)
    sp = time_splits(prices.index, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    pretest_end = prices.index[sp.test[0] - 1]          # last day BEFORE first test date
    first_test = prices.index[sp.test[0]]

    prices_pre = prices.loc[:pretest_end]
    returns_pre = prices_pre.pct_change().dropna()
    cc = leadlag_cc(returns_pre)
    edges = directed_edges_from_cc(cc, cols)

    orig = pd.read_csv(os.path.join(SRC_DIR, "supply_chain.csv"),
                       dtype={"src": str, "dst": str})
    orig["src"] = orig["src"].str.zfill(6)
    orig["dst"] = orig["dst"].str.zfill(6)
    ind = orig[orig["relation"] == "same_industry"]

    rows = [dict(src=s, dst=d, relation=r, weight=round(w, 6)) for s, d, r, w in edges]
    out = pd.concat([pd.DataFrame(rows), ind], ignore_index=True)
    out.to_csv(os.path.join(DST_DIR, "supply_chain.csv"), index=False)
    for f in ("prices.csv", "events.csv"):
        shutil.copy(os.path.join(SRC_DIR, f), os.path.join(DST_DIR, f))

    # drift vs original directed set
    o_dir = orig[orig["relation"].isin(["supplies_to", "buys_from"])]
    oset = {(r.src, r.dst, r.relation) for r in o_dir.itertuples()}
    cset = {(s, d, r) for s, d, r, _ in edges}
    stats = dict(
        pretest_end=str(pretest_end.date()), first_test=str(first_test.date()),
        n_days_used=int(len(prices_pre)),
        n_directed_clean=len(cset), n_directed_orig=len(oset),
        jaccard=len(oset & cset) / len(oset | cset),
        counts={r: sum(1 for *_x, rr, _ in [(s, d, rr, w) for s, d, rr, w in edges] if rr == r)
                for r in ("supplies_to", "buys_from")},
    )
    save_json(stats, os.path.join(OUT_DIR, "graph_build_pretest.json"))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
