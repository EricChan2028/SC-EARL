#!/usr/bin/env python3
"""AAAI-27 revision (tag: fullscale_clean) -- STEP 1: rebuild the directed
supply-chain edges WITHOUT look-ahead.

Provenance checks proved data_fullsample_audit/supply_chain.csv directed edges
(supplies_to/buys_from) are the `scearl.ashare._edges_proxy` lag-1 lead-lag
cross-correlation proxy computed on the FULL 2018-2025 window (look-ahead).

This script:
  1. REPRODUCES the ROOT file construction exactly and asserts it
     (recipe: returns = prices.pct_change().iloc[1:] (drop first row, no
     fillna); z-score with ddof=0 + 1e-9 eps; cc = src_z.T@dst_z/T; per-source
     top-8 by |cc|; NO binding min-weight filter; weight=|cc|;
     cc>0 -> supplies_to, cc<0 -> buys_from).
  2. Rebuilds directed edges on the TRAIN window only
     (dates <= 2022-10-21, the 60% chronological train end).
  3. Rebuilds directed edges per anchored walk-forward fold
     (dates < Y-01-01 for test year Y in 2020..2025).
  4. Keeps the 1366 same_industry rows byte-identical (real industry
     classification, no leakage).
  5. Writes data_cleanfull/{supply_chain.csv, supply_chain_fold{Y}.csv,
     prices.csv, events.csv} and outputs/aaai_fullscale_clean/edge_drift.json.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.path.join(REPO, "data_fullsample_audit")
os.chdir(REPO)
sys.path.insert(0, REPO)

from scearl.utils import ensure_dir, save_json, time_splits

OUT = ensure_dir("outputs/aaai_fullscale_clean")
DATA = ensure_dir("data_cleanfull")
FOLD_YEARS = (2020, 2021, 2022, 2023, 2024, 2025)


def load_prices():
    """Mirror scearl.uploaded._load_prices with the fullscale config."""
    df = pd.read_csv(os.path.join(ROOT, "prices.csv"))
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df.columns = [str(c).strip().split(".")[0].zfill(6) for c in df.columns]
    df = df[(df.index >= "2018-01-01") & (df.index <= "2025-12-31")]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, thresh=int(0.8 * len(df))).ffill().dropna()
    return df


def directed_edges(returns: pd.DataFrame, topk: int = 8) -> pd.DataFrame:
    """Verbatim `_edges_proxy` lead-lag math (lag=1) on the given return rows.
    Min-weight filter intentionally ABSENT: verified non-binding in ROOT file
    (min file weight 0.0406 < the code's 0.05; all 500 sources have exactly 8)."""
    cols = list(returns.columns)
    R = returns.values
    src_mat, dst_mat = R[:-1], R[1:]
    src_z = (src_mat - src_mat.mean(0)) / (src_mat.std(0) + 1e-9)
    dst_z = (dst_mat - dst_mat.mean(0)) / (dst_mat.std(0) + 1e-9)
    cc = (src_z.T @ dst_z) / src_z.shape[0]
    np.fill_diagonal(cc, 0.0)
    rows = []
    for i in range(len(cols)):
        order = np.argsort(-np.abs(cc[i]))[:topk]
        for j in order:
            w = float(abs(cc[i, j]))
            rel = "supplies_to" if cc[i, j] > 0 else "buys_from"
            rows.append((cols[i], cols[j], rel, w))
    return pd.DataFrame(rows, columns=["src", "dst", "relation", "weight"])


def drift(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Directed-edge drift stats a (reference) vs b (candidate)."""
    ka = set(zip(a.src, a.dst, a.relation))
    kb = set(zip(b.src, b.dst, b.relation))
    pa = set(zip(a.src, a.dst))
    pb = set(zip(b.src, b.dst))
    common_pairs = pa & pb
    am = a.set_index(["src", "dst"])
    bm = b.set_index(["src", "dst"])
    cp = sorted(common_pairs)
    wa = am.loc[cp, "weight"].values.astype(float)
    wb = bm.loc[cp, "weight"].values.astype(float)
    ra = am.loc[cp, "relation"].values
    rb = bm.loc[cp, "relation"].values
    flips = int((ra != rb).sum())
    return dict(
        n_ref=len(a), n_cand=len(b),
        counts_ref=a.relation.value_counts().to_dict(),
        counts_cand=b.relation.value_counts().to_dict(),
        jaccard_pairs=len(common_pairs) / len(pa | pb),
        jaccard_keyed=len(ka & kb) / len(ka | kb),
        n_common_pairs=len(common_pairs),
        relation_flips_on_common=flips,
        relation_flip_frac=flips / max(1, len(common_pairs)),
        weight_corr_on_common=float(np.corrcoef(wa, wb)[0, 1]),
        weight_mean_absdiff_on_common=float(np.abs(wa - wb).mean()),
    )


def write_sc(path: str, directed: pd.DataFrame, same_ind_raw: pd.DataFrame):
    d = directed.copy()
    d["weight"] = d["weight"].map(lambda x: f"{x:.6f}")
    out = pd.concat([same_ind_raw, d[["src", "dst", "relation", "weight"]]],
                    ignore_index=True)
    out.to_csv(path, index=False)


def main():
    prices = load_prices()
    assert prices.shape == (1942, 500), prices.shape
    rets = prices.pct_change().iloc[1:]  # drop-first, NOT fillna(0) -- exact recipe

    # --- reference file ---
    sc_raw = pd.read_csv(os.path.join(ROOT, "supply_chain.csv"), dtype=str)
    sc = sc_raw.copy()
    sc["src"] = sc["src"].str.zfill(6)
    sc["dst"] = sc["dst"].str.zfill(6)
    file_dir = sc[sc.relation.isin(["supplies_to", "buys_from"])].copy()
    file_dir["weight"] = file_dir["weight"].astype(float)
    same_ind_raw = sc_raw[sc_raw.relation == "same_industry"].copy()
    same_ind_raw["src"] = same_ind_raw["src"].str.zfill(6)
    same_ind_raw["dst"] = same_ind_raw["dst"].str.zfill(6)
    assert len(same_ind_raw) == 1366, len(same_ind_raw)

    # --- 1. exact reproduction of the ROOT (leaky) construction ---
    repro = directed_edges(rets)
    kf = set(zip(file_dir.src, file_dir.dst, file_dir.relation))
    kr = set(zip(repro.src, repro.dst, repro.relation))
    fm = file_dir.set_index(["src", "dst", "relation"]).weight
    rm = repro.set_index(["src", "dst", "relation"]).weight
    inter = sorted(kf & kr)
    maxdw = float(np.abs(fm.loc[inter].values - rm.loc[inter].values).max())
    repro_ok = (kf == kr) and maxdw < 1e-6
    print(f"[repro] full-window reproduction: keys {len(inter)}/{len(kf)} "
          f"max|dw|={maxdw:.2e} -> {'EXACT' if repro_ok else 'MISMATCH'}")
    assert repro_ok, "cannot reproduce ROOT construction -- aborting"

    # --- 2. train-only rebuild (main split) ---
    sp = time_splits(prices.index, 0.6, 0.15)
    train_end = prices.index[sp.train[1] - 1]
    assert str(train_end.date()) == "2022-10-21", train_end
    clean = directed_edges(rets[rets.index <= train_end])
    write_sc(os.path.join(DATA, "supply_chain.csv"), clean, same_ind_raw)

    # --- 3. per-fold rebuilds for anchored walk-forward ---
    fold_info = {}
    for Y in FOLD_YEARS:
        sub = rets[rets.index < pd.Timestamp(f"{Y}-01-01")]
        fe = directed_edges(sub)
        write_sc(os.path.join(DATA, f"supply_chain_fold{Y}.csv"), fe, same_ind_raw)
        fold_info[Y] = dict(
            n_return_rows=len(sub),
            last_date=str(sub.index.max().date()),
            drift_vs_leaky=drift(file_dir, fe),
            drift_vs_main_clean=drift(clean, fe),
        )
        print(f"[fold {Y}] {len(fe)} directed edges on returns "
              f"<= {sub.index.max().date()}")

    # --- 4. copy prices/events unchanged ---
    for f in ("prices.csv", "events.csv"):
        shutil.copyfile(os.path.join(ROOT, f), os.path.join(DATA, f))

    stats = dict(
        recipe="lag-1 lead-lag cc on pct_change().iloc[1:]; z-score ddof=0 eps=1e-9; "
               "cc=src_z.T@dst_z/T; per-source top-8 by |cc|; weight=|cc|; "
               "cc>0=supplies_to cc<0=buys_from; same_industry rows kept verbatim",
        reproduction=dict(exact=bool(repro_ok), n_keys=len(inter),
                          max_weight_absdiff=maxdw),
        train_end=str(train_end.date()),
        n_train_return_rows=int((rets.index <= train_end).sum()),
        main_clean_drift_vs_leaky=drift(file_dir, clean),
        folds=fold_info,
    )
    save_json(stats, os.path.join(OUT, "edge_drift.json"))
    md = stats["main_clean_drift_vs_leaky"]
    print(f"[clean-main] {len(clean)} directed edges | vs leaky: "
          f"jaccard(pairs)={md['jaccard_pairs']:.3f} keyed={md['jaccard_keyed']:.3f} "
          f"flips={md['relation_flips_on_common']}/{md['n_common_pairs']} "
          f"w_corr={md['weight_corr_on_common']:.3f}")
    print(f"[done] -> {DATA}/ and {OUT}/edge_drift.json")


if __name__ == "__main__":
    main()
