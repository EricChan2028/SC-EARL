#!/usr/bin/env python3
"""AAAI-27 corrective experiment (tag: cleangraph30), steps 1-3.

1. REVERSE-ENGINEER the existing 30-stock supply_chain.csv directed-edge
   construction: recompute the lag-1 lead-lag cross-correlation (the exact
   `scearl.ashare._edges_proxy` recipe) on the FULL 484-day return panel and
   verify weight == |cc| / relation == sign(cc); infer topk and the min-weight
   threshold from out-degree stats; then reproduce the file's directed edge set
   EXACTLY with the inferred recipe.
2. BUILD the CLEAN graph: same recipe, returns restricted to the strict TRAIN
   window (dates <= 2023-03-16, the last train day of the 0.6/0.15/0.25
   chronological split). same_industry rows are copied byte-identical from the
   original file. Writes data_cleangraph30/supply_chain.csv and copies
   prices.csv + events.csv unchanged.
3. DRIFT stats: edge counts, Jaccard overlap of (src,dst,relation), weight
   correlation on intersecting pairs, relation flips.

Output: outputs/aaai_cleangraph30/graph_build.json
Run from sckg_trade/:  python scripts/aaai_cleangraph30_build.py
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

OUT_DIR = "outputs/aaai_cleangraph30"
SRC_DIR = "data_uploaded"
DST_DIR = "data_cleangraph30"
TRAIN_END = "2023-03-16"          # verified: outputs/aaai_timing/results_30stock.json


# --------------------------------------------------------------------------- #
def leadlag_cc(returns: pd.DataFrame, lag: int = 1) -> np.ndarray:
    """Exact replica of the cc computation in scearl.ashare._edges_proxy.

    NOTE the one deviation from the in-repo _edges_proxy: the file's return
    panel was built with prices.pct_change().dropna() (first NaN row DROPPED,
    483 rows), not .fillna(0.0) (484 rows with a leading zero row). Verified by
    exhaustive variant search: dropna reproduces the original directed edge set
    BYTE-EXACTLY (169/169 triples, all round(|cc|,6) weights equal); fillna(0)
    matches only 168/169 triples with max weight diff 0.002.
    """
    R = returns.values
    src_mat = R[:-lag]
    dst_mat = R[lag:]
    src_z = (src_mat - src_mat.mean(0)) / (src_mat.std(0) + 1e-9)
    dst_z = (dst_mat - dst_mat.mean(0)) / (dst_mat.std(0) + 1e-9)
    cc = (src_z.T @ dst_z) / src_z.shape[0]
    np.fill_diagonal(cc, 0.0)
    return cc


def directed_edges_from_cc(cc: np.ndarray, cols, topk: int, min_w: float):
    """Exact replica of the directed-edge loop in _edges_proxy."""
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


def fmt_w(w: float) -> str:
    """Weight formatting used by the original file (float repr of round(w,6))."""
    return repr(round(w, 6))


# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {}

    cfg = load_config("configs/uploaded.yaml")
    prices = _load_prices(os.path.join(SRC_DIR, "prices.csv"), cfg)
    returns = prices.pct_change().dropna()      # dropna: see leadlag_cc docstring
    cols = list(prices.columns)
    report["panel"] = dict(n_stocks=len(cols), n_days=int(len(prices)),
                           first=str(prices.index[0].date()),
                           last=str(prices.index[-1].date()))

    sp = time_splits(prices.index, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    train_end_date = prices.index[sp.train[1] - 1]
    assert str(train_end_date.date()) == TRAIN_END, f"train end {train_end_date} != {TRAIN_END}"
    report["split"] = dict(train=[str(prices.index[sp.train[0]].date()), TRAIN_END],
                           test=[str(prices.index[sp.test[0]].date()),
                                 str(prices.index[sp.test[1] - 1].date())],
                           i_train_end_excl=int(sp.train[1]))

    # ---------------- original file ---------------------------------------- #
    orig = pd.read_csv(os.path.join(SRC_DIR, "supply_chain.csv"),
                       dtype={"src": str, "dst": str})
    orig["src"] = orig["src"].str.zfill(6)
    orig["dst"] = orig["dst"].str.zfill(6)
    o_dir = orig[orig["relation"].isin(["supplies_to", "buys_from"])].copy()
    o_ind = orig[orig["relation"] == "same_industry"].copy()
    report["original_counts"] = dict(orig["relation"].value_counts())
    report["original_counts"] = {k: int(v) for k, v in report["original_counts"].items()}

    # ---------------- STEP 1: reverse-engineer ----------------------------- #
    cc_full = leadlag_cc(returns)
    idx = {c: i for i, c in enumerate(cols)}
    recomputed, matched = [], []
    for _, r in o_dir.iterrows():
        c = cc_full[idx[r["src"]], idx[r["dst"]]]
        recomputed.append(abs(c))
        sign_rel = "supplies_to" if c > 0 else "buys_from"
        matched.append(sign_rel == r["relation"])
    recomputed = np.asarray(recomputed)
    fw = o_dir["weight"].values.astype(float)
    report["step1_weight_check"] = dict(
        n_directed=int(len(o_dir)),
        corr_fileweight_vs_abscc=float(np.corrcoef(fw, recomputed)[0, 1]),
        max_absdiff=float(np.max(np.abs(fw - recomputed))),
        frac_within_0p01=float(np.mean(np.abs(fw - recomputed) < 0.01)),
        sign_convention_match=float(np.mean(matched)),
    )

    outdeg = o_dir.groupby("src").size()
    report["step1_outdeg"] = dict(min=int(outdeg.min()), max=int(outdeg.max()),
                                  mean=float(outdeg.mean()),
                                  n_sources=int(len(outdeg)),
                                  min_file_weight=float(fw.min()))

    # try to reproduce the directed edge set exactly for candidate topk
    file_set = {(r["src"], r["dst"], r["relation"], round(float(r["weight"]), 6))
                for _, r in o_dir.iterrows()}
    repro = {}
    exact_topk = None
    for tk in range(int(outdeg.max()), int(outdeg.max()) + 5):
        cand = directed_edges_from_cc(cc_full, cols, topk=tk, min_w=0.05)
        cand_set = {(a, b, rel, round(w, 6)) for a, b, rel, w in cand}
        repro[tk] = dict(n_edges=len(cand_set),
                         set_equal=cand_set == file_set,
                         n_missing=len(file_set - cand_set),
                         n_extra=len(cand_set - file_set))
        if cand_set == file_set and exact_topk is None:
            exact_topk = tk
    report["step1_reproduction_by_topk"] = repro
    report["step1_recipe"] = dict(
        lag=1, weight="abs(lead-lag cc)", sign="cc>0 -> supplies_to else buys_from",
        min_weight=0.05, topk=exact_topk,
        note="exact reproduction of the file's directed edge set" if exact_topk
        else "NO exact reproduction found -- inspect repro table")
    print("[step1]", json.dumps(report["step1_recipe"]))
    print("[step1] weight check:", report["step1_weight_check"])

    if exact_topk is None:
        # fall back: also try lower topk in case max out-degree < topk due to 0.05 cut
        for tk in range(4, int(outdeg.max())):
            cand = directed_edges_from_cc(cc_full, cols, topk=tk, min_w=0.05)
            cand_set = {(a, b, rel, round(w, 6)) for a, b, rel, w in cand}
            repro[tk] = dict(n_edges=len(cand_set), set_equal=cand_set == file_set,
                             n_missing=len(file_set - cand_set),
                             n_extra=len(cand_set - file_set))
            if cand_set == file_set:
                exact_topk = tk
                report["step1_recipe"]["topk"] = tk
                report["step1_recipe"]["note"] = "exact reproduction (low topk)"
                break

    assert exact_topk is not None, f"could not reproduce edge set: {repro}"

    # ---------------- STEP 2: clean edges (train window only) --------------- #
    prices_tr = prices.loc[:train_end_date]
    returns_tr = prices_tr.pct_change().dropna()   # same recipe, train window only
    report["clean_window"] = dict(n_days=int(len(prices_tr)),
                                  first=str(prices_tr.index[0].date()),
                                  last=str(prices_tr.index[-1].date()))
    cc_tr = leadlag_cc(returns_tr)
    clean_dir = directed_edges_from_cc(cc_tr, cols, topk=exact_topk, min_w=0.05)

    # write: directed rows (formatted like the original) + byte-identical
    # same_industry rows, globally sorted by (src, dst) like the original file.
    with open(os.path.join(SRC_DIR, "supply_chain.csv"), "r", encoding="utf-8") as f:
        orig_lines = f.read().splitlines()
    header = orig_lines[0]
    ind_lines = [ln for ln in orig_lines[1:] if ",same_industry," in ln]
    dir_lines = [f"{a},{b},{rel},{fmt_w(w)}" for a, b, rel, w in clean_dir]
    all_lines = sorted(ind_lines + dir_lines, key=lambda ln: (ln.split(",")[0], ln.split(",")[1]))
    os.makedirs(DST_DIR, exist_ok=True)
    with open(os.path.join(DST_DIR, "supply_chain.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write(header + "\n" + "\n".join(all_lines) + "\n")
    shutil.copyfile(os.path.join(SRC_DIR, "prices.csv"), os.path.join(DST_DIR, "prices.csv"))
    shutil.copyfile(os.path.join(SRC_DIR, "events.csv"), os.path.join(DST_DIR, "events.csv"))
    # sanity: same_industry rows byte-identical
    with open(os.path.join(DST_DIR, "supply_chain.csv"), "r", encoding="utf-8") as f:
        new_lines = f.read().splitlines()
    new_ind = [ln for ln in new_lines[1:] if ",same_industry," in ln]
    assert sorted(new_ind) == sorted(ind_lines), "same_industry rows changed!"
    report["clean_counts"] = dict(
        supplies_to=sum(1 for e in clean_dir if e[2] == "supplies_to"),
        buys_from=sum(1 for e in clean_dir if e[2] == "buys_from"),
        same_industry=len(ind_lines),
        total=len(clean_dir) + len(ind_lines))
    print("[step2] clean counts:", report["clean_counts"])

    # ---------------- STEP 3: drift stats ----------------------------------- #
    o_pairs_rel = {(r["src"], r["dst"], r["relation"]) for _, r in o_dir.iterrows()}
    c_pairs_rel = {(a, b, rel) for a, b, rel, _ in clean_dir}
    o_pairs = {(a, b) for a, b, _ in o_pairs_rel}
    c_pairs = {(a, b) for a, b, _ in c_pairs_rel}
    inter_rel = o_pairs_rel & c_pairs_rel
    inter_pairs = o_pairs & c_pairs
    o_w = {(r["src"], r["dst"]): float(r["weight"]) for _, r in o_dir.iterrows()}
    c_w = {(a, b): w for a, b, _, w in clean_dir}
    o_rel = {(r["src"], r["dst"]): r["relation"] for _, r in o_dir.iterrows()}
    c_rel = {(a, b): rel for a, b, _, rel in
             [(a, b, w, rel) for a, b, rel, w in clean_dir]}
    flips = [p for p in inter_pairs if o_rel[p] != c_rel[p]]
    ws = np.array([[o_w[p], c_w[p]] for p in sorted(inter_pairs)])
    report["step3_drift"] = dict(
        directed_original=len(o_pairs_rel), directed_clean=len(c_pairs_rel),
        jaccard_src_dst_relation=float(len(inter_rel) / len(o_pairs_rel | c_pairs_rel)),
        jaccard_src_dst=float(len(inter_pairs) / len(o_pairs | c_pairs)),
        n_common_pairs=len(inter_pairs),
        n_relation_flips=len(flips),
        flipped_pairs=sorted(flips),
        weight_corr_common_pairs=float(np.corrcoef(ws[:, 0], ws[:, 1])[0, 1]) if len(ws) > 2 else None,
        n_pairs_only_original=len(o_pairs - c_pairs),
        n_pairs_only_clean=len(c_pairs - o_pairs),
    )
    # correlation of the underlying cc matrices (train vs full), off-diagonal
    mask = ~np.eye(len(cols), dtype=bool)
    report["step3_cc_matrix_corr_train_vs_full"] = float(
        np.corrcoef(cc_full[mask], cc_tr[mask])[0, 1])
    print("[step3] drift:", {k: v for k, v in report["step3_drift"].items()
                             if k != "flipped_pairs"})
    print("[step3] cc(train) vs cc(full) corr:", report["step3_cc_matrix_corr_train_vs_full"])

    save_json(report, os.path.join(OUT_DIR, "graph_build.json"))
    print(f"[done] -> {OUT_DIR}/graph_build.json ; clean data in {DST_DIR}/")


if __name__ == "__main__":
    main()
