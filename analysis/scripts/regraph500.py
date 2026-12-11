"""Rebuild the 500-stock lead-lag graphs (pre-test and full-sample) from raw prices; read-only."""
import csv
import json
import sys

import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]


def load_prices(path):
    with open(path, encoding="utf8") as f:
        rows = list(csv.reader(f))
    head = rows[0][1:]
    dates = [r[0] for r in rows[1:]]
    P = np.array([[float(x) if x else np.nan for x in r[1:]] for r in rows[1:]])
    return head, dates, P


def load_edges(path):
    with open(path, encoding="utf8") as f:
        return [(r["src"], r["dst"], r["relation"], float(r["weight"])) for r in csv.DictReader(f)]


def leadlag(P, ddof=1):
    R = P[1:] / P[:-1] - 1.0
    S, D = R[:-1], R[1:]
    S = (S - S.mean(0)) / S.std(0, ddof=ddof)
    D = (D - D.mean(0)) / D.std(0, ddof=ddof)
    C = S.T @ D / (len(S) - 1)
    np.fill_diagonal(C, 0.0)
    return C


def build(C, tick, topk, minw):
    E = {}
    for i in range(len(tick)):
        order = np.argsort(-np.abs(C[i]), kind="stable")
        kept = 0
        for j in order:
            if kept >= topk:
                break
            if j == i or abs(C[i, j]) < minw:
                continue
            E[(tick[i], tick[j])] = ("supplies_to" if C[i, j] > 0 else "buys_from", abs(C[i, j]))
            kept += 1
    return E


def compare(mine, released):
    rel = {(s, d): (r, w) for s, d, r, w in released if r in ("supplies_to", "buys_from")}
    common = set(mine) & set(rel)
    werr = max((abs(mine[k][1] - rel[k][1]) for k in common), default=float("nan"))
    return {"n_mine": len(mine), "n_released": len(rel), "n_common": len(common),
            "set_equal": set(mine) == set(rel), "relation_flips": sum(mine[k][0] != rel[k][0] for k in common),
            "max_weight_absdiff": werr}


tick, dates, P = load_prices(ROOT + "/data_cleanfull/prices.csv")
assert not np.isnan(P).any(), "missing prices"
i_test = dates.index("2023-12-29")            # first test day of the full-scale split
rep = {"n_days": len(dates), "n_stocks": len(tick), "first_test": dates[i_test], "pretest_rows": i_test}
cands = {}
for name, (a, b, ref) in {"pretest": (0, i_test, "/data_cleanfull/supply_chain_pretest.csv"),
                          "full_sample": (0, len(dates), "/data_fullsample_audit/supply_chain.csv")}.items():
    C = leadlag(P[a:b])
    released = load_edges(ROOT + ref)
    best = None
    for topk in (8,):
        for minw in (0.0, 0.02, 0.03, 0.05):
            G = build(C, tick, topk, minw)
            cmp = compare(G, released)
            key = (cmp["set_equal"], cmp["n_common"])
            if best is None or key > best[0]:
                best = (key, topk, minw, cmp, G, C)
    cands[name] = best
    rep[name] = {"topk": best[1], "minw": best[2], **best[3]}

C_test = leadlag(P[i_test - 1:])
ix = {t: k for k, t in enumerate(tick)}
pre, full = cands["pretest"][4], cands["full_sample"][4]


def stats(keys, G):
    absc = [abs(C_test[ix[s], ix[d]]) for s, d in keys]
    agree = [np.sign(C_test[ix[s], ix[d]]) == (1 if G[(s, d)][0] == "supplies_to" else -1) for s, d in keys]
    return {"n": len(keys), "mean_abs_test_C": float(np.mean(absc)), "sign_agree_test": float(np.mean(agree))}


rep["leak_mechanism"] = {"only_full_sample": stats([k for k in full if k not in pre], full),
                         "only_pretest": stats([k for k in pre if k not in full], pre),
                         "in_both": stats([k for k in pre if k in full], pre)}
rep["jaccard_pretest_vs_full"] = len(set(pre) & set(full)) / len(set(pre) | set(full))
Cp, Cf = cands["pretest"][5], cands["full_sample"][5]
m = ~np.eye(len(tick), dtype=bool)
rep["corr_testC_pretestC_allpairs"] = float(np.corrcoef(C_test[m], Cp[m])[0, 1])
rep["corr_testC_fullC_allpairs"] = float(np.corrcoef(C_test[m], Cf[m])[0, 1])
json.dump(rep, open(OUT + "/regraph500.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
