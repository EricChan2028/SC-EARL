"""Independently rebuild the 30-stock lead-lag supply-chain graphs from raw prices.

Recipe (from the technical appendix): returns R before a cutoff; S = R[:-1], D = R[1:],
column-standardized; C = S'D/(T-1) with zero diagonal, so C_ij = corr(r_i(t), r_j(t+1)).
Each source keeps its top-6 targets by |C_ij| with |C_ij| >= 0.05; relation = supplies_to if
C_ij > 0 else buys_from; weight = |C_ij|. Read-only: compares against the released edge files.
"""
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
    P = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    return head, dates, P


def load_edges(path):
    with open(path, encoding="utf8") as f:
        return [(r["src"], r["dst"], r["relation"], float(r["weight"])) for r in csv.DictReader(f)]


def leadlag(P, ddof):
    R = P[1:] / P[:-1] - 1.0
    S, D = R[:-1], R[1:]
    S = (S - S.mean(0)) / S.std(0, ddof=ddof)
    D = (D - D.mean(0)) / D.std(0, ddof=ddof)
    C = S.T @ D / (len(S) - 1)
    np.fill_diagonal(C, 0.0)
    return C


def build(C, tick, topk=6, minw=0.05):
    E = {}
    for i in range(len(tick)):
        order = np.argsort(-np.abs(C[i]), kind="stable")
        kept = 0
        for j in order:
            if j == i or abs(C[i, j]) < minw or kept >= topk:
                continue
            E[(tick[i], tick[j])] = ("supplies_to" if C[i, j] > 0 else "buys_from", abs(C[i, j]))
            kept += 1
    return E


def compare(mine, released):
    rel = {(s, d): (r, w) for s, d, r, w in released if r in ("supplies_to", "buys_from")}
    common = set(mine) & set(rel)
    werr = max((abs(mine[k][1] - rel[k][1]) for k in common), default=float("nan"))
    flips = sum(mine[k][0] != rel[k][0] for k in common)
    return {"n_mine": len(mine), "n_released": len(rel), "n_common": len(common),
            "set_equal": set(mine) == set(rel), "relation_flips": flips, "max_weight_absdiff": werr}


tick, dates, P = load_prices(ROOT + "/data_cleangraph30_pretest/prices.csv")
first_test = "2023-07-06"
i_test = dates.index(first_test)
train_end = dates.index("2023-03-16") + 1          # strict train window: 290 rows
report = {"n_days": len(dates), "first_test": first_test, "pretest_rows": i_test, "train_rows": train_end}
windows = {"pretest": (0, i_test, "/data_cleangraph30_pretest/supply_chain.csv"),
           "train_only": (0, train_end, "/data_cleangraph30/supply_chain.csv"),
           "full_sample": (0, len(dates), "/data_uploaded/supply_chain.csv")}
graphs = {}
for name, (a, b, ref) in windows.items():
    best = None
    for ddof in (0, 1):
        C = leadlag(P[a:b], ddof)
        G = build(C, tick)
        cmp = compare(G, load_edges(ROOT + ref))
        if best is None or (cmp["set_equal"], -cmp["max_weight_absdiff"]) > (best[1]["set_equal"], -best[1]["max_weight_absdiff"]):
            best = (ddof, cmp, G, C)
    graphs[name] = best
    report[name] = {"ddof": best[0], **best[1]}

# Mechanism of the leak: lead-lag measured inside the test window only.
C_test = leadlag(P[i_test - 1:], 0)
ix = {t: k for k, t in enumerate(tick)}
pre, full = graphs["pretest"][2], graphs["full_sample"][2]
only_full = [k for k in full if k not in pre]
only_pre = [k for k in pre if k not in full]
both = [k for k in full if k in pre]


def test_stats(keys, G):
    absc = [abs(C_test[ix[s], ix[d]]) for s, d in keys]
    agree = [np.sign(C_test[ix[s], ix[d]]) == (1 if G[(s, d)][0] == "supplies_to" else -1) for s, d in keys]
    return {"n": len(keys), "mean_abs_test_C": float(np.mean(absc)), "median_abs_test_C": float(np.median(absc)),
            "sign_agree_test": float(np.mean(agree))}


report["leak_mechanism"] = {"only_full_sample": test_stats(only_full, full),
                            "only_pretest": test_stats(only_pre, pre),
                            "in_both": test_stats(both, pre)}
jac = len(set(pre) & set(full)) / len(set(pre) | set(full))
report["jaccard_pretest_vs_full"] = jac
# full-sample C as the sum of pre-test and test pieces: how much of its |C| is test-period co-movement
Cp, Cf = graphs["pretest"][3], graphs["full_sample"][3]
pairs = [(i, j) for i in range(len(tick)) for j in range(len(tick)) if i != j]
report["corr_pretestC_fullC_allpairs"] = float(np.corrcoef([Cp[i, j] for i, j in pairs], [Cf[i, j] for i, j in pairs])[0, 1])
report["corr_testC_fullC_allpairs"] = float(np.corrcoef([C_test[i, j] for i, j in pairs], [Cf[i, j] for i, j in pairs])[0, 1])
report["corr_testC_pretestC_allpairs"] = float(np.corrcoef([C_test[i, j] for i, j in pairs], [Cp[i, j] for i, j in pairs])[0, 1])
json.dump(report, open(OUT + "/regraph.json", "w"), indent=1)
np.savez(OUT + "/regraph.npz", Cp=Cp, Cf=Cf, Ct=C_test, tick=np.array(tick))
with open(OUT + "/regraph_edges.json", "w") as f:
    json.dump({"pretest": [list(k) + list(v) for k, v in pre.items()],
               "full": [list(k) + list(v) for k, v in full.items()]}, f)
print(json.dumps(report, indent=1))
