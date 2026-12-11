"""Camera-ready analysis 7: the LLM's direction split by relation (true relation,
decisions with a non-zero forward return), its agreement with the graph direction,
the graph's edge on first-hop decisions, and the LLM direction with its sign fitted
on training (what a learner would trade)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402

RN = ["supplies_to", "buys_from", "same_industry"]


def edge(dv, fwd, m):
    k = m & (dv != 0) & (fwd != 0)
    return dict(edge=float(2 * (dv[k] == np.sign(fwd[k])).mean() - 1), n=int(k.sum())) if k.any() else None


def report(D, beta):
    g = beta * np.sign(D["pot"])
    fwd, d = D["fwd"], D["d"]
    allm = np.ones(len(d), bool)
    out = {"all": dict(llm=edge(d, fwd, allm), graph=edge(g, fwd, allm),
                       agree=float((d[d != 0] == g[d != 0]).mean()),
                       abstain=float((d == 0).mean()))}
    for r in range(3):
        m = D["rel"] == r
        mm = m & (d != 0)
        out[RN[r]] = dict(llm=edge(d, fwd, m), graph=edge(g, fwd, m), n=int(m.sum()),
                          agree=float((d[mm] == g[mm]).mean()) if mm.any() else None)
    m1 = D["hop"] == 1
    out["first_hop"] = dict(llm=edge(d, fwd, m1), graph=edge(g, fwd, m1))
    return out


def flipped(F):
    tr, te = F["train"], F["test"]
    s = 1.0 if (tr["d"] * tr["fwd"]).mean() >= 0 else -1.0
    pos = s * te["d"]
    return dict(sign=s, sharpe=C.pm_metrics(pos * te["fwd"] - C.TXN * np.abs(pos), te["date_i8"])["sharpe"],
                mtm_rt=C.mtm_metrics(pos, te["t0"], te["tgt"], F["P"], F["lo"], F["hi"])["sharpe"])


def main():
    t0 = time.time()
    out = {}
    S = C.load30_main()
    b = S["params"].graph_sign
    out["30_main"] = dict(train=report(S["train"], b), test=report(S["test"], b), flipped=flipped(S))
    for k in range(5):
        F = C.load30_fold(k)
        out[f"30_fold{k}"] = dict(train=report(F["train"], F["params"].graph_sign),
                                  test=report(F["test"], F["params"].graph_sign), flipped=flipped(F))
    S = C.load500_main()
    b = S["params"].graph_sign
    out["500_main"] = dict(train=report(S["train"], b), test=report(S["test"], b), flipped=flipped(S))
    for Y in C.FOLD_YEARS:
        F = C.load500_fold(Y)
        out[f"500_fold{Y}"] = dict(train=report(F["train"], F["params"].graph_sign),
                                   test=report(F["test"], F["params"].graph_sign), flipped=flipped(F))
    for sc, keys in (("30", [f"30_fold{k}" for k in range(5)]), ("500", [f"500_fold{Y}" for Y in C.FOLD_YEARS])):
        fl = [out[k]["flipped"]["sharpe"] for k in keys]
        out[f"{sc}_flipped_wf_mean"] = float(np.mean(fl))
        out[f"{sc}_flipped_wf_mtm_mean"] = float(np.mean([out[k]["flipped"]["mtm_rt"] for k in keys]))
        out[f"{sc}_llm_edge_train_neg_folds"] = int(sum(out[k]["train"]["all"]["llm"]["edge"] < 0 for k in keys))
        out[f"{sc}_llm_edge_test_neg_folds"] = int(sum(out[k]["test"]["all"]["llm"]["edge"] < 0 for k in keys))
        out[f"{sc}_hop1_graph_edge_gt_all_folds"] = int(sum(out[k]["test"]["first_hop"]["graph"]["edge"] > out[k]["test"]["all"]["graph"]["edge"] for k in keys))
    C.save(dict(results=out, runtime_s=round(time.time() - t0, 1)), "cr_llmrel.json")
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, "train", {r: (round(v["train"][r]["llm"]["edge"], 3) if v["train"][r]["llm"] else None, round(v["train"][r]["agree"], 3) if v["train"][r].get("agree") is not None else None) for r in ("all", "supplies_to", "buys_from")},
                  "test", {r: (round(v["test"][r]["llm"]["edge"], 3) if v["test"][r]["llm"] else None) for r in ("all", "supplies_to", "buys_from")},
                  "g", round(v["test"]["all"]["graph"]["edge"], 3), "g1", round(v["test"]["first_hop"]["graph"]["edge"], 3), "flip", round(v["flipped"]["sharpe"], 2))
        else:
            print(k, v)


if __name__ == "__main__":
    main()
