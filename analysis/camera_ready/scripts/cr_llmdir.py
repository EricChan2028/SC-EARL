"""Camera-ready analysis 5: the LLM's direction, recomputed with the true relation.

The released LLMOnly baseline (scearl.policy.baseline_llm_only, and its vectorized
replica af.policy_actions('llm_only')) queries the LLM without passing the relation,
so every payload is sent as relation=supplies_to. SC-EARL's gate uses the true
relation. Here we recompute the LLM-direction statistics both ways:
  'published'  relation fixed to supplies_to (what Table 1, Fig. 3a and Fig. 4 used)
  'true'       the candidate's own relation (the payload the gate reads)
Reported per split: directional edge 2*acc-1 of the graph direction (decisions with
non-zero forward return) and of the LLM direction on the decisions it trades (fwd==0
counted as a miss, as in the published diagnostic), abstention share, and the
LLMOnly Sharpe (Table-1 convention, net 10 bp) and marked-to-market round trip.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402


def d_supplies_30(D, ag, etypes):
    out = np.zeros(len(D["t0"]))
    cache = {}
    for i in range(len(out)):
        key = (int(D["etype"][i]), int(D["hop"][i]), int(D["bucket"][i]))
        if key not in cache:
            rep = [0.005, 0.02, 0.05][key[2]]
            h = ag.reason(etypes[key[0]], "SRC", "TGT", key[1], relation_path="SRC->TGT",
                          graph_potential=rep, relation="supplies_to")
            cache[key] = float(h.direction)
        out[i] = cache[key]
    return out


def d_supplies_500(D, dir_sup):
    return dir_sup[D["etype"], D["hop"], D["bucket"]]


def stats(D, dvec, beta, P, lo, hi, with_pm=True):
    fwd = D["fwd"]
    g = beta * np.sign(D["pot"])
    nz = fwd != 0
    out = dict(graph_edge=float(2 * (np.sign(fwd[nz]) == g[nz]).mean() - 1),
               llm_abstain=float((dvec == 0).mean()))
    t = dvec != 0
    out["llm_edge_traded"] = float(2 * (dvec[t] == np.sign(fwd[t])).mean() - 1) if t.any() else None
    out["llm_traded"] = int(t.sum())
    if with_pm:
        net = dvec * fwd - C.TXN * np.abs(dvec)
        out["llmonly_sharpe"] = C.pm_metrics(net, D["date_i8"])["sharpe"]
        out["llmonly_mtm_rt"] = C.mtm_metrics(dvec, D["t0"], D["tgt"], P, lo, hi)["sharpe"]
    return out


def main():
    t0 = time.time()
    res = {}
    S = C.load30_main()
    cfg, m, ag = C.market30()
    et = cfg["events"]["types"]
    beta = S["params"].graph_sign
    for split in ("train", "test"):
        D = S[split]
        lo, hi = (S["sp"].train if split == "train" else S["sp"].test)
        res[f"30_main_{split}"] = dict(
            published=stats(D, d_supplies_30(D, ag, et), beta, S["P"], lo, hi),
            true=stats(D, D["d"], beta, S["P"], lo, hi))
    for k in range(5):
        F = C.load30_fold(k)
        D = F["test"]
        res[f"30_fold{k}"] = dict(
            published=stats(D, d_supplies_30(D, ag, et), F["params"].graph_sign, F["P"], F["lo"], F["hi"]),
            true=stats(D, D["d"], F["params"].graph_sign, F["P"], F["lo"], F["hi"]),
            published_train=stats(F["train"], d_supplies_30(F["train"], ag, et), F["params"].graph_sign, F["P"], 0, F["lo"], False),
            true_train=stats(F["train"], F["train"]["d"], F["params"].graph_sign, F["P"], 0, F["lo"], False))
    print("30 done", round(time.time() - t0), flush=True)
    M = C.market500()
    S = C.load500_main()
    beta = S["params"].graph_sign
    for split in ("train", "test"):
        D = S[split]
        lo, hi = (S["sp"].train if split == "train" else S["sp"].test)
        res[f"500_main_{split}"] = dict(
            published=stats(D, d_supplies_500(D, M["dir_sup"]), beta, S["P"], lo, hi),
            true=stats(D, D["d"], beta, S["P"], lo, hi))
    for Y in C.FOLD_YEARS:
        F = C.load500_fold(Y)
        D = F["test"]
        res[f"500_fold{Y}"] = dict(
            published=stats(D, d_supplies_500(D, M["dir_sup"]), F["params"].graph_sign, F["P"], F["lo"], F["hi"]),
            true=stats(D, D["d"], F["params"].graph_sign, F["P"], F["lo"], F["hi"]),
            published_train=stats(F["train"], d_supplies_500(F["train"], M["dir_sup"]), F["params"].graph_sign, F["P"], 0, F["lo"], False),
            true_train=stats(F["train"], F["train"]["d"], F["params"].graph_sign, F["P"], 0, F["lo"], False))
        print("500 fold", Y, round(time.time() - t0), flush=True)
    C.save(dict(results=res, runtime_s=round(time.time() - t0, 1)), "cr_llmdir.json")
    for k, v in res.items():
        print(k)
        for var, s in v.items():
            print("   ", var, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in s.items()})


if __name__ == "__main__":
    main()
