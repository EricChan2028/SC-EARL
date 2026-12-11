"""Camera-ready analysis 8: decompose SC-EARL's departure from the first-hop rule into
its two LLM channels.

  confidence only   g * 1[kappa >= eta]            (lambda forced to 1)
  SC-EARL           as deployed; differs from the above only in folds where
                    training picked lambda < 1, letting the LLM's direction cut
                    confident conflicts
  first hop, no industry  a deterministic rule that drops first-hop
                    same_industry links, the relation the LLM mostly declines

For each split: which first-hop candidates the confidence gate drops (by relation
and event type), and Table-1 and marked-to-market Sharpe of each rule.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402

RN = ["supplies_to", "buys_from", "same_industry", "co_holder"]


def mets(pos, TE, P, lo, hi):
    return dict(sharpe=C.pm_metrics(pos * TE["fwd"] - C.TXN * np.abs(pos), TE["date_i8"])["sharpe"],
                mtm_rt=C.mtm_metrics(pos, TE["t0"], TE["tgt"], P, lo, hi)["sharpe"],
                sharpe_gross=C.pm_metrics(pos * TE["fwd"], TE["date_i8"])["sharpe"],
                traded=int((pos != 0).sum()))


def analyse(S, etypes):
    TE, P, lo, hi, p = S["test"], S["P"], S["lo"], S["hi"], S["params"]
    g = p.graph_sign * np.sign(TE["pot"])
    h1 = TE["hop"] == 1
    conf = g * (TE["kappa"] >= p.imp_gate)
    rules = {"SC-EARL": TE["sc_pos"], "confidence only": conf, "first-hop rule": g * h1,
             "first hop, no industry": g * (h1 & (TE["rel"] != 2))}
    out = {k: mets(v, TE, P, lo, hi) for k, v in rules.items()}
    drop = h1 & (conf == 0)
    comp = {}
    for r in np.unique(TE["rel"][drop]):
        for e in np.unique(TE["etype"][drop & (TE["rel"] == r)]):
            comp[f"{RN[r]}/{etypes[e]}"] = int((drop & (TE["rel"] == r) & (TE["etype"] == e)).sum())
    kept_ind = {etypes[e]: int((h1 & (conf != 0) & (TE["rel"] == 2) & (TE["etype"] == e)).sum())
                for e in np.unique(TE["etype"][h1 & (TE["rel"] == 2)])}
    return dict(params=vars(p), rules=out, dropped_first_hop=comp, kept_first_hop_industry=kept_ind,
                n_first_hop=int(h1.sum()), n_dropped=int(drop.sum()),
                conflict_cut_trades=int(((conf != 0) & (TE["sc_pos"] == 0)).sum()))


def main():
    t0 = time.time()
    out = {}
    cfg, _, _ = C.market30()
    et30 = cfg["events"]["types"]
    out["30_main"] = analyse(C.load30_main(), et30)
    for k in range(5):
        out[f"30_fold{k}"] = analyse(C.load30_fold(k), et30)
    et500 = C.market500()["cfg"]["events"]["types"]
    out["500_main"] = analyse(C.load500_main(), et500)
    for Y in C.FOLD_YEARS:
        out[f"500_fold{Y}"] = analyse(C.load500_fold(Y), et500)
    folds = [f"30_fold{k}" for k in range(5)] + [f"500_fold{Y}" for Y in C.FOLD_YEARS]
    summ = {}
    for a, b in (("confidence only", "first-hop rule"), ("SC-EARL", "first-hop rule"),
                 ("first hop, no industry", "first-hop rule"), ("confidence only", "first hop, no industry"),
                 ("SC-EARL", "confidence only")):
        for met in ("sharpe", "mtm_rt", "sharpe_gross"):
            d = [out[k]["rules"][a][met] - out[k]["rules"][b][met] for k in folds]
            summ[f"{a} - {b} [{met}]"] = dict(wins=int(sum(x > 1e-12 for x in d)), ties=int(sum(abs(x) <= 1e-12 for x in d)),
                                              n=len(d), mean=float(np.mean(d)),
                                              mean30=float(np.mean(d[:5])), mean500=float(np.mean(d[5:])), diffs=d)
    for r in ("SC-EARL", "confidence only", "first hop, no industry", "first-hop rule"):
        for sc, ks in (("30", folds[:5]), ("500", folds[5:])):
            for met in ("sharpe", "mtm_rt", "sharpe_gross"):
                summ[f"wf_mean {r} {sc} {met}"] = float(np.mean([out[k]["rules"][r][met] for k in ks]))
    lam0 = [k for k in folds if out[k]["params"]["conflict_cut"] < 1]
    summ["lambda_lt_1_folds"] = lam0
    C.save(dict(results=out, summary=summ, runtime_s=round(time.time() - t0, 1)), "cr_decompose.json")
    for k, v in out.items():
        print(k, "lam", v["params"]["conflict_cut"], "zeta", v["params"]["conflict_conf"],
              {r: (round(m["sharpe"], 2), round(m["mtm_rt"], 2), m["traded"]) for r, m in v["rules"].items()},
              "drop", v["dropped_first_hop"], "keptInd", v["kept_first_hop_industry"], "cut", v["conflict_cut_trades"])
    for k, v in summ.items():
        if isinstance(v, dict):
            print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "diffs"})
        else:
            print(k, round(v, 3) if isinstance(v, float) else v)


if __name__ == "__main__":
    main()
