"""Camera-ready analysis 1: what does the LLM's confidence add over a first-hop rule?

For every split (30 stocks: main + 5 folds; 500 stocks: main + 6 yearly folds) the
same graph direction g = beta * sgn(phi) is traded under different selection rules:

  SC-EARL         kappa >= eta from the frozen LLM, as deployed (params fitted on train)
  Hop-1 rule      every first-hop candidate, no LLM and nothing fitted
  Hop-1, |phi| k  the k first-hop candidates with the largest |phi|, k = SC-EARL's count
  Payload lookup  cells (event type, relation, hop, strength bucket) whose training-stream
                  mean net payoff of g is positive (>= 30 training decisions); the
                  supervised counterpart of the LLM's table over the same four fields
  GraphOnly       every candidate (ungated)
  Random hop-1 cells: random subsets of the first-hop cells with as many cells as the
                  LLM admits (200 draws), a placebo for the LLM's choice among them

Metrics per rule: Table-1 Sharpe (net 10 bp one way, abstentions as zeros, calendar-
day spreading), the same with 20 bp per decision (entry and exit), gross, and a
marked-to-market calendar-time Sharpe with round-trip costs; trades, overlap with
SC-EARL, mean net bp per trade (round trip). Day-level paired stationary bootstrap
for SC-EARL minus the hop-1 rule on the main splits.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402

R_CELLS = 200


def cells(D):
    return D["etype"] * 1000 + D["rel"] * 100 + D["hop"] * 10 + D["bucket"]


def lookup_mask(TR, TE, beta, min_n=30):
    """Cells whose TRAINING mean net payoff of the graph direction is positive."""
    ctr, cte = cells(TR), cells(TE)
    pay = beta * np.sign(TR["pot"]) * TR["fwd"] - C.TXN
    keep = set()
    for c in np.unique(ctr):
        m = ctr == c
        if m.sum() >= min_n and pay[m].mean() > 0:
            keep.add(int(c))
    return np.isin(cte, list(keep)), sorted(keep)


def metrics(pos, D, P, lo, hi, sc_mask):
    fwd, di8 = D["fwd"], D["date_i8"]
    a = np.abs(pos)
    net1 = pos * fwd - C.TXN * a
    net2 = pos * fwd - 2 * C.TXN * a
    gro = pos * fwd
    t = pos != 0
    pm1 = C.pm_metrics(net1, di8)
    out = dict(
        sharpe=pm1["sharpe"], ann_return=pm1["ann_return"], max_drawdown=pm1["max_drawdown"],
        hit=pm1["hit_rate"],
        sharpe_rt=C.pm_metrics(net2, di8)["sharpe"],
        sharpe_gross=C.pm_metrics(gro, di8)["sharpe"],
        mtm_rt=C.mtm_metrics(pos, D["t0"], D["tgt"], P, lo, hi, cost=C.TXN)["sharpe"],
        mtm_gross=C.mtm_metrics(pos, D["t0"], D["tgt"], P, lo, hi, cost=0.0)["sharpe"],
        traded=int(t.sum()),
        bp_gross=float(gro[t].mean() * 1e4) if t.any() else 0.0,
        bp_net_rt=float(net2[t].mean() * 1e4) if t.any() else 0.0,
        share_of_sc_traded=float((t & sc_mask).sum() / max(1, sc_mask.sum())),
        jaccard_sc=float((t & sc_mask).sum() / max(1, (t | sc_mask).sum())),
    )
    return out


def analyse(S, label, rng):
    TR, TE, P, lo, hi, p = S["train"], S["test"], S["P"], S["lo"], S["hi"], S["params"]
    beta = p.graph_sign
    g = beta * np.sign(TE["pot"])
    sc = TE["sc_pos"]
    scm = sc != 0
    h1 = TE["hop"] == 1
    k = int(scm.sum())
    rules = {}
    rules["SC-EARL"] = sc
    rules["Hop-1 rule"] = g * h1
    # |phi| top-k among first-hop candidates
    idx = np.where(h1)[0]
    order = idx[np.argsort(-np.abs(TE["pot"][idx]), kind="stable")]
    sel = np.zeros(len(g), bool)
    sel[order[:k]] = True
    rules["Hop-1, |phi| top-k"] = g * sel
    lm, kept = lookup_mask(TR, TE, beta)
    rules["Payload lookup"] = g * lm
    rules["GraphOnly"] = g
    res = {nm: metrics(pos, TE, P, lo, hi, scm) for nm, pos in rules.items()}

    # LLM's admitted cells among first-hop cells, vs random subsets of first-hop cells
    c = cells(TE)
    h1_cells = np.unique(c[h1])
    adm = np.unique(c[scm & h1])
    n_adm = len(adm)
    rand = []
    if 0 < n_adm < len(h1_cells):
        for _ in range(R_CELLS):
            pick = rng.choice(h1_cells, size=n_adm, replace=False)
            pos = g * (np.isin(c, pick) & h1)
            rand.append(dict(
                sharpe=C.pm_metrics(pos * TE["fwd"] - C.TXN * np.abs(pos), TE["date_i8"])["sharpe"],
                mtm_rt=C.mtm_metrics(pos, TE["t0"], TE["tgt"], P, lo, hi)["sharpe"],
                traded=int((pos != 0).sum())))
    rnd = None
    if rand:
        sh = np.array([r["sharpe"] for r in rand])
        mt = np.array([r["mtm_rt"] for r in rand])
        rnd = dict(n_draws=len(rand), sharpe_mean=float(sh.mean()),
                   sharpe_p05_p95=[float(np.percentile(sh, 5)), float(np.percentile(sh, 95))],
                   share_draws_ge_sc=float((sh >= res["SC-EARL"]["sharpe"]).mean()),
                   mtm_mean=float(mt.mean()),
                   share_draws_ge_sc_mtm=float((mt >= res["SC-EARL"]["mtm_rt"]).mean()),
                   traded_mean=float(np.mean([r["traded"] for r in rand])))

    # first-hop composition and what the LLM drops within first hop
    kap = TE["kappa"]
    eta = p.imp_gate
    within = dict(
        n_candidates=int(len(g)), n_first_hop=int(h1.sum()), n_sc=int(k),
        sc_first_hop=int((scm & h1).sum()), sc_beyond=int((scm & ~h1).sum()),
        first_hop_dropped=int((h1 & ~scm).sum()),
        first_hop_cells=int(len(h1_cells)), admitted_first_hop_cells=int(n_adm),
        lookup_cells=len(kept), lookup_first_hop_share=float(
            (lm & h1).sum() / max(1, lm.sum())),
        kappa_first_hop_levels=sorted(set(np.round(kap[h1], 3).tolist())),
        eta=eta, beta=beta, params=vars(p),
    )
    gro = g * TE["fwd"]
    for nm, m in (("first_hop_admitted", h1 & scm), ("first_hop_dropped", h1 & ~scm),
                  ("beyond_first_hop", ~h1)):
        within[f"bp_gross_{nm}"] = float(gro[m].mean() * 1e4) if m.any() else None
    return dict(label=label, rules=res, random_first_hop_cells=rnd, composition=within)


def paired_boot(S, ruleA, ruleB, conv):
    TE, P, lo, hi = S["test"], S["P"], S["lo"], S["hi"]
    if conv == "table1":
        _, a = C.pm_series(ruleA * TE["fwd"] - C.TXN * np.abs(ruleA), TE["date_i8"])
        _, b = C.pm_series(ruleB * TE["fwd"] - C.TXN * np.abs(ruleB), TE["date_i8"])
    else:
        _, a = C.mtm_series(ruleA, TE["t0"], TE["tgt"], P, lo, hi)
        _, b = C.mtm_series(ruleB, TE["t0"], TE["tgt"], P, lo, hi)
    return C.stationary_boot_gap(a, b)


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    out = {}
    boots = {}
    S = C.load30_main()
    out["30_main"] = analyse(S, "30 stocks, main split", rng)
    g = S["params"].graph_sign * np.sign(S["test"]["pot"])
    h1 = g * (S["test"]["hop"] == 1)
    boots["30_main"] = {
        "SC-EARL - Hop-1 (table1)": paired_boot(S, S["test"]["sc_pos"], h1, "table1"),
        "SC-EARL - Hop-1 (mtm_rt)": paired_boot(S, S["test"]["sc_pos"], h1, "mtm"),
        "SC-EARL - GraphOnly (table1)": paired_boot(S, S["test"]["sc_pos"], g, "table1"),
        "SC-EARL - GraphOnly (mtm_rt)": paired_boot(S, S["test"]["sc_pos"], g, "mtm"),
        "Hop-1 - GraphOnly (table1)": paired_boot(S, h1, g, "table1"),
    }
    print("30 main done", round(time.time() - t0), flush=True)
    for k in range(5):
        out[f"30_fold{k}"] = analyse(C.load30_fold(k), f"30 stocks, fold {k}", rng)
    print("30 folds done", round(time.time() - t0), flush=True)
    S = C.load500_main()
    out["500_main"] = analyse(S, "500 stocks, main split", rng)
    g = S["params"].graph_sign * np.sign(S["test"]["pot"])
    h1 = g * (S["test"]["hop"] == 1)
    boots["500_main"] = {
        "SC-EARL - Hop-1 (table1)": paired_boot(S, S["test"]["sc_pos"], h1, "table1"),
        "SC-EARL - Hop-1 (mtm_rt)": paired_boot(S, S["test"]["sc_pos"], h1, "mtm"),
        "SC-EARL - GraphOnly (table1)": paired_boot(S, S["test"]["sc_pos"], g, "table1"),
        "SC-EARL - GraphOnly (mtm_rt)": paired_boot(S, S["test"]["sc_pos"], g, "mtm"),
        "Hop-1 - GraphOnly (table1)": paired_boot(S, h1, g, "table1"),
    }
    print("500 main done", round(time.time() - t0), flush=True)
    for Y in C.FOLD_YEARS:
        out[f"500_fold{Y}"] = analyse(C.load500_fold(Y), f"500 stocks, fold {Y}", rng)
        print("500 fold", Y, round(time.time() - t0), flush=True)

    # walk-forward summaries
    summ = {}
    for scale, keys in (("30", [f"30_fold{k}" for k in range(5)]),
                        ("500", [f"500_fold{Y}" for Y in C.FOLD_YEARS])):
        s = {}
        for rule in ("SC-EARL", "Hop-1 rule", "Hop-1, |phi| top-k", "Payload lookup", "GraphOnly"):
            for met in ("sharpe", "sharpe_rt", "sharpe_gross", "mtm_rt", "mtm_gross"):
                v = [out[k]["rules"][rule][met] for k in keys]
                s.setdefault(rule, {})[met] = dict(per_fold=v, mean=float(np.mean(v)),
                                                   sd=float(np.std(v)), n_pos=int(sum(x > 0 for x in v)))
            s[rule]["traded"] = [out[k]["rules"][rule]["traded"] for k in keys]
            s[rule]["share_of_sc_traded"] = [out[k]["rules"][rule]["share_of_sc_traded"] for k in keys]
        for met in ("sharpe", "sharpe_rt", "mtm_rt"):
            a = np.array(s["SC-EARL"][met]["per_fold"])
            for other in ("Hop-1 rule", "Payload lookup", "GraphOnly"):
                b = np.array(s[other][met]["per_fold"])
                s.setdefault("paired", {})[f"SC-EARL vs {other} [{met}]"] = dict(
                    wins=int((a > b).sum()), ties=int((a == b).sum()), n=len(a),
                    mean_diff=float((a - b).mean()), diffs=(a - b).tolist())
        summ[scale] = s
    C.save(dict(results=out, boot=boots, walkforward_summary=summ,
                runtime_s=round(time.time() - t0, 1)), "cr_firsthop.json")
    # console digest
    for key, r in out.items():
        cm = r["composition"]
        print(f"\n== {r['label']}: cand {cm['n_candidates']:,} hop1 {cm['n_first_hop']:,} "
              f"SC {cm['n_sc']:,} (hop1 {cm['sc_first_hop']:,}, dropped hop1 {cm['first_hop_dropped']:,}) "
              f"cells hop1 {cm['first_hop_cells']} admitted {cm['admitted_first_hop_cells']} beta {cm['beta']}")
        for nm, m in r["rules"].items():
            print(f"   {nm:20s} SR {m['sharpe']:+6.2f} rt {m['sharpe_rt']:+6.2f} gross {m['sharpe_gross']:+6.2f} "
                  f"mtm_rt {m['mtm_rt']:+6.2f} n {m['traded']:7,d} ovSC {m['share_of_sc_traded']:.3f} "
                  f"J {m['jaccard_sc']:.3f} bp_g {m['bp_gross']:+6.1f} bp_rt {m['bp_net_rt']:+6.1f}")
        if r["random_first_hop_cells"]:
            print("   random hop1 cells:", r["random_first_hop_cells"])
    for k, b in boots.items():
        for nm, v in b.items():
            print(k, nm, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    for scale, s in summ.items():
        print("\nWF", scale)
        for rule in ("SC-EARL", "Hop-1 rule", "Hop-1, |phi| top-k", "Payload lookup", "GraphOnly"):
            print(f"  {rule:20s}", {m: (round(s[rule][m]['mean'], 2), s[rule][m]['n_pos']) for m in ("sharpe", "sharpe_rt", "mtm_rt")})
        for nm, v in s["paired"].items():
            print("  ", nm, v["wins"], v["ties"], round(v["mean_diff"], 3))


if __name__ == "__main__":
    main()
