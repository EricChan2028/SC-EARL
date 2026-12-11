"""Camera-ready analysis 6: corrected LLMOnly rows (true relation), next-close and
horizon variants, and day-level bootstrap gaps for Table 1 (incl. MDGNN at 30).

LLMOnly trades the LLM's direction d on every candidate where d != 0, using the
payload the gate reads (the candidate's own relation). The released baseline sent
every payload as relation=supplies_to; both versions are recorded.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402
from scearl.env import EventTradingEnv  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.utils import set_seed, time_splits  # noqa: E402


def full_metrics(pos, D, P, lo, hi, hold=C.HOLD):
    net = pos * D["fwd"] - C.TXN * np.abs(pos)
    mm = C.pm_metrics(net, D["date_i8"], hold)
    mm["mtm_rt"] = C.mtm_metrics(pos, D["t0"], D["tgt"], P, lo, hi, hold=hold)["sharpe"]
    return mm


def main():
    t0 = time.time()
    out = {}
    S = C.load30_main()
    TE, P = S["test"], S["P"]
    lo, hi = S["lo"], S["hi"]
    g = S["params"].graph_sign * np.sign(TE["pot"])
    sc = TE["sc_pos"]
    d = TE["d"]
    out["30_llmonly_true"] = full_metrics(d, TE, P, lo, hi)
    out["30_scearl"] = full_metrics(sc, TE, P, lo, hi)
    net_sc = sc * TE["fwd"] - C.TXN * np.abs(sc)
    net_ll = d * TE["fwd"] - C.TXN * np.abs(d)
    diff = net_sc - net_ll
    out["30_wilcoxon_sc_vs_llm_true"] = float(wilcoxon(diff[diff != 0]).pvalue)
    _, a = C.pm_series(net_sc, TE["date_i8"])
    _, b = C.pm_series(net_ll, TE["date_i8"])
    out["30_boot_sc_minus_llm_true"] = C.stationary_boot_gap(a, b)
    # MDGNN rerun (anchor -4.07) for a day-level bootstrap
    try:
        from scearl.gnn_baseline import train_eval_mdgnn
        cfg, m, ag = C.market30()
        kg = SupplyChainKG(m, cfg)
        sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
        set_seed(cfg["seed"])
        tr_env = EventTradingEnv(m, kg, ag, cfg, sp.train, C.HOLD, True)
        te_env = EventTradingEnv(m, kg, ag, cfg, sp.test, C.HOLD, True)
        set_seed(cfg["seed"])
        acts = np.asarray(train_eval_mdgnn(m, tr_env, te_env, cfg))
        posg = np.array([{0: 0.0, 1: 1.0, 2: -1.0}[int(x)] for x in acts])
        net_g = posg * TE["fwd"] - C.TXN * np.abs(posg)
        mg = C.pm_metrics(net_g, TE["date_i8"])
        out["30_mdgnn_rerun"] = dict(sharpe=mg["sharpe"], n_traded=mg["n_traded"],
                                     mtm_rt=C.mtm_metrics(posg, TE["t0"], TE["tgt"], P, lo, hi)["sharpe"])
        if abs(mg["sharpe"] - (-4.07)) < 0.01:
            _, c = C.pm_series(net_g, TE["date_i8"])
            out["30_boot_sc_minus_mdgnn"] = C.stationary_boot_gap(a, c)
            dd = net_sc - net_g
            out["30_wilcoxon_sc_vs_mdgnn"] = float(wilcoxon(dd[dd != 0]).pvalue)
    except Exception as e:  # pragma: no cover
        out["30_mdgnn_rerun"] = f"failed: {e!r}"
    # next-close entry, same trades, for SC-EARL (anchor -1.27) and LLMOnly(true)
    fwd_nc = P[TE["t0"] + 1 + C.HOLD, TE["tgt"]] / P[TE["t0"] + 1, TE["tgt"]] - 1.0
    Dn = dict(TE)
    Dn["fwd"] = fwd_nc
    out["30_nextclose_sc_same_trades"] = C.pm_metrics(sc * fwd_nc - C.TXN * np.abs(sc), TE["date_i8"])["sharpe"]
    out["30_nextclose_llm_true"] = C.pm_metrics(d * fwd_nc - C.TXN * np.abs(d), TE["date_i8"])["sharpe"]
    out["30_nextclose_hop1"] = C.pm_metrics(g * (TE["hop"] == 1) * fwd_nc - C.TXN * np.abs(g * (TE["hop"] == 1)), TE["date_i8"])["sharpe"]
    print("30 main done", json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, default=float), flush=True)
    # horizon sweep for LLMOnly(true), anchoring SC-EARL and GraphOnly to horizon.json
    hz = json.load(open(C.reported("outputs/aaai_pt_core/horizon/horizon.json")))["table"]
    cfg, m, ag = C.market30()
    kg = SupplyChainKG(m, cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    hres = {}
    for H in (1, 2, 3, 4, 5):
        tr = C._table_from_env(EventTradingEnv(m, kg, ag, cfg, sp.train, H, True), m)
        te = C._table_from_env(EventTradingEnv(m, kg, ag, cfg, sp.test, H, True), m)
        p = C.fit_fusion(tr)
        pos = C.scearl_pos(te, p)
        s_sc = C.pm_metrics(pos * te["fwd"] - C.TXN * np.abs(pos), te["date_i8"], H)["sharpe"]
        gr = np.sign(te["pot"])
        s_gr = C.pm_metrics(gr * te["fwd"] - C.TXN * np.abs(gr), te["date_i8"], H)["sharpe"]
        if abs(s_sc - hz[f"H={H}"]["SC-EARL"]["sharpe"]) > 0.002 or abs(s_gr - hz[f"H={H}"]["GraphOnly"]["sharpe"]) > 0.002:
            raise RuntimeError(f"horizon anchor failed at H={H}: {s_sc}, {s_gr}")
        s_ll = C.pm_metrics(te["d"] * te["fwd"] - C.TXN * np.abs(te["d"]), te["date_i8"], H)["sharpe"]
        h1 = p.graph_sign * np.sign(te["pot"]) * (te["hop"] == 1)
        s_h1 = C.pm_metrics(h1 * te["fwd"] - C.TXN * np.abs(h1), te["date_i8"], H)["sharpe"]
        hres[f"H={H}"] = dict(SC_EARL=s_sc, GraphOnly=s_gr, LLMOnly_true=s_ll,
                              LLMOnly_published=hz[f"H={H}"]["LLMOnly"]["sharpe"], Hop1=s_h1)
    out["30_horizon"] = hres
    print("horizon", json.dumps(hres, default=float), flush=True)
    # 500 main
    S = C.load500_main()
    TE, P = S["test"], S["P"]
    out["500_llmonly_true"] = full_metrics(TE["d"], TE, P, S["lo"], S["hi"])
    out["500_scearl"] = full_metrics(TE["sc_pos"], TE, P, S["lo"], S["hi"])
    g = S["params"].graph_sign * np.sign(TE["pot"])
    out["500_graphonly"] = full_metrics(g, TE, P, S["lo"], S["hi"])
    out["500_buyhold"] = full_metrics(np.ones(len(g)), TE, P, S["lo"], S["hi"])
    C.save(dict(results=out, runtime_s=round(time.time() - t0, 1)), "cr_llmonly.json")
    print(json.dumps(out, indent=1, default=float)[:5000])


if __name__ == "__main__":
    main()
