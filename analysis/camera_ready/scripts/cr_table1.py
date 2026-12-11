"""Camera-ready Table 1: every row in the Table-1 convention plus a marked-to-market
round-trip Sharpe, with the first-hop rule added and LLMOnly using the true relation.

Rows whose actions come from trained models are re-run and anchored to the
published Sharpe before their marked-to-market value is used (MDGNN and free PPO at
30 stocks, the selective logistic at both scales); 500-stock MDGNN, PPO and Random
actions are read from the released action file.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402
import aaai_selective_logistic_threshold_audit as SL  # noqa: E402
from aaai_pt_baselines import features as pt_features, stream_arrays  # noqa: E402
from run_experiment import train_ppo  # noqa: E402
from scearl.env import EventTradingEnv  # noqa: E402
from scearl.fusion_policy import RobustFusionTrader  # noqa: E402
from scearl.gnn_baseline import train_eval_mdgnn  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.policy import baseline_random  # noqa: E402
from scearl.utils import set_seed, time_splits  # noqa: E402

POS = np.array([0.0, 1.0, -1.0])


def row(pos, D, P, lo, hi):
    net = pos * D["fwd"] - C.TXN * np.abs(pos)
    mm = C.pm_metrics(net, D["date_i8"])
    return dict(sharpe=mm["sharpe"], ann_return=mm["ann_return"], max_drawdown=mm["max_drawdown"],
                hit=mm["hit_rate"], traded=mm["n_traded"],
                mtm_rt=C.mtm_metrics(pos, D["t0"], D["tgt"], P, lo, hi)["sharpe"])


def check(name, got, want, tol=0.01):
    if abs(got - want) > tol:
        raise RuntimeError(f"anchor {name}: {got} vs {want}")


def main():
    t0 = time.time()
    T = {"30": {}, "500": {}}
    # ---------------- 30 stocks ----------------
    S = C.load30_main()
    TE, P, lo, hi = S["test"], S["P"], S["lo"], S["hi"]
    g = S["params"].graph_sign * np.sign(TE["pot"])
    T["30"]["SC-EARL"] = row(TE["sc_pos"], TE, P, lo, hi)
    T["30"]["First-hop rule"] = row(g * (TE["hop"] == 1), TE, P, lo, hi)
    T["30"]["GraphOnly"] = row(np.sign(TE["pot"]), TE, P, lo, hi)
    T["30"]["LLMOnly"] = row(TE["d"], TE, P, lo, hi)
    T["30"]["BuyHold"] = row(np.ones(len(g)), TE, P, lo, hi)
    cfg, m, ag = C.market30()
    kg = SupplyChainKG(m, cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr_env = EventTradingEnv(m, kg, ag, cfg, sp.train, C.HOLD, True)
    va_env = EventTradingEnv(m, kg, ag, cfg, sp.valid, C.HOLD, True)
    te_env = EventTradingEnv(m, kg, ag, cfg, sp.test, C.HOLD, True)
    T["30"]["Random"] = row(POS[baseline_random(te_env, cfg["seed"])], TE, P, lo, hi)
    check("30 random", T["30"]["Random"]["sharpe"], 0.3392)
    set_seed(cfg["seed"])
    T["30"]["MDGNN"] = row(POS[np.asarray(train_eval_mdgnn(m, tr_env, te_env, cfg))], TE, P, lo, hi)
    check("30 mdgnn", T["30"]["MDGNN"]["sharpe"], -4.0737)
    set_seed(cfg["seed"])
    trader = train_ppo(tr_env, json.loads(json.dumps(cfg)))
    a_ppo, _, _ = trader.act_batch(te_env.all_obs(), greedy=True)
    T["30"]["Free PPO"] = row(POS[np.asarray(a_ppo)], TE, P, lo, hi)
    check("30 ppo", T["30"]["Free PPO"]["sharpe"], -0.1032)
    # selective logistic, validation-fixed threshold (exact audit procedure)
    fuser = RobustFusionTrader(cfg).fit(tr_env)
    a_sc_va = fuser.act(va_env)
    Xtr, Xva, Xte = pt_features(tr_env), pt_features(va_env), pt_features(te_env)
    _, fwd_tr, dates_tr = stream_arrays(tr_env)
    model, _ = SL.fit_logistic(Xtr, (fwd_tr > 0).astype(int), dates_tr, cfg["seed"])
    c_val = SL.calibrate_threshold(SL.score(model, Xva), a_sc_va)
    a_lg = SL.fixed_actions(SL.score(model, Xte), c_val)
    T["30"]["Selective logistic"] = row(POS[a_lg], TE, P, lo, hi)
    check("30 logistic", T["30"]["Selective logistic"]["sharpe"], 3.10, 0.01)
    print("30:", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in T["30"].items()}), flush=True)

    # ---------------- 500 stocks ----------------
    S = C.load500_main()
    M = C.market500()
    TE, P, lo, hi = S["test"], S["P"], S["lo"], S["hi"]
    g = S["params"].graph_sign * np.sign(TE["pot"])
    T["500"]["SC-EARL"] = row(TE["sc_pos"], TE, P, lo, hi)
    T["500"]["First-hop rule"] = row(g * (TE["hop"] == 1), TE, P, lo, hi)
    T["500"]["GraphOnly"] = row(np.sign(TE["pot"]), TE, P, lo, hi)
    T["500"]["LLMOnly"] = row(TE["d"], TE, P, lo, hi)
    T["500"]["BuyHold"] = row(np.ones(len(g)), TE, P, lo, hi)
    z = np.load("outputs/aaai_fullscale_pretest/main_actions.npz")
    for nm, key, want in (("Random", "Random", -9.9053), ("MDGNN", "MDGNN", -3.0031),
                          ("Free PPO", "SC-EARL_(PPO,_200_updates)", 1.7383)):
        T["500"][nm] = row(POS[z[key]], TE, P, lo, hi)
        check("500 " + nm, T["500"][nm]["sharpe"], want)
    # selective logistic at 500 (exact audit procedure on the pretest stream)
    cfg5, m5, af = M["cfg"], S["m"], M["af"]
    Sraw = C._load_stream("outputs/aaai_fullscale_pretest/streams/stream_pretest.npz")
    obs, bucket = af.build_obs(Sraw, m5, S["kg"], cfg5, M["sc_tab"])
    sp5 = S["sp"]
    tr = (Sraw["t0"] >= sp5.train[0]) & (Sraw["t0"] < sp5.train[1])
    va = (Sraw["t0"] >= sp5.valid[0]) & (Sraw["t0"] < sp5.valid[1])
    te = (Sraw["t0"] >= sp5.test[0]) & (Sraw["t0"] < sp5.test[1])
    params = SL.fit_sc_vec(obs[tr], Sraw["fwd"][tr])
    a_sc_va = SL.vector_sc_actions(obs[va], {k: Sraw[k][va] for k in Sraw}, bucket[va], M["dir_sup"], params, cfg5["seed"])
    Xtr = SL.vector_features(obs[tr], Sraw["pot"][tr])
    model, _ = SL.fit_logistic(Xtr, (Sraw["fwd"][tr] > 0).astype(int),
                               Sraw["date_i8"][tr].astype("datetime64[ns]"), cfg5["seed"])
    c_val = SL.calibrate_threshold(SL.score(model, SL.vector_features(obs[va], Sraw["pot"][va])), a_sc_va)
    a_lg = SL.fixed_actions(SL.score(model, SL.vector_features(obs[te], Sraw["pot"][te])), c_val)
    T["500"]["Selective logistic"] = row(POS[a_lg], TE, P, lo, hi)
    check("500 logistic", T["500"]["Selective logistic"]["sharpe"], 1.775, 0.01)
    print("500:", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in T["500"].items()}), flush=True)
    C.save(dict(results=T, runtime_s=round(time.time() - t0, 1)), "cr_table1.json")


if __name__ == "__main__":
    main()
