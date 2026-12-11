"""Camera-ready analysis 4: does the look-ahead inflation survive marked-to-market
accounting with round-trip costs?

Re-runs SC-EARL on the three graph estimation windows (point-in-time, full sample,
train only) at both scales, anchors each run to the published Table-1-convention
Sharpe, and reports the marked-to-market calendar-time Sharpe with round-trip costs
alongside.
"""
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402
from scearl.agent import PropagationAgent  # noqa: E402
from scearl.data import load_market  # noqa: E402
from scearl.env import EventTradingEnv  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.uploaded import _load_edges  # noqa: E402
from scearl.utils import load_config, set_seed, time_splits  # noqa: E402


def run30(cfg_path, anchor):
    cfg = load_config(cfg_path)
    cfg["agent"]["cache_path"] = C.NOCACHE
    cfg["agent"]["provider"] = "frozen"
    set_seed(cfg["seed"])
    m = load_market(cfg)
    ag = PropagationAgent(cfg)
    kg = SupplyChainKG(m, cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = C._table_from_env(EventTradingEnv(m, kg, ag, cfg, sp.train, C.HOLD, True), m)
    te = C._table_from_env(EventTradingEnv(m, kg, ag, cfg, sp.test, C.HOLD, True), m)
    p = C.fit_fusion(tr)
    pos = C.scearl_pos(te, p)
    P = m.prices.values.astype(np.float64)
    pm = C.pm_metrics(pos * te["fwd"] - C.TXN * np.abs(pos), te["date_i8"])
    if abs(pm["sharpe"] - anchor) > 0.01:
        raise RuntimeError(f"{cfg_path}: {pm['sharpe']} vs anchor {anchor}")
    return dict(table1=pm["sharpe"], traded=pm["n_traded"],
                mtm_rt=C.mtm_metrics(pos, te["t0"], te["tgt"], P, sp.test[0], sp.test[1])["sharpe"],
                mtm_gross=C.mtm_metrics(pos, te["t0"], te["tgt"], P, sp.test[0], sp.test[1], cost=0.0)["sharpe"])


def run500(edge_csv, anchor, stream_npz=None):
    M = C.market500()
    cfg, m, af = M["cfg"], M["m"], M["af"]
    edges = [e for e in _load_edges(edge_csv) if e[0] in m.tickers and e[1] in m.tickers]
    mm = dataclasses.replace(m, edges=edges)
    kg = SupplyChainKG(mm, cfg)
    if stream_npz:
        S = C._load_stream(stream_npz)
    else:
        S = af.build_stream(mm, kg, cfg)
        S.pop("meta")
    obs, bucket = af.build_obs(S, mm, kg, cfg, M["sc_tab"])
    src = np.zeros(len(S["t0"]), dtype=np.int64)
    D = C._table500(S, obs, bucket, src, src)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = C.subset(D, (D["t0"] >= sp.train[0]) & (D["t0"] < sp.train[1]))
    te = C.subset(D, (D["t0"] >= sp.test[0]) & (D["t0"] < sp.test[1]))
    p = C.fit_fusion(tr)
    pos = C.scearl_pos(te, p)
    P = m.prices.values.astype(np.float64)
    pm = C.pm_metrics(pos * te["fwd"] - C.TXN * np.abs(pos), te["date_i8"])
    if abs(pm["sharpe"] - anchor) > 0.01:
        raise RuntimeError(f"{edge_csv}: {pm['sharpe']} vs anchor {anchor}")
    return dict(table1=pm["sharpe"], traded=pm["n_traded"], params=vars(p),
                mtm_rt=C.mtm_metrics(pos, te["t0"], te["tgt"], P, sp.test[0], sp.test[1])["sharpe"],
                mtm_gross=C.mtm_metrics(pos, te["t0"], te["tgt"], P, sp.test[0], sp.test[1], cost=0.0)["sharpe"])


def main():
    t0 = time.time()
    out = {"30": {}, "500": {}}
    out["30"]["point_in_time"] = run30("configs/uploaded_clean30_pretest.yaml", 1.4364)
    out["30"]["full_sample"] = run30("configs/cleangraph30_orig.yaml", 4.2018)
    out["30"]["train_only"] = run30("configs/uploaded_clean30.yaml", 1.1197)
    print("30:", json.dumps(out["30"]), round(time.time() - t0), flush=True)
    out["500"]["point_in_time"] = run500("data_cleanfull/supply_chain_pretest.csv", 0.98436,
                                         "outputs/aaai_fullscale_pretest/streams/stream_pretest.npz")
    out["500"]["train_only"] = run500("data_cleanfull/supply_chain.csv", 0.9035,
                                      "outputs/aaai_fullscale_clean/streams/stream_main.npz")
    print("500 pit/train:", json.dumps(out["500"]), round(time.time() - t0), flush=True)
    out["500"]["full_sample"] = run500("data_fullsample_audit/supply_chain.csv", 5.8113)
    print("500:", json.dumps(out["500"]), round(time.time() - t0), flush=True)
    C.save(dict(results=out, runtime_s=round(time.time() - t0, 1)), "cr_audit_mtm.json")


if __name__ == "__main__":
    main()
