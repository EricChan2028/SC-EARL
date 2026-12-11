#!/usr/bin/env python3
"""Tag pt_structure -- activation threshold / frontier pruning / decay gamma
sensitivity (E8 rerun) on the PRETEST clean-graph spec (the paper's corrected
primary configuration).

Adapted from scripts/aaai_theta.py (original graph, configs/uploaded.yaml).
Changes vs the original script:
  * CONFIG      -> configs/uploaded_clean30_pretest.yaml
  * CACHE_PATH  -> outputs/cache_pt_structure/llm_cache.json (private copy)
  * OUT_DIR     -> outputs/aaai_pt_structure/theta
  * sanity anchor -> the pretest headline (net Sharpe 1.436, 472 traded,
    hit 0.515), not the old leaky-graph 4.20/452.

Parts (identical protocol to the original):
  (a) theta sweep {0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02}, pf=0.5
  (b) frontier-pruning factor {0.0, 0.5, 1.0} at theta in {0.002, 0.005}
  (c) decay_gamma sweep {0.4, 0.5, 0.6, 0.7, 0.8} at theta=0
  --diagnostics: |phi| by hop, monkeypatch effectiveness, stream SHA1 identity
  across pruning factors, BFS compute cost, gamma invariance at action level.

Run from the sckg_trade repo root:
  python scripts/aaai_pt_theta.py
  python scripts/aaai_pt_theta.py --diagnostics
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)
os.chdir(_REPO)

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG, _sgn
from scearl.utils import load_config, set_seed, time_splits
from run_experiment import evaluate_actions

OUT_DIR = os.path.join("outputs", "aaai_pt_structure", "theta")
CACHE_PATH = os.path.join("outputs", "cache_pt_structure", "llm_cache.json")
CONFIG = "configs/uploaded_clean30_pretest.yaml"
HOLD = 3


# --------------------------------------------------------------------------- #
# (b) Copy of SupplyChainKG.activate with the frontier-pruning factor exposed.
# Identical to scearl/kg.py::activate except the hardcoded 0.5 in the frontier
# line becomes `prune_factor`. factor 0.0 => keep the whole frontier (no
# pruning, since abs(v) >= 0 always); 0.5 => paper default; 1.0 => aggressive
# (frontier pruned at the full activation threshold).
def make_activate(prune_factor: float):
    def activate(self, source: str, own_signed_shock: float):
        result = {
            source: {"potential": own_signed_shock, "hop": 0,
                     "sign": _sgn(own_signed_shock), "relation": "self"}
        }
        frontier = {source: own_signed_shock}
        visited = {source}
        first_rel = {}
        for hop in range(1, self.max_hops + 1):
            nxt = defaultdict(float)
            for node, val in frontier.items():
                for dst, signed_w, rel in self._adj.get(node, []):
                    if dst in visited:
                        continue
                    nxt[dst] += val * signed_w * (self.gamma ** hop)
                    first_rel.setdefault(dst, rel)
            if not nxt:
                break
            for dst, val in nxt.items():
                visited.add(dst)
                if abs(val) >= self.activation_threshold:
                    result[dst] = {"potential": float(val), "hop": hop,
                                   "sign": _sgn(val),
                                   "relation": first_rel.get(dst, "supplies_to")}
            frontier = {k: v for k, v in nxt.items()
                        if abs(v) >= self.activation_threshold * prune_factor}
        return result

    return activate


_ORIG_ACTIVATE = SupplyChainKG.activate


def run_one(theta: float = 0.0, gamma: float = 0.6, prune_factor: float = 0.5,
            label: str = "") -> dict:
    """Rebuild KG + envs, refit SC-EARL fusion on train, evaluate net on test."""
    t_start = time.time()
    cfg = load_config(CONFIG)
    cfg["agent"]["cache_path"] = CACHE_PATH        # NEVER the shared cache
    cfg["kg"]["activation_threshold"] = float(theta)
    cfg["kg"]["decay_gamma"] = float(gamma)
    set_seed(cfg["seed"])

    SupplyChainKG.activate = make_activate(prune_factor)
    try:
        market = load_market(cfg)
        kg = SupplyChainKG(market, cfg)
        agent = PropagationAgent(cfg)
        sp = time_splits(market.dates, cfg["data"]["train_ratio"],
                         cfg["data"]["valid_ratio"])
        tr = EventTradingEnv(market, kg, agent, cfg, sp.train, HOLD, True)
        te = EventTradingEnv(market, kg, agent, cfg, sp.test, HOLD, True)
        if tr.n == 0 or te.n == 0:
            # threshold so aggressive that the decision stream is (near) empty:
            # nothing to fit/trade -- report the degenerate config honestly.
            res = dict(
                label=label, theta=float(theta), gamma=float(gamma),
                prune_factor=float(prune_factor), sharpe_net=0.0,
                ann_return=0.0, max_drawdown=0.0, hit_rate=0.0, n_traded=0,
                n_test_decisions=int(te.n), n_train_decisions=int(tr.n),
                n_total_decisions=int(te.n + tr.n),
                per_decision_sharpe_traded=0.0, test_hop_mix={},
                fusion_params=None, degenerate=True,
                note="decision stream empty; no tradable candidates at this theta",
                runtime_sec=round(time.time() - t_start, 1),
                n_llm_cache_entries=len(agent._cache),
            )
            print(f"[{label:36s}] theta={theta:<7g} gamma={gamma:<4g} "
                  f"pf={prune_factor:<4g} DEGENERATE stream(train/test)="
                  f"{tr.n}/{te.n} -> no trades", flush=True)
            return res
        fuser = RobustFusionTrader(cfg).fit(tr)
        acts = fuser.act(te)
        pnl, dec = evaluate_actions(te, acts)
        mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)
        traded = pnl != 0
        pd_sharpe = (float(pnl[traded].mean() / (pnl[traded].std() + 1e-9)
                           * np.sqrt(252)) if traded.sum() > 1 else 0.0)
        # hop mix of the test stream (how pruning reshapes the candidate set)
        hop_counts = {}
        for it in te.stream:
            hop_counts[int(it["hop"])] = hop_counts.get(int(it["hop"]), 0) + 1
        res = dict(
            label=label, theta=float(theta), gamma=float(gamma),
            prune_factor=float(prune_factor),
            sharpe_net=round(float(mm["sharpe"]), 4),
            ann_return=round(float(mm["ann_return"]), 4),
            max_drawdown=round(float(mm["max_drawdown"]), 4),
            hit_rate=round(float(mm["hit_rate"]), 4),
            n_traded=int(mm["n_traded"]),
            n_test_decisions=int(te.n),
            n_train_decisions=int(tr.n),
            n_total_decisions=int(te.n + tr.n),
            per_decision_sharpe_traded=round(pd_sharpe, 4),
            test_hop_mix={str(k): v for k, v in sorted(hop_counts.items())},
            fusion_params=vars(fuser.p),
            runtime_sec=round(time.time() - t_start, 1),
            n_llm_cache_entries=len(agent._cache),
        )
    finally:
        SupplyChainKG.activate = _ORIG_ACTIVATE
    print(f"[{label:36s}] theta={theta:<7g} gamma={gamma:<4g} pf={prune_factor:<4g} "
          f"Sharpe={res['sharpe_net']:7.3f} traded={res['n_traded']:4d} "
          f"hit={res['hit_rate']:.3f} stream(train/test)={res['n_train_decisions']}/"
          f"{res['n_test_decisions']} t={res['runtime_sec']}s", flush=True)
    return res


# --------------------------------------------------------------------------- #
# Diagnostics: verify the monkeypatch has effect, measure the BFS compute cost
# (edge relaxations) saved by frontier pruning, explain the result structure.
def make_counting_activate(prune_factor: float, counter: dict):
    def activate(self, source: str, own_signed_shock: float):
        result = {
            source: {"potential": own_signed_shock, "hop": 0,
                     "sign": _sgn(own_signed_shock), "relation": "self"}
        }
        frontier = {source: own_signed_shock}
        visited = {source}
        first_rel = {}
        for hop in range(1, self.max_hops + 1):
            counter["frontier_nodes"] += len(frontier)
            nxt = defaultdict(float)
            for node, val in frontier.items():
                for dst, signed_w, rel in self._adj.get(node, []):
                    counter["edge_relaxations"] += 1
                    if dst in visited:
                        continue
                    nxt[dst] += val * signed_w * (self.gamma ** hop)
                    first_rel.setdefault(dst, rel)
            if not nxt:
                break
            for dst, val in nxt.items():
                visited.add(dst)
                if abs(val) >= self.activation_threshold:
                    result[dst] = {"potential": float(val), "hop": hop,
                                   "sign": _sgn(val),
                                   "relation": first_rel.get(dst, "supplies_to")}
            frontier = {k: v for k, v in nxt.items()
                        if abs(v) >= self.activation_threshold * prune_factor}
        return result

    return activate


def stream_signature(env) -> tuple:
    """Order-independent signature of the (event,target) decision stream."""
    sig = sorted((str(it["date"]), it["source"], it["target"], it["hop"],
                  round(it["graph_potential"], 12)) for it in env.stream)
    import hashlib
    return len(sig), hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:12]


def build_test_env(theta, gamma, prune_factor, counter=None):
    cfg = load_config(CONFIG)
    cfg["agent"]["cache_path"] = CACHE_PATH
    cfg["kg"]["activation_threshold"] = float(theta)
    cfg["kg"]["decay_gamma"] = float(gamma)
    set_seed(cfg["seed"])
    if counter is not None:
        SupplyChainKG.activate = make_counting_activate(prune_factor, counter)
    else:
        SupplyChainKG.activate = make_activate(prune_factor)
    try:
        market = load_market(cfg)
        kg = SupplyChainKG(market, cfg)
        agent = PropagationAgent(cfg)
        sp = time_splits(market.dates, cfg["data"]["train_ratio"],
                         cfg["data"]["valid_ratio"])
        tr = EventTradingEnv(market, kg, agent, cfg, sp.train, HOLD, True)
        te = EventTradingEnv(market, kg, agent, cfg, sp.test, HOLD, True)
    finally:
        SupplyChainKG.activate = _ORIG_ACTIVATE
    return cfg, market, kg, agent, tr, te


def diagnostics():
    os.makedirs(OUT_DIR, exist_ok=True)
    diag = {}

    # 1) |phi| distribution by hop at theta=0 (why small theta collapses stream)
    _, _, _, _, tr0, te0 = build_test_env(0.0, 0.6, 0.5)
    byhop = {}
    for it in tr0.stream + te0.stream:
        byhop.setdefault(it["hop"], []).append(abs(it["graph_potential"]))
    diag["abs_phi_by_hop_theta0"] = {
        str(h): dict(n=len(v),
                     q10=float(np.quantile(v, .10)), q50=float(np.quantile(v, .50)),
                     q90=float(np.quantile(v, .90)), max=float(np.max(v)))
        for h, v in sorted(byhop.items())
    }

    # 2) monkeypatch effectiveness: at theta=0.0005 an absurd prune factor must
    #    change the stream (kills the surviving hop-2 candidates)
    eff = {}
    for pf in (0.0, 0.5, 1.0, 50.0):
        _, _, _, _, tr, te = build_test_env(0.0005, 0.6, pf)
        eff[str(pf)] = dict(train=stream_signature(tr), test=stream_signature(te))
    diag["patch_effectiveness_theta0.0005"] = eff

    # 3) stream identity across pruning factors at theta in {0.002, 0.005}
    ident = {}
    for th in (0.002, 0.005):
        sigs = {}
        for pf in (0.0, 0.5, 1.0):
            _, _, _, _, tr, te = build_test_env(th, 0.6, pf)
            sigs[str(pf)] = dict(train=stream_signature(tr),
                                 test=stream_signature(te))
        ident[str(th)] = sigs
    diag["stream_identity_by_prune_factor"] = ident

    # 4) BFS compute cost (edge relaxations + frontier sizes over all events in
    #    both spans) per (theta, prune_factor): the pruning/compute trade-off
    cost = []
    for th, pf in [(0.0, 0.5), (0.002, 0.0), (0.002, 0.5), (0.002, 1.0),
                   (0.005, 0.0), (0.005, 0.5), (0.005, 1.0)]:
        counter = {"edge_relaxations": 0, "frontier_nodes": 0}
        _, _, _, _, tr, te = build_test_env(th, 0.6, pf, counter=counter)
        cost.append(dict(theta=th, prune_factor=pf,
                         edge_relaxations=counter["edge_relaxations"],
                         frontier_nodes=counter["frontier_nodes"],
                         stream_train=tr.n, stream_test=te.n))
        print(f"[cost] theta={th} pf={pf} relax={counter['edge_relaxations']} "
              f"frontier={counter['frontier_nodes']} stream={tr.n}/{te.n}",
              flush=True)
    diag["bfs_compute_cost"] = cost

    # 5) gamma invariance: compare LLM strength-bucket mix, llm_conf, and the
    #    traded action vectors across gamma
    gam = {}
    ref_actions = None
    for g in (0.4, 0.6, 0.8):
        cfg, market, kg, agent, tr, te = build_test_env(0.0, g, 0.5)
        buckets = {"low": 0, "mid": 0, "high": 0}
        for it in te.stream:
            m = abs(it["graph_potential"])
            b = "high" if m >= 0.03 else ("mid" if m >= 0.01 else "low")
            buckets[b] += 1
        SupplyChainKG.activate = make_activate(0.5)
        try:
            fuser = RobustFusionTrader(cfg).fit(tr)
            acts = fuser.act(te)
        finally:
            SupplyChainKG.activate = _ORIG_ACTIVATE
        obs = te.all_obs()
        lc = np.abs(obs[:, 4])
        gam[str(g)] = dict(
            test_bucket_mix=buckets,
            llm_conf_mean=round(float(lc.mean()), 4),
            llm_conf_ge_0_4=int((lc >= 0.4).sum()),
            n_traded=int((acts != 0).sum()),
        )
        if ref_actions is None:
            ref_actions = acts
            gam[str(g)]["actions_equal_gamma0.4"] = True
        else:
            gam[str(g)]["actions_equal_gamma0.4"] = bool(
                len(acts) == len(ref_actions) and (acts == ref_actions).all())
        agent.flush()
    diag["gamma_invariance"] = gam

    out = os.path.join(OUT_DIR, "diagnostics.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, ensure_ascii=False)
    print(f"[done] wrote {out}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_results = {"task": "pt_structure E8 rerun: theta / pruning / gamma on pretest spec",
                   "config": CONFIG, "hold_days": HOLD,
                   "txn_cost_one_way": 0.001, "seed": 2026,
                   "parts": {}}

    # ---- (a) theta sweep, default pruning factor 0.5 -----------------------
    thetas = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
    part_a = [run_one(theta=th, gamma=0.6, prune_factor=0.5,
                      label=f"a_theta={th}") for th in thetas]
    all_results["parts"]["a_theta_sweep"] = part_a

    # sanity: theta=0, gamma=0.6, pf=0.5 must reproduce the PRETEST headline
    # (outputs/aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json:
    #  net Sharpe 1.4364, 472 traded, hit 0.5148)
    base = part_a[0]
    all_results["sanity_baseline_reproduced"] = dict(
        expected=dict(sharpe=1.4364, n_traded=472, hit_rate=0.5148),
        got=dict(sharpe=base["sharpe_net"], n_traded=base["n_traded"],
                 hit_rate=base["hit_rate"]),
        ok=bool(abs(base["sharpe_net"] - 1.4364) < 0.02
                and base["n_traded"] == 472),
    )

    # ---- (b) frontier-pruning factor at theta in {0.002, 0.005} ------------
    part_b = []
    for th in (0.002, 0.005):
        for pf in (0.0, 0.5, 1.0):
            part_b.append(run_one(theta=th, gamma=0.6, prune_factor=pf,
                                  label=f"b_theta={th}_pf={pf}"))
    all_results["parts"]["b_frontier_pruning"] = part_b

    # ---- (c) gamma sweep at default theta=0 --------------------------------
    gammas = [0.4, 0.5, 0.6, 0.7, 0.8]
    part_c = [run_one(theta=0.0, gamma=g, prune_factor=0.5,
                      label=f"c_gamma={g}") for g in gammas]
    all_results["parts"]["c_gamma_sweep"] = part_c

    out_path = os.path.join(OUT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"[done] wrote {out_path}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--diagnostics":
        diagnostics()
    else:
        main()
