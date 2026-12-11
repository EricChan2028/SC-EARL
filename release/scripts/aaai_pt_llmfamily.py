#!/usr/bin/env python3
"""LLM-family sensitivity of SC-EARL on the PRETEST (look-ahead-free) spec.

Tag: pt_llmfamily. Adapted from scripts/aaai_llmfamily.py (original-graph
experiment, TASK E4 / reviewer Q2a) with three changes ONLY:
  1. CONFIG -> configs/uploaded_clean30_pretest.yaml (directed edges re-fit on
     all data strictly before the first test day; 191 edges; train
     2022-01-04..2023-03-16, test 2023-07-06..2023-12-29).
  2. All caches are PRIVATE COPIES under outputs/cache_pt_llmfamily*:
       qwen-plus   seeded from outputs/cache_cleangraph30_pretest/llm_cache.json
       qwen-<m>    seeded from outputs/cache_llm_<m>/llm_cache.json (the
                   original experiment's fresh per-model caches). Neither the
                   shared pretest cache nor the original per-model caches are
                   ever written; only genuinely new payload combos on the
                   pretest stream hit the API (temperature 0).
  3. Model list fixed to the task list: qwen-plus (reference), qwen-turbo,
     qwen-max, qwen-long. (qwen2.5-7b/72b were 403 access-denied on this key
     in the original run and are out of scope here.)

Everything else (fusion re-tuning on train per model, direction-accuracy,
abstention, confidence-half split, matched-selectivity LLM-conf vs |phi| gate,
cross-model agreement/Spearman, date-block bootstrap of the plus-vs-|phi| gap,
ETA=0.4, HOLD=3, TXN=10bps, N_BOOT=1000, seeds) is byte-identical in logic.

Run (cwd = sckg_trade):
  python scripts/aaai_pt_llmfamily.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scearl.agent import PropagationAgent
from scearl.backtest import perf_metrics
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.fusion_policy import RobustFusionTrader
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits
from run_experiment import evaluate_actions

CONFIG = "configs/uploaded_clean30_pretest.yaml"
OUT_DIR = ensure_dir("outputs/aaai_pt_llmfamily")
# seeds (READ-ONLY): shared pretest cache + original experiment's per-model caches
SEED_PLUS = "outputs/cache_cleangraph30_pretest/llm_cache.json"
SEED_MODEL = "outputs/cache_llm_{m}/llm_cache.json"
# private caches (the only ones ever written)
REF_CACHE = "outputs/cache_pt_llmfamily/llm_cache.json"
MODEL_CACHE = "outputs/cache_pt_llmfamily_{m}/llm_cache.json"
REF_METRICS = "outputs/aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json"
HOLD = 3
TXN = 0.001          # 10 bps one-way, matches cfg rl.txn_cost
ETA = 0.4            # LLM-confidence gate threshold (same as original E4; also
                     # the imp_gate the pretest headline fusion selected on train)
N_BOOT = 1000
BOOT_SEED = 2026

API_FAILURES: list = []   # verbatim log of every API failure


# --------------------------------------------------------------------------- #
# Retry wrapper for transient API errors (rate limits etc.). Monkeypatched so
# no core file is modified. Non-transient errors are re-raised after logging.
_orig_qwen = PropagationAgent._qwen


def _qwen_retry(self, payload):
    last = None
    for attempt, pause in enumerate((0, 2, 6, 15)):
        if pause:
            time.sleep(pause)
        try:
            return _orig_qwen(self, payload)
        except Exception as e:  # noqa: BLE001
            last = e
            msg = f"model={self.cfg.get('model')} attempt={attempt + 1} payload={payload!r} error={type(e).__name__}: {e}"
            API_FAILURES.append(msg)
            print(f"[api-fail] {msg}", flush=True)
    raise last


PropagationAgent._qwen = _qwen_retry


# --------------------------------------------------------------------------- #
def per_decision_sharpe(pnl):
    """Annualized Sharpe over TRADED (non-zero) per-decision PnLs (same
    definition as scripts/gate_comparison.py)."""
    pnl = np.asarray(pnl, dtype=float)
    pnl = pnl[pnl != 0]
    if len(pnl) < 2 or pnl.std() == 0:
        return 0.0
    return float(pnl.mean() / (pnl.std() + 1e-9) * np.sqrt(252))


def coarse_payload(item) -> str:
    """Reproduce PropagationAgent's coarse-bucketed prompt for a stream item."""
    mag = abs(item["graph_potential"])
    b = "high" if mag >= 0.03 else ("mid" if mag >= 0.01 else "low")
    return (f"event={item['etype']}; relation={item.get('relation', 'supplies_to')}; "
            f"hop={item['hop']}; link_strength={b}")


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def seed_cache(seed_path: str, private_path: str) -> str:
    """Copy a READ-ONLY seed cache to a private path (only if the private copy
    does not exist yet. In the anonymous release, the raw seed cache is absent;
    an empty overlay is created and PropagationAgent loads the released frozen
    table for the requested model."""
    ensure_dir(os.path.dirname(private_path))
    if not os.path.exists(private_path):
        if os.path.exists(seed_path):
            shutil.copyfile(seed_path, private_path)
            print(f"[cache] seeded {private_path} from {seed_path}", flush=True)
        else:
            with open(private_path, "w", encoding="utf-8") as fh:
                json.dump({}, fh)
            print(f"[cache] empty overlay {private_path}; using frozen table",
                  flush=True)
    else:
        print(f"[cache] reusing existing private cache {private_path}", flush=True)
    return private_path


def run_model(model: str, cache_path: str):
    """Full 30-stock SC-EARL pipeline (pretest graph) with the given LLM model.
    Returns a dict of metrics plus the raw arrays needed for the bootstrap
    (qwen-plus only)."""
    cfg = load_config(CONFIG)
    set_seed(cfg["seed"])
    cfg["agent"]["model"] = model
    cfg["agent"]["cache_path"] = cache_path
    cfg["agent"]["temperature"] = 0.0

    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    n_cache0 = len(ag._cache)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, HOLD, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, HOLD, True)

    fuser = RobustFusionTrader(cfg).fit(tr)       # re-tuned on train per model
    actions = fuser.act(te)
    pnl, dec = evaluate_actions(te, actions)
    mm = perf_metrics(pnl, decisions=dec, hold_days=HOLD)

    # ------- per-decision signals on the test stream -------
    obs = te.all_obs()
    llm_signed = obs[:, 4]
    llm_dir = np.sign(llm_signed)
    llm_conf = np.abs(llm_signed)
    gp = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in te.stream])
    fwd = np.array([it["fwd"] for it in te.stream])
    beta = fuser.p.graph_sign                      # train-calibrated graph sign

    traded = actions != 0
    # LLM direction accuracy vs realized sign of the forward return
    def dir_acc(mask):
        mk = mask & (llm_dir != 0) & (np.sign(fwd) != 0)
        if mk.sum() == 0:
            return float("nan"), 0
        return float((llm_dir[mk] == np.sign(fwd)[mk]).mean()), int(mk.sum())

    acc_traded, n_acc_traded = dir_acc(traded)
    acc_all, n_acc_all = dir_acc(np.ones_like(traded, dtype=bool))
    abstain = float((llm_signed == 0).mean())

    # ------- gate-ordering property: high vs low confidence halves -------
    # Trade the train-calibrated graph direction on every decision; split the
    # stream into low/high confidence halves and compare per-decision Sharpe.
    pos_graph = beta * np.sign(gp)
    pnl_graph = pos_graph * fwd - TXN * np.abs(pos_graph)      # net
    order = np.argsort(llm_conf, kind="stable")
    n_half = len(order) // 2
    lo_idx, hi_idx = order[:n_half], order[n_half:]
    s_lo = per_decision_sharpe(pnl_graph[lo_idx])
    s_hi = per_decision_sharpe(pnl_graph[hi_idx])

    # ------- matched-selectivity gate comparison: LLM-conf vs |phi| -------
    llm_mask = llm_conf >= ETA
    k = int(llm_mask.sum())
    if k >= 2:
        thr = np.sort(np.abs(gp))[::-1][min(k, len(gp)) - 1]
        phi_mask = np.abs(gp) >= thr
    else:
        phi_mask = np.zeros_like(llm_mask)
    pnl_llm_gate = np.where(llm_mask, pnl_graph, 0.0)
    pnl_phi_gate = np.where(phi_mask, pnl_graph, 0.0)
    gate_llm_s = per_decision_sharpe(pnl_llm_gate)
    gate_phi_s = per_decision_sharpe(pnl_phi_gate)
    # gross versions (to reconcile with the earlier gate tables)
    pnl_graph_g = pos_graph * fwd
    gate_llm_s_g = per_decision_sharpe(np.where(llm_mask, pnl_graph_g, 0.0))
    gate_phi_s_g = per_decision_sharpe(np.where(phi_mask, pnl_graph_g, 0.0))

    ag.flush()
    n_new_calls = len(ag._cache) - n_cache0

    # per-payload responses for cross-model consistency analysis
    payloads = sorted({coarse_payload(it) for it in tr.stream}
                      | {coarse_payload(it) for it in te.stream})
    resp = {}
    for p in payloads:
        v = ag._cache.get(sha1(p))
        if v is not None:
            resp[p] = {"direction": int(v["direction"]), "confidence": float(v["confidence"]),
                       "rationale": str(v.get("rationale", ""))[:120]}
    parse_errors = sum(1 for v in resp.values() if v["rationale"] == "parse_error")

    res = dict(
        model=model,
        cache_path=cache_path,
        fusion_params=vars(fuser.p),
        sharpe=mm["sharpe"], hit_rate=mm["hit_rate"],
        n_traded=mm["n_traded"], n_decisions=mm["n"],
        ann_return=mm["ann_return"], max_drawdown=mm["max_drawdown"],
        llm_dir_acc_traded=acc_traded, n_dir_acc_traded=n_acc_traded,
        llm_dir_acc_all=acc_all, n_dir_acc_all=n_acc_all,
        abstention_frac=abstain,
        mean_confidence=float(llm_conf.mean()),
        conf_half_sharpe_low=s_lo, conf_half_sharpe_high=s_hi,
        conf_half_gap=s_hi - s_lo,
        gate_llm_sharpe_net=gate_llm_s, gate_phi_sharpe_net=gate_phi_s,
        gate_llm_sharpe_gross=gate_llm_s_g, gate_phi_sharpe_gross=gate_phi_s_g,
        gate_trades=k,
        n_new_api_calls=n_new_calls, n_unique_payloads=len(payloads),
        parse_errors_on_payload_set=parse_errors,
    )
    raw = dict(gp=gp, fwd=fwd, llm_conf=llm_conf, llm_dir=llm_dir, beta=beta,
               dates=[str(it["date"]) for it in te.stream])
    return res, raw, resp


# --------------------------------------------------------------------------- #
def block_bootstrap_gap(raw, n_boot=N_BOOT, seed=BOOT_SEED):
    """Block bootstrap (blocks = event dates) of the LLM-gate minus |phi|-gate
    per-decision Sharpe gap, net of cost, at matched selectivity."""
    gp, fwd, lc, beta = raw["gp"], raw["fwd"], raw["llm_conf"], raw["beta"]
    dates = np.asarray(raw["dates"])
    pos = beta * np.sign(gp)
    pnl = pos * fwd - TXN * np.abs(pos)
    llm_mask = lc >= ETA
    k = int(llm_mask.sum())
    thr = np.sort(np.abs(gp))[::-1][min(k, len(gp)) - 1]
    phi_mask = np.abs(gp) >= thr

    uniq = np.unique(dates)
    by_date = {d: np.where(dates == d)[0] for d in uniq}
    rng = np.random.default_rng(seed)
    gaps, s_llm_b, s_phi_b = [], [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_date[d] for d in pick])
        s_l = per_decision_sharpe(np.where(llm_mask[idx], pnl[idx], 0.0))
        s_p = per_decision_sharpe(np.where(phi_mask[idx], pnl[idx], 0.0))
        gaps.append(s_l - s_p)
        s_llm_b.append(s_l)
        s_phi_b.append(s_p)
    gaps = np.asarray(gaps)
    point_l = per_decision_sharpe(np.where(llm_mask, pnl, 0.0))
    point_p = per_decision_sharpe(np.where(phi_mask, pnl, 0.0))
    return dict(
        n_boot=n_boot, block_unit="event_date", n_blocks=int(len(uniq)),
        eta=ETA, matched_trades=k,
        point_llm_gate_sharpe=point_l, point_phi_gate_sharpe=point_p,
        point_gap=point_l - point_p,
        gap_mean=float(gaps.mean()), gap_std=float(gaps.std(ddof=0)),
        gap_ci95=[float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))],
        gap_ci90=[float(np.percentile(gaps, 5)), float(np.percentile(gaps, 95))],
        prob_gap_le_0=float((gaps <= 0).mean()),
        llm_gate_sharpe_ci95=[float(np.percentile(s_llm_b, 2.5)), float(np.percentile(s_llm_b, 97.5))],
        phi_gate_sharpe_ci95=[float(np.percentile(s_phi_b, 2.5)), float(np.percentile(s_phi_b, 97.5))],
    )


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    out = {"config": CONFIG, "eta": ETA, "txn_cost": TXN, "hold_days": HOLD,
           "models": {}, "model_probe": {}, "api_failures": API_FAILURES,
           "cross_model_consistency": {}}

    # ---- reference: qwen-plus from a PRIVATE COPY of the shared pretest cache
    seed_cache(SEED_PLUS, REF_CACHE)
    print("[ref] running qwen-plus (cached reference) ...", flush=True)
    res_ref, raw_ref, resp_ref = run_model("qwen-plus", REF_CACHE)
    out["models"]["qwen-plus"] = res_ref
    print(f"[ref] qwen-plus Sharpe={res_ref['sharpe']:.3f} traded={res_ref['n_traded']} "
          f"hit={res_ref['hit_rate']:.3f} new_calls={res_ref['n_new_api_calls']}", flush=True)

    # sanity: reproduce the pretest headline exactly
    try:
        headline = json.load(open(REF_METRICS))["SC-EARL (KG+LLM gate)"]
        out["sanity_headline_reproduced"] = dict(
            expected_sharpe=headline["sharpe"], got_sharpe=res_ref["sharpe"],
            expected_traded=headline["n_traded"], got_traded=res_ref["n_traded"],
            ok=bool(abs(headline["sharpe"] - res_ref["sharpe"]) < 1e-9
                    and headline["n_traded"] == res_ref["n_traded"]),
        )
        print(f"[sanity] headline reproduced: {out['sanity_headline_reproduced']['ok']}", flush=True)
    except Exception as e:  # noqa: BLE001
        out["sanity_headline_reproduced"] = {"error": f"{type(e).__name__}: {e}"}

    # ---- probe the task's model list ----
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ.get("DASHSCOPE_API_KEY", ""),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    candidates = ["qwen-turbo", "qwen-max", "qwen-long"]
    run_list = []
    for mdl in candidates:
        try:
            cl.chat.completions.create(model=mdl,
                                       messages=[{"role": "user", "content": "Reply OK."}],
                                       temperature=0.0, max_tokens=8)
            out["model_probe"][mdl] = "ok"
            run_list.append(mdl)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e)[:400]}"
            out["model_probe"][mdl] = msg
            API_FAILURES.append(f"probe model={mdl} error={msg}")
            print(f"[probe] {mdl} unavailable: {msg}", flush=True)
    print(f"[probe] running models: {run_list}", flush=True)

    responses = {"qwen-plus": resp_ref}
    for mdl in run_list:
        # private cache seeded from the ORIGINAL experiment's per-model cache,
        # so the 37/39 already-answered payloads are reused; only genuinely new
        # payload combos on the pretest stream hit the API.
        cache_path = seed_cache(SEED_MODEL.format(m=mdl), MODEL_CACHE.format(m=mdl))
        try:
            print(f"[{mdl}] running pipeline ...", flush=True)
            res, _, resp = run_model(mdl, cache_path)
            out["models"][mdl] = res
            responses[mdl] = resp
            print(f"[{mdl}] Sharpe={res['sharpe']:.3f} traded={res['n_traded']} "
                  f"hit={res['hit_rate']:.3f} dir_acc={res['llm_dir_acc_traded']:.3f} "
                  f"abstain={res['abstention_frac']:.3f} "
                  f"confHalf lo/hi={res['conf_half_sharpe_low']:.2f}/{res['conf_half_sharpe_high']:.2f} "
                  f"new_calls={res['n_new_api_calls']} parse_err={res['parse_errors_on_payload_set']}", flush=True)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            out["models"][mdl] = {"model": mdl, "status": "failed", "error": err}
            API_FAILURES.append(f"pipeline model={mdl} error={err}")
            print(f"[{mdl}] FAILED: {err}\n{traceback.format_exc()}", flush=True)

    # ---- cross-model response consistency on the shared coarse payloads ----
    from scipy.stats import spearmanr
    base = responses["qwen-plus"]
    keys = sorted(base.keys())
    for mdl, resp in responses.items():
        if mdl == "qwen-plus":
            continue
        common = [p for p in keys if p in resp]
        if len(common) < 5:
            continue
        d_ref = np.array([base[p]["direction"] for p in common])
        d_m = np.array([resp[p]["direction"] for p in common])
        c_ref = np.array([base[p]["confidence"] for p in common])
        c_m = np.array([resp[p]["confidence"] for p in common])
        rho, rho_p = spearmanr(c_ref, c_m)
        out["cross_model_consistency"][mdl] = dict(
            n_common_payloads=len(common),
            direction_agreement_with_plus=float((d_ref == d_m).mean()),
            confidence_spearman_with_plus=float(rho),
            confidence_spearman_p=float(rho_p),
            gate_membership_agree=int(((c_ref >= ETA) == (c_m >= ETA)).sum()),
            mean_conf=float(c_m.mean()), mean_conf_plus=float(c_ref.mean()),
        )

    # ---- offline bootstrap of the qwen-plus gate advantage ----
    print("[boot] block bootstrap of gate-vs-|phi| gap (qwen-plus) ...", flush=True)
    out["bootstrap_gate_gap_qwen_plus"] = block_bootstrap_gap(raw_ref)
    bb = out["bootstrap_gate_gap_qwen_plus"]
    print(f"[boot] point gap={bb['point_gap']:.3f}  CI95=[{bb['gap_ci95'][0]:.3f}, "
          f"{bb['gap_ci95'][1]:.3f}]  P(gap<=0)={bb['prob_gap_le_0']:.3f}", flush=True)

    out["runtime_sec"] = round(time.time() - t0, 1)
    out["api_failures"] = API_FAILURES
    save_json(out, os.path.join(OUT_DIR, "results.json"))
    # per-payload responses for auditability
    save_json(responses, os.path.join(OUT_DIR, "per_payload_responses.json"))
    print(f"[done] results -> {OUT_DIR}/results.json  ({out['runtime_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
