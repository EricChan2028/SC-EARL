#!/usr/bin/env python3
"""AAAI-27 revision, tag pt_figures: regenerate ALL paper figures from the
CLEAN pretest outputs at publication quality (300 dpi PNG + vector PDF).

Reads ONLY these JSONs (all produced by the pt_* / cleangraph30 fleet on the
look-ahead-free pretest spec, configs/uploaded_clean30_pretest.yaml):

  fig_regime      outputs/aaai_pt_core/regime_diag/regime_diag.json ["figure"]
                  outputs/aaai_cleangraph30/walkforward_clean.json  ["clean"]
  fig_robustness  outputs/aaai_pt_gates/gate_ladder_pretest.json    ["table"]
                  outputs/aaai_pt_gates/robust_gates_pretest.json   (env-worst split bar)
                  outputs/aaai_pt_gatewf/gatewf.json ["summary_per_dec_at_test_implied_frac"]
                  outputs/aaai_pt_structure/theta/results.json ["parts"]["a_theta_sweep"]
                  outputs/aaai_pt_structure/polarity/results.json   (A runs + B flips)
  fig_equity      outputs/aaai_pt_figures/equity_series.json (dumped here on first
                  run from the pretest main split via the ORIGINAL pipeline;
                  100% LLM-cache-hit, asserted)
  fig_horizon     outputs/aaai_pt_core/horizon/horizon.json ["table"]
  fig_calibration outputs/aaai_pt_gates/calibration_pretest.json
  fig_hops        outputs/aaai_pt_core/ablations/ablations.json ["table"]
                  outputs/aaai_pt_structure/theta/results.json (hop candidate counts)
  fig_ablation    outputs/aaai_pt_core/ablations/ablations.json ["table"]

Writes <name>.png (dpi=300) + <name>.pdf into ../paper_aaai/figures/ and a run
log to outputs/aaai_pt_figures_run.log.  Idempotent; single entry point:

  python scripts/aaai_pt_figures.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(_HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, _HERE)
os.chdir(REPO)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIG_DIR = os.path.abspath(os.path.join(REPO, "..", "paper_aaai", "figures"))
OUT_DIR = os.path.join("outputs", "aaai_pt_figures")
LOG_PATH = os.path.join("outputs", "aaai_pt_figures_run.log")
EQUITY_JSON = os.path.join(OUT_DIR, "equity_series.json")
CONFIG = "configs/uploaded_clean30_pretest.yaml"
CACHE_SRC = "outputs/cache_cleangraph30_pretest/llm_cache.json"
CACHE_EXTRA = "outputs/cache_pt_structure/llm_cache.json"
CACHE = "outputs/cache_pt_figures/llm_cache.json"
EXPECT = dict(sharpe=1.4364, n_traded=472, hit_rate=0.5148)   # pretest headline

# Okabe-Ito (colorblind-safe; validated with the dataviz six-checks script:
# adjacent-pair CVD dE >= 7.6, normal-vision floor 24.2, lightness band PASS).
BLUE, AMBER, GREEN, PINK, VERM, SKY, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#7F7F7F")
# fixed entity assignment (never cycled): SC-EARL=BLUE GraphOnly=AMBER
# LLMOnly=GREEN BuyHold=PINK; condition pair: train=SKY test=BLUE;
# harmful/flip=VERM; neutral=GREY.

# LaTeX display widths (in): AAAI two-column, columnwidth=3.3, textwidth=6.875.
COL_W, TEXT_W = 3.3, 6.875
DISPLAY_W = {
    "fig_regime": 0.78 * COL_W,
    "fig_robustness": 0.92 * TEXT_W,
    "fig_equity": 0.90 * COL_W,
    "fig_horizon": 0.82 * COL_W,
    "fig_calibration": 0.82 * COL_W,
    "fig_hops": 0.72 * COL_W,
    "fig_ablation": 0.95 * COL_W,
}

LOG_LINES: list[str] = []


def log(msg: str):
    print(msg, flush=True)
    LOG_LINES.append(msg)


def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def style(base_font: float):
    plt.rcParams.update({
        "font.size": base_font,
        "font.family": "sans-serif",
        "axes.titlesize": base_font,
        "axes.labelsize": base_font,
        "xtick.labelsize": base_font - 0.5,
        "ytick.labelsize": base_font - 0.5,
        "legend.fontsize": base_font - 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name: str, fig_w_in: float, base_font: float):
    png = os.path.join(FIG_DIR, name + ".png")
    pdf = os.path.join(FIG_DIR, name + ".pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    disp = DISPLAY_W[name]
    eff_dpi = fig_w_in * 300.0 / disp
    eff_pt = base_font * disp / fig_w_in
    log(f"[save] {name}: png+pdf  fig_w={fig_w_in:.2f}in  display={disp:.2f}in  "
        f"effective_dpi={eff_dpi:.0f}  min_font_at_display~{(base_font-1.0)*disp/fig_w_in:.1f}pt "
        f"(base {base_font}pt -> {eff_pt:.1f}pt)")


def panel_label(ax, s, dx=-0.02, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 0.5,
            fontweight="bold", va="bottom", ha="right")


# ========================================================================= #
# fig_equity data dump (pretest main split, ORIGINAL pipeline, cache-only)
# ========================================================================= #
def dump_equity_series():
    """Re-run the pretest main split through the original pipeline and save the
    daily net portfolio return series for SC-EARL / GraphOnly / LLMOnly /
    BuyHold. 100% LLM-cache-hit enforced (placeholder API key + cache-size
    assertion => new_api_calls == 0)."""
    if os.path.exists(EQUITY_JSON):
        log(f"[equity] reusing existing {EQUITY_JSON}")
        return load(EQUITY_JSON)

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    merged = {}
    for src in (CACHE_SRC, CACHE_EXTRA):
        if os.path.exists(src):
            merged.update(load(src))
    if os.path.exists(CACHE):
        merged.update(load(CACHE))
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)

    # Offline cache-only mode: the agent requires the env var to exist, but a
    # placeholder guarantees any cache MISS raises (auth error) instead of
    # silently spending API calls -> new_api_calls == 0 by construction.
    if not os.environ.get("DASHSCOPE_API_KEY"):
        os.environ["DASHSCOPE_API_KEY"] = "offline-cache-only-placeholder"
        log("[equity] DASHSCOPE_API_KEY not set -> placeholder (cache-only mode)")

    from scearl.agent import PropagationAgent
    from scearl.backtest import daily_portfolio_returns, perf_metrics
    from scearl.data import load_market
    from scearl.env import EventTradingEnv
    from scearl.fusion_policy import RobustFusionTrader
    from scearl.kg import SupplyChainKG
    from scearl.policy import (baseline_buy_and_hold, baseline_graph_only,
                               baseline_llm_only)
    from scearl.utils import load_config, set_seed, time_splits
    from run_experiment import evaluate_actions

    cfg = load_config(CONFIG)
    cfg["agent"]["cache_path"] = CACHE
    set_seed(cfg["seed"])
    m = load_market(cfg)
    kg = SupplyChainKG(m, cfg)
    ag = PropagationAgent(cfg)
    cache_pre = len(ag._cache)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    hold = 3
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, hold, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, hold, True)

    fuser = RobustFusionTrader(cfg).fit(tr)
    acts = {
        "SC-EARL": fuser.act(te),
        "GraphOnly": baseline_graph_only(te),
        "LLMOnly": baseline_llm_only(te),
        "BuyHold": baseline_buy_and_hold(te),
    }
    out = {"config": CONFIG, "hold_days": hold, "txn_cost_note":
           "env pnl is NET of rl.txn_cost=10bps one-way per unit position",
           "series": {}, "metrics": {}}
    for name, a in acts.items():
        pnl, dec = evaluate_actions(te, a)
        mm = perf_metrics(pnl, decisions=dec, hold_days=hold)
        daily = daily_portfolio_returns(pnl, dec, hold_days=hold)
        out["series"][name] = {
            "dates": [str(d.date()) for d in daily.index],
            "daily_net_return": [float(x) for x in daily.values],
        }
        out["metrics"][name] = {k: (float(v) if isinstance(v, (int, float)) else v)
                                for k, v in mm.items()}
        log(f"[equity] {name}: sharpe={mm['sharpe']:.4f} traded={mm.get('n_traded')} "
            f"days={len(daily)}")

    sc = out["metrics"]["SC-EARL"]
    ok = (abs(sc["sharpe"] - EXPECT["sharpe"]) < 0.02
          and int(sc["n_traded"]) == EXPECT["n_traded"]
          and abs(sc["hit_rate"] - EXPECT["hit_rate"]) < 0.005)
    if not ok:
        raise RuntimeError(f"SANITY FAIL equity dump: expected {EXPECT} got {sc}")
    cache_post = len(ag._cache)
    if cache_post != cache_pre:
        raise RuntimeError(f"CACHE MISS: {cache_post - cache_pre} new LLM calls")
    out["sanity"] = {"expected": EXPECT,
                     "got": {k: sc[k] for k in ("sharpe", "n_traded", "hit_rate")},
                     "cache_entries_pre": cache_pre, "cache_entries_post": cache_post,
                     "new_api_calls": 0}
    log(f"[equity] sanity OK (sharpe {sc['sharpe']:.4f}, {sc['n_traded']} traded); "
        f"cache {cache_pre}->{cache_post}, new_api_calls=0")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(EQUITY_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


# ========================================================================= #
# MAIN PAPER
# ========================================================================= #
def fig_regime():
    """(a) clean walk-forward per-fold net Sharpe; (b) train-vs-test directional
    accuracy; (c) LLM per-decision net Sharpe sign flip."""
    base = 9.5
    style(base)
    rd = load("outputs/aaai_pt_core/regime_diag/regime_diag.json")["figure"]
    wf = load("outputs/aaai_cleangraph30/walkforward_clean.json")

    fig = plt.figure(figsize=(3.35, 4.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02], width_ratios=[1.6, 1.0],
                          hspace=0.52, wspace=0.55)
    axa = fig.add_subplot(gs[0, :])
    axb = fig.add_subplot(gs[1, 0])
    axc = fig.add_subplot(gs[1, 1])

    # --- (a) walk-forward per fold ---
    folds = wf["clean"]
    x = np.arange(len(folds))
    sc = [f["sc_earl"]["sharpe"] for f in folds]
    go = [f["graph_only"]["sharpe"] for f in folds]
    lo = [f["llm_only"]["sharpe"] for f in folds]
    w = 0.27
    axa.bar(x - w, sc, w, color=BLUE, edgecolor="black", lw=0.4,
            label=f"SC-EARL (mean {np.mean(sc):+.2f})")
    axa.bar(x, go, w, color=AMBER, edgecolor="black", lw=0.4,
            label=f"GraphOnly (mean {np.mean(go):+.2f})")
    axa.bar(x + w, lo, w, color=GREEN, edgecolor="black", lw=0.4,
            label=f"LLMOnly (mean {np.mean(lo):+.2f})")
    axa.axhline(0, color="black", lw=0.7)
    axa.set_xticks(x)
    axa.set_xticklabels([f"{i+1}" for i in x])
    axa.set_xlabel("Walk-forward fold", labelpad=1)
    axa.set_ylabel("Net Sharpe")
    axa.legend(loc="lower left", frameon=False, borderpad=0.1,
               handlelength=1.0, labelspacing=0.25, fontsize=base - 1.6)
    panel_label(axa, "(a)")

    # --- (b) directional accuracy train vs test ---
    acc = [
        ("Graph\n(all)", rd["graph_polarity_directional_acc"]),
        ("LLM\n(traded)", rd["llm_traded_acc"]),
        ("LLM\n(all)", rd["llm_all_decision_acc"]),
    ]
    xb = np.arange(len(acc))
    wb = 0.36
    axb.bar(xb - wb / 2, [a[1]["train"] for a in acc], wb, color=SKY,
            edgecolor="black", lw=0.4, label="train")
    axb.bar(xb + wb / 2, [a[1]["test"] for a in acc], wb, color=BLUE,
            edgecolor="black", lw=0.4, label="test")
    axb.axhline(0.5, color=GREY, ls="--", lw=0.8)
    axb.text(2.35, 0.505, "chance", color=GREY, fontsize=base - 2.2,
             ha="right", va="bottom")
    ab = rd["llm_abstain_frac"]
    axb.text(2.0, max(acc[2][1].values()) + 0.03,
             f"abstains\n{ab['train']:.0%}/{ab['test']:.0%}",
             ha="center", va="bottom", fontsize=base - 2.2, color=GREY)
    axb.set_xticks(xb)
    axb.set_xticklabels([a[0] for a in acc], fontsize=base - 1.5)
    axb.set_ylim(0, 0.72)
    axb.set_ylabel("Directional accuracy")
    axb.legend(loc="upper right", frameon=False, borderpad=0.1,
               handlelength=1.0, labelspacing=0.25)
    panel_label(axb, "(b)")

    # --- (c) LLM per-decision net Sharpe: sign flip ---
    sh = rd["llm_per_decision_sharpe_net_all"]
    nt = rd["llm_n_traded"]
    axc.bar([0], [sh["train"]], 0.55, color=SKY, edgecolor="black", lw=0.4)
    axc.bar([1], [sh["test"]], 0.55, color=BLUE, edgecolor="black", lw=0.4)
    axc.axhline(0, color="black", lw=0.7)
    axc.text(0, sh["train"] - 0.13, f"{sh['train']:+.2f}", ha="center",
             va="top", fontsize=base - 1.8)
    axc.text(1, sh["test"] + 0.11, f"{sh['test']:+.2f}", ha="center",
             va="bottom", fontsize=base - 1.8)
    axc.set_xticks([0, 1])
    axc.set_xticklabels([f"train\nn={nt['train']}", f"test\nn={nt['test']}"],
                        fontsize=base - 1.5)
    axc.set_ylim(-1.75, 2.35)
    axc.set_ylabel("LLM net Sharpe\n(per-decision)", labelpad=0)
    axc.annotate("sign\nflips", xy=(0.5, 0.62), xycoords="axes fraction",
                 ha="center", fontsize=base - 2.0, color=VERM, fontweight="bold")
    panel_label(axc, "(c)")

    save(fig, "fig_regime", 3.35, base)


def fig_robustness():
    """(a) gate ladder: main split vs walk-forward mean (+per-fold dots);
    (b) theta sweep; (c) polarity variants vs adversarial sign flips."""
    base = 8.5
    style(base)
    gl = load("outputs/aaai_pt_gates/gate_ladder_pretest.json")["table"]
    rg = load("outputs/aaai_pt_gates/robust_gates_pretest.json")["table"]
    wfs = load("outputs/aaai_pt_gatewf/gatewf.json")[
        "summary_per_dec_at_test_implied_frac"]
    th = load("outputs/aaai_pt_structure/theta/results.json")["parts"]["a_theta_sweep"]
    pol = load("outputs/aaai_pt_structure/polarity/results.json")

    fig = plt.figure(figsize=(7.2, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.62)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])

    # --- (a) gate ladder, split vs WF ---
    rows = [  # (label, split net, WF summary key)
        ("LLM confidence", gl["LLM-confidence gate (ours)"]["sharpe_net"],
         "LLM-confidence gate"),
        (r"$|\hat\varphi|$ (structural)", gl["|graph potential| gate"]["sharpe_net"],
         "|graph potential| gate"),
        ("learned logistic", gl["Learned logistic gate"]["sharpe_net"],
         "Learned logistic gate"),
        ("|recent move|", gl["|recent move| gate"]["sharpe_net"],
         "|recent move| gate"),
        ("random (matched)", gl["random gate (matched)"]["sharpe_net"],
         "random gate (matched)"),
        ("no gate", gl["no gate (all)"]["sharpe_net"], "no gate (all)"),
        ("env-ens. worst",
         rg["Env-ensemble logistic (min/worst-case)"]["sharpe_net"],
         "Env-ensemble logistic (worst-case)"),
    ]
    rows.sort(key=lambda r: wfs[r[2]]["net_mean"], reverse=True)
    y = np.arange(len(rows))[::-1]
    hb = 0.34
    split_v = [r[1] for r in rows]
    wf_v = [wfs[r[2]]["net_mean"] for r in rows]
    axa.barh(y + hb / 2, split_v, hb, color="#CFCFCF", edgecolor="black",
             lw=0.4, label="main split")
    axa.barh(y - hb / 2, wf_v, hb, color=BLUE, edgecolor="black",
             lw=0.4, label="walk-forward mean")  # legend shortened below
    for yi, r in zip(y, rows):
        pf = wfs[r[2]]["net_per_fold"]
        axa.plot(pf, [yi - hb / 2] * len(pf), "o", ms=2.6, mfc="white",
                 mec=BLUE, mew=0.7, zorder=5)
    axa.axvline(0, color="black", lw=0.7)
    axa.set_yticks(y)
    axa.set_yticklabels([r[0] for r in rows], fontsize=base - 1.0)
    axa.set_xlim(-2.05, 1.9)
    axa.set_xlabel("Per-decision net Sharpe (matched selectivity)", labelpad=1)
    i_llm = [i for i, r in enumerate(rows) if r[0] == "LLM confidence"][0]
    axa.text(0.55, y[i_llm] - hb / 2,
             f"+ in {wfs['LLM-confidence gate']['n_pos_net']}/5 folds",
             va="center", fontsize=base - 1.8, color=BLUE)
    i_rm = [i for i, r in enumerate(rows) if r[0] == "|recent move|"][0]
    i_ew = [i for i, r in enumerate(rows) if r[0] == "env-ens. worst"][0]
    axa.annotate("split winners\ncollapse", xy=(split_v[i_rm], y[i_rm] + hb / 2),
                 xytext=(1.55, 1.62), fontsize=base - 1.8, color=VERM,
                 ha="center", va="center",
                 arrowprops=dict(arrowstyle="-", color=VERM, lw=0.7,
                                 shrinkB=2))
    axa.annotate("", xy=(split_v[i_ew], y[i_ew] + hb / 2), xytext=(1.55, 1.30),
                 arrowprops=dict(arrowstyle="-", color=VERM, lw=0.7, shrinkB=2))
    handles, labels = axa.get_legend_handles_labels()
    labels = ["main split", "WF mean"]
    handles.append(Line2D([], [], marker="o", ls="none", ms=2.6, mfc="white",
                          mec=BLUE, mew=0.7))
    labels.append("per fold")
    axa.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.995),
               ncol=3, frameon=False, borderpad=0.1, handlelength=1.0,
               columnspacing=0.8, handletextpad=0.4, fontsize=base - 2.0)
    panel_label(axa, "(a)", dx=-0.32, dy=1.05)

    # --- (b) theta sweep ---
    thetas = [r["theta"] for r in th]
    sh = [r["sharpe_net"] for r in th]
    nt = [r["n_traded"] for r in th]
    xs = np.arange(len(thetas))
    live = [i for i in range(len(th)) if nt[i] >= 100]
    axb.plot([xs[i] for i in live], [sh[i] for i in live], "-o", color=BLUE,
             lw=1.5, ms=4, zorder=4)
    # degenerate / collapsed points
    for i in range(len(th)):
        if i in live:
            continue
        if nt[i] > 0:  # theta=0.005: 40 trades, Sharpe 8.2 -> clipped arrow
            axb.annotate(f"{sh[i]:.1f}\n(n={nt[i]})", xy=(xs[i], 2.05),
                         ha="center", va="top", fontsize=base - 1.8, color=GREY)
            axb.plot(xs[i], 2.18, marker="^", color=GREY, ms=4, clip_on=False)
        else:
            axb.plot(xs[i], 0.0, marker="x", color=GREY, ms=4, mew=1.2)
    axb.axvspan(3.5, len(thetas) - 0.5, color=GREY, alpha=0.10, lw=0)
    axb.text(5.0, 1.35, "decision stream\ncollapses", ha="center",
             fontsize=base - 1.8, color=GREY)
    n_off = {0: (-14, -10), 1: (-4, -13), 2: (2, -13), 3: (12, -6)}
    for i in live:
        axb.annotate(f"n={nt[i]}", xy=(xs[i], sh[i]),
                     xytext=n_off.get(i, (0, -12)),
                     textcoords="offset points", ha="center",
                     fontsize=base - 2.4, color=GREY)
    axb.axhline(0, color="black", lw=0.7)
    axb.set_xticks(xs)
    axb.set_xticklabels(["0", "5e-4", "1e-3", "2e-3", "5e-3", "1e-2", "2e-2"],
                        fontsize=base - 2.2, rotation=38, ha="right",
                        rotation_mode="anchor")
    axb.set_ylim(-0.45, 2.3)
    axb.set_xlabel(r"Activation threshold $\theta$", labelpad=1)
    axb.set_ylabel("Net Sharpe (test)")
    panel_label(axb, "(b)", dx=-0.18)

    # --- (c) polarity variants ---
    A = pol["A_30stock_pretest"]["runs"]
    B = pol["B_perturbation_30stock_pretest"]
    bars = [
        ("hand-set", A["hand_baseline"]["sharpe"], BLUE),
        ("estimated", A["estimated"]["sharpe"], SKY),
        ("sign-only", A["sign_only"]["sharpe"], SKY),
        ("magnitude-wtd", A["mw"]["sharpe"], SKY),
        ("flip supplies_to", B["supplies_to_flip"]["sharpe"], VERM),
        ("flip buys_from", B["buys_from_flip"]["sharpe"], VERM),
    ]
    yc = np.arange(len(bars))[::-1]
    axc.barh(yc, [b[1] for b in bars], 0.62,
             color=[b[2] for b in bars], edgecolor="black", lw=0.4)
    for yi, b in zip(yc, bars):
        v = b[1]
        if v < -4:      # long negative bar: label inside, white
            axc.text(v + 0.25, yi, f"{v:+.2f}", va="center", ha="left",
                     fontsize=base - 1.8, color="white")
        else:
            axc.text(v + (0.18 if v >= 0 else -0.18), yi, f"{v:+.2f}",
                     va="center", ha="left" if v >= 0 else "right",
                     fontsize=base - 1.8)
    axc.axvline(0, color="black", lw=0.7)
    axc.set_yticks(yc)
    axc.set_yticklabels([b[0] for b in bars], fontsize=base - 1.0)
    axc.set_xlim(-7.4, 3.6)
    axc.set_xlabel("Net Sharpe (test)", labelpad=1)
    axc.legend(handles=[Patch(fc=SKY, ec="black", lw=0.4, label="data-driven"),
                        Patch(fc=VERM, ec="black", lw=0.4, label="adversarial flip")],
               loc="upper left", frameon=False, borderpad=0.1,
               handlelength=1.0, labelspacing=0.25, fontsize=base - 2.0)
    panel_label(axc, "(c)", dx=-0.40)

    save(fig, "fig_robustness", 7.2, base)


# ========================================================================= #
# SUPPLEMENTARY
# ========================================================================= #
def fig_equity(eq):
    base = 8.5
    style(base)
    import matplotlib.dates as mdates
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    order = [("SC-EARL", BLUE, "-", 1.7),
             ("LLMOnly", GREEN, "--", 1.1),
             ("GraphOnly", AMBER, "-.", 1.1),
             ("BuyHold", PINK, ":", 1.1)]
    for name, c, ls, lw in order:
        s = eq["series"][name]
        dates = np.array(s["dates"], dtype="datetime64[D]")
        eqty = np.cumprod(1.0 + np.asarray(s["daily_net_return"]))
        ax.plot(dates, eqty, ls, color=c, lw=lw, label=name)
    ax.axhline(1.0, color=GREY, lw=0.6, ls="-", alpha=0.6)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlabel("2023 test period", labelpad=1)
    ax.set_ylabel("Cumulative wealth (net)")
    ax.legend(loc="lower left", frameon=False, borderpad=0.1,
              handlelength=1.5, labelspacing=0.25)
    save(fig, "fig_equity", 3.4, base)


def fig_horizon():
    base = 9.0
    style(base)
    t = load("outputs/aaai_pt_core/horizon/horizon.json")["table"]
    H = [1, 2, 3, 4, 5]
    sc = [t[f"H={h}"]["SC-EARL"]["sharpe"] for h in H]
    lo = [t[f"H={h}"]["LLMOnly"]["sharpe"] for h in H]
    go = [t[f"H={h}"]["GraphOnly"]["sharpe"] for h in H]
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    ax.plot(H, sc, "-o", color=BLUE, lw=1.6, ms=4.5, label="SC-EARL")
    ax.plot(H, lo, "--s", color=GREEN, lw=1.3, ms=4, label="LLMOnly")
    ax.plot(H, go, "-.^", color=AMBER, lw=1.3, ms=4, label="GraphOnly")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(H)
    ax.set_xlabel("Holding horizon $H$ (days)", labelpad=1)
    ax.set_ylabel("Net Sharpe (test)")
    ax.annotate(f"{sc[2]:+.2f}", xy=(3, sc[2]), xytext=(10, -8),
                textcoords="offset points", ha="left", fontsize=base - 1.8,
                color=BLUE)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=3,
              frameon=False, borderpad=0.1, handlelength=1.2,
              columnspacing=0.7, handletextpad=0.35, fontsize=base - 2.0)
    save(fig, "fig_horizon", 3.2, base)


def fig_calibration():
    base = 9.0
    style(base)
    c = load("outputs/aaai_pt_gates/calibration_pretest.json")
    et = c["ece_test"]
    fig, ax = plt.subplots(figsize=(3.2, 2.7))
    lo, hi = 0.30, 0.66
    ax.plot([lo, hi], [lo, hi], ls="--", color=GREY, lw=0.9, zorder=1)
    ax.text(0.63, 0.645, "perfect", color=GREY, fontsize=base - 2.2,
            ha="right", va="top", rotation=38)
    specs = [("raw", BLUE, "o"), ("isotonic", GREEN, "s"), ("platt", AMBER, "^")]
    nmax = max(b["n"] for k, _, _ in specs for b in et[k]["bins"] if b["n"])
    for key, col, mk in specs:
        bins = [b for b in et[key]["bins"] if b["n"]]
        xs = [b["conf"] for b in bins]
        ys = [b["acc"] for b in bins]
        ss = [30 + 70 * b["n"] / nmax for b in bins]
        ax.plot(xs, ys, "-", color=col, lw=1.0, alpha=0.7, zorder=2)
        ax.scatter(xs, ys, s=ss, marker=mk, facecolor=col, edgecolor="black",
                   lw=0.5, zorder=3,
                   label=f"{'Platt' if key == 'platt' else key} "
                         f"(ECE {et[key]['ece']:.3f})")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted confidence (bin mean)", labelpad=1)
    ax.set_ylabel("Empirical accuracy")
    ax.legend(loc="lower right", frameon=False, borderpad=0.1,
              handlelength=1.0, labelspacing=0.3, fontsize=base - 1.6)
    ax.text(0.02, 0.985, "marker size $\\propto$ bin count",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=base - 2.4, color=GREY)
    save(fig, "fig_calibration", 3.2, base)


def fig_hops():
    base = 9.5
    style(base)
    a = load("outputs/aaai_pt_core/ablations/ablations.json")["table"]
    th0 = load("outputs/aaai_pt_structure/theta/results.json")["parts"]["a_theta_sweep"][0]
    ks = [1, 2, 3]
    sh = [a[f"hops={k}"]["sharpe"] for k in ks]
    counts = [th0["test_hop_mix"][str(k)] for k in ks]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(2.8, 2.9), sharex=True,
        gridspec_kw=dict(height_ratios=[1.7, 1.0], hspace=0.14))
    ax1.plot(ks, sh, "-o", color=BLUE, lw=1.6, ms=5)
    for k, v in zip(ks, sh):
        ax1.annotate(f"{v:.2f}", xy=(k, v), xytext=(0, 5),
                     textcoords="offset points", ha="center", fontsize=base - 1.8)
    ax1.axhline(0, color="black", lw=0.7)
    ax1.set_ylim(-0.15, 1.85)
    ax1.set_ylabel("Net Sharpe")
    ax2.bar(ks, counts, 0.5, color=SKY, edgecolor="black", lw=0.4)
    for k, n in zip(ks, counts):
        ax2.annotate(f"{n}", xy=(k, n), xytext=(0, 1.5),
                     textcoords="offset points", ha="center", fontsize=base - 2.2)
    ax2.set_ylim(0, 1420)
    ax2.set_yticks([0, 600, 1200])
    ax2.set_ylabel("Candidates", labelpad=2)
    ax2.set_xticks(ks)
    ax2.set_xlabel("Propagation depth $k$ (hops)", labelpad=1)
    save(fig, "fig_hops", 2.8, base)


def fig_ablation():
    base = 8.5
    style(base)
    a = load("outputs/aaai_pt_core/ablations/ablations.json")["table"]
    rows = [
        ("SC-EARL (full)", a["SC-EARL (full)"]["sharpe"], BLUE),
        ("w/o conflict de-risk", a["w/o conflict de-risk"]["sharpe"], SKY),
        (r"decay $\gamma\in[0.4,0.8]$", a["decay gamma=0.6"]["sharpe"], SKY),
        ("pre-event magnitude", a["preevent magnitude (SC-EARL)"]["sharpe"], SKY),
        ("hops $k$=1", a["hops=1"]["sharpe"], SKY),
        ("hops $k$=2", a["hops=2"]["sharpe"], SKY),
        ("PPO fusion (free RL)", a["PPO fusion (overfit ctrl)"]["sharpe"], AMBER),
        ("w/o importance gate", a["w/o importance gate"]["sharpe"], VERM),
        ("mid-conf gate (thr 0.2/0.3)", a["gate thr=0.3"]["sharpe"], VERM),
    ]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ax.barh(y, [r[1] for r in rows], 0.62, color=[r[2] for r in rows],
            edgecolor="black", lw=0.4)
    for yi, r in zip(y, rows):
        v = r[1]
        ax.text(v + (0.10 if v >= 0 else -0.10), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=base - 1.8)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=base - 1.0)
    ax.set_xlim(-4.4, 2.6)
    ax.set_xlabel("Net Sharpe (test)", labelpad=1)
    ax.text(0.02, 0.62,
            "invariances: conflict de-risk,\n$\\gamma$ sweep, pre-event magnitude\n"
            "$\\equiv$ full (bit-identical trades)",
            transform=ax.transAxes, fontsize=base - 2.4, color=GREY, va="top")
    save(fig, "fig_ablation", 3.5, base)


# ========================================================================= #
def verify():
    from PIL import Image
    log("[verify] file check:")
    ok = True
    now = time.time()
    for name, disp in DISPLAY_W.items():
        for ext in (".png", ".pdf"):
            p = os.path.join(FIG_DIR, name + ext)
            if not os.path.exists(p):
                log(f"  MISSING {p}")
                ok = False
                continue
            age = now - os.path.getmtime(p)
            if age > 3600:
                log(f"  STALE   {p} ({age/60:.0f} min old)")
                ok = False
        p = os.path.join(FIG_DIR, name + ".png")
        if os.path.exists(p):
            im = Image.open(p)
            wpx, hpx = im.size
            meta_dpi = im.info.get("dpi", ("?",))[0]
            eff = wpx / disp
            flag = "OK " if eff >= 300 else "LOW"
            if eff < 300:
                ok = False
            log(f"  {flag} {name}.png {wpx}x{hpx}px meta_dpi={meta_dpi} "
                f"display={disp:.2f}in -> effective {eff:.0f} dpi")
    return ok


def main():
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    log(f"[pt_figures] {time.strftime('%Y-%m-%d %H:%M:%S')}  fig_dir={FIG_DIR}")
    eq = dump_equity_series()
    fig_regime()
    fig_robustness()
    fig_equity(eq)
    fig_horizon()
    fig_calibration()
    fig_hops()
    fig_ablation()
    ok = verify()
    log(f"[pt_figures] done in {time.time()-t0:.1f}s  verify={'OK' if ok else 'FAIL'}")
    log("[data gaps] none blocking. Notes: (1) no saved daily-PnL series existed "
        "for the pretest main split -> dumped via original pipeline into "
        f"{EQUITY_JSON} (cache-only, new_api_calls=0 asserted). "
        "(2) calibration reliability diagram has only 2 populated raw bins "
        "(LLM emits 5 discrete confidence levels; bins drawn as measured). "
        "(3) theta>=0.005 rows have n_traded<=40 (stream collapse) -> shown "
        "clipped/annotated, not as a comparable Sharpe.")
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    print(f"[log] {LOG_PATH}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
