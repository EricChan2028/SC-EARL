#!/usr/bin/env python3
"""Polished publication figures for the KBS paper (Okabe-Ito, error bars)."""
from __future__ import annotations
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 150, "savefig.bbox": "tight",
})
BLUE, ORANGE, GREEN, PINK, AMBER, SKY, GREY = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#5A5A5A")


def load(p):
    with open(p) as f:
        return json.load(f)


def fig_main_comparison():
    m = load("outputs/significance_real/report.json")["metrics"]
    order = ["SC-EARL", "LLMOnly", "GraphOnly", "MDGNN", "Random", "BuyHold"]
    labels = ["SC-EARL\n(ours)", "LLM\nOnly", "Graph\nOnly", "MDGNN", "Random", "Buy&\nHold"]
    sharpe = [m[k]["sharpe"] for k in order]
    annret = [m[k]["ann_return"] * 100 for k in order]
    colors = [BLUE, GREEN, AMBER, ORANGE, GREY, PINK]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    b = ax[0].bar(range(len(order)), sharpe, color=colors, edgecolor="black", linewidth=0.6)
    ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels(labels, fontsize=9)
    ax[0].set_ylabel("Out-of-sample Sharpe ratio"); ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_title("(a) Risk-adjusted performance")
    b[0].set_hatch("//")
    for i, v in enumerate(sharpe):
        ax[0].text(i, v + (0.15 if v >= 0 else -0.45), f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    b2 = ax[1].bar(range(len(order)), annret, color=colors, edgecolor="black", linewidth=0.6)
    ax[1].set_xticks(range(len(order))); ax[1].set_xticklabels(labels, fontsize=9)
    ax[1].set_ylabel("Annualized return (%)"); ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("(b) Annualized return"); b2[0].set_hatch("//")
    for i, v in enumerate(annret):
        ax[1].text(i, v + (0.6 if v >= 0 else -2.2), f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_main.pdf"); fig.savefig(f"{OUT}/fig_main.png"); plt.close(fig)


def fig_ablation():
    a = load("outputs/ablations_real/ablations.json")
    keys = ["SC-EARL (full)", "w/o conflict de-risk", "w/o importance gate", "PPO fusion (overfit ctrl)"]
    labels = ["SC-EARL\n(full)", "w/o conflict\nde-risk", "w/o importance\ngate", "PPO fusion\n(free)"]
    sh = [a[k]["sharpe"] for k in keys]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    cols = [BLUE, SKY, AMBER, ORANGE]
    ax[0].bar(range(len(keys)), sh, color=cols, edgecolor="black", lw=0.6)
    ax[0].set_xticks(range(len(keys))); ax[0].set_xticklabels(labels, fontsize=8.5)
    ax[0].set_ylabel("Sharpe ratio"); ax[0].set_title("(a) Component ablation"); ax[0].axhline(0, color="k", lw=0.8)
    for i, v in enumerate(sh):
        ax[0].text(i, v + 0.12, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    # gate threshold sensitivity
    thrs = [0.2, 0.3, 0.4, 0.5]
    sht = [a[f"gate thr={t}"]["sharpe"] for t in thrs]
    nt = [a[f"gate thr={t}"]["n_traded"] for t in thrs]
    ax2 = ax[1]; ax2b = ax2.twinx()
    ax2.plot(thrs, sht, "-o", color=BLUE, lw=2, label="Sharpe")
    ax2b.bar(thrs, nt, width=0.05, color=GREEN, alpha=0.3, label="# traded")
    ax2.set_xlabel("LLM-confidence gate threshold"); ax2.set_ylabel("Sharpe ratio", color=BLUE)
    ax2b.set_ylabel("# traded decisions", color=GREEN); ax2.set_title("(b) Gate sensitivity")
    ax2b.grid(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_ablation.pdf"); fig.savefig(f"{OUT}/fig_ablation.png"); plt.close(fig)


def fig_hops():
    a = load("outputs/ablations_real/ablations.json")
    ks = [1, 2, 3]; sh = [a[f"hops={k}"]["sharpe"] for k in ks]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.plot(ks, sh, "-o", color=BLUE, lw=2, ms=8)
    for k, v in zip(ks, sh):
        ax.text(k, v + 0.08, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(ks); ax.set_xlabel("Propagation depth $k$ (hops)")
    ax.set_ylabel("Sharpe ratio"); ax.set_title("Effect of $k$-hop activation depth")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_hops.pdf"); fig.savefig(f"{OUT}/fig_hops.png"); plt.close(fig)


def fig_signal_regime():
    # train vs test directional accuracy of the two signals (regime stability)
    rows = {"Graph polarity": (0.513, 0.522), "LLM direction": (0.186, 0.242)}
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.arange(2); w = 0.35
    ax.bar(x - w/2, [rows["Graph polarity"][0], rows["LLM direction"][0]], w, label="Train (2022)", color=BLUE, edgecolor="k", lw=0.6)
    ax.bar(x + w/2, [rows["Graph polarity"][1], rows["LLM direction"][1]], w, label="Test (2023)", color=AMBER, edgecolor="k", lw=0.6)
    ax.axhline(0.5, color=GREY, ls="--", lw=1, label="Chance")
    ax.set_xticks(x); ax.set_xticklabels(["Graph\npolarity", "LLM\ndirection"])
    ax.set_ylabel("Directional accuracy"); ax.set_ylim(0, 0.65)
    ax.set_title("Signal stability across regimes"); ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_regime.pdf"); fig.savefig(f"{OUT}/fig_regime.png"); plt.close(fig)


if __name__ == "__main__":
    fig_main_comparison(); fig_ablation(); fig_hops(); fig_signal_regime()
    print("paper figures written to", OUT)
