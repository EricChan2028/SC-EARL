"""Publication-quality figures (Okabe-Ito palette, error bars)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def fig_metric_bars(table: dict, out_dir: str):
    names = list(table.keys())
    sharpe = [table[n]["sharpe"] for n in names]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    colors = [OKABE_ITO[i % len(OKABE_ITO)] for i in range(len(names))]
    ax.bar(range(len(names)), sharpe, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Annualized Sharpe ratio")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Out-of-sample risk-adjusted performance")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_sharpe.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_sharpe.png"), dpi=150)
    plt.close(fig)


def fig_equity_curves(results: dict, out_dir: str):
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for i, (name, (pnl, _)) in enumerate(results.items()):
        if len(pnl) == 0:
            continue
        eq = np.cumprod(1.0 + np.asarray(pnl))
        ax.plot(eq, label=name, color=OKABE_ITO[i % len(OKABE_ITO)], lw=1.4)
    ax.set_xlabel("Event-decision index (test span)")
    ax.set_ylabel("Cumulative wealth (init=1)")
    ax.set_title("Event-decision equity curves")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_equity.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_equity.png"), dpi=150)
    plt.close(fig)


def fig_event_study(car, out_dir: str):
    if car is None or len(car) == 0:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, hop in enumerate(sorted(car["hop"].unique())):
        sub = car[car["hop"] == hop].sort_values("day_offset")
        ax.errorbar(
            sub["day_offset"], sub["car_mean"], yerr=1.96 * sub["car_se"],
            marker="o", ms=3, capsize=2, lw=1.3,
            color=OKABE_ITO[i % len(OKABE_ITO)], label=f"{hop}-hop targets",
        )
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Trading days after event")
    ax.set_ylabel("Direction-aligned CAR")
    ax.set_title("Supply-chain propagation: cumulative abnormal returns by hop")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_event_study.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_event_study.png"), dpi=150)
    plt.close(fig)


def make_all(table, car, results, out_dir):
    fig_metric_bars(table, out_dir)
    fig_equity_curves(results, out_dir)
    fig_event_study(car, out_dir)
