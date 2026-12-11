"""Data figures of the paper (Figures 2-4). Every plotted value is read from the released
result files or from the independent graph rebuild (regraph*.json)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R, AN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]   # reported-results dir, analysis dir, output dir


def J(rel):
    with open(os.path.join(R, rel), encoding="utf8") as f:
        return json.load(f)


def JA(name):
    with open(os.path.join(AN, name), encoding="utf8") as f:
        return json.load(f)


BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, LBLUE, BAND = "#000000", "#cde2fb", "#dceef9"
EDGE = dict(edgecolor="black", linewidth=0.9)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.0, "axes.titlesize": 7.4, "axes.labelsize": 7.0,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.4,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "hatch.color": "black", "hatch.linewidth": 0.5, "pdf.fonttype": 42,
})


def tidy(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_axisbelow(True)


def bar_labels(ax, rects, fmt="{:.2f}", pad=0.06, fs=5.8):
    lo, hi = ax.get_ylim()
    span = hi - lo
    for r in rects:
        v = r.get_height()
        y = v + pad * span * 0.35 if v >= 0 else v - pad * span * 0.35
        ax.text(r.get_x() + r.get_width() / 2, y, fmt.format(v), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=fs, color=INK)


# ------------------------------------------------------------------ audit figure
m30_pre = J("aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
m30_full = J("aaai_cleangraph30/orig_check/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
m30_train = J("aaai_cleangraph30/main/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
fp = J("aaai_fullscale_pretest/results.json")
fc = J("aaai_fullscale_clean/results.json")
m500_pre = fp["main_split"]["SC-EARL (KG+LLM gate)"]["sharpe"]
m500_full = fc["leaky_reference"]["scearl_same_day_sharpe"]
m500_train = fc["main_split"]["SC-EARL (KG+LLM gate)"]["sharpe"]
g30, g500 = JA("regraph.json"), JA("regraph500.json")
wf = J("aaai_cleangraph30/walkforward_clean.json")
wf_clean = [f["sc_earl"]["sharpe"] for f in wf["clean"]]
wf_leak = [f["sc_earl"]["sharpe"] for f in wf["orig"]]

fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.78), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
ax = axs[0]
w = 0.24
xs = [0, 1]
rows = [("point-in-time, primary", BLUE, [m30_pre, m500_pre]),
        ("full sample", ORANGE, [m30_full, m500_full]),
        ("train only", AQUA, [m30_train, m500_train])]
rects = []
for k, (lab, col, vals) in enumerate(rows):
    rects += ax.bar([x + (k - 1) * (w + 0.02) for x in xs], vals, w, color=col, label=lab, **EDGE)
ax.set_xticks(xs)
ax.set_xticklabels(["30 stocks", "500 stocks"])
ax.set_ylim(0, 6.9)
ax.set_ylabel("net Sharpe, held-out split")
ax.set_title("(a) What the leak buys", loc="left")
tidy(ax)
bar_labels(ax, rects)
for x, hp, hf in ((0, m30_pre, m30_full), (1, m500_pre, m500_full)):
    ax.annotate("", xy=(x - 0.03, hf * 0.96), xytext=(x - 0.27, hp + 1.15),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=6,
                                connectionstyle="arc3,rad=-0.35"))
    ax.text(x - 0.27, hp + 0.62, f"\u00d7{hf / hp:.1f}", ha="center", va="bottom", fontsize=6.4,
            fontweight="bold")
ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1)

ax = axs[1]
sets = [("added by full-sample fit", dict(color=ORANGE), "only_full_sample"),
        ("kept by both fits", dict(color="white", hatch="//////"), "in_both"),
        ("dropped by full-sample fit", dict(color=BLUE), "only_pretest")]
xb = [0, 1.15]   # wider gap so the chance label sits between the groups
rects = []
for k, (lab, sty, key) in enumerate(sets):
    vals = [g30["leak_mechanism"][key]["sign_agree_test"], g500["leak_mechanism"][key]["sign_agree_test"]]
    ns = [g30["leak_mechanism"][key]["n"], g500["leak_mechanism"][key]["n"]]
    bx = [x + (k - 1) * (w + 0.02) for x in xb]
    rects += ax.bar(bx, vals, w, label=lab, **sty, **EDGE)
    for xx, nn in zip(bx, ns):
        ax.text(xx, 0.035, f"{nn:,}", ha="center", va="bottom", fontsize=5.0, rotation=90,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
ax.axhline(0.5, color=INK, lw=0.6, ls=(0, (2, 2)))
ax.text(0.575, 0.515, "chance", fontsize=5.8, color=INK, ha="center", va="bottom")
ax.set_xticks(xb)
ax.set_xticklabels(["30 stocks", "500 stocks"])
ax.set_ylim(0, 1.62)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("edge sign = test-window sign")
ax.set_title("(b) How it buys it", loc="left")
tidy(ax)
bar_labels(ax, rects, fmt="{:.2f}")
ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1, ncol=1)

ax = axs[2]
folds = range(1, 6)
w2 = 0.34
ax.bar([f - w2 / 2 - 0.01 for f in folds], wf_leak, w2, color=ORANGE,
       label=f"full-sample graph, mean {sum(wf_leak) / 5:.2f}", **EDGE)
ax.bar([f + w2 / 2 + 0.01 for f in folds], wf_clean, w2, color=BLUE,
       label=f"point-in-time graph, mean {sum(wf_clean) / 5:.2f}", **EDGE)
ax.axhline(0, color=INK, lw=0.6)
ax.axhline(sum(wf_leak) / 5, color=ORANGE, lw=0.8, ls=(0, (3, 2)), zorder=0)
ax.axhline(sum(wf_clean) / 5, color=BLUE, lw=0.8, ls=(0, (3, 2)), zorder=0)
for f, a, b in zip(folds, wf_leak, wf_clean):
    ax.text(f - w2 / 2 - 0.01, a + 0.25, f"{a:.1f}", ha="center", va="bottom", fontsize=5.2)
    ax.text(f + w2 / 2 + 0.01, b + 0.25 if b >= 0 else b - 0.25, f"{b:.1f}".replace("-", "\u2212"),
            ha="center", va="bottom" if b >= 0 else "top", fontsize=5.2)
ax.set_xticks(list(folds))
ax.set_xticklabels([f"fold {f}" for f in folds])
ax.set_ylim(-3.2, 14.2)
ax.set_yticks([-2, 0, 2, 4, 6, 8, 10, 12])
ax.set_ylabel("net Sharpe per fold")
ax.set_title("(c) The leak inflates every walk-forward fold", loc="left")
tidy(ax)
ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.1)
fig.tight_layout(pad=0.25, w_pad=1.1)
fig.savefig(os.path.join(OUT, "fig_audit.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_audit.png"), dpi=220, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ asymmetry figure
rd = J("aaai_pt_core/regime_diag/regime_diag.json")
gp_tr = 2 * rd["graph_polarity"]["train"]["acc_nonzero_fwd"] - 1
gp_te = 2 * rd["graph_polarity"]["test"]["acc_nonzero_fwd"] - 1
ll_tr = 2 * rd["llm_direction"]["train"]["acc_on_traded"] - 1
ll_te = 2 * rd["llm_direction"]["test"]["acc_on_traded"] - 1
lad = J("aaai_pt_gates/gate_ladder_pretest.json")["table"]
rob = J("aaai_pt_gates/robust_gates_pretest.json")["table"]
gw = J("aaai_pt_gatewf/gatewf.json")["summary_per_dec_at_test_implied_frac"]
GATES = [("LLM confidence", lad["LLM-confidence gate (ours)"]["sharpe_net"], "LLM-confidence gate"),
         (r"structural $|\hat\phi|$", lad["|graph potential| gate"]["sharpe_net"], "|graph potential| gate"),
         ("learned logistic", lad["Learned logistic gate"]["sharpe_net"], "Learned logistic gate"),
         ("|recent move|", lad["|recent move| gate"]["sharpe_net"], "|recent move| gate"),
         ("env. ensemble, worst case", rob["Env-ensemble logistic (min/worst-case)"]["sharpe_net"],
          "Env-ensemble logistic (worst-case)"),
         ("random, matched", lad["random gate (matched)"]["sharpe_net"], "random gate (matched)"),
         ("no gate", lad["no gate (all)"]["sharpe_net"], "no gate (all)")]

hop = J("aaai_pt_structure/theta/trades_by_hop.json")["by_hop"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.86), gridspec_kw={"width_ratios": [0.80, 1.25, 0.72]},
                        layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
ax = axs[0]
for lab, col, a, b in (("graph direction", ORANGE, gp_tr, gp_te), ("LLM direction, traded", AQUA, ll_tr, ll_te)):
    ax.plot([0, 1], [a, b], color=col, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot([0, 1], [a, b], "o", ms=5.2, color=col, mec="black", mew=0.6, zorder=3, label=lab)
    ax.text(-0.07, a, f"{a:+.3f}".replace("-", "−"), ha="right", va="center", fontsize=6.0, color=INK)
    ax.text(1.07, b, f"{b:+.3f}".replace("-", "−"), ha="left", va="center", fontsize=6.0, color=INK)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlim(-0.55, 1.55)
ax.set_xticks([0, 1])
ax.set_xticklabels([f"train\nn={rd['n_decisions']['train']:,}", f"test\nn={rd['n_decisions']['test']:,}"])
ab_tr = rd["llm_direction"]["train"]["frac_abstain"]
ab_te = rd["llm_direction"]["test"]["frac_abstain"]
ax.text(0.06, ll_tr - 0.012, f"LLM abstains {100 * ab_tr:.0f}%", ha="left", va="top", fontsize=5.4)
ax.text(1.05, ll_te - 0.014, f"abstains {100 * ab_te:.0f}%", ha="left", va="top", fontsize=5.4)
ax.set_ylim(-0.1, 0.16)
ax.set_ylabel(r"directional edge, $2\cdot$accuracy$-1$")
ax.set_title("(a) Direction: one stable, one flips", loc="left")
tidy(ax)
ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1, fontsize=5.8)

ax = axs[1]
ys = list(range(len(GATES)))[::-1]
for y, (lab, single, key) in zip(ys, GATES):
    per = gw[key]["net_per_fold"]
    mean = gw[key]["net_mean"]
    ax.plot(per, [y] * len(per), "o", ms=3.0, mfc=LBLUE, mec="black", mew=0.4, zorder=1)
    ax.annotate("", xy=(mean, y), xytext=(single, y),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, shrinkA=3.2, shrinkB=3.2,
                                mutation_scale=6), zorder=2)
    ax.plot(single, y, "o", ms=5.0, mfc="white", mec=INK, mew=0.9, zorder=3)
    ax.plot(mean, y, "o", ms=5.4, color=BLUE, mec="black", mew=0.6, zorder=4)
ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(ys)
ax.set_yticklabels([g[0] for g in GATES])
ax.get_yticklabels()[0].set_fontweight("bold")
ax.set_xlabel("per-decision net Sharpe at matched trade count")
ax.set_title("(b) Materiality: single-split winners collapse", loc="left")
ax.set_xlim(-2.05, 1.85)
tidy(ax)
ax.tick_params(axis="y", length=0)
handles = [Line2D([], [], ls="", marker="o", ms=5.0, mfc="white", mec=INK, mew=0.9, label="single split"),
           Line2D([], [], ls="", marker="o", ms=5.4, color=BLUE, mec="black", mew=0.6, label="walk-forward mean"),
           Line2D([], [], ls="", marker="o", ms=3.0, mfc=LBLUE, mec="black", mew=0.4, label="individual folds")]
ax.legend(handles=handles, loc="lower right", handletextpad=0.3, borderaxespad=0.1)

ax = axs[2]
hk = ["1", "2", "3"]
cand = [hop[h]["candidates"] for h in hk]
trad = [hop[h]["traded"] for h in hk]
ax.bar([i - 0.19 for i in range(3)], cand, 0.36, color=LBLUE, label="candidates", **EDGE)
ax.bar([i + 0.19 for i in range(3)], trad, 0.36, color=BLUE, label="traded", **EDGE)
for i, (c, t) in enumerate(zip(cand, trad)):
    ax.text(i - 0.19, c + 25, f"{c:,}", ha="center", va="bottom", fontsize=5.4)
    ax.text(i + 0.19, t + 25, f"{t:,}", ha="center", va="bottom", fontsize=5.4)
ax.set_xticks(range(3))
ax.set_xticklabels(["hop 1", "hop 2", "hop 3"])
ax.set_ylim(0, 1450)
ax.set_ylabel("decisions, 30 stocks")
ax.set_title("(c) Only first hops pass", loc="left")
ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.1)
tidy(ax)
fig.savefig(os.path.join(OUT, "fig_asym.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_asym.png"), dpi=220, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ walk-forward + horizon figure
wf500 = J("aaai_fullscale_clean/walkforward.json")["summary"]
hz = J("aaai_pt_core/horizon/horizon.json")["table"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.62), gridspec_kw={"width_ratios": [1.0, 1.15, 0.95]})
S3 = [("SC-EARL", BLUE), ("GraphOnly", ORANGE), ("LLMOnly", AQUA)]
ax = axs[0]
vals30 = {"SC-EARL": wf_clean, "GraphOnly": [f["graph_only"]["sharpe"] for f in wf["clean"]],
          "LLMOnly": [f["llm_only"]["sharpe"] for f in wf["clean"]]}
w3 = 0.25
for k, (name, col) in enumerate(S3):
    ax.bar([f + (k - 1) * (w3 + 0.015) for f in range(1, 6)], vals30[name], w3, color=col, label=name, **EDGE)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(1, 6))
for name, col in S3:
    ax.axhline(sum(vals30[name]) / 5, color=col, lw=0.8, ls=(0, (3, 2)), zorder=0)
ax.set_xticklabels([f"F{f}" for f in range(1, 6)])
ax.set_ylabel("net Sharpe per fold")
ax.set_title("(a) 30 stocks, five anchored folds", loc="left")
ax.set_ylim(-6.8, 4.3)
tidy(ax)
ax.text(5.45, 3.75, "SC-EARL above GraphOnly: 5/5", ha="right", va="center", fontsize=6.0, color=INK)

ax = axs[1]
years = list(range(2020, 2026))
vals500 = {"SC-EARL": wf500["SC-EARL"]["per_fold"], "GraphOnly": wf500["GraphOnly(cal)"]["per_fold"],
           "LLMOnly": wf500["LLMOnly"]["per_fold"]}
for k, (name, col) in enumerate(S3):
    ax.bar([i + (k - 1) * (w3 + 0.015) for i in range(6)], vals500[name], w3, color=col, label=name, **EDGE)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(6))
for name, col in S3:
    ax.axhline(sum(vals500[name]) / 6, color=col, lw=0.8, ls=(0, (3, 2)), zorder=0)
ax.set_xticklabels([str(y) for y in years])
ax.set_title("(b) 500 stocks, six yearly folds", loc="left")
ax.set_ylim(-6.8, 4.3)
tidy(ax)
ax.text(-0.45, 3.75, "SC-EARL above GraphOnly: 6/6", ha="left", va="center", fontsize=6.0, color=INK)

ax = axs[2]
H = [1, 2, 3, 4, 5]
ax.axvspan(2.8, 3.2, color=BAND, lw=0, zorder=0)
for name, col in S3:
    v = [hz[f"H={h}"][name]["sharpe"] for h in H]
    ax.plot(H, v, color=col, lw=1.4, solid_capstyle="round", zorder=2)
    ax.plot(H, v, "o", ms=4.2, color=col, mec="black", mew=0.5, zorder=3, label=name)
    dy = -0.35 if name == "SC-EARL" else 0.35
    ax.text(3.12, v[2] + dy, f"{v[2]:.2f}".replace("-", "\u2212"), ha="left", va="top" if dy < 0 else "bottom",
            fontsize=5.4)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(H)
ax.set_xlabel("holding horizon $H$, days")
ax.set_title("(c) Two signals, two clocks", loc="left")
ax.set_ylim(-7.6, 3.0)
tidy(ax)
ax.legend(handles=[Patch(facecolor=c, edgecolor="black", linewidth=0.9, label=n) for n, c in S3],
          loc="lower right", handlelength=1.2, borderaxespad=0.1, ncol=1)
fig.tight_layout(pad=0.25, w_pad=1.0)
fig.savefig(os.path.join(OUT, "fig_wf.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_wf.png"), dpi=220, bbox_inches="tight")
plt.close(fig)

# record exactly what was plotted
dump = {"audit_a": {"30": [m30_pre, m30_full, m30_train], "500": [m500_pre, m500_full, m500_train]},
        "audit_c": {"leak": wf_leak, "clean": wf_clean},
        "asym_a": {"graph": [gp_tr, gp_te], "llm": [ll_tr, ll_te]},
        "asym_b": {g[0]: {"single": g[1], "wf_mean": gw[g[2]]["net_mean"], "wf": gw[g[2]]["net_per_fold"]} for g in GATES},
        "wf500": vals500, "wf30": vals30,
        "horizon": {n: [hz[f"H={h}"][n]["sharpe"] for h in H] for n, _ in S3},
        "asym_c": {"candidates": cand, "traded": trad}}
json.dump(dump, open(os.path.join(OUT, "plotted_values.json"), "w"), indent=1)
print("figures written")
