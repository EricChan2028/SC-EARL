"""Camera-ready data figures for ASTAD #10 (fig_asym and fig_wf; fig_audit is unchanged).

Every plotted value is read from a result file: the released reported results (R),
the submitted-version analyses (AN) and the camera-ready analyses cr_*.json (AN).
Style rules from the author: no grey text or lines, every bar framed in black,
dense panels without overlaps."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

R, AN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]


def J(rel):
    with open(os.path.join(R, rel), encoding="utf8") as f:
        return json.load(f)


def JA(name):
    with open(os.path.join(AN, name), encoding="utf8") as f:
        return json.load(f)


BLUE, ORANGE, AQUA, NAVY = "#2a78d6", "#eb6834", "#1baf7a", "#001E5F"
INK, LBLUE, BAND, LORANGE = "#000000", "#cde2fb", "#dceef9", "#fbd9c7"
EDGE = dict(edgecolor="black", linewidth=0.9)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.0, "axes.titlesize": 7.4, "axes.labelsize": 7.0,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.2,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "hatch.color": "black", "hatch.linewidth": 0.5, "pdf.fonttype": 42,
})


def tidy(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_axisbelow(True)


def neg(s):
    return s.replace("-", "−")


rel = JA("cr_llmrel.json")["results"]
fh = JA("cr_firsthop.json")["results"]
dec = JA("cr_decompose.json")["results"]
lld = JA("cr_llmdir.json")["results"]
llo = JA("cr_llmonly.json")["results"]
K30 = ["30_main"] + [f"30_fold{k}" for k in range(5)]
K500 = ["500_main"] + [f"500_fold{y}" for y in range(2020, 2026)]
F30 = [f"30_fold{k}" for k in range(5)]
F500 = [f"500_fold{y}" for y in range(2020, 2026)]

# ------------------------------------------------------------------ audit figure (content unchanged)
def bar_labels(ax, rects, fmt="{:.2f}", pad=0.06, fs=5.8):
    lo, hi = ax.get_ylim()
    span = hi - lo
    for r in rects:
        v = r.get_height()
        y = v + pad * span * 0.35 if v >= 0 else v - pad * span * 0.35
        ax.text(r.get_x() + r.get_width() / 2, y, fmt.format(v), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=fs, color=INK)


m30_pre = J("aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
m30_full = J("aaai_cleangraph30/orig_check/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
m30_train = J("aaai_cleangraph30/main/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
fpj = J("aaai_fullscale_pretest/results.json")
fcj = J("aaai_fullscale_clean/results.json")
m500_pre = fpj["main_split"]["SC-EARL (KG+LLM gate)"]["sharpe"]
m500_full = fcj["leaky_reference"]["scearl_same_day_sharpe"]
m500_train = fcj["main_split"]["SC-EARL (KG+LLM gate)"]["sharpe"]
g30, g500 = JA("regraph_44783.json"), JA("regraph500_44783.json")
wfa = J("aaai_cleangraph30/walkforward_clean.json")
wf_clean = [f["sc_earl"]["sharpe"] for f in wfa["clean"]]
wf_leak = [f["sc_earl"]["sharpe"] for f in wfa["orig"]]

fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.64), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
ax = axs[0]
w = 0.24
xb0 = [0, 1]
rows = [("point-in-time, primary", BLUE, [m30_pre, m500_pre]),
        ("full sample", ORANGE, [m30_full, m500_full]),
        ("train only", AQUA, [m30_train, m500_train])]
rects = []
for k, (lab, col, vals) in enumerate(rows):
    rects += ax.bar([x + (k - 1) * (w + 0.02) for x in xb0], vals, w, color=col, label=lab, **EDGE)
ax.set_xticks(xb0)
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
    ax.text(x - 0.27, hp + 0.62, f"×{hf / hp:.1f}", ha="center", va="bottom", fontsize=6.4,
            fontweight="bold")
ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1)

ax = axs[1]
sets = [("added by full-sample fit", dict(color=ORANGE), "only_full_sample"),
        ("kept by both fits", dict(color="white", hatch="//////"), "in_both"),
        ("dropped by full-sample fit", dict(color=BLUE), "only_pretest")]
xb = [0, 1.15]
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
    ax.text(f + w2 / 2 + 0.01, b + 0.25 if b >= 0 else b - 0.25, f"{b:.1f}".replace("-", "−"),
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

fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.84), gridspec_kw={"width_ratios": [1.0, 1.22, 0.92]},
                        layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.035)

# (a) LLM direction by relation, every training and test window
ax = axs[0]
dump_a = {}
xs = {("supplies_to", "train"): 0.0, ("supplies_to", "test"): 0.62,
      ("buys_from", "train"): 1.62, ("buys_from", "test"): 2.24}
ax.axvspan(1.31, 2.55, color=LORANGE, lw=0, zorder=0)
for (r, w), x0 in xs.items():
    for keys, col, dx in ((K30, ORANGE, -0.11), (K500, BLUE, 0.11)):
        for i, k in enumerate(keys):
            v = rel[k][w][r]["llm"]["edge"]
            main = k.endswith("main")
            ax.plot(x0 + dx + (0.035 * (i - 3) if not main else 0.0), v,
                    "s" if main else "o", ms=4.6 if main else 3.4,
                    mfc=(col if w == "test" else "white"), mec=col if w == "train" else "black",
                    mew=0.9 if w == "train" else 0.45, zorder=3)
            dump_a.setdefault(f"{r}/{w}", {})[k] = v
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(list(xs.values()))
ax.set_xticklabels(["train", "test", "train", "test"])
ax.set_xlim(-0.42, 2.62)
ax.set_ylim(-0.345, 0.27)
agree_s = [rel[k]["train"]["supplies_to"]["agree"] for k in K30 + K500]
agree_b = [rel[k]["train"]["buys_from"]["agree"] for k in K30 + K500]
dump_a["agree_range"] = dict(supplies_to=[min(agree_s), max(agree_s)], buys_from=[min(agree_b), max(agree_b)])
ax.text(0.31, 0.258, r"$\mathtt{supplies\_to}$", ha="center", va="top", fontsize=6.6)
ax.text(1.93, 0.258, r"$\mathtt{buys\_from}$", ha="center", va="top", fontsize=6.6)
ax.set_ylabel(r"LLM directional edge, $2\cdot$acc$-1$")
ax.set_title("(a) The LLM misreads $\\mathtt{buys\\_from}$", loc="left")
tidy(ax)
handles = [Line2D([], [], ls="", marker="o", ms=3.6, mfc=ORANGE, mec="black", mew=0.45, label="30 stocks"),
           Line2D([], [], ls="", marker="o", ms=3.6, mfc=BLUE, mec="black", mew=0.45, label="500 stocks"),
           Line2D([], [], ls="", marker="s", ms=4.2, mfc="white", mec=INK, mew=0.8, label="main split")]
ax.legend(handles=handles, loc="lower center", handletextpad=0.15, borderaxespad=0.05, fontsize=5.6,
          ncol=3, columnspacing=0.7, bbox_to_anchor=(0.5, -0.015))

# (b) gate ladder (unchanged content)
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
ax.set_title("(b) Single-split winners collapse", loc="left")
ax.set_xlim(-2.05, 1.85)
tidy(ax)
ax.tick_params(axis="y", length=0)
handles = [Line2D([], [], ls="", marker="o", ms=5.0, mfc="white", mec=INK, mew=0.9, label="single split"),
           Line2D([], [], ls="", marker="o", ms=5.4, color=BLUE, mec="black", mew=0.6, label="walk-forward mean"),
           Line2D([], [], ls="", marker="o", ms=3.0, mfc=LBLUE, mec="black", mew=0.4, label="individual folds")]
ax.legend(handles=handles, loc="upper left", handletextpad=0.3, borderaxespad=0.05, fontsize=5.8,
          labelspacing=0.2, bbox_to_anchor=(-0.01, 1.03))

# (c) SC-EARL against the first-hop rule, every fold, two accountings
ax = axs[2]
dump_c = {}
lims = (-2.9, 3.7)
ax.plot(lims, lims, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
for keys, col in ((F30, ORANGE), (F500, BLUE)):
    for k in keys:
        a = fh[k]["rules"]["Hop-1 rule"]
        b = fh[k]["rules"]["SC-EARL"]
        ax.plot(a["sharpe"], b["sharpe"], "o", ms=4.2, color=col, mec="black", mew=0.5, zorder=3)
        ax.plot(a["mtm_rt"], b["mtm_rt"], "D", ms=3.6, mfc="white", mec=col, mew=1.0, zorder=3)
        if dec[k]["params"]["conflict_cut"] < 1:
            for xx, yy in ((a["sharpe"], b["sharpe"]), (a["mtm_rt"], b["mtm_rt"])):
                ax.plot(xx, yy, "o", ms=8.0, mfc="none", mec=INK, mew=0.7, zorder=4)
        dump_c[k] = dict(table1=[a["sharpe"], b["sharpe"]], mtm=[a["mtm_rt"], b["mtm_rt"]])
ax.set_xlim(*lims)
ax.set_ylim(*lims)
ax.set_xlabel("first-hop rule, no LLM")
ax.set_ylabel("SC-EARL, LLM gate")
won_t = sum(fh[k]["rules"]["SC-EARL"]["sharpe"] > fh[k]["rules"]["Hop-1 rule"]["sharpe"] for k in F30 + F500)
won_m = sum(fh[k]["rules"]["SC-EARL"]["mtm_rt"] > fh[k]["rules"]["Hop-1 rule"]["mtm_rt"] for k in F30 + F500)
ax.text(-2.75, 3.45, f"above the diagonal:\n{won_t}/11 net, {won_m}/11 MTM", ha="left", va="top", fontsize=5.8)
ax.set_title("(c) SC-EARL against a first-hop rule", loc="left")
tidy(ax)
handles = [Line2D([], [], ls="", marker="o", ms=4.0, color=ORANGE, mec="black", mew=0.5, label="30 stocks"),
           Line2D([], [], ls="", marker="o", ms=4.0, color=BLUE, mec="black", mew=0.5, label="500 stocks"),
           Line2D([], [], ls="", marker="D", ms=3.4, mfc="white", mec=INK, mew=0.9, label="MTM"),
           Line2D([], [], ls="", marker="o", ms=6.6, mfc="none", mec=INK, mew=0.7, label=r"$\lambda{=}0$ fold")]
ax.legend(handles=handles, loc="lower right", handletextpad=0.15, borderaxespad=0.05, fontsize=5.6,
          labelspacing=0.22, bbox_to_anchor=(1.02, -0.02))
fig.savefig(os.path.join(OUT, "fig_asym.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_asym.png"), dpi=220, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ walk-forward + horizon figure
wf = J("aaai_cleangraph30/walkforward_clean.json")
wf500 = J("aaai_fullscale_clean/walkforward.json")["summary"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.52), gridspec_kw={"width_ratios": [1.0, 1.15, 0.95]})
S3 = [("SC-EARL", BLUE), ("GraphOnly", ORANGE), ("LLMOnly", AQUA)]
ax = axs[0]
vals30 = {"SC-EARL": [f["sc_earl"]["sharpe"] for f in wf["clean"]],
          "GraphOnly": [f["graph_only"]["sharpe"] for f in wf["clean"]],
          "LLMOnly": [lld[k]["true"]["llmonly_sharpe"] for k in F30]}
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
           "LLMOnly": [lld[k]["true"]["llmonly_sharpe"] for k in F500]}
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
hz = llo["30_horizon"]
H = [1, 2, 3, 4, 5]
ax.axvspan(2.8, 3.2, color=BAND, lw=0, zorder=0)
SER = [("SC-EARL", "SC_EARL", BLUE, "-"), ("GraphOnly", "GraphOnly", ORANGE, "-"),
       ("LLMOnly", "LLMOnly_true", AQUA, "-"), ("first-hop rule", "Hop1", NAVY, (0, (3, 1.6)))]
for name, key, col, ls in SER:
    v = [hz[f"H={h}"][key] for h in H]
    ax.plot(H, v, color=col, lw=1.3, ls=ls, solid_capstyle="round", zorder=2)
    ax.plot(H, v, "o", ms=3.8, color=col, mec="black", mew=0.5, zorder=3, label=name)
v_sc, v_h1 = hz["H=3"]["SC_EARL"], hz["H=3"]["Hop1"]
ax.text(0.9, 4.25, f"at $H{{=}}3$: SC-EARL {v_sc:.2f},\nfirst-hop rule {v_h1:.2f}", ha="left", va="top",
        fontsize=5.6, linespacing=1.15)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(H)
ax.set_xlabel("holding horizon $H$, days")
ax.set_title("(c) Two signals, two clocks", loc="left")
ax.set_ylim(-9.4, 4.4)
ax.set_yticks([-7.5, -5, -2.5, 0, 2.5])
tidy(ax)
ax.legend(handles=[Line2D([], [], color=c, lw=1.3, ls=ls, marker="o", ms=3.4, mec="black", mew=0.5, label=n)
                   for n, _, c, ls in SER],
          loc="lower right", handlelength=1.8, borderaxespad=0.05, ncol=2, columnspacing=0.8,
          fontsize=5.6, bbox_to_anchor=(1.02, -0.02))
fig.tight_layout(pad=0.25, w_pad=1.0)
fig.savefig(os.path.join(OUT, "fig_wf.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_wf.png"), dpi=220, bbox_inches="tight")
plt.close(fig)

dump = {"asym_a": dump_a, "asym_b": {g[0]: {"single": g[1], "wf_mean": gw[g[2]]["net_mean"]} for g in GATES},
        "asym_c": dump_c, "wf30": vals30, "wf500": vals500,
        "horizon": {n: [hz[f"H={h}"][k] for h in H] for n, k, _, _ in SER}}
json.dump(dump, open(os.path.join(AN, "plotted_values_cr.json"), "w"), indent=1)
print("figures written")
