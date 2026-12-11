"""Re-derive every number in the camera-ready 44783_astad/camera_ready/main.tex from the
released result files (R) and the camera-ready analyses (AN), and check that the
manuscript states each one with the same rounding. A wrong number anywhere fails.

usage: python verify_cr_44783.py <release outputs dir> <analysis outputs dir> <main.tex>
"""
import csv
import json
import os
import re
import sys

import numpy as np

R, AN, TEX = sys.argv[1], sys.argv[2], sys.argv[3]
tex = open(TEX, encoding="utf8").read()
flat = re.sub(r"\s+", " ", tex)
ok = bad = 0


def J(rel):
    with open(os.path.join(R, rel), encoding="utf8") as f:
        return json.load(f)


def JA(name):
    with open(os.path.join(AN, name), encoding="utf8") as f:
        return json.load(f)


def check(label, value, fmt, snippet="{v}"):
    """fmt.format(value) must occur in the flattened manuscript (inside snippet)."""
    global ok, bad
    s = fmt.format(value)
    pat = snippet.replace("{v}", re.escape(s))
    if re.search(pat, flat):
        ok += 1
    else:
        bad += 1
        print(f"MISMATCH {label}: {s!r}")


def truth(label, cond):
    global ok, bad
    if cond:
        ok += 1
    else:
        bad += 1
        print(f"MISMATCH {label}")


def m2(x):
    """number as typeset inside math: $-0.09$ or 0.84"""
    return f"{x:.2f}"


# ------------------------------------------------------------------ sources
m30 = J("aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json")
fp = J("aaai_fullscale_pretest/results.json")["main_split"]
fc = J("aaai_fullscale_clean/results.json")
abl = J("aaai_pt_core/ablations/ablations.json")["table"]
lc = J("aaai_pt_core/legs_costs/legs_costs.json")
tm = J("aaai_pt_core/timing/timing_pretest.json")["results"]
rd = J("aaai_pt_core/regime_diag/regime_diag.json")
gw = J("aaai_pt_gatewf/gatewf.json")
fam = J("aaai_pt_llmfamily/results.json")
pol = J("aaai_pt_structure/polarity/results.json")
wf30 = J("aaai_cleangraph30/walkforward_clean.json")
wf500 = J("aaai_fullscale_clean/walkforward.json")["summary"]
sel = J("aaai_selective_logistic_threshold_audit/results.json")
sb = J("aaai_pt_baselines/results.json")["results"]
loc = J("aaai_pt_core/mdgnn_localized/mdgnn_localized.json")["metrics"]
g30, g500 = JA("regraph_44783.json"), JA("regraph500_44783.json")
fh = JA("cr_firsthop.json")
mat = JA("cr_materiality.json")["results"]
acc = JA("cr_accounting.json")["results"]
amtm = JA("cr_audit_mtm.json")["results"]
lld = JA("cr_llmdir.json")["results"]
llo = JA("cr_llmonly.json")["results"]
t1 = JA("cr_table1.json")["results"]
rel = JA("cr_llmrel.json")["results"]
dec = JA("cr_decompose.json")
pv = JA("plotted_values_cr.json")

# ------------------------------------------------------------------ Table 1
pub30 = {"SC-EARL, gated": m30["SC-EARL (KG+LLM gate)"], "GraphOnly, ungated": m30["GraphOnly"],
         "MDGNN": m30["MDGNN"], "Free PPO": abl["PPO fusion (overfit ctrl)"], "Random": m30["Random"],
         "BuyHold": m30["BuyHold"]}
pub500 = {"SC-EARL, gated": fp["SC-EARL (KG+LLM gate)"], "GraphOnly, ungated": fp["GraphOnly (calibrated sign)"],
          "MDGNN": fp["MDGNN"], "Free PPO": fp["SC-EARL (PPO, 200 updates)"], "Random": fp["Random"],
          "BuyHold": fp["BuyHold"]}
key = {"SC-EARL, gated": "SC-EARL", "First-hop rule, no LLM": "First-hop rule", "GraphOnly, ungated": "GraphOnly",
       "LLMOnly": "LLMOnly", "MDGNN": "MDGNN", "Free PPO": "Free PPO", "Random": "Random", "BuyHold": "BuyHold",
       "Selective logistic": "Selective logistic"}
s30 = sel["thirty_stock"]["main"]["rows"]["Logistic validation-fixed"]
s500 = sel["five_hundred_stock"]["main"]["rows"]["Logistic validation-fixed"]


def want_cells(scale, name):
    new = t1[scale][key[name]]
    if name in ("LLMOnly", "First-hop rule, no LLM"):
        sh, mdd, hit, n = new["sharpe"], new["max_drawdown"], new["hit"], new["traded"]
    elif name == "Selective logistic":
        s = s30 if scale == "30" else s500
        sh, mdd, hit, n = s["pm_sharpe_net"], s["max_drawdown_net"], s["hit_net"], s["n_traded"]
        truth(f"logistic re-run {scale}", abs(new["sharpe"] - sh) < 0.005)
    else:
        p = (pub30 if scale == "30" else pub500)[name]
        sh, mdd, hit, n = p["sharpe"], p["max_drawdown"], p["hit_rate"], p["n_traded"]
        truth(f"recomputed = published {scale} {name}", abs(new["sharpe"] - sh) < 5e-4 and new["traded"] == n)
    cnt = f"{n / 1000:.1f}k" if n >= 10000 else f"{n:,}"
    return [m2(sh), m2(new["mtm_rt"]), f"{100 * mdd:.2f}", f"{hit:.3f}", cnt]


for name in key:
    line = re.search(re.escape(name) + r" & (.*?)\\\\", flat)
    if not line:
        truth(f"table1 row {name} present", False)
        continue
    cells = [c.strip().replace("$", "") for c in line.group(1).split("&")]
    got = cells[:5] + cells[6:11]
    want = want_cells("30", name) + want_cells("500", name)
    truth(f"table1 {name}: {got} vs {want}", got == want)

# ------------------------------------------------------------------ Table 2
ds = dec["summary"]
wfs = fh["walkforward_summary"]


def wfmean(rule, sc, met):
    k = {"SC-EARL": "SC-EARL", "Confidence only": "confidence only", "Hop 1, no peers": "first hop, no industry",
         "First-hop rule": "first-hop rule"}.get(rule)
    if k:
        return ds[f"wf_mean {k} {sc} {met}"]
    return wfs[sc][{"Payload lookup": "Payload lookup", "GraphOnly": "GraphOnly"}[rule]][met]["mean"]


for rule in ("SC-EARL", "Confidence only", "Hop 1, no peers", "First-hop rule", "Payload lookup", "GraphOnly"):
    # SC-EARL appears in two tables; take the Table 2 row (seven cells with an empty gap)
    cands = [m.group(1) for m in re.finditer(re.escape(rule) + r" & (.*?)\\\\", flat)]
    cands = [c for c in cands if len(c.split("&")) == 7]
    if not cands:
        truth(f"table2 row {rule} present", False)
        continue
    cells = [c.strip().replace("$", "") for c in cands[0].split("&")]
    got = cells[:3] + cells[4:]
    want = []
    for sc in ("30", "500"):
        for met in ("sharpe", "mtm_rt", "sharpe_gross"):
            v = wfmean(rule, sc, met)
            want.append("0.00" if f"{v:.2f}" == "-0.00" else f"{v:.2f}")
    truth(f"table2 {rule}: {got} vs {want}", got == want)
for sc in ("30", "500"):
    for met in ("sharpe", "mtm_rt", "sharpe_gross"):
        truth(f"table2 consistency {sc} {met}",
              abs(ds[f"wf_mean SC-EARL {sc} {met}"] - wfs[sc]["SC-EARL"][met]["mean"]) < 1e-9)

# ------------------------------------------------------------------ Table 3 (stress)
mods = fam["models"]
fh30 = fh["results"]["30_main"]["rules"]
t3 = [("next close, rule refitted", tm["delayed"]["SC-EARL"]["sharpe"], tm["delayed"]["SC-EARL"]["n_traded"]),
      ("next close, same trades", tm["delayed"]["SC-EARL (same-day-fit policy, delayed fill)"]["sharpe"], 472),
      ("entry and exit, 20 bp", fh30["SC-EARL"]["sharpe_rt"], fh30["SC-EARL"]["traded"]),
      ("recomputed $|z|>2.5$", acc["event_threshold_30"]["sharpe_kept"], acc["event_threshold_30"]["traded_kept"]),
      ("limit entries removed", acc["limits_30"]["sharpe_excluding"],
       acc["limits_30"]["traded"] - acc["limits_30"]["entry_at_limit"]),
      ("admit $\\kappa\\ge0.3$", abl["gate thr=0.3"]["sharpe"], abl["gate thr=0.3"]["n_traded"]),
      ("flip \\texttt{supplies\\_to}", pol["B_perturbation_30stock_pretest"]["supplies_to_flip"]["sharpe"],
       pol["B_perturbation_30stock_pretest"]["supplies_to_flip"]["n_traded"]),
      ("flip \\texttt{buys\\_from}", pol["B_perturbation_30stock_pretest"]["buys_from_flip"]["sharpe"],
       pol["B_perturbation_30stock_pretest"]["buys_from_flip"]["n_traded"]),
      ("\\texttt{qwen-turbo}", mods["qwen-turbo"]["sharpe"], mods["qwen-turbo"]["n_traded"]),
      ("\\texttt{qwen-max}", mods["qwen-max"]["sharpe"], mods["qwen-max"]["n_traded"])]
for name, sh, n in t3:
    m = re.search(re.escape(name) + r" & \$?(-?[0-9.]+)\$? & ([0-9,]+)\\\\", flat)
    want = (f"{sh:.2f}", f"{int(n):,}")
    truth(f"table3 {name}: {m.groups() if m else None} vs {want}", bool(m) and m.groups() == want)
check("depth", (abl["hops=1"]["sharpe"], abl["hops=2"]["sharpe"]), "{0[0]:.2f}, {0[1]:.2f} & 472")
truth("qwen-long identical to default", mods["qwen-long"]["sharpe"] == mods["qwen-plus"]["sharpe"]
      and mods["qwen-long"]["n_traded"] == mods["qwen-plus"]["n_traded"])

# ------------------------------------------------------------------ data and setup
DATA = os.path.dirname(os.path.dirname(R)) if os.path.basename(os.path.normpath(R)) == "reported" \
    else os.path.dirname(R)
P30 = os.path.join(DATA, "data_cleangraph30_pretest")
with open(os.path.join(P30, "supply_chain.csv"), encoding="utf8") as f:
    rows = list(csv.DictReader(f))
cnt = {r: sum(1 for x in rows if x["relation"] == r) for r in ("supplies_to", "buys_from", "same_industry")}
check("edges 30", (len(rows), cnt["supplies_to"], cnt["buys_from"], cnt["same_industry"]),
      "{0[0]} edges, {0[1]} \\texttt{{supplies\\_to}}, {0[2]} \\texttt{{buys\\_from}} and {0[3]} \\texttt{{same\\_industry}}")
with open(os.path.join(P30, "events.csv"), encoding="utf8") as f:
    n_ev30 = sum(1 for _ in csv.DictReader(f))
check("events 30", n_ev30, "has {} events of four types")
with open(os.path.join(P30, "prices.csv"), encoding="utf8") as f:
    pr = list(csv.reader(f))
check("days 30", (len(pr[0]) - 1, len(pr) - 1), "{0[0]} Shenzhen main-board large caps, tickers 000001 to 000938, over {0[1]} trading days")
truth("tickers 000001..000938", pr[0][1] == "000001" and pr[0][-1] == "000938")


def zshare(sub):
    with open(os.path.join(DATA, sub, "prices.csv"), encoding="utf8") as f:
        rr = list(csv.reader(f))
    tick = rr[0][1:]
    dates = [r[0] for r in rr[1:]]
    P = np.array([[float(x) for x in r[1:]] for r in rr[1:]])
    Rt = P[1:] / P[:-1] - 1.0
    rd_ = {d: i for i, d in enumerate(dates[1:])}
    ti = {t: i for i, t in enumerate(tick)}
    with open(os.path.join(DATA, sub, "events.csv"), encoding="utf8") as f:
        ev = list(csv.DictReader(f))
    zs = []
    for e in ev:
        if e["date"] in rd_ and e["ticker"].zfill(6) in ti:
            t, j = rd_[e["date"]], ti[e["ticker"].zfill(6)]
            if t >= 21:
                w = Rt[t - 20:t, j]
                zs.append((Rt[t, j] - w.mean()) / w.std(ddof=1))
    zs = np.abs(np.array(zs))
    zs = zs[np.isfinite(zs)]
    return 100 * np.mean(zs > 2.5), 100 * np.mean(zs > 2.0)


z30, z500 = zshare("data_cleangraph30_pretest"), zshare("data_cleanfull")
check("detector", (z30[0], z500[0]), "{0[0]:.0f}\\% of small-universe and {0[1]:.0f}\\% of full-scale events exceed $2.5$")
truth("detector >2.0 at least 96%", round(min(z30[1], z500[1])) >= 96)

# ------------------------------------------------------------------ audit
m30_full = J("aaai_cleangraph30/orig_check/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
m30_train = J("aaai_cleangraph30/main/metrics.json")["SC-EARL (KG+LLM gate)"]["sharpe"]
sc30 = m30["SC-EARL (KG+LLM gate)"]["sharpe"]
check("leak 30", (sc30, m30_full), "from {0[0]:.2f} to {0[1]:.2f} at 30 stocks")
check("leak 500", (fp["SC-EARL (KG+LLM gate)"]["sharpe"], fc["leaky_reference"]["scearl_same_day_sharpe"]),
      "from {0[0]:.2f} to {0[1]:.2f} at 500")
check("leak 30 audit", (sc30, m30_full), "from ${0[0]:.2f}$ to ${0[1]:.2f}$ at 30 stocks")
check("train-only", (m30_train, fc["main_split"]["SC-EARL (KG+LLM gate)"]["sharpe"]), "gives ${0[0]:.2f}$ and ${0[1]:.2f}$")
pre_ev = J("aaai_fullscale_clean/preevent_main.json")["table"]["SC-EARL (KG+LLM gate)"]["sharpe"]
check("pre-event", (fc["main_split"]["SC-EARL (KG+LLM gate)"]["sharpe"], pre_ev), "from ${0[0]:.2f}$ to ${0[1]:.2f}$. The graph")
check("wf leak", (sum(f["sc_earl"]["sharpe"] for f in wf30["clean"]) / 5, sum(f["sc_earl"]["sharpe"] for f in wf30["orig"]) / 5),
      "raising the mean from ${0[0]:.2f}$ to ${0[1]:.2f}$")
check("audit mtm", (amtm["30"]["point_in_time"]["mtm_rt"], amtm["30"]["full_sample"]["mtm_rt"],
                    amtm["500"]["point_in_time"]["mtm_rt"], amtm["500"]["full_sample"]["mtm_rt"]),
      "still lifts Sharpe from ${0[0]:.2f}$ to ${0[1]:.2f}$ at 30 stocks and from ${0[2]:.2f}$ to ${0[3]:.2f}$ at 500")
truth("audit mtm anchors", abs(amtm["30"]["full_sample"]["table1"] - m30_full) < 0.01
      and abs(amtm["500"]["full_sample"]["table1"] - fc["leaky_reference"]["scearl_same_day_sharpe"]) < 0.01)
lm30, lm500 = g30["leak_mechanism"], g500["leak_mechanism"]
check("added agree", (100 * lm30["only_full_sample"]["sign_agree_test"], 100 * lm500["only_full_sample"]["sign_agree_test"]),
      "{0[0]:.0f}\\% at 30 stocks and {0[1]:.1f}\\% at 500 carry")
check("added agree abstract", (100 * lm30["only_full_sample"]["sign_agree_test"], 100 * lm500["only_full_sample"]["sign_agree_test"]),
      "as {0[0]:.0f}\\% and {0[1]:.1f}\\% of the edges they add")
check("dropped agree", (100 * lm30["only_pretest"]["sign_agree_test"], 100 * lm500["only_pretest"]["sign_agree_test"]),
      "only {0[0]:.0f}\\% and {0[1]:.0f}\\% of the time")
check("corr pre", (g30["corr_testC_pretestC_allpairs"], g500["corr_testC_pretestC_allpairs"]), "only ${0[0]:.2f}$ and ${0[1]:.2f}$")
check("corr full", (g30["corr_testC_fullC_allpairs"], g500["corr_testC_fullC_allpairs"]), "at ${0[0]:.2f}$ and ${0[1]:.2f}$")
for gname in ("pretest", "train_only", "full_sample"):
    truth(f"rebuild 30 {gname}", g30[gname]["set_equal"] and g30[gname]["max_weight_absdiff"] < 1e-6)
for gname in ("pretest", "full_sample"):
    truth(f"rebuild 500 {gname}", g500[gname]["set_equal"] and g500[gname]["max_weight_absdiff"] < 1e-6)

# ------------------------------------------------------------------ main results text
b30 = fh["boot"]["30_main"]
b500 = fh["boot"]["500_main"]
g = b30["SC-EARL - GraphOnly (table1)"]
check("boot graph", (g["gap"], g["ci"][0], g["ci"][1]), "gap of ${0[0]:.2f}$ with a 95\\% interval of $[{0[1]:.2f}, {0[2]:.2f}]$")
g = b30["SC-EARL - GraphOnly (mtm_rt)"]
check("boot graph mtm", (g["ci"][0], g["ci"][1]), "marked to market, with $[{0[0]:.2f}, {0[1]:.2f}]$. Per-decision")
check("graph mtm", (t1["30"]["GraphOnly"]["mtm_rt"], t1["30"]["SC-EARL"]["mtm_rt"]), "from ${0[0]:.2f}$ to ${0[1]:.2f}$ marked to market")
check("old per-decision gap", acc["old_bootstrap_30"]["gap_point"], "a gap of only ${:.2f}$")
check("first-hop 30", (t1["30"]["First-hop rule"]["sharpe"], t1["30"]["First-hop rule"]["mtm_rt"]), "reaches ${0[0]:.2f}$ and ${0[1]:.2f}$")
check("llm 30", (t1["30"]["LLMOnly"]["sharpe"], t1["30"]["LLMOnly"]["mtm_rt"]), "earns ${0[0]:.2f}$ on this split but ${0[1]:.2f}$ marked")
ll30 = np.mean([lld[f"30_fold{k}"]["true"]["llmonly_sharpe"] for k in range(5)])
ll500 = np.mean([lld[f"500_fold{y}"]["true"]["llmonly_sharpe"] for y in range(2020, 2026)])
check("llm wf", (ll30, ll500), "averages ${0[0]:.2f}$ at 30 stocks and ${0[1]:.2f}$ at 500")
check("llm wf dir", (ll30, ll500), "following it averages ${0[0]:.2f}$ and ${0[1]:.2f}$ across folds")
w = acc["weighting_500"]
check("500 per trade", -w["mean_bp_net_per_trade"], "loses {:.1f} basis points per trade")
q, c = w["by_event_day_crowding"]["quiet"], w["by_event_day_crowding"]["crowded"]
check("weighting", (100 * q["weight_share"], q["bp_net"], -c["bp_net"], 100 * c["weight_share"]),
      "carry {0[0]:.0f}\\% of the weight in the daily mean and earn {0[1]:.1f} basis points, those on the most crowded third lose {0[2]:.1f} with {0[3]:.0f}\\% of the weight")
check("500 mtm", t1["500"]["SC-EARL"]["mtm_rt"], "the book is flat, ${:.2f}$")
truth("first-hop 500 mtm also flat", abs(t1["500"]["First-hop rule"]["mtm_rt"]) < 0.1)
check("logistic mtm", (t1["30"]["Selective logistic"]["mtm_rt"], t1["500"]["Selective logistic"]["mtm_rt"]), "falls to ${0[0]:.2f}$ and ${0[1]:.2f}$")
check("intro mtm", (t1["30"]["SC-EARL"]["mtm_rt"], t1["500"]["SC-EARL"]["mtm_rt"]), "Sharpe ratio of {0[0]:.2f} at 30 stocks and ${0[1]:.2f}$ at 500")
truth("logistic 500 rerun trades 40.2k", f"{t1['500']['Selective logistic']['traded'] / 1000:.1f}k" == "40.2k" and "40.2k trades" in flat)

# ------------------------------------------------------------------ direction
gp = rd["graph_polarity"]
check("graph acc", (100 * gp["train"]["acc_nonzero_fwd"], 100 * gp["test"]["acc_nonzero_fwd"]),
      "right on ${0[0]:.1f}\\%$ of training and ${0[1]:.1f}\\%$ of test decisions")
wins_ = [k for k in rel if isinstance(rel[k], dict) and "train" in rel[k]]
truth("13 training windows", len(wins_) == 13)
truth("supplies_to positive in all training windows", all(rel[k]["train"]["supplies_to"]["llm"]["edge"] > 0 for k in wins_))
truth("buys_from negative in all training windows", all(rel[k]["train"]["buys_from"]["llm"]["edge"] < 0 for k in wins_))
check("flip 30", (rel["30_main"]["train"]["all"]["llm"]["edge"], rel["30_main"]["test"]["all"]["llm"]["edge"]),
      "flips from ${0[0]:.2f}$ to $+{0[1]:.2f}$")
check("500 negative", (rel["500_main"]["train"]["all"]["llm"]["edge"], rel["500_main"]["test"]["all"]["llm"]["edge"]),
      "stays negative, ${0[0]:.2f}$ and ${0[1]:.2f}$")
check("flipped", (rel["30_flipped_wf_mean"], rel["500_flipped_wf_mean"]), "as a learner would, ${0[0]:.2f}$ and ${0[1]:.2f}$")
ag = pv["asym_a"]["agree_range"]
check("agree ranges", (100 * ag["supplies_to"][0], 100 * ag["supplies_to"][1], 100 * ag["buys_from"][0], 100 * ag["buys_from"][1]),
      "on {0[0]:.0f}--{0[1]:.0f}\\% of \\texttt{{supplies\\_to}} training decisions but on only {0[2]:.0f}--{0[3]:.0f}\\%")
truth("llm sign changes across folds 30", min(lld[f"30_fold{k}"]["true"]["llmonly_sharpe"] for k in range(5)) < 0
      < max(lld[f"30_fold{k}"]["true"]["llmonly_sharpe"] for k in range(5)))
truth("llm sign changes across folds 500", min(lld[f"500_fold{y}"]["true"]["llmonly_sharpe"] for y in range(2020, 2026)) < 0
      < max(lld[f"500_fold{y}"]["true"]["llmonly_sharpe"] for y in range(2020, 2026)))

# ------------------------------------------------------------------ gates
ti = gw["summary_per_dec_at_test_implied_frac"]
check("wf gates", (ti["|recent move| gate"]["net_mean"], ti["Env-ensemble logistic (worst-case)"]["net_mean"]),
      "collapse across folds to ${0[0]:.2f}$ and ${0[1]:.2f}$")
check("llm gate wf", (ti["LLM-confidence gate"]["net_mean"], ti["|graph potential| gate"]["net_mean"]),
      "the confidence gate averages ${0[0]:.2f}$, the structural gate ${0[1]:.2f}$")
truth("fitted gates negative", all(ti[k]["net_mean"] < 0 for k in ("Learned logistic gate", "|recent move| gate",
                                                                   "Env-ensemble logistic (worst-case)", "Env-ensemble logistic (mean)")))
check("train-implied", gw["summary_per_dec"]["LLM-confidence gate"]["net_mean"], "push the confidence gate to ${:.2f}$")

# ------------------------------------------------------------------ first-hop subsection
pay = J("aaai_pt_llmfamily/per_payload_responses.json")["qwen-plus"]
passing = [k for k, v in pay.items() if v["confidence"] >= 0.4]
check("payloads", (len(pay), len(passing)), "Of the {0[0]} small-universe payloads, the {0[1]} that reach")
truth("passing payloads are first-hop", all("hop=1" in k for k in passing))
deep = [v["confidence"] for k, v in pay.items() if "hop=1" not in k]
truth("deep payloads all low bucket", all("link_strength=low" in k for k in pay if "hop=1" not in k))
check("deep max conf", max(deep), "never exceeds ${:.2f}$")
dp = JA("cr_deep.json")["max_all"]
truth(f"deep |phi| below 0.0013 ({dp:.5f})", dp < 0.0013 and "stays below $0.0013$" in flat)
check("abstract payload count", len(pay), "uses only {} payloads")
comp30 = fh["results"]["30_main"]["composition"]
check("first-hop differ", (comp30["first_hop_dropped"], comp30["n_first_hop"]), "differ by {0[0]} of {0[1]} trades")
g = b30["SC-EARL - Hop-1 (table1)"]
check("boot hop1 30", (g["gap"], g["ci"][0], g["ci"][1]), "gap of ${0[0]:.2f}$ with $[{0[1]:.2f}, {0[2]:.2f}]$ at 30 stocks")
g = b500["SC-EARL - Hop-1 (table1)"]
check("boot hop1 500", (-g["gap"], g["ci"][0], g["ci"][1]), "At 500 stocks it trails by ${0[0]:.2f}$ with $[{0[1]:.2f}, {0[2]:.2f}]$")
rc = fh["results"]["500_main"]["random_first_hop_cells"]
truth("random cells half of 200", rc["n_draws"] == 200 and abs(rc["share_draws_ge_sc"] - 0.5) < 0.03)
g, g2 = b30["SC-EARL - Hop-1 (mtm_rt)"], b500["SC-EARL - Hop-1 (mtm_rt)"]
check("boot hop1 mtm", (g["gap"], g["ci"][0], g["ci"][1], g2["gap"]),
      "the gaps are ${0[0]:.2f}$ with $[{0[1]:.2f}, {0[2]:.2f}]$ and ${0[3]:.2f}$")
a = ds["confidence only - first-hop rule [sharpe]"]
b = ds["confidence only - first-hop rule [mtm_rt]"]
check("conf vs hop1", ({8: "eight"}.get(a["wins"], "??"), a["mean"], b["mean"]),
      "leads the first-hop rule in {0[0]}, by ${0[1]:.2f}$ Sharpe on average but ${0[2]:.2f}$ marked to market")
c1, c2 = ds["confidence only - first hop, no industry [sharpe]"], ds["confidence only - first hop, no industry [mtm_rt]"]
truth("no-peer rule within 0.04", max(abs(c1["mean"]), abs(c2["mean"])) <= 0.04 and "to within $0.04$" in flat)
lam0 = ds["lambda_lt_1_folds"]
d = ds["SC-EARL - confidence only [sharpe]"]
cut = [x for x in d["diffs"] if abs(x) > 1e-12]
truth("three lambda=0 folds", len(lam0) == 3 and len(cut) == 3 and all(x < 0 for x in cut))
check("max cut", -min(cut), "by up to ${:.2f}$")
s_ = ds["SC-EARL - first-hop rule [sharpe]"]
check("deployed vs hop1", ({7: "seven"}.get(s_["wins"], "??"), s_["mean"]), "leads the first-hop rule in {0[0]} folds, by ${0[1]:.2f}$ on average")
truth("figure 3c annotation 7/11 net, 8/11 MTM", s_["wins"] == 7 and ds["SC-EARL - first-hop rule [mtm_rt]"]["wins"] == 8)
truth("first-hop edge higher in all five folds", rel["30_hop1_graph_edge_gt_all_folds"] == 5)
check("gross 30", (wfs["30"]["Hop-1 rule"]["sharpe_gross"]["mean"], wfs["30"]["GraphOnly"]["sharpe_gross"]["mean"]),
      "gross walk-forward means of ${0[0]:.2f}$ against ${0[1]:.2f}$")
check("gross 500", (wfs["500"]["Hop-1 rule"]["sharpe_gross"]["mean"], wfs["500"]["GraphOnly"]["sharpe_gross"]["mean"]),
      "with or without it, ${0[0]:.2f}$ against ${0[1]:.2f}$")
shares = [fh["results"][k]["composition"]["n_first_hop"] / fh["results"][k]["composition"]["n_candidates"]
          for k in fh["results"] if k.startswith("500")]
truth("under 4% first hop at 500", max(shares) < 0.04 and "under 4\\%" in flat)
truth("all SC-EARL trades first-hop", all(fh["results"][k]["composition"]["sc_beyond"] == 0 for k in fh["results"]))
# materiality
mt30, mt500 = mat["30_main"]["materiality"], mat["500_main"]["materiality"]
check("material rates", (100 * mt30["rate_hop1"], 100 * mt30["rate_placebo"], 100 * mt500["rate_hop1"], 100 * mt500["rate_placebo"]),
      "{0[0]:.1f}\\% against {0[1]:.1f}\\% at 30 stocks and {0[2]:.1f}\\% against {0[3]:.1f}\\% at 500")
check("auc main", (mt30["auc_kappa"], mt500["auc_kappa"]), "{0[0]:.2f}")
truth("auc both 0.50", f"{mt30['auc_kappa']:.2f}" == f"{mt500['auc_kappa']:.2f}" == "0.50")
fa = [mat[k]["materiality"]["auc_kappa"] for k in mat if "fold" in k]
check("auc folds", (min(fa), max(fa)), "${0[0]:.2f}$ to ${0[1]:.2f}$ across folds")

# ------------------------------------------------------------------ walk-forward
check("wf30", (wf30["clean_summary"]["scearl_mean"], wf30["clean_summary"]["graph_mean"]), "${0[0]:.2f}$ against ${0[1]:.2f}$ on average")
check("wf500", (wf500["SC-EARL"]["mean"], wf500["SC-EARL"]["std"], wf500["GraphOnly(cal)"]["mean"]), "${0[0]:.2f}\\pm{0[1]:.2f}$ against ${0[2]:.2f}$")
truth("fold wins vs GraphOnly", wf30["clean_summary"]["scearl_beats_graph"] == "5/5" and wf500["scearl_wins_vs_graph_cal"] == 6)
nb = sum(dec["results"][k]["rules"]["confidence only"]["sharpe"] > fh["results"][k]["rules"]["GraphOnly"]["sharpe"]
         for k in dec["results"] if "fold" in k)
truth(f"confidence gate beats GraphOnly in {nb}/11 folds", nb == 11 and "beats the ungated graph direction in all eleven folds" in flat)
p_ = wfs["30"]["paired"]["SC-EARL vs GraphOnly [mtm_rt]"], wfs["500"]["paired"]["SC-EARL vs GraphOnly [mtm_rt]"]
check("wf mtm gaps", (p_[0]["mean_diff"], p_[1]["mean_diff"]), "the gaps remain, ${0[0]:.2f}$ and ${0[1]:.2f}$")
check("wf mtm means", (wfs["30"]["SC-EARL"]["mtm_rt"]["mean"], wfs["500"]["SC-EARL"]["mtm_rt"]["mean"]),
      "own means fall to ${0[0]:.2f}$ and ${0[1]:.2f}$")

# ------------------------------------------------------------------ boundaries
check("delay", (tm["delayed"]["SC-EARL"]["sharpe"], tm["delayed"]["SC-EARL (same-day-fit policy, delayed fill)"]["sharpe"]),
      "into ${0[0]:.2f}$ when the rule is refitted and ${0[1]:.2f}$ for the same trades")
truth("next close same trades anchor", abs(llo["30_nextclose_sc_same_trades"] - tm["delayed"]["SC-EARL (same-day-fit policy, delayed fill)"]["sharpe"]) < 0.005)
check("hop1 delay", llo["30_nextclose_hop1"], "the first-hop rule falls to ${:.2f}$")
check("gross bps", lc["legs"]["both"]["mean_gross_bps_per_trade"], "Margins are thin, {:.1f} basis points per trade gross")
check("round trip", fh30["SC-EARL"]["sharpe_rt"], "a cost at entry and exit leaves ${:.2f}$")
pl30, pl500 = mat["30_main"]["placebo"]["SC-EARL"], mat["500_main"]["placebo"]["SC-EARL"]
check("market adjusted", (pl30["market_adjusted"], pl500["market_adjusted"]), "SC-EARL earns ${0[0]:.2f}$ at 30 stocks and ${0[1]:.2f}$ at 500")
check("placebo", (100 * pl500["share_placebo_ge_actual"], pl500["n_draws"], 100 * pl30["share_placebo_ge_actual"], pl30["n_draws"]),
      "in {0[0]:.0f}\\% of {0[1]} placebo draws at 500 stocks but {0[2]:.0f}\\% of {0[3]} at 30")
nsig = sum(mat[k]["placebo"]["SC-EARL"]["share_placebo_ge_actual"] <= 0.05 for k in mat if "fold" in k)
check("placebo folds", {4: "four"}.get(nsig, "??"), "at the 5\\% level in {} of eleven")
l5 = acc["limits_500"]
check("limits 500", (100 * l5["entry_at_limit"] / l5["traded"], l5["sharpe_excluding"]),
      "{0[0]:.1f}\\% of the entries sit at a price limit in the direction of entry; dropping them lowers the Sharpe to ${0[1]:.2f}$")
check("common window", acc["common_window_500_on_30_test_dates"]["rules"]["SC-EARL"]["sharpe"], "the 500-stock rule earns ${:.2f}$")
hz = llo["30_horizon"]
truth("horizon peak at 3 and negative at 5", max(range(1, 6), key=lambda h: hz[f"H={h}"]["SC_EARL"]) == 3
      and max(range(1, 6), key=lambda h: hz[f"H={h}"]["Hop1"]) == 3 and hz["H=5"]["SC_EARL"] < 0 and hz["H=5"]["Hop1"] < 0)
check("llm horizon", (hz["H=4"]["LLMOnly_true"] + hz["H=5"]["LLMOnly_true"]) / 2, "holds near ${:.1f}$")
e = pol["A_30stock_pretest"]["estimates"]
check("polarity", (e["supplies_to"]["pol_hat"], e["supplies_to"]["t_stat"], e["buys_from"]["pol_hat"], e["buys_from"]["t_stat"]),
      "$+{0[0]:.3f}$ for \\texttt{{supplies\\_to}} with $t={0[1]:.1f}$ and ${0[2]:.3f}$ for \\texttt{{buys\\_from}} with $t={0[3]:.1f}$")
sp = [fam["cross_model_consistency"][m]["confidence_spearman_with_plus"] for m in fam["cross_model_consistency"]]
check("tier spearman", (min(sp), max(sp)), "Spearman ${0[0]:.2f}$ to ${0[1]:.2f}$")
check("qwen-max", (100 * mods["qwen-max"]["abstention_frac"], mods["qwen-max"]["sharpe"]),
      "only {0[0]:.0f}\\% of decisions and its gate loses, ${0[1]:.2f}$")

# ------------------------------------------------------------------ strongest baseline
check("learners", (sb["Logistic-L2 (all decisions)"]["sharpe"], loc["MDGNN-localized (pretest)"]["sharpe"]),
      "from ${0[0]:.2f}$ for logistic regression to ${0[1]:.2f}$ for an event-localized MDGNN")
check("sel main", (s30["pm_sharpe_net"], s30["n_traded"]), "reaches ${0[0]:.2f}$ on {0[1]} trades")
w30 = sel["thirty_stock"]["walkforward"]["summary"]["Logistic train-fixed"]
check("sel wf30", w30["pm_net_mean"], "averages ${:.2f}$ across the small-universe folds")
w500 = sel["five_hundred_stock"]["walkforward"]["summary"]["Logistic train-fixed"]
check("sel wf500", (w500["pm_net_mean"], w500["pm_net_std"], wf500["SC-EARL"]["mean"], wf500["SC-EARL"]["std"]),
      "${0[0]:.2f}\\pm{0[1]:.2f}$ against ${0[2]:.2f}\\pm{0[3]:.2f}$")
truth("logistic leads 500 main", s500["pm_sharpe_net"] > fp["SC-EARL (KG+LLM gate)"]["sharpe"])

# ------------------------------------------------------------------ fusion parameters
params = [v["params"] for v in dec["results"].values()]
truth("eta 0.4 everywhere", all(p["imp_gate"] == 0.4 for p in params))
truth("lambda 1 on main splits", dec["results"]["30_main"]["params"]["conflict_cut"] == 1.0
      and dec["results"]["500_main"]["params"]["conflict_cut"] == 1.0)

print(f"\n{ok} checks passed, {bad} mismatches")
sys.exit(1 if bad else 0)
