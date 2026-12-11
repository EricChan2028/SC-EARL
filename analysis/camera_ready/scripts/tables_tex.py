"""Emit the LaTeX rows of the camera-ready Tables 1-3 from the result files, so that no
number is transcribed by hand. Table 1 keeps the published values for rows whose
actions did not change and takes LLMOnly, the first-hop rule and every MTM entry
from the camera-ready runs."""
import json
import os
import sys

R, AN = sys.argv[1], sys.argv[2]


def J(rel):
    return json.load(open(os.path.join(R, rel), encoding="utf8"))


def JA(name):
    return json.load(open(os.path.join(AN, name), encoding="utf8"))


def f2(x, bold=False):
    s = f"{x:.2f}"
    s = f"${s}$" if x < 0 else s
    if s in ("$-0.00$",):
        s = "0.00"
    return f"\\textbf{{{s}}}" if bold else s


def dd(x):
    return f"${100 * x:.2f}$" if x < 0 else f"{100 * x:.2f}"


def cnt(n):
    return f"{n / 1000:.1f}k" if n >= 10000 else f"{n:,}"


t1 = JA("cr_table1.json")["results"]
m30 = J("aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json")
fp = J("aaai_fullscale_pretest/results.json")["main_split"]
sel = J("aaai_selective_logistic_threshold_audit/results.json")
s30 = sel["thirty_stock"]["main"]["rows"]["Logistic validation-fixed"]
s500 = sel["five_hundred_stock"]["main"]["rows"]["Logistic validation-fixed"]
abl = J("aaai_pt_core/ablations/ablations.json")["table"]

pub30 = {"SC-EARL": m30["SC-EARL (KG+LLM gate)"], "GraphOnly": m30["GraphOnly"], "MDGNN": m30["MDGNN"],
         "Free PPO": abl["PPO fusion (overfit ctrl)"], "Random": m30["Random"], "BuyHold": m30["BuyHold"]}
pub500 = {"SC-EARL": fp["SC-EARL (KG+LLM gate)"], "GraphOnly": fp["GraphOnly (calibrated sign)"],
          "MDGNN": fp["MDGNN"], "Free PPO": fp["SC-EARL (PPO, 200 updates)"], "Random": fp["Random"],
          "BuyHold": fp["BuyHold"]}


def cells(scale, name):
    new = t1[scale][name]
    if name in ("LLMOnly", "First-hop rule"):
        sh, mdd, hit, n = new["sharpe"], new["max_drawdown"], new["hit"], new["traded"]
    elif name == "Selective logistic":
        s = s30 if scale == "30" else s500
        sh, mdd, hit, n = s["pm_sharpe_net"], s["max_drawdown_net"], s["hit_net"], s["n_traded"]
    else:
        p = (pub30 if scale == "30" else pub500)[name]
        sh, mdd, hit, n = p["sharpe"], p["max_drawdown"], p["hit_rate"], p["n_traded"]
        # the recomputation must agree with the published values
        assert abs(sh - new["sharpe"]) < 5e-4 and n == new["traded"], (scale, name, sh, new)
    return [f2(sh, name == "SC-EARL"), f2(new["mtm_rt"], name == "SC-EARL"), dd(mdd), f"{hit:.3f}", cnt(n)]


ROWS = [("SC-EARL, gated", "SC-EARL"), ("First-hop rule, no LLM", "First-hop rule"),
        ("GraphOnly, ungated", "GraphOnly"), ("LLMOnly", "LLMOnly"), ("MDGNN", "MDGNN"),
        ("Free PPO", "Free PPO"), ("Random", "Random"), ("BuyHold", "BuyHold"),
        ("Selective logistic", "Selective logistic")]
print("% ---- Table 1 rows")
for lab, key in ROWS:
    print(f"{lab} & " + " & ".join(cells("30", key)) + " & & " + " & ".join(cells("500", key)) + "\\\\")

fh = JA("cr_firsthop.json")["walkforward_summary"]
dc = JA("cr_decompose.json")["summary"]
print("% ---- Table 2 rows")


def wf(rule, sc, met):
    key = {"SC-EARL": "SC-EARL", "conf": "confidence only", "noind": "first hop, no industry",
           "hop1": "first-hop rule"}.get(rule)
    if key is not None:
        return dc[f"wf_mean {key} {sc} {met}"]
    return fh[sc][rule][met]["mean"]


T2 = [("SC-EARL, as deployed", "SC-EARL"), ("LLM confidence gate only", "conf"),
      ("First hop, no industry peers", "noind"), ("First-hop rule", "hop1"),
      ("Payload lookup, fitted", "Payload lookup"), ("GraphOnly, ungated", "GraphOnly")]
for lab, key in T2:
    c = [f2(wf(key, sc, met)) for sc in ("30", "500") for met in ("sharpe", "mtm_rt", "sharpe_gross")]
    print(f"{lab} & " + " & ".join(c[:3]) + " & & " + " & ".join(c[3:]) + "\\\\")
# consistency: deployed SC-EARL and first-hop rule means agree across the two analyses
for sc in ("30", "500"):
    for met in ("sharpe", "mtm_rt", "sharpe_gross"):
        assert abs(dc[f"wf_mean SC-EARL {sc} {met}"] - fh[sc]["SC-EARL"][met]["mean"]) < 1e-9
        assert abs(dc[f"wf_mean first-hop rule {sc} {met}"] - fh[sc]["Hop-1 rule"][met]["mean"]) < 1e-9
