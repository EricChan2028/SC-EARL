#!/usr/bin/env python3
"""Data provenance audit of the bundled full-scale dataset.

Audits whether data_fullsample_audit/prices.csv (500 tickers, 2018-2025),
events.csv (10000 rows), and supply_chain.csv (5366 edges) can be described
as real A-share data in the paper.

Read-only with respect to all existing data/code. Writes results JSON to
sckg_trade/outputs/aaai_provenance/. No trading experiments, no LLM calls.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "data_fullsample_audit")
OUT = os.path.join(REPO, "outputs", "aaai_provenance")
os.makedirs(OUT, exist_ok=True)

res: dict = {}


def jsafe(o):
    if isinstance(o, dict):
        return {str(k): jsafe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsafe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def zf(x):
    s = str(x).strip().split(".")[0]
    return s.zfill(6) if s.isdigit() else s


# --------------------------------------------------------------------------- #
# Load everything
# --------------------------------------------------------------------------- #
prices = pd.read_csv(os.path.join(ROOT, "prices.csv"), index_col=0, parse_dates=True).sort_index()
prices.columns = [zf(c) for c in prices.columns]
rets = prices.pct_change()

events = pd.read_csv(os.path.join(ROOT, "events.csv"), parse_dates=["date"])
events["ticker"] = events["ticker"].map(zf)

edges = pd.read_csv(os.path.join(ROOT, "supply_chain.csv"))
edges["src"] = edges["src"].map(zf)
edges["dst"] = edges["dst"].map(zf)

sub_p = pd.read_csv(os.path.join(REPO, "data_uploaded", "prices.csv"), index_col=0, parse_dates=True).sort_index()
sub_p.columns = [zf(c) for c in sub_p.columns]
sub_e = pd.read_csv(os.path.join(REPO, "data_uploaded", "events.csv"), parse_dates=["date"])
sub_e["ticker"] = sub_e["ticker"].map(zf)
sub_g = pd.read_csv(os.path.join(REPO, "data_uploaded", "supply_chain.csv"))
sub_g["src"] = sub_g["src"].map(zf)
sub_g["dst"] = sub_g["dst"].map(zf)
ewt = pd.read_csv(os.path.join(REPO, "data_uploaded", "events.csv"), parse_dates=["date"])
ewt["ticker"] = ewt["ticker"].map(zf)

res["shapes"] = {
    "prices": list(prices.shape), "events": len(events), "edges": len(edges),
    "subset_prices": list(sub_p.shape), "subset_events": len(sub_e),
    "subset_edges": len(sub_g), "events_with_text": len(ewt),
    "date_min": prices.index.min(), "date_max": prices.index.max(),
}

# --------------------------------------------------------------------------- #
# (a) PRICES
# --------------------------------------------------------------------------- #
a: dict = {}

# calendar
a["weekend_rows"] = int((prices.index.dayofweek >= 5).sum())
a["days_per_year"] = prices.index.year.value_counts().sort_index().to_dict()
# known closed windows (must be ABSENT) and known open days (must be PRESENT)
closed = {
    "2022_CNY_2022-01-31..02-04": ("2022-01-31", "2022-02-04"),
    "2022_national_day_10-01..10-07": ("2022-10-01", "2022-10-07"),
    "2024_CNY_02-10..02-16": ("2024-02-10", "2024-02-16"),
    "2024_national_day_10-01..10-07": ("2024-10-01", "2024-10-07"),
    "2025_CNY_01-28..02-04": ("2025-01-28", "2025-02-04"),
}
a["holiday_windows_absent"] = {
    k: int(((prices.index >= s) & (prices.index <= e)).sum())
    for k, (s, e) in closed.items()
}
present = ["2024-09-30", "2024-10-08", "2025-04-07", "2018-10-29", "2020-02-03", "2022-04-25"]
a["known_trading_days_present"] = {d: bool(pd.Timestamp(d) in prices.index) for d in present}

# sanity of levels
a["n_nan"] = int(prices.isna().sum().sum())
a["n_nonpositive"] = int((prices.values <= 0).sum())
a["n_zero_return_days"] = int((rets.values == 0).sum())  # suspensions show as ffilled zeros

# equal-weight market return on famous market days
famous_days = {
    "2018-10-11_global_selloff(SSE-5.2%)": "2018-10-11",
    "2019-05-06_tradewar_crash(SSE-5.6%)": "2019-05-06",
    "2020-02-03_covid_reopen(SSE-7.7%)": "2020-02-03",
    "2020-07-06_bull_day(SSE+5.7%)": "2020-07-06",
    "2022-04-25_crash(SSE-5.1%)": "2022-04-25",
    "2024-09-24_policy_rally(SSE+4.2%)": "2024-09-24",
    "2024-09-30_policy_rally(SSE+8.1%)": "2024-09-30",
    "2024-10-08_post_holiday(SSE+4.6%)": "2024-10-08",
    "2025-04-07_tariff_crash(SSE-7.3%)": "2025-04-07",
}
a["market_day_mean_returns"] = {}
for k, d in famous_days.items():
    d = pd.Timestamp(d)
    a["market_day_mean_returns"][k] = (
        float(rets.loc[d].mean()) if d in rets.index else None
    )

# yearly equal-weight mean cumulative return (broad shape: 2018 bear, 2019-20 bull,
# 2022 bear, 2024 recovery)
ew = rets.mean(axis=1)
a["yearly_equalweight_return"] = {
    int(y): float((1 + ew[ew.index.year == y]).prod() - 1) for y in sorted(set(ew.index.year))
}

# five famous tickers: trajectory shape
famous = {
    "600519": "Kweichow Moutai", "601318": "Ping An Insurance",
    "000858": "Wuliangye", "601888": "China Duty Free (CTG)", "002594": "BYD",
}
a["famous"] = {}
for tk, name in famous.items():
    if tk not in prices.columns:
        a["famous"][tk] = {"name": name, "present": False}
        continue
    p = prices[tk]
    peak_date = p.idxmax()
    peak_2021h1 = p[(p.index >= "2020-06-01") & (p.index <= "2021-06-30")].idxmax()
    pre_rally = p[p.index <= "2024-09-13"]
    trough_22_24 = p[(p.index >= "2022-01-01") & (p.index <= "2024-09-13")].idxmin()
    r_sep24 = float(p.asof(pd.Timestamp("2024-10-08")) / p.asof(pd.Timestamp("2024-09-13")) - 1)
    a["famous"][tk] = {
        "name": name, "present": True,
        "p_start": float(p.iloc[0]), "p_end": float(p.iloc[-1]),
        "global_peak_date": peak_date, "peak_2020H2_2021H1_date": peak_2021h1,
        "x_start_to_global_peak": float(p.max() / p.iloc[0]),
        "trough_2022_2024_date": trough_22_24,
        "drawdown_globalpeak_to_trough": float(p[trough_22_24] / p.max() - 1),
        "ret_2024-09-13_to_10-08": r_sep24,
        "ret_2018-10-29": float(rets[tk].get(pd.Timestamp("2018-10-29"), np.nan)),
        "ret_2021-02-18": float(rets[tk].get(pd.Timestamp("2021-02-18"), np.nan)),
        "ann_vol": float(rets[tk].std() * np.sqrt(243)),
    }

# pairwise correlations of the five
fam = [t for t in famous if t in rets.columns]
cm = rets[fam].corr()
a["famous_return_correlations"] = {
    f"{x}~{y}": float(cm.loc[x, y]) for i, x in enumerate(fam) for y in fam[i + 1:]
}
# average pairwise corr across 100 random stocks (market comovement level)
rng = np.random.default_rng(0)
samp = list(rng.choice(prices.columns, size=100, replace=False))
cc_all = rets[samp].corr().values
a["avg_pairwise_corr_100stocks"] = float(cc_all[np.triu_indices(100, 1)].mean())

# limit-up/down behaviour
r = rets.iloc[1:]
absr = r.abs()
board = pd.Series([c[:3] for c in r.columns], index=r.columns)
a["limit_stats"] = {
    "frac_days_absret_gt_10.5pct": float((absr > 0.105).values.mean()),
    "count_absret_gt_10.5pct": int((absr > 0.105).values.sum()),
    "count_absret_gt_20.5pct": int((absr > 0.205).values.sum()),
    "count_ret_in_limit_band_[9.9,10.1]pct": int(((absr >= 0.099) & (absr <= 0.101)).values.sum()),
    "count_absret_gt_9.5pct": int((absr > 0.095).values.sum()),
    "board_prefixes": board.value_counts().to_dict(),
}
# largest single-day moves (top 5) for manual inspection
flat = absr.stack()
top5 = flat.nlargest(5)
a["limit_stats"]["top5_abs_moves"] = [
    {"date": d, "ticker": t, "ret": float(r.loc[d, t])} for (d, t) in top5.index
]
a["ann_vol_cross_section"] = {
    "q10": float((rets.std() * np.sqrt(243)).quantile(0.10)),
    "median": float((rets.std() * np.sqrt(243)).median()),
    "q90": float((rets.std() * np.sqrt(243)).quantile(0.90)),
}
res["a_prices"] = a

# --------------------------------------------------------------------------- #
# (b) EVENTS
# --------------------------------------------------------------------------- #
b: dict = {}
b["by_etype"] = events["etype"].value_counts().to_dict()
b["by_year"] = events["date"].dt.year.value_counts().sort_index().to_dict()
b["sign_values_by_etype"] = {
    et: sorted(set(events.loc[events.etype == et, "sign"].tolist()))
    for et in events["etype"].unique()
}
per_tk = events["ticker"].value_counts()
b["events_per_ticker"] = {
    "min": int(per_tk.min()), "median": float(per_tk.median()), "max": int(per_tk.max()),
    "n_tickers_with_events": int(len(per_tk)),
    "all_exactly_20": bool((per_tk == 20).all()),
}
b["top10_tickers"] = per_tk.head(10).to_dict()
b["dates_are_trading_days"] = int(events["date"].isin(prices.index).sum())
b["dates_not_trading_days"] = int((~events["date"].isin(prices.index)).sum())

# magnitude == |same-day return| convention?
mags, srets = [], []
for _, rrow in events.iterrows():
    tk, d = rrow["ticker"], rrow["date"]
    if tk in rets.columns and d in rets.index:
        mags.append(rrow["magnitude"])
        srets.append(rets.loc[d, tk])
mags = np.array(mags); srets = np.array(srets)
cap = np.minimum(np.abs(srets), 0.12)
diff = np.abs(mags - cap)
b["magnitude_vs_capped_absret"] = {
    "n_checked": int(len(diff)),
    "frac_exact_1e-6": float((diff < 1e-6).mean()),
    "frac_within_1e-4": float((diff < 1e-4).mean()),
    "max_abs_diff": float(diff.max()),
    "corr": float(np.corrcoef(mags, cap)[0, 1]),
}
b["sign_matches_sameday_ret_sign"] = float(
    (np.sign(srets) == np.sign([events.iloc[i]["sign"] for i in range(len(events))
                                if events.iloc[i]["ticker"] in rets.columns
                                and events.iloc[i]["date"] in rets.index])).mean()
)
b["magnitude_stats_by_etype"] = {
    et: {"min": float(g.min()), "mean": float(g.mean()), "max": float(g.max())}
    for et, g in events.groupby("etype")["magnitude"]
}

# does the deterministic ashare rule (sign & 6% split) explain etype labels?
def rule_etype(sign, mag):
    if sign > 0:
        return "major_contract" if mag > 0.06 else "capacity_expansion"
    return "production_halt" if mag > 0.06 else "guidance_cut"

pred = events.apply(lambda rr: rule_etype(rr["sign"], rr["magnitude"]), axis=1)
b["frac_etype_matches_ashare_rule"] = float((pred == events["etype"]).mean())
b["rule_mismatch_by_etype"] = (
    events.loc[pred != events["etype"], "etype"].value_counts().to_dict()
)

# statistical-detection reproduction: |z20| >= 2.5 coverage
roll_mean = rets.rolling(20, min_periods=10).mean()
roll_std = rets.rolling(20, min_periods=10).std()
z = (rets - roll_mean) / (roll_std + 1e-9)
zvals = []
for _, rrow in events.iterrows():
    tk, d = rrow["ticker"], rrow["date"]
    zvals.append(float(z.loc[d, tk]) if tk in z.columns and d in z.index else np.nan)
zvals = np.array(zvals)
b["event_day_zscores"] = {
    "frac_absz_ge_2.5": float((np.abs(zvals) >= 2.5).mean()),
    "frac_absz_ge_2.0": float((np.abs(zvals) >= 2.0).mean()),
    "median_absz": float(np.nanmedian(np.abs(zvals))),
}
n_z_days = int((np.abs(z.values) >= 2.5).sum())
b["total_absz_ge_2.5_days_in_panel"] = n_z_days
b["n_events_vs_z_days"] = f"{len(events)} events vs {n_z_days} z>=2.5 stock-days"

# famous-ticker event profiles
b["event_profile_600519"] = events[events.ticker == "600519"].astype(str).to_dict("records")
b["etype_counts_famous"] = {
    tk: events[events.ticker == tk]["etype"].value_counts().to_dict() for tk in famous
}
res["b_events"] = b

# --------------------------------------------------------------------------- #
# (c) SUPPLY-CHAIN EDGES
# --------------------------------------------------------------------------- #
c: dict = {}
c["by_relation"] = edges["relation"].value_counts().to_dict()
c["weight_stats_by_relation"] = {
    rel: {"min": float(g.min()), "mean": float(g.mean()), "max": float(g.max()),
          "n_unique": int(g.nunique())}
    for rel, g in edges.groupby("relation")["weight"]
}
c["self_loops"] = int((edges.src == edges.dst).sum())
c["all_endpoints_in_price_universe"] = bool(
    edges.src.isin(prices.columns).all() and edges.dst.isin(prices.columns).all()
)

sup = edges[edges.relation == "supplies_to"]
buy = edges[edges.relation == "buys_from"]
sup_set = set(zip(sup.src, sup.dst))
buy_set = set(zip(buy.src, buy.dst))
c["reciprocity"] = {
    "n_supplies_to": len(sup_set), "n_buys_from": len(buy_set),
    "frac_supplies_with_reciprocal_buys": float(
        np.mean([(d, s) in buy_set for (s, d) in sup_set])) if sup_set else 0.0,
    "frac_buys_with_reciprocal_supplies": float(
        np.mean([(d, s) in sup_set for (s, d) in buy_set])) if buy_set else 0.0,
}
outdeg = sup.groupby("src").size()
indeg = sup.groupby("dst").size()
c["supplies_to_outdegree"] = {
    "min": int(outdeg.min()), "median": float(outdeg.median()), "max": int(outdeg.max()),
    "n_src": int(len(outdeg)), "constant_topk": bool(outdeg.nunique() == 1),
}
c["supplies_to_indegree"] = {"min": int(indeg.min()), "median": float(indeg.median()),
                             "max": int(indeg.max()), "n_dst": int(len(indeg))}

# same_industry block structure: connected components + clique check
si = edges[edges.relation == "same_industry"]
si_und = set()
for s, d in zip(si.src, si.dst):
    si_und.add(tuple(sorted((s, d))))
c["same_industry_symmetric"] = bool(
    all(((d, s) in set(zip(si.src, si.dst))) for s, d in zip(si.src, si.dst)))
# union-find components
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(x, y):
    parent[find(x)] = find(y)
for s, d in si_und:
    union(s, d)
comps: dict = {}
nodes_si = set(si.src) | set(si.dst)
for nd in nodes_si:
    comps.setdefault(find(nd), []).append(nd)
sizes = sorted((len(v) for v in comps.values()), reverse=True)
c["same_industry_components"] = {"n": len(comps), "sizes_top10": sizes[:10]}
# clique check: for each component, is the edge count == n*(n-1)/2 undirected?
clique_flags = []
for members in comps.values():
    n_m = len(members)
    m_edges = sum(1 for e in si_und if e[0] in members and e[1] in members)
    clique_flags.append(m_edges == n_m * (n_m - 1) // 2)
c["same_industry_all_cliques"] = bool(all(clique_flags))
c["industry_block_of_600519"] = sorted(comps.get(find("600519"), [])) if "600519" in parent else []
c["industry_block_of_601318"] = sorted(comps.get(find("601318"), [])) if "601318" in parent else []
c["industry_block_of_002594"] = sorted(comps.get(find("002594"), [])) if "002594" in parent else []

# does the lead-lag proxy explain supplies_to weights? (recompute cc on full panel)
R = rets.fillna(0.0).values
lag = 1
src_mat = R[:-lag]; dst_mat = R[lag:]
src_z = (src_mat - src_mat.mean(0)) / (src_mat.std(0) + 1e-9)
dst_z = (dst_mat - dst_mat.mean(0)) / (dst_mat.std(0) + 1e-9)
cc = (src_z.T @ dst_z) / src_z.shape[0]
np.fill_diagonal(cc, 0.0)
col_ix = {t: i for i, t in enumerate(rets.columns)}
w_file, w_cc = [], []
for _, e in sup.iterrows():
    if e.src in col_ix and e.dst in col_ix:
        w_file.append(e.weight)
        w_cc.append(abs(cc[col_ix[e.src], col_ix[e.dst]]))
w_file = np.array(w_file); w_cc = np.array(w_cc)
c["supplies_weight_vs_fullperiod_leadlag"] = {
    "corr": float(np.corrcoef(w_file, w_cc)[0, 1]),
    "frac_within_0.01": float((np.abs(w_file - w_cc) < 0.01).mean()),
    "mean_file_w": float(w_file.mean()), "mean_cc": float(w_cc.mean()),
}

# fixed sample of 10 supplies_to edges for human plausibility judgement
rng = np.random.default_rng(42)
samp_ix = rng.choice(len(sup), size=10, replace=False)
c["sample_supplies_to"] = sup.iloc[samp_ix][["src", "dst", "weight"]].to_dict("records")
# plus all supply edges touching the famous five
c["supply_edges_touching_famous"] = sup[
    sup.src.isin(famous) | sup.dst.isin(famous)][["src", "dst", "weight"]].to_dict("records")
res["c_edges"] = c

# --------------------------------------------------------------------------- #
# (d) SUBSET CROSS-CHECK
# --------------------------------------------------------------------------- #
d: dict = {}
d["subset_tickers_in_root"] = bool(all(t in prices.columns for t in sub_p.columns))
common_dates = sub_p.index.intersection(prices.index)
d["subset_dates_in_root"] = int(len(common_dates)) == len(sub_p.index)
if d["subset_tickers_in_root"]:
    A = sub_p.loc[common_dates, sub_p.columns]
    B = prices.loc[common_dates, sub_p.columns]
    reldiff = (A - B).abs() / B.abs()
    d["prices_max_rel_diff"] = float(reldiff.values.max())
    d["prices_exact_subset"] = bool(reldiff.values.max() < 1e-9)
    # also constant-rescale check per ticker
    ratio = (A / B)
    d["prices_ratio_range"] = [float(ratio.values.min()), float(ratio.values.max())]

ev_key_root = set(zip(events.date, events.ticker, events.etype))
ev_key_sub = list(zip(sub_e.date, sub_e.ticker, sub_e.etype))
d["subset_events_in_root_frac"] = float(np.mean([k in ev_key_root for k in ev_key_sub]))
# magnitude match for those in both
root_ix = {(dd, t, et): m for dd, t, et, m in
           zip(events.date, events.ticker, events.etype, events.magnitude)}
mm_diffs = [abs(m - root_ix[k]) for k, m in
            zip(ev_key_sub, sub_e.magnitude) if k in root_ix]
d["subset_event_magnitude_max_diff"] = float(max(mm_diffs)) if mm_diffs else None

edge_key_root = set(zip(edges.src, edges.dst, edges.relation))
edge_key_sub = list(zip(sub_g.src, sub_g.dst, sub_g.relation))
d["subset_edges_in_root_frac"] = float(np.mean([k in edge_key_root for k in edge_key_sub]))
d["subset_edge_relations"] = sub_g["relation"].value_counts().to_dict()
d["subset_edge_weight_stats"] = {
    rel: {"min": float(g.min()), "max": float(g.max()), "n_unique": int(g.nunique())}
    for rel, g in sub_g.groupby("relation")["weight"]
}

# events_with_text: how many subset events are backed by a real announcement URL
d["ewt_n"] = len(ewt)
d["ewt_with_url"] = int((ewt["source_url"].fillna("") != "").sum())
d["ewt_match_strategy"] = ewt["match_strategy"].fillna("empty").value_counts().to_dict()
ewt_key = set(zip(ewt.date, ewt.ticker, ewt.etype))
d["subset_events_covered_by_ewt"] = float(np.mean([k in ewt_key for k in ev_key_sub]))
# lag between matched announcement and event date
lags = pd.to_numeric(ewt["text_match_lag"], errors="coerce").dropna()
d["ewt_text_match_lag"] = {"median": float(lags.median()), "max": float(lags.max()),
                           "frac_within_3d": float((lags.abs() <= 3).mean())}
res["d_subset"] = d

# --------------------------------------------------------------------------- #
with open(os.path.join(OUT, "provenance_audit.json"), "w", encoding="utf-8") as f:
    json.dump(jsafe(res), f, indent=2, ensure_ascii=False)

print(json.dumps(jsafe(res), indent=2, ensure_ascii=False))
print("\nwritten:", os.path.join(OUT, "provenance_audit.json"))
