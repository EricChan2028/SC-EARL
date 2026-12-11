#!/usr/bin/env python3
"""TASK E10 follow-up: pin down exact construction rules for events/edges."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "data_fullsample_audit")
OUT = os.path.join(REPO, "outputs", "aaai_provenance")


def zf(x):
    s = str(x).strip().split(".")[0]
    return s.zfill(6) if s.isdigit() else s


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

res = {}

# 1) magnitude cap: how many events sit exactly at 0.15 / 0.12?
res["n_mag_eq_0.15"] = int((events.magnitude == 0.15).sum())
res["n_mag_eq_0.12"] = int((events.magnitude == 0.12).sum())
res["n_mag_gt_0.12"] = int((events.magnitude > 0.12).sum())
# the 000792 relisting +306% day: is it an event?
m = events[(events.ticker == "000792") & (events.date == "2021-08-10")]
res["000792_relisting_event"] = m.astype(str).to_dict("records")

# 2) is the per-ticker selection = top-20 by |same-day return|? by |z|?
roll_mean = rets.rolling(20, min_periods=10).mean()
roll_std = rets.rolling(20, min_periods=10).std()
z = (rets - roll_mean) / (roll_std + 1e-9)
hit_absret, hit_z = [], []
rng = np.random.default_rng(1)
for tk in rng.choice(events.ticker.unique(), size=30, replace=False):
    ev_dates = set(events.loc[events.ticker == tk, "date"])
    top_r = set(rets[tk].abs().nlargest(20).index)
    top_z = set(z[tk].abs().nlargest(20).index)
    hit_absret.append(len(ev_dates & top_r) / 20)
    hit_z.append(len(ev_dates & top_z) / 20)
res["frac_event_days_in_top20_absret"] = float(np.mean(hit_absret))
res["frac_event_days_in_top20_absz"] = float(np.mean(hit_z))

# with min-spacing? check min gap between consecutive events per ticker
gaps = []
for tk, g in events.groupby("ticker"):
    d = sorted(g.date)
    pos = prices.index.get_indexer(d)
    gaps.extend(np.diff(pos).tolist())
res["min_event_gap_tradingdays"] = int(np.min(gaps))
res["frac_gap_ge_5"] = float(np.mean(np.array(gaps) >= 5))

# 3) buys_from edges: do they equal |cc| with cc<0 (proxy sign convention)?
R = rets.fillna(0.0).values
src_mat, dst_mat = R[:-1], R[1:]
src_z = (src_mat - src_mat.mean(0)) / (src_mat.std(0) + 1e-9)
dst_z = (dst_mat - dst_mat.mean(0)) / (dst_mat.std(0) + 1e-9)
cc = (src_z.T @ dst_z) / src_z.shape[0]
np.fill_diagonal(cc, 0.0)
ix = {t: i for i, t in enumerate(rets.columns)}
buy = edges[edges.relation == "buys_from"]
sup = edges[edges.relation == "supplies_to"]
bw = np.array([abs(cc[ix[s], ix[d]]) for s, d in zip(buy.src, buy.dst)])
bs = np.array([np.sign(cc[ix[s], ix[d]]) for s, d in zip(buy.src, buy.dst)])
sw_sign = np.array([np.sign(cc[ix[s], ix[d]]) for s, d in zip(sup.src, sup.dst)])
res["buys_from_weight_matches_cc"] = float(np.mean(np.abs(bw - buy.weight.values) < 0.01))
res["buys_from_cc_negative_frac"] = float((bs < 0).mean())
res["supplies_to_cc_positive_frac"] = float((sw_sign > 0).mean())

# 4) subset events vs ROOT events on (date,ticker) only (ignore etype)
root_dt = set(zip(events.date, events.ticker))
sub_dt = list(zip(sub_e.date, sub_e.ticker))
res["subset_events_dateticker_in_root"] = float(np.mean([k in root_dt for k in sub_dt]))
# subset events: magnitude == same-day |ret| on subset panel?
sub_rets = sub_p.pct_change()
diffs, zs30 = [], []
rm = sub_rets.rolling(20, min_periods=10).mean()
rs = sub_rets.rolling(20, min_periods=10).std()
z30 = (sub_rets - rm) / (rs + 1e-9)
for _, rrow in sub_e.iterrows():
    tk, d = rrow["ticker"], rrow["date"]
    if tk in sub_rets.columns and d in sub_rets.index:
        diffs.append(abs(rrow["magnitude"] - min(0.12, abs(sub_rets.loc[d, tk]))))
        zs30.append(abs(z30.loc[d, tk]))
res["subset_mag_eq_capped_absret_frac"] = float(np.mean(np.array(diffs) < 1e-4))
res["subset_eventday_absz_ge2.0_frac"] = float(np.mean(np.array(zs30) >= 2.0))
res["subset_events_per_ticker_minmax"] = [
    int(sub_e.ticker.value_counts().min()), int(sub_e.ticker.value_counts().max())]

# 5) subset supply edges vs lead-lag proxy on the 30-stock 2022-23 panel
R30 = sub_rets.fillna(0.0).values
s30, d30 = R30[:-1], R30[1:]
s30 = (s30 - s30.mean(0)) / (s30.std(0) + 1e-9)
d30 = (d30 - d30.mean(0)) / (d30.std(0) + 1e-9)
cc30 = (s30.T @ d30) / s30.shape[0]
np.fill_diagonal(cc30, 0.0)
ix30 = {t: i for i, t in enumerate(sub_rets.columns)}
sg = sub_g[sub_g.relation.isin(["supplies_to", "buys_from"])]
ok = [(s in ix30 and d in ix30) for s, d in zip(sg.src, sg.dst)]
sw = np.array([abs(cc30[ix30[s], ix30[d]]) for s, d, o in zip(sg.src, sg.dst, ok) if o])
fw = sg.weight.values[np.array(ok)]
res["subset_supply_weight_matches_leadlag_2223"] = float(np.mean(np.abs(sw - fw) < 0.01))
res["subset_supply_weight_corr_leadlag_2223"] = float(np.corrcoef(sw, fw)[0, 1])

# 6) same_industry blocks: dump a few more for the report
si = edges[edges.relation == "same_industry"]
und = set(tuple(sorted((s, d))) for s, d in zip(si.src, si.dst))
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
for s, d in und:
    parent.setdefault(s, s); parent.setdefault(d, d)
    parent[find(s)] = find(d)
comps = {}
for nd in set(si.src) | set(si.dst):
    comps.setdefault(find(nd), []).append(nd)
for probe in ["601398", "600030", "601012", "600276", "601899"]:
    if probe in parent:
        res[f"industry_block_of_{probe}"] = sorted(comps[find(probe)])[:40]

# how many of the 500 tickers appear in ANY same_industry edge
res["same_industry_node_coverage"] = len(set(si.src) | set(si.dst))

with open(os.path.join(OUT, "provenance_followup.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
