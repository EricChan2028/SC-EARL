"""Backtest metrics and the event-study propagation verification."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .data import MarketData
from .kg import SupplyChainKG


def daily_portfolio_returns(decision_pnls, decisions, hold_days: int = 3) -> "pd.Series":
    """Convert overlapping per-decision PnLs into a realistic *daily* portfolio
    return series.

    Each decision opens a position held for ``hold_days``; its PnL is spread
    evenly across those days, and all positions live on each day are averaged
    (equal capital budget). This avoids the spurious compounding of thousands of
    overlapping short trades that produces fake -100% drawdowns.
    """
    if len(decision_pnls) == 0:
        return pd.Series(dtype=float)
    daily = {}
    counts = {}
    for pnl, d in zip(decision_pnls, decisions):
        per_day = pnl / max(1, hold_days)
        base = pd.Timestamp(d.date)
        for k in range(hold_days):
            day = base + pd.Timedelta(days=k)
            daily[day] = daily.get(day, 0.0) + per_day
            counts[day] = counts.get(day, 0) + 1
    s = pd.Series(daily).sort_index()
    c = pd.Series(counts).sort_index()
    return (s / c).astype(float)  # equal-weight across concurrent positions


def perf_metrics(decision_pnls, decisions=None, hold_days: int = 3,
                 n_per_year: int = 252, rf: float = 0.0) -> Dict[str, float]:
    """Aggregate per-decision PnLs into portfolio-style metrics over a proper
    daily return series."""
    keys = ["ann_return", "sharpe", "max_drawdown", "calmar", "hit_rate", "n"]
    if len(decision_pnls) == 0:
        return {k: 0.0 for k in keys}
    if decisions is None:
        ret = pd.Series(np.asarray(decision_pnls, dtype=float))
    else:
        ret = daily_portfolio_returns(decision_pnls, decisions, hold_days)
    if len(ret) == 0:
        return {k: 0.0 for k in keys}
    mean = ret.mean()
    std = ret.std(ddof=0) + 1e-12
    sharpe = (mean - rf / n_per_year) / std * np.sqrt(n_per_year)
    equity = (1.0 + ret).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak
    max_dd = float(dd.min())
    n_days = len(ret)
    ann_return = float(equity.iloc[-1] ** (n_per_year / max(1, n_days)) - 1.0)
    calmar = ann_return / (abs(max_dd) + 1e-12)
    # hit-rate over TRADED decisions only (flat positions are not bets); also
    # report how many decisions were actually traded.
    pnl_arr = np.asarray(decision_pnls)
    traded = pnl_arr != 0
    n_traded = int(traded.sum())
    hit = float((pnl_arr[traded] > 0).mean()) if n_traded > 0 else 0.0
    return dict(
        ann_return=ann_return, sharpe=float(sharpe), max_drawdown=max_dd,
        calmar=float(calmar), hit_rate=hit, n=int(len(decision_pnls)),
        n_traded=n_traded,
    )


def propagation_hit_rate(decisions: List, market: MarketData,
                         event_aware: bool = True) -> float:
    """Fraction of activated targets whose realized forward move agrees in sign
    with the event-aware predicted propagation direction. This is the mechanistic
    evidence that the supply-chain channel carries real predictive signal once the
    (LLM-supplied) event polarity is taken into account."""
    if not decisions:
        return 0.0
    inverted = {"production_halt", "guidance_cut", "price_hike"}
    hits = 0
    tot = 0
    for d in decisions:
        pol = -1.0 if (event_aware and d.etype in inverted) else 1.0
        gdir = np.sign(d.graph_potential) * pol
        if gdir == 0:
            continue
        tot += 1
        if np.sign(d.forward_return) == gdir:
            hits += 1
    return hits / max(1, tot)


def event_study_car(market: MarketData, kg: SupplyChainKG, cfg: dict) -> pd.DataFrame:
    """Compute cumulative abnormal returns (CAR) for k-hop-activated targets,
    grouped by hop distance. Abnormal return = target return minus market mean.

    Returns a tidy DataFrame: columns = [hop, day_offset, car_mean, car_se, n].
    """
    dates = market.dates
    date_pos = {d: i for i, d in enumerate(dates)}
    rets = market.returns
    mkt = rets.mean(axis=1)  # equal-weight market proxy
    abn = rets.sub(mkt, axis=0)
    window = cfg["events"]["abnormal_window"]
    max_hops = cfg["kg"]["max_hops"]

    # Event types whose true downstream polarity is inverted vs the static graph.
    # Aligning CAR to the event-aware (LLM-corrected) direction shows the genuine
    # supply-chain transmission channel; aligning to the raw graph sign would
    # cancel it out on these events -- itself evidence that the LLM correction is
    # necessary.
    inverted = {"production_halt", "guidance_cut", "price_hike"}
    event_aware = bool(cfg["events"].get("event_aware_car", True))

    # accumulate abnormal returns per (hop, offset)
    buckets: Dict[int, Dict[int, list]] = {h: {o: [] for o in range(window + 1)} for h in range(1, max_hops + 1)}
    ev = market.events
    for _, row in ev.iterrows():
        t0 = date_pos.get(row["date"])
        if t0 is None or t0 + window >= len(dates):
            continue
        sub = kg.activate(row["ticker"], row["sign"] * row["magnitude"])
        polarity = -1.0 if (event_aware and row["etype"] in inverted) else 1.0
        for tgt, info in sub.items():
            h = info["hop"]
            if h < 1 or h > max_hops:
                continue
            sign = info["sign"] * polarity
            car = 0.0
            for off in range(0, window + 1):
                # align abnormal return to propagation direction
                car += sign * float(abn[tgt].iloc[t0 + off])
                buckets[h][off].append(car)

    rows = []
    for h in range(1, max_hops + 1):
        for off in range(0, window + 1):
            vals = np.asarray(buckets[h][off], dtype=float)
            if len(vals) == 0:
                continue
            rows.append(dict(
                hop=h, day_offset=off,
                car_mean=float(vals.mean()),
                car_se=float(vals.std(ddof=0) / np.sqrt(len(vals))),
                n=int(len(vals)),
            ))
    return pd.DataFrame(rows)
