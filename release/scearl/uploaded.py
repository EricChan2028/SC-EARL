"""Loader for user-uploaded real A-share CSVs.

Expects up to three files in ``data.upload_dir`` (default ``data_uploaded/``):

    prices.csv        REQUIRED. index col 'date' (YYYY-MM-DD), one column per
                      6-digit ticker, hfq-adjusted close.
    supply_chain.csv  OPTIONAL. columns: src,dst,relation,weight
                      relation in {supplies_to,buys_from,same_industry,co_holder}
    events.csv        OPTIONAL. columns: date,ticker,etype[,sign,magnitude]
                      etype in {major_contract,production_halt,price_hike,
                                capacity_expansion,guidance_cut}

Whatever is missing degrades gracefully:
  * no supply_chain.csv -> data-driven lead-lag + correlation-industry proxy graph
  * no events.csv       -> statistical abnormal-return event detection
  * missing sign        -> inferred from etype
  * missing magnitude   -> announcement-day absolute return from prices

Produces the same MarketData container as every other loader, so all downstream
code (KG, agent, env, RL, GNN baseline, backtest) runs unchanged.
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from .data import MarketData

ETYPE_SIGN = {
    "major_contract": 1.0, "production_halt": -1.0, "price_hike": 1.0,
    "capacity_expansion": -0.6, "guidance_cut": -1.0,
}
VALID_RELATIONS = {"supplies_to", "buys_from", "same_industry", "co_holder"}


def _norm_code(x) -> str:
    s = str(x).strip().split(".")[0]
    return s.zfill(6) if s.isdigit() else s


def _load_prices(path: str, cfg) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = "date" if "date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.columns = [_norm_code(c) for c in df.columns]
    # restrict to configured window if present
    s, e = cfg["data"].get("start_date"), cfg["data"].get("end_date")
    if s:
        df = df[df.index >= pd.Timestamp(s)]
    if e:
        df = df[df.index <= pd.Timestamp(e)]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, thresh=int(0.8 * len(df))).ffill().dropna()
    n_max = cfg["data"].get("n_stocks")
    if n_max and df.shape[1] > n_max:
        df = df.iloc[:, :n_max]
    return df


def _load_edges(path: str) -> List[tuple]:
    df = pd.read_csv(path)
    edges = []
    for _, r in df.iterrows():
        rel = str(r["relation"]).strip()
        if rel not in VALID_RELATIONS:
            continue
        w = float(r["weight"]) if "weight" in df.columns and not pd.isna(r["weight"]) else 1.0
        edges.append((_norm_code(r["src"]), _norm_code(r["dst"]), rel, w))
    return edges


def _load_events(path: str, prices: pd.DataFrame, mag_mode: str = "file") -> pd.DataFrame:
    """Build the event table.

    mag_mode controls how the event magnitude m is set, to allow a strict
    point-in-time (no-look-ahead) audit:
      * "file"     : use the magnitude column if provided, else same-day |return|
                     (the original behaviour).
      * "preevent" : use ONLY pre-event information -- the trailing 20-day
                     realized volatility ending the day BEFORE the event -- so m
                     is known strictly before trade entry and cannot leak the
                     event-day move into the propagation potential.
    """
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].map(_norm_code)
    rets = prices.pct_change()
    roll_vol = rets.rolling(20, min_periods=5).std().shift(1)  # shift(1): strictly prior
    pos = {d: i for i, d in enumerate(prices.index)}
    rows = []
    for _, r in df.iterrows():
        et = str(r["etype"]).strip()
        if et not in ETYPE_SIGN:
            continue
        tk = r["ticker"]
        if tk not in prices.columns:
            continue
        sign = float(r["sign"]) if "sign" in df.columns and not pd.isna(r.get("sign")) else ETYPE_SIGN[et]
        d = pd.Timestamp(r["date"])
        if mag_mode == "preevent":
            # trailing realized vol known strictly before the event day
            try:
                v = float(roll_vol[tk].asof(d))
                # scale daily vol to a comparable magnitude (3-day move proxy)
                mag = float(min(0.12, max(0.005, v * np.sqrt(3))))
            except Exception:
                mag = 0.03
            if not np.isfinite(mag):
                mag = 0.03
        elif "magnitude" in df.columns and not pd.isna(r.get("magnitude")):
            mag = float(r["magnitude"])
        else:
            try:
                mag = float(min(0.12, abs(rets[tk].asof(d))))
            except Exception:
                mag = 0.03
            if not np.isfinite(mag):
                mag = 0.03
        row = dict(date=pd.Timestamp(r["date"]), ticker=tk, etype=et,
                   sign=sign, magnitude=mag)
        # Preserve optional announcement-text fields for instance-grounded LLM prompts.
        for extra in ["company_name", "industry", "announcement_title",
                      "announcement_summary", "announcement_text", "source_url",
                      "text_match_lag", "match_strategy"]:
            if extra in df.columns:
                val = r.get(extra)
                row[extra] = "" if pd.isna(val) else str(val)
        rows.append(row)
    ev = pd.DataFrame(rows)
    if ev.empty:
        ev = pd.DataFrame(columns=["date", "ticker", "etype", "sign", "magnitude"])
    return ev.sort_values("date").reset_index(drop=True)


def load_uploaded(cfg) -> MarketData:
    updir = cfg["data"].get("upload_dir", "data_uploaded")
    ppath = os.path.join(updir, "prices.csv")
    if not os.path.exists(ppath):
        raise FileNotFoundError(
            f"{ppath} not found. Place prices.csv (required) in {updir}/. "
            "See scearl/uploaded.py docstring for the format.")
    prices = _load_prices(ppath, cfg)
    returns = prices.pct_change().fillna(0.0)
    tickers = list(prices.columns)
    print(f"[uploaded] prices: {prices.shape[1]} stocks x {len(prices)} days "
          f"[{prices.index.min().date()} .. {prices.index.max().date()}]")

    # industry: from edges file co-membership if present, else correlation cluster
    from .ashare import _spectral_kmeans
    corr = np.nan_to_num(np.corrcoef(returns.values.T))
    labels = _spectral_kmeans(corr, min(12, max(2, len(tickers) // 5)), seed=0)
    industries = {t: f"CORR{int(l)}" for t, l in zip(tickers, labels)}

    # edges
    epath = os.path.join(updir, "supply_chain.csv")
    if os.path.exists(epath):
        edges = [e for e in _load_edges(epath) if e[0] in tickers and e[1] in tickers]
        print(f"[uploaded] supply_chain.csv: {len(edges)} real edges")
    else:
        from .ashare import _edges_proxy
        edges = _edges_proxy(returns, industries, cfg["kg"]["relations"],
                             topk=cfg["data"].get("edge_topk", 6))
        print(f"[uploaded] no supply_chain.csv -> {len(edges)} lead-lag proxy edges")

    # events
    vpath = os.path.join(updir, "events.csv")
    mag_mode = cfg["data"].get("magnitude_mode", "file")
    if os.path.exists(vpath):
        events = _load_events(vpath, prices, mag_mode=mag_mode)
        events = events[events["ticker"].isin(tickers)]
        print(f"[uploaded] events.csv: {len(events)} real events (magnitude_mode={mag_mode})")
    else:
        from .ashare import _events_from_prices
        events = _events_from_prices(returns, z_thresh=cfg["data"].get("event_z", 2.5))
        print(f"[uploaded] no events.csv -> {len(events)} detected events")

    return MarketData(
        tickers=tickers, dates=prices.index, prices=prices, returns=returns,
        industries=industries, edges=edges, events=events,
        meta={"mode": "uploaded", "upload_dir": updir},
    )
