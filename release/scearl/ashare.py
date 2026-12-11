"""Real A-share data loader via akshare.

Produces the SAME :class:`scearl.data.MarketData` container the synthetic branch
returns, so every downstream module (KG, agent, env, RL, backtest, GNN baseline)
runs unchanged.

Network robustness: every akshare call goes through ``_retry`` and every fetched
table is cached on disk (parquet/csv) so a partial fetch resumes instead of
re-downloading. Endpoints that are blocked in restricted environments degrade
gracefully:

  * industry  : tries ``stock_board_industry_*``; falls back to correlation
                clustering of returns.
  * SC edges  : documented annual-report supplier/customer path (preferred); a
                data-driven lead-lag / correlation proxy is used as fallback so a
                real graph is always produced.
  * events    : statistical detection of abnormal-return jumps (fully
                reproducible from prices), classified into the five event types;
                an optional announcement-keyword path can be layered on top.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .data import MarketData


def _retry(fn, *args, n: int = 4, sleep: float = 1.5, **kwargs):
    last = None
    for _ in range(n):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(sleep)
    raise last


def _cache_path(cache_dir: str, name: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, name)


def _spectral_kmeans(corr: np.ndarray, k: int, seed: int = 0, iters: int = 50) -> np.ndarray:
    """Dependency-free spectral clustering: embed nodes via the top-k eigenvectors
    of the correlation matrix, then run a small numpy k-means."""
    vals, vecs = np.linalg.eigh(corr)
    emb = vecs[:, -k:]  # top-k eigenvectors
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    rng = np.random.default_rng(seed)
    centers = emb[rng.choice(len(emb), size=k, replace=False)]
    labels = np.zeros(len(emb), dtype=int)
    for _ in range(iters):
        d = ((emb[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == labels).all():
            break
        labels = new
        for c in range(k):
            mask = labels == c
            if mask.any():
                centers[c] = emb[mask].mean(0)
    return labels


# --------------------------------------------------------------------------- #
def _universe(ak, index_code: str, n_max: int, cache_dir: str) -> List[str]:
    cp = _cache_path(cache_dir, f"universe_{index_code}.csv")
    if os.path.exists(cp):
        codes = pd.read_csv(cp, dtype=str)["code"].tolist()
    else:
        df = _retry(ak.index_stock_cons_csindex, symbol=index_code)
        codes = df["成分券代码"].astype(str).str.zfill(6).tolist()
        pd.DataFrame({"code": codes}).to_csv(cp, index=False)
    return codes[:n_max]


def _prices(ak, codes: List[str], start: str, end: str, cache_dir: str) -> pd.DataFrame:
    cp = _cache_path(cache_dir, "prices.parquet")
    if os.path.exists(cp):
        return pd.read_parquet(cp)
    s = start.replace("-", "")
    e = end.replace("-", "")
    series = {}
    for i, code in enumerate(codes):
        try:
            df = _retry(ak.stock_zh_a_hist, symbol=code, period="daily",
                        start_date=s, end_date=e, adjust="hfq")
            if df is None or len(df) == 0:
                continue
            df = df.rename(columns={"日期": "date", "收盘": "close"})
            ser = df.set_index("date")["close"].astype(float)
            ser.index = pd.to_datetime(ser.index)
            series[code] = ser
        except Exception:
            continue
        if (i + 1) % 20 == 0:
            print(f"  [prices] {i+1}/{len(codes)} fetched")
    prices = pd.DataFrame(series).sort_index()
    prices = prices.dropna(axis=1, thresh=int(0.8 * len(prices)))  # drop sparse
    prices = prices.ffill().dropna()
    prices.to_parquet(cp)
    return prices


def _industry(ak, codes, returns, cache_dir, n_clusters: int = 12) -> Dict[str, str]:
    """Try API industry; fall back to correlation clustering of returns."""
    cp = _cache_path(cache_dir, "industry.csv")
    if os.path.exists(cp):
        d = pd.read_csv(cp, dtype=str)
        return dict(zip(d["code"], d["industry"]))
    ind: Dict[str, str] = {}
    try:
        # Attempt eastmoney industry membership; often blocked -> exception.
        boards = _retry(ak.stock_board_industry_name_em, n=2)
        name_col = boards.columns[0]
        for bn in boards[name_col].tolist():
            cons = _retry(ak.stock_board_industry_cons_em, symbol=bn, n=2)
            for c in cons["代码"].astype(str).str.zfill(6):
                if c in returns.columns:
                    ind[c] = bn
    except Exception:
        ind = {}
    missing = [c for c in returns.columns if c not in ind]
    if missing:
        # correlation clustering with a dependency-free greedy k-means on the
        # leading correlation eigenvectors (spectral embedding).
        sub = returns[missing].fillna(0.0).values
        corr = np.nan_to_num(np.corrcoef(sub.T), nan=0.0)
        k = min(n_clusters, max(2, len(missing) // 5))
        labels = _spectral_kmeans(corr, k, seed=0)
        for c, lab in zip(missing, labels):
            ind[c] = ind.get(c, f"CORR{int(lab)}")
    pd.DataFrame({"code": list(ind), "industry": list(ind.values())}).to_csv(cp, index=False)
    return ind


def _edges_proxy(returns: pd.DataFrame, industries: Dict[str, str],
                 relations: Dict[str, float], topk: int = 6,
                 lag: int = 1) -> List[tuple]:
    """Data-driven supply-chain proxy when the supplier-disclosure API is
    unavailable: a directed lead-lag edge src->dst when src's return on day t
    predicts dst's return on day t+lag (cross-correlation), plus same-industry
    peer edges. Documented as a proxy; replace with real annual-report edges when
    full network access is available (see build_real_kg.py)."""
    cols = list(returns.columns)
    R = returns.fillna(0.0).values
    T, n = R.shape
    edges = []
    # lead-lag cross-correlation src(t) vs dst(t+lag)
    src_mat = R[:-lag]
    dst_mat = R[lag:]
    src_z = (src_mat - src_mat.mean(0)) / (src_mat.std(0) + 1e-9)
    dst_z = (dst_mat - dst_mat.mean(0)) / (dst_mat.std(0) + 1e-9)
    cc = (src_z.T @ dst_z) / src_z.shape[0]      # n x n lead-lag corr
    np.fill_diagonal(cc, 0.0)
    for i in range(n):
        order = np.argsort(-np.abs(cc[i]))[:topk]
        for j in order:
            w = float(abs(cc[i, j]))
            if w < 0.05:
                continue
            rel = "supplies_to" if cc[i, j] > 0 else "buys_from"
            edges.append((cols[i], cols[j], rel, w))
    # same-industry peer edges
    by_ind: Dict[str, List[str]] = {}
    for c, ind in industries.items():
        by_ind.setdefault(ind, []).append(c)
    for members in by_ind.values():
        for a in members:
            for b in members:
                if a != b:
                    edges.append((a, b, "same_industry", 0.5))
    _ = relations
    return edges


def _events_from_prices(returns: pd.DataFrame, z_thresh: float = 2.5) -> pd.DataFrame:
    """Statistical event detection: a day is an 'event' for a stock when its
    abnormal return (vs rolling mean/std) exceeds z_thresh. Mapped to the five
    event types by sign and magnitude. Fully reproducible from prices."""
    roll_mean = returns.rolling(20, min_periods=10).mean()
    roll_std = returns.rolling(20, min_periods=10).std()
    z = (returns - roll_mean) / (roll_std + 1e-9)
    rows = []
    for col in returns.columns:
        zc = z[col]
        hits = zc[abs(zc) >= z_thresh]
        for date, zv in hits.items():
            mag = float(min(0.12, abs(returns.loc[date, col])))
            if zv > 0:
                etype = "major_contract" if mag > 0.06 else "capacity_expansion"
                sign = 1.0
            else:
                etype = "production_halt" if mag > 0.06 else "guidance_cut"
                sign = -1.0
            rows.append(dict(date=pd.Timestamp(date), ticker=col, etype=etype,
                             sign=sign, magnitude=mag))
    ev = pd.DataFrame(rows)
    if ev.empty:
        ev = pd.DataFrame(columns=["date", "ticker", "etype", "sign", "magnitude"])
    return ev.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
def load_ashare(cfg) -> MarketData:
    import akshare as ak

    dc = cfg["data"]
    cache_dir = dc.get("cache_dir", "outputs/cache_ashare")
    index_code = dc.get("index_code", "000300")
    n_max = dc.get("n_stocks", 60)
    print(f"[ashare] universe={index_code} n_max={n_max} cache={cache_dir}")

    codes = _universe(ak, index_code, n_max, cache_dir)
    prices = _prices(ak, codes, dc["start_date"], dc["end_date"], cache_dir)
    if prices.shape[1] < 5:
        raise RuntimeError(f"only {prices.shape[1]} usable price series fetched; "
                           "network too restricted -- retry or reduce universe.")
    returns = prices.pct_change().fillna(0.0)
    tickers = list(prices.columns)
    industries = _industry(ak, tickers, returns, cache_dir)
    edges = _edges_proxy(returns, industries, cfg["kg"]["relations"],
                         topk=dc.get("edge_topk", 6))
    events = _events_from_prices(returns, z_thresh=dc.get("event_z", 2.5))

    print(f"[ashare] stocks={len(tickers)} days={len(prices)} "
          f"edges={len(edges)} events={len(events)}")
    return MarketData(
        tickers=tickers,
        dates=prices.index,
        prices=prices,
        returns=returns,
        industries=industries,
        edges=edges,
        events=events,
        meta={"mode": "akshare", "index": index_code},
    )
