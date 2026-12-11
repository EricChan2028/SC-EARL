"""Shared loaders for the camera-ready analyses (ASTAD #10).

Read-only on the research repository: no cache, stream or result file there is
written. Decision tables are rebuilt with the repository's own code (30 stocks:
EventTradingEnv; 500 stocks: the cached columnar streams plus the repository's
vectorized feature builder), and every loader checks the published anchors
before returning, so a silent drift in the reconstruction raises an error.

Each split is returned as a dict of numpy arrays, one row per candidate decision
(event e, target v): t0 (row index into the price panel), date_i8, ev (event id),
src, tgt (column indices), etype, rel, hop, pot (signed potential), bucket
(0/1/2 strength bucket), sc (LLM signed confidence d*kappa), kappa, d, g
(tanh(5*pot), the fusion input), rec (tanh(20*r5)), fwd (H-day forward return).
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd

_CR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # analysis/camera_ready
_SUPP = os.path.dirname(os.path.dirname(_CR))                             # SC-EARL_supplement
REPO = os.environ.get("SCEARL_RELEASE", os.path.join(_SUPP, "release"))
OUTD = os.environ.get("SCEARL_CR_OUT", os.path.join(_CR, "outputs"))
CACHED = os.environ.get("SCEARL_CR_CACHE", os.path.join(_CR, "cache"))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.chdir(REPO)

from scearl.agent import PropagationAgent  # noqa: E402
from scearl.data import load_market  # noqa: E402
from scearl.env import EventTradingEnv  # noqa: E402
from scearl.fusion_policy import FusionParams, _positions, _sharpe  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.uploaded import _load_edges  # noqa: E402
from scearl.utils import load_config, set_seed, time_splits  # noqa: E402
from aaai_cleangraph30_build import directed_edges_from_cc, leadlag_cc  # noqa: E402

HOLD = 3
TXN = 0.001
DAY_NS = 86400 * 10**9
RELS = ["supplies_to", "buys_from", "same_industry", "co_holder"]
NOCACHE = os.path.join(CACHED, "_no_such_cache.json")   # never created
os.makedirs(CACHED, exist_ok=True)

def reported(rel):
    """A result path in a fresh run, or its copy under outputs/reported/ in the release."""
    if os.path.exists(rel):
        return rel
    return os.path.join("outputs", "reported", rel.split("outputs/", 1)[1])


FOLD30_REF = [-0.6671, -1.9610, 2.9005, 1.4332, -0.5251]
FOLD_YEARS = (2020, 2021, 2022, 2023, 2024, 2025)


# --------------------------------------------------------------------------- #
# Portfolio conventions
# --------------------------------------------------------------------------- #
_PM_IDX = {}


def _pm_index(date_i8, hold):
    d = np.asarray(date_i8)
    key = (len(d), int(d[0]), int(d[-1]), int(d[::997].sum() % (1 << 61)), hold)
    if key not in _PM_IDX:
        days = np.concatenate([d + k * DAY_NS for k in range(hold)])
        uniq, inv = np.unique(days, return_inverse=True)
        _PM_IDX[key] = (uniq, inv, np.bincount(inv).astype(np.float64))
    return _PM_IDX[key]


def pm_series(pnl, date_i8, hold=HOLD):
    """Table-1 convention, exact replica of scearl.backtest.daily_portfolio_returns:
    each decision's PnL is spread evenly over `hold` CALENDAR days from the event
    date, and each day's return is the mean over ALL candidate decisions live that
    day, abstentions entering as zeros. Returns (days_i8, returns)."""
    uniq, inv, cnt = _pm_index(date_i8, hold)
    vals = np.tile(np.asarray(pnl, dtype=np.float64) / max(1, hold), hold)
    return uniq, np.bincount(inv, weights=vals, minlength=len(uniq)) / cnt


def sharpe(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean() / (x.std() + 1e-12) * np.sqrt(252)) if len(x) else 0.0


def pm_metrics(pnl, date_i8, hold=HOLD):
    """Exact replica of scearl.backtest.perf_metrics on the daily series."""
    _, ret = pm_series(pnl, date_i8, hold)
    pnl = np.asarray(pnl, dtype=np.float64)
    eq = np.cumprod(1.0 + ret)
    dd = (eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)
    traded = pnl != 0
    return dict(sharpe=sharpe(ret),
                ann_return=float(eq[-1] ** (252 / max(1, len(ret))) - 1.0),
                max_drawdown=float(dd.min()),
                hit_rate=float((pnl[traded] > 0).mean()) if traded.any() else 0.0,
                n=int(len(pnl)), n_traded=int(traded.sum()), n_days=int(len(ret)))


def mtm_series(pos, t0, tgt, P, lo, hi, cost=TXN, hold=HOLD):
    """Marked-to-market calendar-time portfolio on the trading-day calendar.

    A traded decision opened at the close of row t0 is marked at the closes of
    t0+1..t0+hold; it pays `cost` at entry (charged on day t0+1) and `cost` at
    exit (day t0+hold), i.e. a round trip. Each trading day's portfolio return is
    the equal-weighted mean over the positions open that day; days with no open
    position earn zero. The series runs over trading rows lo+1 .. hi-1+hold."""
    pos = np.asarray(pos, dtype=np.float64)
    m = pos != 0
    t0, tgt, pos = np.asarray(t0)[m], np.asarray(tgt)[m], pos[m]
    T = P.shape[0]
    end = min(T - 1, hi - 1 + hold)
    days = np.arange(lo + 1, end + 1)
    tot = np.zeros(T)
    cnt = np.zeros(T)
    for j in range(1, hold + 1):
        r = P[t0 + j, tgt] / P[t0 + j - 1, tgt] - 1.0
        x = pos * r
        if j == 1:
            x = x - cost
        if j == hold:
            x = x - cost
        tot += np.bincount(t0 + j, weights=x, minlength=T)[:T]
        cnt += np.bincount(t0 + j, minlength=T)[:T]
    ret = np.where(cnt[days] > 0, tot[days] / np.maximum(cnt[days], 1), 0.0)
    return days, ret


def mtm_metrics(pos, t0, tgt, P, lo, hi, cost=TXN, hold=HOLD):
    days, ret = mtm_series(pos, t0, tgt, P, lo, hi, cost, hold)
    eq = np.cumprod(1.0 + ret)
    dd = (eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)
    return dict(sharpe=sharpe(ret), ann_return=float(eq[-1] ** (252 / len(ret)) - 1.0),
                max_drawdown=float(dd.min()), n_days=int(len(ret)),
                active_days=int((ret != 0).sum()))


def stationary_boot_gap(a, b, n_boot=2000, mean_block=10, seed=2026, stat=sharpe):
    """Paired stationary bootstrap (Politis-Romano, geometric blocks with mean
    `mean_block`, circular) of stat(a)-stat(b) over aligned daily series."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    gaps = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        j = 0
        while j < n:
            s = rng.integers(0, n)
            L = rng.geometric(p)
            k = min(L, n - j)
            idx[j:j + k] = (s + np.arange(k)) % n
            j += k
        gaps[i] = stat(a[idx]) - stat(b[idx])
    obs = stat(a) - stat(b)
    return dict(gap=float(obs), boot_mean=float(gaps.mean()),
                ci=[float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))],
                p_le0=float((gaps <= 0).mean()))


# --------------------------------------------------------------------------- #
# SC-EARL fit (exact replica of RobustFusionTrader.fit / af.fit_fusion_vec)
# --------------------------------------------------------------------------- #
def fit_fusion(D):
    g, ld, lc, rec, fwd = D["g"], D["d"], D["kappa"], D["rec"], D["fwd"]
    gs = 1.0 if (np.sign(g) * fwd).mean() >= 0 else -1.0
    best = (-1e9, FusionParams(graph_sign=gs))
    for ig in (0.0, 0.2, 0.3, 0.4):
        for cc in (0.0, 0.5, 1.0):
            for cf in (0.3, 0.4, 0.5):
                for mt in (0.0, 0.2):
                    p = FusionParams(gs, ig, cc, cf, mt)
                    pos = _positions(g, ld, lc, rec, p)
                    tr = pos != 0
                    if tr.sum() < 50:
                        continue
                    s = _sharpe((pos * fwd)[tr])
                    if s > best[0]:
                        best = (s, p)
    return best[1]


def scearl_pos(D, p):
    return _positions(D["g"], D["d"], D["kappa"], D["rec"], p)


def beta_of(D):
    return 1.0 if (np.sign(D["g"]) * D["fwd"]).mean() >= 0 else -1.0


def subset(D, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v)
            for k, v in D.items()}


# --------------------------------------------------------------------------- #
# 30 stocks
# --------------------------------------------------------------------------- #
def _cfg30():
    cfg = load_config("configs/uploaded_clean30_pretest.yaml")
    cfg["agent"]["cache_path"] = NOCACHE
    return cfg


def _table_from_env(env, m):
    st = env.stream
    obs = env.all_obs()
    tick = {t: i for i, t in enumerate(m.tickers)}
    dpos = {d: i for i, d in enumerate(m.dates)}
    et = env.etypes
    D = dict(
        t0=np.array([dpos[it["date"]] for it in st], dtype=np.int64),
        date_i8=np.array([pd.Timestamp(it["date"]).value for it in st], dtype=np.int64),
        src=np.array([tick[it["source"]] for it in st], dtype=np.int64),
        tgt=np.array([tick[it["target"]] for it in st], dtype=np.int64),
        etype=np.array([et.index(it["etype"]) for it in st], dtype=np.int64),
        rel=np.array([RELS.index(it.get("relation", "supplies_to")) for it in st], dtype=np.int64),
        hop=np.array([it["hop"] for it in st], dtype=np.int64),
        pot=np.array([it["graph_potential"] for it in st], dtype=np.float64),
        fwd=np.array([it["fwd"] for it in st], dtype=np.float64),
        sc=obs[:, 4].astype(np.float64), g=obs[:, 0].astype(np.float64),
        rec=obs[:, 5].astype(np.float64),
    )
    D["kappa"] = np.abs(D["sc"])
    D["d"] = np.sign(D["sc"])
    mag = np.abs(D["pot"])
    D["bucket"] = np.where(mag >= 0.03, 2, np.where(mag >= 0.01, 1, 0))
    key = D["t0"] * 10000 + D["src"]
    _, D["ev"] = np.unique(key, return_inverse=True)
    return D


def _same_industry_edges(path="data_uploaded/supply_chain.csv"):
    df = pd.read_csv(path, dtype={"src": str, "dst": str})
    df = df[df["relation"] == "same_industry"]
    return [(r["src"].zfill(6), r["dst"].zfill(6), "same_industry", float(r["weight"]))
            for _, r in df.iterrows()]


_M30 = {}


def market30():
    if "m" not in _M30:
        cfg = _cfg30()
        set_seed(cfg["seed"])
        _M30["cfg"] = cfg
        _M30["m"] = load_market(cfg)
        _M30["ag"] = PropagationAgent(cfg)
    return _M30["cfg"], _M30["m"], _M30["ag"]


def load30_main():
    """Main split (train / valid / test) on the point-in-time graph."""
    cfg, m, ag = market30()
    kg = SupplyChainKG(m, cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    out = dict(cfg=cfg, m=m, kg=kg, sp=sp, P=m.prices.values.astype(np.float64))
    for name, span in (("train", sp.train), ("valid", sp.valid), ("test", sp.test)):
        out[name] = _table_from_env(EventTradingEnv(m, kg, ag, cfg, span, HOLD, True), m)
    p = fit_fusion(out["train"])
    out["params"] = p
    pos = scearl_pos(out["test"], p)
    mm = pm_metrics(pos * out["test"]["fwd"] - TXN * np.abs(pos), out["test"]["date_i8"])
    ok = abs(mm["sharpe"] - 1.4364) < 0.002 and mm["n_traded"] == 472 and abs(mm["hit_rate"] - 0.5148) < 0.0005
    if not ok:
        raise RuntimeError(f"30-stock main anchor failed: {mm}")
    out["test"]["sc_pos"] = pos
    out["lo"], out["hi"] = sp.test
    return out


def load30_fold(k):
    """Anchored walk-forward fold k (0..4), per-fold point-in-time graph."""
    cfg, m, ag = market30()
    T = len(m.dates)
    s = np.linspace(0.45, 0.78, 5)[k]
    i_tr, i_te = int(T * s), min(T, int(T * (s + 0.18)))
    rets = m.prices.iloc[:i_tr].pct_change().dropna()
    cols = list(m.prices.columns)
    edges = [(a, b, rel, round(w, 6)) for a, b, rel, w in
             directed_edges_from_cc(leadlag_cc(rets), cols, topk=6, min_w=0.05)]
    m_k = dataclasses.replace(m, edges=edges + _same_industry_edges())
    kg = SupplyChainKG(m_k, cfg)
    out = dict(cfg=cfg, m=m_k, kg=kg, P=m.prices.values.astype(np.float64), lo=i_tr, hi=i_te)
    out["train"] = _table_from_env(EventTradingEnv(m_k, kg, ag, cfg, (0, i_tr), HOLD, True), m)
    out["test"] = _table_from_env(EventTradingEnv(m_k, kg, ag, cfg, (i_tr, i_te), HOLD, True), m)
    p = fit_fusion(out["train"])
    out["params"] = p
    pos = scearl_pos(out["test"], p)
    mm = pm_metrics(pos * out["test"]["fwd"] - TXN * np.abs(pos), out["test"]["date_i8"])
    if abs(mm["sharpe"] - FOLD30_REF[k]) > 0.002:
        raise RuntimeError(f"30-stock fold {k} anchor failed: {mm} vs {FOLD30_REF[k]}")
    out["test"]["sc_pos"] = pos
    out["dates"] = (str(m.dates[i_tr].date()), str(m.dates[i_te - 1].date()))
    return out


# --------------------------------------------------------------------------- #
# 500 stocks
# --------------------------------------------------------------------------- #
_M500 = {}


def market500():
    if "m" not in _M500:
        import aaai_fullscale as af  # noqa: F401  (module-level dirs already exist)
        cfg = load_config("configs/aaai_fullscale_clean.yaml")
        cfg["data"]["upload_dir"] = "data_cleanfull"
        cfg["agent"]["provider"] = "frozen"
        cfg["agent"]["cache_path"] = NOCACHE   # the released frozen table covers every payload
        set_seed(cfg["seed"])
        m = load_market(cfg)
        ag = PropagationAgent(cfg)
        sc_tab, dir_sup = af.build_llm_tables(ag, cfg)
        _M500.update(cfg=cfg, m=m, ag=ag, sc_tab=sc_tab, dir_sup=dir_sup, af=af)
    return _M500


def _events_index(m, kg, hold=HOLD):
    """Recompute, in af.build_stream's exact order, the source and event id of
    every stream row, plus the activated set of each event (for placebos)."""
    dates = m.dates
    dpos = {d: i for i, d in enumerate(dates)}
    tick = {t: i for i, t in enumerate(m.tickers)}
    src, ev, tg = [], [], []
    e = 0
    for _, row in m.events.iterrows():
        t0 = dpos.get(row["date"])
        if t0 is None or t0 + hold + 1 >= len(dates):
            continue
        sub = kg.activate(row["ticker"], row["sign"] * row["magnitude"])
        tl = [tick[t] for t, info in sub.items() if info["hop"] != 0]
        if not tl:
            continue
        src.append(np.full(len(tl), tick[row["ticker"]], dtype=np.int64))
        ev.append(np.full(len(tl), e, dtype=np.int64))
        tg.append(np.asarray(tl, dtype=np.int64))
        e += 1
    return np.concatenate(src), np.concatenate(ev), np.concatenate(tg)


def _table500(S, obs, bucket, src, ev):
    D = dict(t0=S["t0"].astype(np.int64), date_i8=S["date_i8"].astype(np.int64),
             src=src, tgt=S["tgt"].astype(np.int64), etype=S["etype"].astype(np.int64),
             rel=S["rel"].astype(np.int64), hop=S["hop"].astype(np.int64),
             pot=S["pot"].astype(np.float64), fwd=S["fwd"].astype(np.float64),
             sc=obs[:, 4].astype(np.float64), g=obs[:, 0].astype(np.float64),
             rec=obs[:, 5].astype(np.float64), bucket=bucket.astype(np.int64), ev=ev,
             year=S["year"].astype(np.int64))
    D["kappa"] = np.abs(D["sc"])
    D["d"] = np.sign(D["sc"])
    return D


def _load_stream(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _with_index(tag, m, kg, S):
    cpath = os.path.join(CACHED, f"evidx_{tag}.npz")
    if os.path.exists(cpath):
        z = np.load(cpath)
        src, ev = z["src"], z["ev"]
    else:
        src, ev, tg = _events_index(m, kg)
        if len(tg) != len(S["tgt"]) or not np.array_equal(tg, S["tgt"].astype(np.int64)):
            raise RuntimeError(f"{tag}: event index reconstruction does not match the stream")
        np.savez_compressed(cpath, src=src, ev=ev)
    return src, ev


def load500_main():
    M = market500()
    cfg, m, af = M["cfg"], M["m"], M["af"]
    edges = [e for e in _load_edges("data_cleanfull/supply_chain_pretest.csv")
             if e[0] in m.tickers and e[1] in m.tickers]
    mP = dataclasses.replace(m, edges=edges)
    kg = SupplyChainKG(mP, cfg)
    S = _load_stream("outputs/aaai_fullscale_pretest/streams/stream_pretest.npz")
    obs, bucket = af.build_obs(S, mP, kg, cfg, M["sc_tab"])
    src, ev = _with_index("pretest", mP, kg, S)
    D = _table500(S, obs, bucket, src, ev)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    out = dict(cfg=cfg, m=mP, kg=kg, sp=sp, P=m.prices.values.astype(np.float64),
               lo=sp.test[0], hi=sp.test[1])
    for name, (a, b) in (("train", sp.train), ("valid", sp.valid), ("test", sp.test)):
        out[name] = subset(D, (D["t0"] >= a) & (D["t0"] < b))
    p = fit_fusion(out["train"])
    out["params"] = p
    pos = scearl_pos(out["test"], p)
    mm = pm_metrics(pos * out["test"]["fwd"] - TXN * np.abs(pos), out["test"]["date_i8"])
    if abs(mm["sharpe"] - 0.98436) > 0.001 or mm["n_traded"] != 25578:
        raise RuntimeError(f"500-stock main anchor failed: {mm}")
    out["test"]["sc_pos"] = pos
    return out


def load500_fold(Y):
    M = market500()
    cfg, m, af = M["cfg"], M["m"], M["af"]
    edges = [e for e in _load_edges(f"data_cleanfull/supply_chain_fold{Y}.csv")
             if e[0] in m.tickers and e[1] in m.tickers]
    evs = m.events[m.events["date"] < pd.Timestamp(f"{Y + 1}-01-01")].reset_index(drop=True)
    mY = dataclasses.replace(m, edges=edges, events=evs)
    kg = SupplyChainKG(mY, cfg)
    S = _load_stream(f"outputs/aaai_fullscale_clean/streams/stream_fold{Y}.npz")
    obs, bucket = af.build_obs(S, mY, kg, cfg, M["sc_tab"])
    src, ev = _with_index(f"fold{Y}", mY, kg, S)
    D = _table500(S, obs, bucket, src, ev)
    years = m.dates.year.values
    i_start = int(np.searchsorted(years, Y))
    i_end = int(np.searchsorted(years, Y + 1))
    out = dict(cfg=cfg, m=mY, kg=kg, P=m.prices.values.astype(np.float64), lo=i_start, hi=i_end)
    out["train"] = subset(D, D["t0"] < i_start)
    out["test"] = subset(D, D["year"] == Y)
    p = fit_fusion(out["train"])
    out["params"] = p
    pos = scearl_pos(out["test"], p)
    mm = pm_metrics(pos * out["test"]["fwd"] - TXN * np.abs(pos), out["test"]["date_i8"])
    ref = json.load(open(reported("outputs/aaai_fullscale_clean/walkforward.json")))["folds"][str(Y)]["SC-EARL"]
    if abs(mm["sharpe"] - ref["sharpe"]) > 0.001 or mm["n_traded"] != ref["n_traded"]:
        raise RuntimeError(f"500-stock fold {Y} anchor failed: {mm} vs {ref}")
    out["test"]["sc_pos"] = pos
    return out


def save(obj, name):
    path = os.path.join(OUTD, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
    return path
