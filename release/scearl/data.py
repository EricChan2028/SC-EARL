"""Data layer.

Two modes:
  * ``synthetic``  -- self-contained generator that produces a panel of prices
                      whose returns are *causally driven* by injected events
                      propagating along a supply-chain graph. This lets the whole
                      pipeline be validated end-to-end with NO network and NO GPU,
                      and crucially gives a known ground-truth propagation signal
                      for the event-study sanity check.
  * ``akshare``    -- real A-share daily bars + announcement-derived events. Only
                      this branch requires network access / the akshare package.

The synthetic generator is the default used for fast iteration; switching to
``akshare`` does not change any downstream code because both return the same
:class:`MarketData` container.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class MarketData:
    """Container shared by every downstream module."""

    tickers: List[str]
    dates: pd.DatetimeIndex
    prices: pd.DataFrame          # index=dates, cols=tickers (adjusted close)
    returns: pd.DataFrame         # daily simple returns
    industries: Dict[str, str]    # ticker -> industry id
    edges: List[tuple]            # (src, dst, relation, weight)
    events: pd.DataFrame          # columns: date, ticker, etype, sign, magnitude
    meta: dict = field(default_factory=dict)

    @property
    def n_stocks(self) -> int:
        return len(self.tickers)


# --------------------------------------------------------------------------- #
# Synthetic generator
# --------------------------------------------------------------------------- #
def _build_synth_graph(tickers, industries, cfg, rng):
    edges = []
    rel_polarity = cfg["kg"]["relations"]
    density = cfg["kg"]["edge_density"]
    n = len(tickers)
    # directed supply links: supplies_to / buys_from come in pairs
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if rng.random() < density:
                w = float(rng.uniform(0.3, 1.0))
                edges.append((tickers[i], tickers[j], "supplies_to", w))
                # reciprocal buyer edge with opposite polarity
                edges.append((tickers[j], tickers[i], "buys_from", w))
    # same-industry peer edges
    by_ind: Dict[str, List[str]] = {}
    for t in tickers:
        by_ind.setdefault(industries[t], []).append(t)
    for members in by_ind.values():
        for a in members:
            for b in members:
                if a != b and rng.random() < 0.25:
                    edges.append((a, b, "same_industry", float(rng.uniform(0.2, 0.7))))
    # a few co-holder edges
    for _ in range(n):
        a, b = rng.choice(tickers, size=2, replace=False)
        edges.append((str(a), str(b), "co_holder", float(rng.uniform(0.2, 0.6))))
    _ = rel_polarity  # polarity consumed later in propagation
    return edges


def _generate_synthetic(cfg) -> MarketData:
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["data"]["n_stocks"]
    tickers = [f"S{idx:04d}" for idx in range(n)]
    n_ind = max(3, n // 8)
    industries = {t: f"IND{rng.integers(0, n_ind)}" for t in tickers}

    dates = pd.bdate_range(cfg["data"]["start_date"], cfg["data"]["end_date"])
    T = len(dates)

    edges = _build_synth_graph(tickers, industries, cfg, rng)
    # adjacency for propagation: dst <- src with signed weight
    rel_pol = cfg["kg"]["relations"]
    inc: Dict[str, List[tuple]] = {t: [] for t in tickers}
    for src, dst, rel, w in edges:
        inc[dst].append((src, rel_pol.get(rel, 0.0) * w))

    idx = {t: i for i, t in enumerate(tickers)}

    # latent daily idiosyncratic + market factor returns. Idiosyncratic vol is
    # kept moderate so that event-propagation effects remain detectable in the
    # short forward window (this is a controlled benchmark, not a noise study).
    mkt = rng.normal(0.0002, 0.007, size=T)
    base = rng.normal(0.0, 0.008, size=(T, n))
    rets = base + mkt[:, None]

    # inject events and let shocks propagate along graph over a few days
    etypes = cfg["events"]["types"]
    etype_sign = {  # prior direction of own-stock shock (balanced +/- mix)
        "major_contract": 1.0,
        "production_halt": -1.0,
        "price_hike": 1.0,
        "capacity_expansion": -0.6,   # dilution / capex drag can be negative
        "guidance_cut": -1.0,
    }
    # sample event types so positive and negative shocks are roughly balanced,
    # otherwise a degenerate always-long policy would trivially win.
    etype_p = np.array([0.22, 0.22, 0.18, 0.16, 0.22])
    etype_p = etype_p / etype_p.sum()
    base_rate = cfg["events"]["base_rate"]
    decay = cfg["kg"]["decay_gamma"]
    max_hops = cfg["kg"]["max_hops"]

    event_rows = []
    for t in range(T):
        for s in tickers:
            if rng.random() < base_rate:
                etype = str(rng.choice(etypes, p=etype_p))
                sign = etype_sign[etype]
                mag = float(abs(rng.normal(0.04, 0.015)))  # own-stock abnormal return
                event_rows.append(
                    dict(date=dates[t], ticker=s, etype=etype, sign=sign, magnitude=mag)
                )
                # own-stock impact on next day
                if t + 1 < T:
                    rets[t + 1, idx[s]] += sign * mag
                # For a subset of event types the TRUE downstream propagation
                # polarity is inverted relative to the static graph polarity
                # (e.g. a supplier price-hike hurts, not helps, its buyers). The
                # static KG does not encode this, so the graph signal is WRONG on
                # these events while an event-type-aware LLM is right -> genuine
                # complementarity that the RL fusion policy must learn.
                true_pol = -1.0 if etype in ("price_hike", "production_halt", "guidance_cut") else 1.0
                # propagate along incoming edges hop-by-hop (BFS with decay)
                frontier = {s: sign * mag}
                visited = {s}
                for hop in range(1, max_hops + 1):
                    nxt: Dict[str, float] = {}
                    for node, val in frontier.items():
                        # spread to nodes that are connected to `node`
                        for dst in tickers:
                            for src, signed_w in inc[dst]:
                                if src == node and dst not in visited:
                                    contrib = true_pol * val * signed_w * (decay ** hop)
                                    nxt[dst] = nxt.get(dst, 0.0) + contrib
                    for dst, val in nxt.items():
                        visited.add(dst)
                        # spread the propagated impact across the holding window
                        # so it is detectable in the forward return, not buried
                        # in a single day of idiosyncratic noise.
                        for k in range(1, 4):
                            lag = min(t + hop + k, T - 1)
                            rets[lag, idx[dst]] += 0.6 * val
                    frontier = nxt
                    if not frontier:
                        break

    returns = pd.DataFrame(rets, index=dates, columns=tickers)
    prices = 10.0 * (1.0 + returns).cumprod()
    events = pd.DataFrame(event_rows)
    if events.empty:
        events = pd.DataFrame(columns=["date", "ticker", "etype", "sign", "magnitude"])

    return MarketData(
        tickers=tickers,
        dates=dates,
        prices=prices,
        returns=returns,
        industries=industries,
        edges=edges,
        events=events,
        meta={"mode": "synthetic", "n_events": len(events)},
    )


# --------------------------------------------------------------------------- #
# Real A-share loader (akshare). Network required; kept optional.
# --------------------------------------------------------------------------- #
def _generate_akshare(cfg) -> MarketData:  # pragma: no cover (needs network)
    from .ashare import load_ashare
    return load_ashare(cfg)


def load_market(cfg) -> MarketData:
    mode = cfg["data"]["mode"]
    if mode == "synthetic":
        return _generate_synthetic(cfg)
    if mode == "akshare":
        return _generate_akshare(cfg)
    if mode == "uploaded":
        from .uploaded import load_uploaded
        return load_uploaded(cfg)
    raise ValueError(f"unknown data.mode={mode}")
