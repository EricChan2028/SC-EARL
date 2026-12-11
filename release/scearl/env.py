"""Event-driven multi-step trading environment.

Decision points are *events* (sparse), not every bar -- this is what makes the
problem low-dimensional and CPU-friendly. When an event fires at a source firm,
the KG activates a k-hop subgraph; for each activated *target* the agent forms a
propagation hypothesis. The RL policy then decides, per target, whether to take a
long / flat / short position to be held for ``hold_days``.

State (per target candidate):
    [ graph_potential, hop_norm, in_deg_norm, out_deg_norm,
      llm_signed_conf, recent_ret_5d, recent_vol_5d, event_onehot... ]

Action: discrete {0: flat, 1: long, 2: short}.

Reward for a realized decision:
    r = position * forward_return - txn_cost * |position_change|
        + lambda_path * path_consistency_bonus
where path_consistency_bonus rewards the agent ONLY when its position direction
agrees with the graph propagation direction AND the realized forward return
confirms it -- mitigating reward sparsity/noise in financial RL.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .agent import PropagationAgent
from .data import MarketData
from .kg import SupplyChainKG


@dataclass
class Decision:
    date: pd.Timestamp
    source: str
    target: str
    etype: str
    hop: int
    graph_potential: float
    llm_signed_conf: float
    action: int               # 0 flat,1 long,2 short
    forward_return: float
    reward: float


ACTION_TO_POS = {0: 0.0, 1: 1.0, 2: -1.0}


class EventTradingEnv:
    def __init__(
        self,
        market: MarketData,
        kg: SupplyChainKG,
        agent: PropagationAgent,
        cfg: dict,
        span: tuple,
        hold_days: int = 3,
        use_llm: bool = True,
    ):
        self.m = market
        self.kg = kg
        self.agent = agent
        self.cfg = cfg
        self.lo, self.hi = span
        self.hold = hold_days
        self.use_llm = use_llm
        self.txn = cfg["rl"]["txn_cost"]
        self.lam = cfg["rl"]["lambda_path"]
        self.etypes = cfg["events"]["types"]
        self._build_decision_stream()
        self.n = len(self.stream)
        self.ptr = 0
        self.obs_dim = self._obs_dim()

    # ----------------------------------------------------------------- #
    def _build_decision_stream(self):
        """Materialize the ordered list of (event, target) decision points."""
        dates = self.m.dates
        win_dates = set(dates[self.lo:self.hi])
        ev = self.m.events
        ev = ev[ev["date"].isin(win_dates)] if not ev.empty else ev
        rets = self.m.returns
        date_pos = {d: i for i, d in enumerate(dates)}
        rng = np.random.default_rng(self.cfg["seed"] + self.lo)
        gp_noise = float(self.cfg["kg"].get("potential_obs_noise", 0.04))
        stream = []
        for _, row in ev.iterrows():
            d = row["date"]
            t0 = date_pos[d]
            if t0 + self.hold + 1 >= len(dates):
                continue
            own_shock = row["sign"] * row["magnitude"]
            sub = self.kg.activate(row["ticker"], own_shock)
            for tgt, info in sub.items():
                if info["hop"] == 0:
                    continue  # skip the source itself; trade the propagation
                fwd = float(
                    self.m.prices[tgt].iloc[t0 + self.hold] / self.m.prices[tgt].iloc[t0] - 1.0
                )
                # recent context
                r5 = float(rets[tgt].iloc[max(0, t0 - 5):t0].mean())
                v5 = float(rets[tgt].iloc[max(0, t0 - 5):t0].std(ddof=0))
                gp_obs = info["potential"] + float(rng.normal(0.0, gp_noise))
                item = dict(
                    date=d, source=row["ticker"], target=tgt, etype=row["etype"],
                    hop=info["hop"], graph_potential=info["potential"],
                    graph_potential_obs=gp_obs, relation=info.get("relation", "supplies_to"),
                    fwd=fwd, r5=r5 if np.isfinite(r5) else 0.0,
                    v5=v5 if np.isfinite(v5) else 0.0,
                )
                for extra in ["company_name", "industry", "announcement_title",
                              "announcement_summary", "announcement_text", "source_url",
                              "text_match_lag", "match_strategy"]:
                    if extra in row.index:
                        val = row[extra]
                        item[extra] = "" if pd.isna(val) else str(val)
                stream.append(item)
        self.stream = stream

    def _obs_dim(self) -> int:
        return 7 + len(self.etypes)

    def _featurize(self, item) -> np.ndarray:
        nf = self.kg.node_features(item["target"])
        if self.use_llm:
            hyp = self.agent.reason(
                item["etype"], item["source"], item["target"], item["hop"],
                relation_path=f"{item['source']}->{item['target']}",
                graph_potential=item["graph_potential"],
                relation=item.get("relation", "supplies_to"),
                company_name=item.get("company_name", ""),
                industry=item.get("industry", ""),
                announcement_title=item.get("announcement_title", ""),
                announcement_summary=item.get("announcement_summary", ""),
                announcement_text=item.get("announcement_text", ""),
                match_strategy=item.get("match_strategy", ""),
            )
            llm_sc = hyp.signed_conf()
        else:
            llm_sc = 0.0
        onehot = [1.0 if item["etype"] == e else 0.0 for e in self.etypes]
        # observed graph potential is a noisy view of the latent propagation
        # (edge weights are estimated, not known), so the graph signal alone is
        # imperfect -- fusing it with the LLM belief is what the policy learns.
        gp_obs = item.get("graph_potential_obs", item["graph_potential"])
        feat = [
            np.tanh(gp_obs * 5.0),
            item["hop"] / max(1, self.kg.max_hops),
            np.tanh(nf["in_deg"] / 10.0),
            np.tanh(nf["out_deg"] / 10.0),
            llm_sc,
            np.tanh(item["r5"] * 20.0),
            np.tanh(item["v5"] * 20.0),
        ] + onehot
        return np.asarray(feat, dtype=np.float32)

    # ----------------------------------------------------------------- #
    def reset(self):
        self.ptr = 0
        return self._featurize(self.stream[self.ptr])

    def step(self, action: int):
        item = self.stream[self.ptr]
        pos = ACTION_TO_POS[action]
        fwd = item["fwd"]
        cost = self.txn * abs(pos)
        pnl = pos * fwd - cost          # NET PnL (transaction cost applied)
        gp_obs = item.get("graph_potential_obs", item["graph_potential"])
        graph_dir = 1 if gp_obs > 0 else (-1 if gp_obs < 0 else 0)
        # path-consistency credit: position agrees with graph AND realized move
        consistent = (np.sign(pos) == graph_dir) and (np.sign(pos) == np.sign(fwd)) and pos != 0
        bonus = self.lam * abs(fwd) if consistent else 0.0
        reward = pnl + bonus            # pnl already net of cost

        dec = Decision(
            date=item["date"], source=item["source"], target=item["target"],
            etype=item["etype"], hop=item["hop"], graph_potential=item["graph_potential"],
            llm_signed_conf=self._last_llm_sc(item), action=action,
            forward_return=fwd, reward=reward,
        )
        self.ptr += 1
        done = self.ptr >= self.n
        next_obs = None if done else self._featurize(self.stream[self.ptr])
        return next_obs, reward, done, {"decision": dec, "pnl": pnl, "cost": cost}

    def _last_llm_sc(self, item) -> float:
        if not self.use_llm:
            return 0.0
        hyp = self.agent.reason(
            item["etype"], item["source"], item["target"], item["hop"],
            relation_path=f"{item['source']}->{item['target']}",
            graph_potential=item["graph_potential"],
            relation=item.get("relation", "supplies_to"),
            company_name=item.get("company_name", ""),
            industry=item.get("industry", ""),
            announcement_title=item.get("announcement_title", ""),
            announcement_summary=item.get("announcement_summary", ""),
            announcement_text=item.get("announcement_text", ""),
            match_strategy=item.get("match_strategy", ""),
        )
        return hyp.signed_conf()

    def all_obs(self) -> np.ndarray:
        return np.stack([self._featurize(it) for it in self.stream]) if self.stream else np.zeros((0, self.obs_dim), dtype=np.float32)
