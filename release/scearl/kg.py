"""Supply-chain knowledge graph + event-triggered k-hop subgraph activation.

Core idea (the method contribution that keeps the RL state low-dimensional and
GPU-free): instead of feeding the whole graph to the policy, an event at node
``s`` *activates* only the k-hop subgraph reachable from ``s``. Each reached node
receives a signed, hop-decayed *propagation potential*

    phi_h(v) = sum over paths s->...->v of  prod(rel_polarity * w) * gamma^len

which is computed by a damped BFS. These potentials are the structural features
the LLM agent and the RL policy consume.

Paper cross-reference: ``paper_aaai/main.tex``, Eq. (2), label
``eq:potential`` (event-triggered propagation potential and thresholded
activation set).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import networkx as nx

from .data import MarketData


class SupplyChainKG:
    def __init__(self, market: MarketData, cfg: dict):
        self.cfg = cfg
        self.relations = cfg["kg"]["relations"]
        self.max_hops = cfg["kg"]["max_hops"]
        self.gamma = cfg["kg"]["decay_gamma"]
        self.activation_threshold = float(cfg["kg"].get("activation_threshold", 0.0))
        self.G = nx.MultiDiGraph()
        for t in market.tickers:
            self.G.add_node(t, industry=market.industries[t])
        for src, dst, rel, w in market.edges:
            self.G.add_edge(src, dst, relation=rel, weight=float(w))
        # precompute signed adjacency: src -> [(dst, signed_weight, relation)]
        self._adj: Dict[str, List[Tuple[str, float, str]]] = defaultdict(list)
        for src, dst, data in self.G.edges(data=True):
            pol = self.relations.get(data["relation"], 0.0)
            self._adj[src].append((dst, pol * data["weight"], data["relation"]))

    # ----------------------------------------------------------------- #
    def activate(self, source: str, own_signed_shock: float) -> Dict[str, dict]:
        """Return activated subgraph as {node: {potential, hop, sign}}.

        ``own_signed_shock`` is +/- magnitude of the triggering event at source.
        This is the implementation entry point for Eq. (2)
        (``paper_aaai/main.tex``, ``eq:potential``).
        """
        result: Dict[str, dict] = {
            source: {"potential": own_signed_shock, "hop": 0, "sign": _sgn(own_signed_shock),
                     "relation": "self"}
        }
        frontier = {source: own_signed_shock}
        visited = {source}
        first_rel: Dict[str, str] = {}
        for hop in range(1, self.max_hops + 1):
            nxt: Dict[str, float] = defaultdict(float)
            for node, val in frontier.items():
                for dst, signed_w, rel in self._adj.get(node, []):
                    if dst in visited:
                        continue
                    nxt[dst] += val * signed_w * (self.gamma ** hop)
                    first_rel.setdefault(dst, rel)
            if not nxt:
                break
            for dst, val in nxt.items():
                visited.add(dst)
                # only keep targets whose propagated potential is materially
                # large; weak, far-hop nodes carry no tradable signal and would
                # only add label noise to the decision stream.
                if abs(val) >= self.activation_threshold:
                    result[dst] = {"potential": float(val), "hop": hop, "sign": _sgn(val),
                                   "relation": first_rel.get(dst, "supplies_to")}
            frontier = {k: v for k, v in nxt.items() if abs(v) >= self.activation_threshold * 0.5}
        return result

    def node_features(self, node: str) -> dict:
        """Static structural features used as part of the RL state."""
        return {
            "in_deg": self.G.in_degree(node),
            "out_deg": self.G.out_degree(node),
            "industry": self.G.nodes[node].get("industry", "NA"),
        }

    def stats(self) -> dict:
        return {
            "n_nodes": self.G.number_of_nodes(),
            "n_edges": self.G.number_of_edges(),
            "relations": {
                r: sum(1 for *_, d in self.G.edges(data=True) if d["relation"] == r)
                for r in self.relations
            },
        }


def _sgn(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)
