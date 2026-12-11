"""MDGNN-style relational GNN baseline (cf. Qian et al., AAAI 2024).

A strong supervised baseline that uses the supply-chain graph the way prior work
does: a multi-relational graph encoder produces node embeddings from recent price
features, and a head predicts the next-window movement *direction*. Unlike
SC-EARL it has (i) NO event-triggered subgraph activation -- it encodes the whole
static graph, (ii) NO LLM propagation reasoning, and (iii) NO RL credit
assignment -- it is trained with supervised cross-entropy. Comparing against it
isolates the value of those three contributions.

Implementation: a lightweight relational graph convolution (one weight matrix per
relation type, RGCN-style) over a sparse adjacency, runs on CPU. Node input
features are rolling return statistics; the model is trained to classify the sign
of each stock's forward return on the event-decision dates so it is evaluated on
the *identical* decision stream and metrics as SC-EARL.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RGCNLayer(nn.Module):
    """Relational graph conv: separate linear per relation + self loop."""

    def __init__(self, in_dim: int, out_dim: int, n_rel: int):
        super().__init__()
        self.self_w = nn.Linear(in_dim, out_dim)
        self.rel_w = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(n_rel)])

    def forward(self, x, adj_list):
        out = self.self_w(x)
        for r, A in enumerate(adj_list):
            # A: sparse (n x n) row-normalized adjacency for relation r
            out = out + torch.sparse.mm(A, self.rel_w[r](x))
        return F.relu(out)


class MDGNNBaseline(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_rel: int, n_classes: int = 3):
        super().__init__()
        self.g1 = RGCNLayer(in_dim, hidden, n_rel)
        self.g2 = RGCNLayer(hidden, hidden, n_rel)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x, adj_list):
        h = self.g1(x, adj_list)
        h = self.g2(h, adj_list)
        return self.head(h)


def build_relation_adjacencies(market, relations: List[str]):
    """One row-normalized sparse adjacency per relation type."""
    tickers = market.tickers
    idx = {t: i for i, t in enumerate(tickers)}
    n = len(tickers)
    rel_idx = {r: k for k, r in enumerate(relations)}
    buckets: Dict[int, List[tuple]] = {k: [] for k in range(len(relations))}
    for src, dst, rel, w in market.edges:
        if rel in rel_idx and src in idx and dst in idx:
            buckets[rel_idx[rel]].append((idx[dst], idx[src], float(w)))  # dst<-src
    adj_list = []
    for k in range(len(relations)):
        if not buckets[k]:
            adj_list.append(torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long),
                                                    torch.zeros(0), (n, n)).coalesce())
            continue
        rows, cols, vals = zip(*buckets[k])
        i = torch.tensor([rows, cols], dtype=torch.long)
        v = torch.tensor(vals, dtype=torch.float32)
        A = torch.sparse_coo_tensor(i, v, (n, n)).coalesce()
        # row-normalize
        deg = torch.sparse.sum(A, dim=1).to_dense() + 1e-9
        A = torch.sparse_coo_tensor(A.indices(), A.values() / deg[A.indices()[0]], (n, n)).coalesce()
        adj_list.append(A)
    return adj_list


def node_features_on(market, date_pos: int, lookback: int = 10) -> np.ndarray:
    """Per-node rolling return features as of a date index."""
    rets = market.returns
    lo = max(0, date_pos - lookback)
    win = rets.iloc[lo:date_pos]
    if len(win) == 0:
        win = rets.iloc[:1]
    feats = np.stack([
        win.mean(axis=0).values,
        win.std(axis=0).values,
        win.iloc[-1].values if len(win) else np.zeros(market.n_stocks),
        (win > 0).mean(axis=0).values,
    ], axis=1)
    return np.nan_to_num(feats, nan=0.0).astype(np.float32)


def train_eval_mdgnn(market, train_env, test_env, cfg):
    """Train the GNN to predict forward-return sign on TRAIN decision dates, then
    derive actions on TEST decisions (long if pred up, short if down)."""
    relations = list(cfg["kg"]["relations"].keys())
    adj_list = build_relation_adjacencies(market, relations)
    idx = {t: i for i, t in enumerate(market.tickers)}
    date_pos = {d: i for i, d in enumerate(market.dates)}

    model = MDGNNBaseline(in_dim=4, hidden=cfg["rl"]["hidden_dim"],
                          n_rel=len(relations), n_classes=3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # build supervised samples from the train decision stream
    def samples(env):
        X_dates, node_ids, labels = [], [], []
        for it in env.stream:
            t0 = date_pos[it["date"]]
            X_dates.append(t0)
            node_ids.append(idx[it["target"]])
            fwd = it["fwd"]
            labels.append(1 if fwd > 0 else (2 if fwd < 0 else 0))
        return X_dates, node_ids, labels

    tr_dates, tr_nodes, tr_labels = samples(train_env)
    # cache node-feature matrices per unique date to amortize
    uniq = sorted(set(tr_dates))
    feat_cache = {d: torch.tensor(node_features_on(market, d)) for d in uniq}
    tr_nodes_t = torch.tensor(tr_nodes)
    tr_labels_t = torch.tensor(tr_labels)

    rng = np.random.default_rng(cfg["seed"])
    for epoch in range(15):
        perm = rng.permutation(len(tr_dates))
        # group by date for batched graph forward
        # (simple: iterate unique dates, gather samples on that date)
        total_loss = 0.0
        for d in uniq:
            sel = [i for i in perm if tr_dates[i] == d]
            if not sel:
                continue
            logits = model(feat_cache[d], adj_list)         # (n, 3)
            nid = tr_nodes_t[sel]
            lab = tr_labels_t[sel]
            loss = F.cross_entropy(logits[nid], lab)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += float(loss.item())

    # evaluate: produce actions on the TEST stream
    model.eval()
    actions = []
    with torch.no_grad():
        te_feat_cache = {}
        for it in test_env.stream:
            t0 = date_pos[it["date"]]
            if t0 not in te_feat_cache:
                te_feat_cache[t0] = torch.tensor(node_features_on(market, t0))
            logits = model(te_feat_cache[t0], adj_list)
            pred = int(torch.argmax(logits[idx[it["target"]]]).item())
            actions.append(pred)
    return np.asarray(actions)


# --------------------------------------------------------------------------- #
# Event-localized MDGNN (reviewer-requested fair baseline): the encoder receives
# event context as extra node features -- the signed propagation potential of the
# activating event on each node and a one-hot of the event type -- so the GNN
# operates on the *activated* event neighbourhood rather than a static full graph.
# --------------------------------------------------------------------------- #
def train_eval_mdgnn_localized(market, train_env, test_env, cfg, kg):
    relations = list(cfg["kg"]["relations"].keys())
    adj_list = build_relation_adjacencies(market, relations)
    idx = {t: i for i, t in enumerate(market.tickers)}
    date_pos = {d: i for i, d in enumerate(market.dates)}
    etypes = cfg["events"]["types"]
    n = market.n_stocks
    base_dim = 4
    ev_dim = 1 + len(etypes)          # signed potential + event-type one-hot
    in_dim = base_dim + ev_dim

    model = MDGNNBaseline(in_dim=in_dim, hidden=cfg["rl"]["hidden_dim"],
                          n_rel=len(relations), n_classes=3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def decision_graphfeat(it):
        """Per-decision node-feature matrix: base price features at the event day
        plus the activating event's signed potential broadcast over the activated
        subgraph and the event-type one-hot (event-localized context)."""
        t0 = date_pos[it["date"]]
        base = node_features_on(market, t0)                 # (n, 4)
        ev = np.zeros((n, ev_dim), dtype=np.float32)
        # reconstruct the activated subgraph for this event
        sub = kg.activate(it["source"], it["graph_potential"] if "graph_potential" in it else 0.0)
        oh = [1.0 if it["etype"] == e else 0.0 for e in etypes]
        for node, info in sub.items():
            if node in idx:
                ev[idx[node], 0] = np.tanh(info["potential"] * 5.0)
                ev[idx[node], 1:] = oh
        return np.concatenate([base, ev], axis=1).astype(np.float32)

    def build(env):
        feats, nids, labs = [], [], []
        for it in env.stream:
            feats.append(decision_graphfeat(it))
            nids.append(idx[it["target"]])
            labs.append(1 if it["fwd"] > 0 else (2 if it["fwd"] < 0 else 0))
        return feats, nids, labs

    tr_f, tr_n, tr_l = build(train_env)
    rng = np.random.default_rng(cfg["seed"])
    tr_n_t = torch.tensor(tr_n); tr_l_t = torch.tensor(tr_l)
    for _ in range(15):
        perm = rng.permutation(len(tr_f))
        for i in perm:
            logits = model(torch.tensor(tr_f[i]), adj_list)
            loss = F.cross_entropy(logits[tr_n_t[i]].unsqueeze(0), tr_l_t[i].unsqueeze(0))
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval(); actions = []
    with torch.no_grad():
        for it in test_env.stream:
            f = decision_graphfeat(it)
            logits = model(torch.tensor(f), adj_list)
            actions.append(int(torch.argmax(logits[idx[it["target"]]]).item()))
    return np.asarray(actions)
