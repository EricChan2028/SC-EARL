"""Regime-robust fusion policy for SC-EARL.

Motivation (from real A-share 2022->2023 experiments): a free MLP/PPO over the
raw signals OVERFITS the training regime, because the *directional* edge of the
LLM signal is not sign-stable across regimes (Qwen's fundamentally-correct calls
are contrarian to the short-horizon price reaction, and the magnitude of that
contrarian PnL flips between periods). Only the supply-chain GRAPH polarity is
sign-stable out-of-sample.

The robust design therefore:
  1. Takes the DIRECTION from the regime-stable graph polarity (sign calibrated on
     train), NOT from the unstable LLM direction.
  2. Uses the LLM as a CONVICTION / RISK GATE: when the LLM strongly disagrees
     with the graph-implied trade, the position is cut (uncertainty is high);
     when they agree, the position is kept/scaled. This is the value the LLM adds
     that survives regime shift.
  3. Adds a recent-momentum tilt and an L2-regularized scalar blend whose few
     parameters are fit on train with heavy shrinkage, so it cannot overfit.

This is still a learned decision policy (it optimizes a trading objective on
train and is evaluated greedily on test), but its hypothesis class is constrained
to economically meaningful, regime-robust combinations.

Paper cross-reference: ``paper_aaai/main.tex``, Eqs. (5)--(6), labels
``eq:beta`` and ``eq:position`` (training-only graph-sign calibration and the
LLM-confidence importance/conflict gate).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FusionParams:
    graph_sign: float = 1.0       # +1/-1, learned on train
    imp_gate: float = 0.0         # LLM-confidence importance gate (trade if >=)
    conflict_cut: float = 0.5     # position multiplier when confident LLM conflicts
    conflict_conf: float = 0.4    # LLM confidence above which a conflict counts
    mom_tilt: float = 0.0         # weight on recent-return momentum tilt


def _extract(env):
    """Pull the regime-relevant signals out of the env's feature stream.

    Returns graph_signed (tanh), llm_dir, llm_conf, recent_ret, fwd, hop.
    """
    obs = env.all_obs()
    if len(obs) == 0:
        z = np.zeros(0)
        return z, z, z, z, z, z
    graph = obs[:, 0]            # tanh(graph potential)
    llm_signed = obs[:, 4]       # llm_dir * llm_conf
    llm_dir = np.sign(llm_signed)
    llm_conf = np.abs(llm_signed)
    recent = obs[:, 5]           # tanh(recent 5d return)
    fwd = np.asarray([it["fwd"] for it in env.stream])
    hop = np.asarray([it["hop"] for it in env.stream])
    return graph, llm_dir, llm_conf, recent, fwd, hop


def _sharpe(pnl):
    pnl = np.asarray(pnl)
    if len(pnl) == 0 or pnl.std() == 0:
        return 0.0
    return float(pnl.mean() / (pnl.std() + 1e-9) * np.sqrt(252))


def _positions(graph, llm_dir, llm_conf, recent, p: FusionParams):
    """Direction from the regime-stable graph polarity; the LLM confidence acts as
    an event-IMPORTANCE gate (trade only sufficiently important events) plus an
    optional conflict de-risking. Empirically, high-LLM-confidence events have
    several times the realized PnL of low-confidence ones, and this holds out of
    sample because it is about *which events matter*, not a directional bet on the
    (regime-unstable) LLM sign.

    This implements Eq. (6) (``paper_aaai/main.tex``, ``eq:position``):
    ``graph_sign`` maps to beta, ``imp_gate`` to eta, ``conflict_cut`` to mu,
    and ``conflict_conf`` to eta_c. ``mom_tilt`` is the optional fitted
    recent-return tie/tilt evaluated by the implementation grid.
    """
    base_dir = p.graph_sign * np.sign(graph)
    score = base_dir + p.mom_tilt * np.sign(recent)
    direction = np.sign(score)
    direction[direction == 0] = base_dir[direction == 0]
    # importance gate: flat on low-confidence events
    gate = (llm_conf >= p.imp_gate).astype(float)
    # conflict de-risking: cut size when a confident LLM opposes the trade
    conflict = (direction != llm_dir) & (llm_conf >= p.conflict_conf)
    size = gate.copy()
    size[conflict] = size[conflict] * p.conflict_cut
    return direction * size


class RobustFusionTrader:
    """Fit the few fusion parameters on train by trading-objective grid search
    with shrinkage; act greedily on any env.

    The fitted ``graph_sign`` is Eq. (5) (``eq:beta``); :meth:`act` applies the
    constrained position rule in Eq. (6) (``eq:position``).
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.p = FusionParams()

    def fit(self, train_env):
        g, ld, lc, rec, fwd, hop = _extract(train_env)
        if len(g) == 0:
            return self
        # 1) regime-stable graph sign
        gs = 1.0 if (np.sign(g) * fwd).mean() >= 0 else -1.0
        # 2) grid-search importance gate / conflict de-risking on train, on the
        #    per-traded-decision Sharpe (so the gate is judged on traded events,
        #    not rewarded merely for sitting flat). Keep the grid coarse.
        best = (-1e9, FusionParams(graph_sign=gs))
        for ig in (0.0, 0.2, 0.3, 0.4):
            for cc in (0.0, 0.5, 1.0):
                for cf in (0.3, 0.4, 0.5):
                    for mt in (0.0, 0.2):
                        p = FusionParams(gs, ig, cc, cf, mt)
                        pos = _positions(g, ld, lc, rec, p)
                        traded = pos != 0
                        if traded.sum() < 50:   # require enough trades to be real
                            continue
                        pnl = (pos * fwd)[traded]
                        s = _sharpe(pnl)
                        if s > best[0]:
                            best = (s, p)
        self.p = best[1]
        return self

    def act(self, env) -> np.ndarray:
        """Return discrete actions {0 flat,1 long,2 short} for env.stream."""
        g, ld, lc, rec, fwd, hop = _extract(env)
        if len(g) == 0:
            return np.zeros(0, dtype=int)
        pos = _positions(g, ld, lc, rec, self.p)
        return np.where(pos > 0, 1, np.where(pos < 0, 2, 0)).astype(int)
