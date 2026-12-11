"""Deterministic offline smoke test for the anonymous AAAI-27 package.

This test exercises the released 30-stock point-in-time pipeline end to end:
data loading, graph activation, frozen reasoner lookup, train-only fusion fit,
test actions, transaction costs, and reported metrics. It never initializes a
network client and fails closed if a frozen reasoner entry is missing.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from run_experiment import evaluate_actions  # noqa: E402
from scearl.agent import PropagationAgent  # noqa: E402
from scearl.backtest import perf_metrics  # noqa: E402
from scearl.data import load_market  # noqa: E402
from scearl.env import EventTradingEnv  # noqa: E402
from scearl.fusion_policy import RobustFusionTrader  # noqa: E402
from scearl.kg import SupplyChainKG  # noqa: E402
from scearl.utils import load_config, set_seed, time_splits  # noqa: E402


CONFIG = "configs/uploaded_clean30_pretest.yaml"
EXPECTED = {
    "sharpe": 1.4364,
    "n_traded": 472,
    "hit_rate": 0.5148,
}


def main() -> None:
    cfg = load_config(CONFIG)
    if cfg["agent"]["provider"] != "frozen":
        raise RuntimeError("release config must use the offline frozen provider")

    set_seed(cfg["seed"])
    market = load_market(cfg)
    graph = SupplyChainKG(market, cfg)
    agent = PropagationAgent(cfg)
    split = time_splits(
        market.dates,
        cfg["data"]["train_ratio"],
        cfg["data"]["valid_ratio"],
    )
    train = EventTradingEnv(market, graph, agent, cfg, split.train, 3, True)
    test = EventTradingEnv(market, graph, agent, cfg, split.test, 3, True)

    trader = RobustFusionTrader(cfg).fit(train)
    actions = trader.act(test)
    pnl, decisions = evaluate_actions(test, actions)
    metrics = perf_metrics(pnl, decisions=decisions, hold_days=3)

    got = {
        "sharpe": round(float(metrics["sharpe"]), 6),
        "n_traded": int(metrics["n_traded"]),
        "hit_rate": round(float(metrics["hit_rate"]), 6),
        "frozen_entries": len(agent._cache),
        "provider": agent.provider,
    }
    ok = (
        abs(got["sharpe"] - EXPECTED["sharpe"]) < 0.02
        and got["n_traded"] == EXPECTED["n_traded"]
        and abs(got["hit_rate"] - EXPECTED["hit_rate"]) < 0.005
        and got["frozen_entries"] >= 4001
    )
    result = {"ok": ok, "expected": EXPECTED, "got": got}

    out = REPO / "outputs" / "release_smoke_test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    if not ok:
        raise RuntimeError("release smoke-test anchor failed")


if __name__ == "__main__":
    main()
