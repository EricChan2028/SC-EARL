#!/usr/bin/env python3
"""Ablate the path-consistency credit weight lambda_path (a core method term).

Shows that the path-consistency reward shaping improves the learned policy over
plain PnL reward (lambda=0). Runs each setting over a few seeds.

Usage:
    python scripts/ablate_lambda.py --config configs/default.yaml --seeds 3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scearl.utils import ensure_dir, load_config, save_json
from run_multiseed import one_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    lambdas = [0.0, 0.1, 0.3, 0.5]
    table = {}
    for lam in lambdas:
        sharpes, hits = [], []
        for s in range(args.seeds):
            cfg = load_config(args.config)
            cfg["seed"] = cfg["seed"] + s
            cfg["rl"]["lambda_path"] = lam
            res = one_run(cfg, use_llm=True)
            if res is None:
                continue
            metrics, _ = res
            sharpes.append(metrics["SC-EARL"]["sharpe"])
            hits.append(metrics["SC-EARL"]["hit_rate"])
        table[f"lambda={lam}"] = {
            "sharpe_mean": float(np.mean(sharpes)), "sharpe_std": float(np.std(sharpes)),
            "hit_mean": float(np.mean(hits)), "hit_std": float(np.std(hits)),
        }
        print(f"lambda_path={lam:.2f}: Sharpe={np.mean(sharpes):.3f}+/-{np.std(sharpes):.3f}  "
              f"Hit={np.mean(hits):.3f}+/-{np.std(hits):.3f}")

    out_dir = ensure_dir(os.path.join(load_config(args.config)["experiment"]["out_dir"], "ablation_lambda"))
    save_json(table, os.path.join(out_dir, "lambda_sweep.json"))
    print(f"[done] -> {out_dir}/lambda_sweep.json")


if __name__ == "__main__":
    main()
