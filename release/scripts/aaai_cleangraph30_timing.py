#!/usr/bin/env python3
"""AAAI-27 cleangraph30 step 7a: execution-timing bracket on the CLEAN graph.

Reuses scripts/aaai_timing.py's run() VERBATIM (same-day-close vs next-day-close
entry definitions, re-fit fusion in the delayed world, day-1 concession
decomposition) -- only the config (clean train-only graph) and the private
cache/output locations change. The original-graph counterpart of this exact
procedure is outputs/aaai_timing/results_30stock.json.

Output: outputs/aaai_cleangraph30/timing_clean.json
Run from sckg_trade/ with DASHSCOPE_API_KEY exported.
"""
from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.chdir(REPO)

import aaai_timing as T
from scearl.utils import save_json

T.PRIVATE_CACHE = "outputs/cache_cleangraph30/llm_cache.json"   # never the shared cache
OUT = "outputs/aaai_cleangraph30/timing_clean.json"


def main():
    out = T.run("configs/uploaded_clean30.yaml", include_llm_only=True,
                use_fast_eval=False, cross_check_fast=True)
    out["note"] = ("CLEAN train-only directed graph (data_cleangraph30); "
                   "original-graph twin = outputs/aaai_timing/results_30stock.json")
    save_json(out, OUT)
    print(f"[done] -> {OUT}")


if __name__ == "__main__":
    main()
