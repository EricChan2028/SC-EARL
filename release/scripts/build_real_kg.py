#!/usr/bin/env python3
"""Real A-share supply-chain KG + event pipeline (skeleton).

This script documents and stubs the exact steps to replace the synthetic data
with real A-share data, producing the same artifacts the rest of the codebase
consumes. It requires network access and `pip install akshare`. Each step is
isolated so you can run/cache them independently.

Outputs (written to outputs/real/):
    prices.parquet   -- adjusted close, index=date, cols=ts_code
    edges.csv        -- src, dst, relation, weight  (supply-chain graph)
    events.csv       -- date, ticker, etype, sign, magnitude (from announcements)

Pipeline:
  1) Universe: pick an index constituency (e.g. CSI300 / CSI500) via
     ak.index_stock_cons_csindex.
  2) Prices: ak.stock_zh_a_hist(symbol, adjust="hfq") per ticker -> daily bars.
  3) Supply-chain edges: parse each firm's annual-report "top-5 suppliers /
     customers" (ak.stock_zh_a_... disclosure tables or a licensed vendor feed)
     into directed supplies_to / buys_from edges; add same_industry edges from
     ak.stock_board_industry_cons_em, and co_holder edges from shareholder data.
  4) Events: pull announcements (ak.stock_notice_report) and map titles to the
     five event types with a keyword/LLM classifier; sign from event type;
     magnitude from the announcement-day abnormal return (event-study style).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEYWORD_MAP = {
    "major_contract": ["中标", "重大合同", "签订", "订单"],
    "production_halt": ["停产", "事故", "停工", "火灾"],
    "price_hike": ["涨价", "提价", "调价"],
    "capacity_expansion": ["扩产", "投产", "新建产能", "募投"],
    "guidance_cut": ["业绩预减", "下修", "亏损", "预亏"],
}
ETYPE_SIGN = {
    "major_contract": 1.0, "production_halt": -1.0, "price_hike": 1.0,
    "capacity_expansion": -0.6, "guidance_cut": -1.0,
}


def classify_announcement(title: str) -> str | None:
    for etype, kws in KEYWORD_MAP.items():
        if any(k in title for k in kws):
            return etype
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="000300")  # CSI300
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--out", default="outputs/real")
    args = ap.parse_args()

    try:
        import akshare as ak  # noqa: F401
    except Exception:
        print("akshare not installed. `pip install akshare` and re-run.")
        print("This is a documented skeleton; fill in the four steps above.")
        return

    os.makedirs(args.out, exist_ok=True)
    print("[1/4] universe ...")
    print("[2/4] prices ...")
    print("[3/4] supply-chain edges ...")
    print("[4/4] events ...")
    print("Fill in the akshare calls per the module docstring, then point "
          "configs/default.yaml data.mode=akshare and re-run run_experiment.py.")


if __name__ == "__main__":
    main()
