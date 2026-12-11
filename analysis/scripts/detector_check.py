"""Which z-score convention reproduces the released event sets? Read-only check."""
import csv
import sys

import numpy as np

ROOT = sys.argv[1]


def load(sub):
    with open(f"{ROOT}/{sub}/prices.csv", encoding="utf8") as f:
        rows = list(csv.reader(f))
    tick = rows[0][1:]
    dates = [r[0] for r in rows[1:]]
    P = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    with open(f"{ROOT}/{sub}/events.csv", encoding="utf8") as f:
        ev = list(csv.DictReader(f))
    return tick, dates, P, ev


def zs(R, t, j, win, ddof, include_today):
    lo, hi = (t - win + 1, t + 1) if include_today else (t - win, t)
    w = R[lo:hi, j]
    return (R[t, j] - w.mean()) / w.std(ddof=ddof)


for sub in ("data_cleangraph30_pretest", "data_cleanfull"):
    tick, dates, P, ev = load(sub)
    R = P[1:] / P[:-1] - 1.0
    rd = {d: i for i, d in enumerate(dates[1:])}
    ti = {t: i for i, t in enumerate(tick)}
    M = R - R.mean(1, keepdims=True)          # market-adjusted (equal-weight) abnormal return
    ok = [(rd[e["date"]], ti[e["ticker"]], float(e["magnitude"])) for e in ev if e["date"] in rd and e["ticker"] in ti]
    ok = [o for o in ok if o[0] >= 21]
    print(f"{sub}: events usable {len(ok)} of {len(ev)}")
    for name, X in (("raw", R), ("market-adj", M)):
        for win in (20,):
            for inc in (False, True):
                z = np.array([zs(X, t, j, win, 1, inc) for t, j, _ in ok])
                print(f"  {name:10s} win={win} incl_today={inc!s:5s}  |z|>2.5: {np.mean(np.abs(z) > 2.5):.3f}  |z|>2.0: {np.mean(np.abs(z) > 2.0):.3f}  median|z| {np.median(np.abs(z)):.2f}")
    mag_match = np.mean([abs(min(abs(R[t, j]), 0.12) - m) < 1e-4 for t, j, m in ok])
    print(f"  magnitude == min(|r|, 0.12): {mag_match:.3f}")
    # same-day sign rule check: up-moves -> major_contract / capacity_expansion
    up = {"major_contract", "capacity_expansion"}
    sign_ok = np.mean([(R[rd[e['date']], ti[e['ticker']]] > 0) == (e["etype"] in up)
                       for e in ev if e["date"] in rd and e["etype"] != "price_hike"])
    print(f"  type sign rule agrees with same-day return sign: {sign_ok:.3f}")
