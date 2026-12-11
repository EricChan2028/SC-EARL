"""Pick one real detected event in the 30-stock test window and export a TikZ-ready return trace."""
import csv
import json
import sys

import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
with open(ROOT + "/data_cleangraph30_pretest/prices.csv", encoding="utf8") as f:
    rows = list(csv.reader(f))
tick = rows[0][1:]
dates = [r[0] for r in rows[1:]]
P = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
R = P[1:] / P[:-1] - 1.0
rdates = dates[1:]
with open(ROOT + "/data_cleangraph30_pretest/events.csv", encoding="utf8") as f:
    ev = list(csv.DictReader(f))
cands = []
for e in ev:
    if not ("2023-07-06" <= e["date"] <= "2023-12-15") or e["date"] not in rdates:
        continue
    j, t = tick.index(e["ticker"]), rdates.index(e["date"])
    if t < 25:
        continue
    win = R[t - 20:t, j]
    z = (R[t, j] - win.mean()) / win.std(ddof=1)
    cands.append((abs(z), e["date"], e["ticker"], e["etype"], float(e["magnitude"]), float(z), t, j))
cands.sort(reverse=True)
print("events in window with z computed:", len(cands))
for c in cands[:8]:
    print(f"|z|={c[0]:.2f} {c[1]} {c[3]:18s} mag={c[4]:.3f} z={c[5]:+.2f}")
n_ok = sum(c[0] > 2.5 for c in cands)
print("share with |z|>2.5 under our recomputation:", n_ok, "/", len(cands))
# pick the strongest down-move event for the illustration
pick = next(c for c in cands if c[5] < 0)
_, d, tk, et, mag, z, t, j = pick
seg = R[t - 24:t + 6, j]
mu = np.array([R[k - 20:k, j].mean() for k in range(t - 24, t + 6)])
sd = np.array([R[k - 20:k, j].std(ddof=1) for k in range(t - 24, t + 6)])
json.dump({"date": d, "etype": et, "magnitude": mag, "z": z, "ret": seg.tolist(),
           "band_hi": (mu + 2.5 * sd).tolist(), "band_lo": (mu - 2.5 * sd).tolist(), "event_index": 24},
          open(OUT, "w"), indent=1)
print("picked", d, et, f"z={z:+.2f}", f"ret={R[t, j]:+.4f}")
