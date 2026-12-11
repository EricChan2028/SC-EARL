"""Camera-ready analysis 3: accounting, timing-adjacent and data checks.

(1) Accounting. Table 1 spreads each decision's PnL over H calendar days and
    averages over all candidate decisions live on a day, abstentions entering as
    zeros. We (a) give a worked example from the 30-stock test window; (b) explain
    why the 500-stock book has a negative mean per trade but a positive Sharpe, via
    the weight each trade receives in the daily mean; (c) reproduce the old
    per-decision bootstrap gap (+0.78) to show which series it used.
(2) Price limits. Share of SC-EARL entries whose target closed at its daily limit
    in the direction of entry on the event day (infeasible at the close), and the
    Sharpe without them.
(3) Event threshold. SC-EARL restricted to events whose recomputed trailing
    20-day |z| exceeds 2.5.
(4) Common window. The 500-stock 2023 fold restricted to the 30-stock test dates.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402


def per_decision_boot_gap(a, b, n_boot=2000, block=10, seed=2026):
    """Exact replica of aaai_pt_core.block_bootstrap_sharpe_gap (per-decision PnL,
    stream order, fixed blocks of 10)."""
    rng = np.random.default_rng(seed)
    n = min(len(a), len(b))
    a, b = np.asarray(a)[:n], np.asarray(b)[:n]

    def sh(x):
        return x.mean() / (x.std() + 1e-9) * np.sqrt(252)
    gaps = []
    for _ in range(n_boot):
        idx = []
        while len(idx) < n:
            s = rng.integers(0, n)
            idx.extend(range(s, min(s + block, n)))
        idx = np.array(idx[:n])
        gaps.append(sh(a[idx]) - sh(b[idx]))
    return float(np.mean(gaps)), float(sh(a) - sh(b))


def trade_weights(pos, date_i8, hold=C.HOLD):
    """Weight of each decision in the mean of the Table-1 daily series."""
    uniq, inv, cnt = C._pm_index(date_i8, hold)
    n = len(pos)
    w = np.zeros(n)
    inv2 = inv.reshape(hold, n)
    for k in range(hold):
        w += 1.0 / cnt[inv2[k]]
    return w / (hold * len(uniq))


def limit_flags(m, P, t0, tgt, pos):
    """Entry at a limit close in the direction of entry: long at limit-up, short at
    limit-down. Limits: +-10% main board; +-20% for 300/301/688 from 2020-08-24."""
    r = P[t0, tgt] / P[t0 - 1, tgt] - 1.0
    tick = np.array(m.tickers)[tgt]
    dates = m.dates[t0]
    wide = np.array([t.startswith(("300", "301", "688")) for t in tick]) & \
        (dates >= pd.Timestamp("2020-08-24"))
    lim = np.where(wide, 0.195, 0.095)
    up, dn = r >= lim, r <= -lim
    return (pos > 0) & up | (pos < 0) & dn, up | dn


def event_z(P, t0, src):
    R = np.full(P.shape, np.nan)
    R[1:] = P[1:] / P[:-1] - 1.0
    z = np.full(len(t0), np.nan)
    for i, (t, s) in enumerate(zip(t0, src)):
        if t >= 21:
            w = R[t - 20:t, s]
            z[i] = (R[t, s] - w.mean()) / w.std(ddof=1)
    return z


def main():
    t0 = time.time()
    out = {}
    # ---------------- 30 stocks ----------------
    S = C.load30_main()
    TE, P, m = S["test"], S["P"], S["m"]
    pos = TE["sc_pos"]
    g = S["params"].graph_sign * np.sign(TE["pot"])
    net = pos * TE["fwd"] - C.TXN * np.abs(pos)
    netg = g * TE["fwd"] - C.TXN
    # (1a) worked example: first calendar day with two overlapping traded decisions
    uniq, inv, cnt = C._pm_index(TE["date_i8"], C.HOLD)
    days, ret = C.pm_series(net, TE["date_i8"])
    ex = None
    tr = np.where(pos != 0)[0]
    by_day = {}
    inv2 = inv.reshape(C.HOLD, len(pos))
    for i in tr:
        for k in range(C.HOLD):
            by_day.setdefault(int(inv2[k][i]), []).append((int(i), k))
    for dj in sorted(by_day):
        evs = {TE["ev"][i] for i, _ in by_day[dj]}
        if len(evs) >= 2:
            items = by_day[dj]
            ex = dict(day=str(pd.Timestamp(uniq[dj]).date()), live_candidates=int(cnt[dj]),
                      traded_live=len(items),
                      trades=[dict(event_day=str(pd.Timestamp(TE["date_i8"][i]).date()),
                                   source=m.tickers[TE["src"][i]], target=m.tickers[TE["tgt"][i]],
                                   pos=float(pos[i]), fwd=float(TE["fwd"][i]), net=float(net[i]),
                                   day_of_window=k + 1) for i, k in items],
                      daily_return=float(ret[dj]),
                      check=float(sum(net[i] for i, _ in items) / C.HOLD / cnt[dj]))
            break
    out["worked_example_30"] = ex
    # (1c) the old per-decision bootstrap
    bm, raw = per_decision_boot_gap(net, netg)
    out["old_bootstrap_30"] = dict(per_decision_sharpe_sc=float(net.mean() / (net.std() + 1e-9) * np.sqrt(252)),
                                   per_decision_sharpe_graph=float(netg.mean() / (netg.std() + 1e-9) * np.sqrt(252)),
                                   gap_point=raw, gap_boot_mean=bm,
                                   table1_sharpe_sc=C.pm_metrics(net, TE["date_i8"])["sharpe"],
                                   table1_sharpe_graph=C.pm_metrics(netg, TE["date_i8"])["sharpe"])
    # (2) price limits
    bad, anylim = limit_flags(m, P, TE["t0"], TE["tgt"], pos)
    keep = pos * ~bad
    out["limits_30"] = dict(traded=int((pos != 0).sum()), entry_at_limit=int((bad & (pos != 0)).sum()),
                            target_at_any_limit=int((anylim & (pos != 0)).sum()),
                            sharpe_all=C.pm_metrics(net, TE["date_i8"])["sharpe"],
                            sharpe_excluding=C.pm_metrics(keep * TE["fwd"] - C.TXN * np.abs(keep), TE["date_i8"])["sharpe"])
    # (3) event threshold
    z = event_z(P, TE["t0"], TE["src"])
    ok = np.abs(z) > 2.5
    keep = pos * ok
    evz = {}
    for e, zz in zip(TE["ev"], z):
        evz[int(e)] = zz
    zz = np.array(list(evz.values()))
    out["event_threshold_30"] = dict(
        test_events=len(evz), share_events_z_gt_2p5=float(np.mean(np.abs(zz) > 2.5)),
        traded=int((pos != 0).sum()), traded_kept=int((keep != 0).sum()),
        sharpe_all=C.pm_metrics(net, TE["date_i8"])["sharpe"],
        sharpe_kept=C.pm_metrics(keep * TE["fwd"] - C.TXN * np.abs(keep), TE["date_i8"])["sharpe"],
        mtm_all=C.mtm_metrics(pos, TE["t0"], TE["tgt"], P, S["lo"], S["hi"])["sharpe"],
        mtm_kept=C.mtm_metrics(keep, TE["t0"], TE["tgt"], P, S["lo"], S["hi"])["sharpe"])
    test_dates_30 = (m.dates[S["lo"]], m.dates[S["hi"] - 1])
    print("30 done", round(time.time() - t0), flush=True)

    # ---------------- 500 stocks ----------------
    S = C.load500_main()
    TE, P, m = S["test"], S["P"], S["m"]
    pos = TE["sc_pos"]
    net = pos * TE["fwd"] - C.TXN * np.abs(pos)
    t = pos != 0
    w = trade_weights(pos, TE["date_i8"])
    uniq, inv, cnt = C._pm_index(TE["date_i8"], C.HOLD)
    inv2 = inv.reshape(C.HOLD, len(pos))
    crowd = cnt[inv2[0]]          # live candidates on the event day
    q = np.quantile(crowd[t], [1 / 3, 2 / 3])
    terc = {}
    for nm, mk in (("quiet", crowd[t] <= q[0]), ("mid", (crowd[t] > q[0]) & (crowd[t] <= q[1])), ("crowded", crowd[t] > q[1])):
        terc[nm] = dict(n=int(mk.sum()), bp_net=float(net[t][mk].mean() * 1e4),
                        weight_share=float(w[t][mk].sum() / w[t].sum()))
    out["weighting_500"] = dict(
        mean_bp_net_per_trade=float(net[t].mean() * 1e4),
        day_weighted_bp_net_per_trade=float((w[t] * net[t]).sum() / w[t].sum() * 1e4),
        by_event_day_crowding=terc,
        table1=C.pm_metrics(net, TE["date_i8"]),
        mtm_rt=C.mtm_metrics(pos, TE["t0"], TE["tgt"], P, S["lo"], S["hi"]))
    bad, anylim = limit_flags(m, P, TE["t0"], TE["tgt"], pos)
    keep = pos * ~bad
    out["limits_500"] = dict(traded=int(t.sum()), entry_at_limit=int((bad & t).sum()),
                             target_at_any_limit=int((anylim & t).sum()),
                             sharpe_all=C.pm_metrics(net, TE["date_i8"])["sharpe"],
                             sharpe_excluding=C.pm_metrics(keep * TE["fwd"] - C.TXN * np.abs(keep), TE["date_i8"])["sharpe"])
    print("500 main done", round(time.time() - t0), flush=True)
    # (4) common window: 500-stock 2023 fold on the 30-stock test dates
    S = C.load500_fold(2023)
    TE, P, m = S["test"], S["P"], S["m"]
    lo_d, hi_d = test_dates_30
    win = (TE["date_i8"] >= lo_d.value) & (TE["date_i8"] <= hi_d.value)
    W = C.subset(TE, win)
    g = S["params"].graph_sign * np.sign(W["pot"])
    lo = int(np.searchsorted(m.dates.values, np.datetime64(lo_d)))
    hi = int(np.searchsorted(m.dates.values, np.datetime64(hi_d))) + 1
    cw = {}
    for nm, p_ in (("SC-EARL", W["sc_pos"]), ("Hop-1 rule", g * (W["hop"] == 1)), ("GraphOnly", g)):
        cw[nm] = dict(sharpe=C.pm_metrics(p_ * W["fwd"] - C.TXN * np.abs(p_), W["date_i8"])["sharpe"],
                      mtm_rt=C.mtm_metrics(p_, W["t0"], W["tgt"], P, lo, hi)["sharpe"],
                      traded=int((p_ != 0).sum()))
    out["common_window_500_on_30_test_dates"] = dict(window=[str(lo_d.date()), str(hi_d.date())], rows=int(win.sum()), rules=cw)
    C.save(dict(results=out, runtime_s=round(time.time() - t0, 1)), "cr_accounting.json")
    import json
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
