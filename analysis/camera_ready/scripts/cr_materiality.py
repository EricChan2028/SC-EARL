"""Camera-ready analysis 2: materiality measured without trading, and a random-target
placebo for the traded book.

(a) Materiality target. For a candidate (e, v) the target's abnormal H-day return
    is AR = rho_v - rho_mkt, where rho_mkt is the equal-weight universe return over
    the same three sessions after the event-day close; it is standardized by v's
    market-adjusted daily volatility over the 20 sessions before the event day,
    z = AR / (sigma_v * sqrt(H)). A candidate is a material response when |z| >= 2,
    i.e. the target itself shows an anomaly in the holding window. Direction, costs
    and portfolio accounting play no role. We report the rate by hop, the rate for
    random non-neighbors of the source on the same day (placebo base rate), and the
    AUC of kappa, of the first-hop indicator and of |phi| for this target, overall
    and within first-hop candidates.
(b) Random-target placebo (Reviewer mWx9). Each traded decision keeps its day and
    position sign but its target is replaced by a random firm that is neither the
    source nor one of the source's first-hop neighbors. If the book's edge were a
    market-wide reversal after extreme days, the placebo would earn as much.
    Also: the same book on market-adjusted returns.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402


def market_parts(P, hold=C.HOLD):
    T, N = P.shape
    mf = np.full(T, np.nan)
    mf[:T - hold] = (P[hold:] / P[:-hold] - 1.0).mean(axis=1)
    R = np.full((T, N), np.nan)
    R[1:] = P[1:] / P[:-1] - 1.0
    Radj = R - np.nanmean(R, axis=1, keepdims=True)
    sig = pd.DataFrame(Radj).rolling(20, min_periods=15).std().shift(1).values
    return mf, R, Radj, sig


def excl_matrix(kg, m):
    N = len(m.tickers)
    tick = {t: i for i, t in enumerate(m.tickers)}
    E = np.eye(N, dtype=bool)
    for s, lst in kg._adj.items():
        if s not in tick:
            continue
        for dst, _, _ in lst:
            if dst in tick:
                E[tick[s], tick[dst]] = True
    return E


def draw_placebo(src, E, rng):
    N = E.shape[0]
    v = rng.integers(0, N, size=len(src))
    bad = E[src, v]
    while bad.any():
        v[bad] = rng.integers(0, N, size=int(bad.sum()))
        bad = E[src, v]
    return v


def auc(y, s):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    return float(roc_auc_score(y, s))


def materiality(S, rng, n_placebo=20):
    TE, P = S["test"], S["P"]
    mf, R, Radj, sig = market_parts(P)
    t0, tgt = TE["t0"], TE["tgt"]
    AR = TE["fwd"] - mf[t0]
    z = AR / (sig[t0, tgt] * np.sqrt(C.HOLD))
    ok = np.isfinite(z)
    mat = np.abs(z) >= 2.0
    h = TE["hop"]
    kap = TE["kappa"]
    adm = TE["sc_pos"] != 0
    out = dict(n=int(ok.sum()))
    for hh in (1, 2, 3):
        m = ok & (h == hh)
        out[f"rate_hop{hh}"] = float(mat[m].mean()) if m.any() else None
        out[f"n_hop{hh}"] = int(m.sum())
    out["rate_admitted"] = float(mat[ok & adm].mean())
    out["rate_first_hop_dropped"] = float(mat[ok & (h == 1) & ~adm].mean()) if (ok & (h == 1) & ~adm).any() else None
    out["mean_abs_z_hop1"] = float(np.abs(z[ok & (h == 1)]).mean())
    out["mean_abs_z_beyond"] = float(np.abs(z[ok & (h > 1)]).mean())
    # placebo base rate: random non-neighbors of the source on the same day,
    # one draw per first-hop candidate, repeated
    E = excl_matrix(S["kg"], S["m"])
    m1 = ok & (h == 1)
    rates = []
    absz = []
    for _ in range(n_placebo):
        v = draw_placebo(TE["src"][m1], E, rng)
        fw = P[t0[m1] + C.HOLD, v] / P[t0[m1], v] - 1.0
        zz = (fw - mf[t0[m1]]) / (sig[t0[m1], v] * np.sqrt(C.HOLD))
        f = np.isfinite(zz)
        rates.append(float((np.abs(zz[f]) >= 2).mean()))
        absz.append(float(np.abs(zz[f]).mean()))
    out["rate_placebo"] = float(np.mean(rates))
    out["mean_abs_z_placebo"] = float(np.mean(absz))
    out["auc_kappa"] = auc(mat[ok], kap[ok])
    out["auc_hop1"] = auc(mat[ok], (h[ok] == 1).astype(float))
    out["auc_absphi"] = auc(mat[ok], np.abs(TE["pot"][ok]))
    out["auc_kappa_within_hop1"] = auc(mat[m1], kap[m1])
    out["auc_absphi_within_hop1"] = auc(mat[m1], np.abs(TE["pot"][m1]))
    out["kappa_levels_hop1"] = int(len(np.unique(np.round(kap[m1], 3))))
    # rate by kappa level within first hop
    lv = {}
    for k in np.unique(np.round(kap[m1], 2)):
        mm = m1 & (np.round(kap, 2) == k)
        lv[f"{k:.2f}"] = dict(n=int(mm.sum()), rate=float(mat[mm].mean()))
    out["rate_by_kappa_hop1"] = lv
    return out


def placebo(S, rng, n_draws):
    TE, P, lo, hi = S["test"], S["P"], S["lo"], S["hi"]
    mf, R, Radj, sig = market_parts(P)
    E = excl_matrix(S["kg"], S["m"])
    g = S["params"].graph_sign * np.sign(TE["pot"])
    books = {"SC-EARL": TE["sc_pos"], "Hop-1 rule": g * (TE["hop"] == 1)}
    res = {}
    for nm, pos in books.items():
        t = pos != 0
        net = pos * TE["fwd"] - C.TXN * np.abs(pos)
        actual = C.pm_metrics(net, TE["date_i8"])["sharpe"]
        actual_mtm = C.mtm_metrics(pos, TE["t0"], TE["tgt"], P, lo, hi)["sharpe"]
        adj = pos * (TE["fwd"] - mf[TE["t0"]]) - C.TXN * np.abs(pos)
        adj_sharpe = C.pm_metrics(adj, TE["date_i8"])["sharpe"]
        idx = np.where(t)[0]
        pl, pl_mtm = [], []
        for _ in range(n_draws):
            v = draw_placebo(TE["src"][idx], E, rng)
            fw = P[TE["t0"][idx] + C.HOLD, v] / P[TE["t0"][idx], v] - 1.0
            x = np.zeros(len(pos))
            x[idx] = pos[idx] * fw - C.TXN
            pl.append(C.pm_metrics(x, TE["date_i8"])["sharpe"])
            tg = TE["tgt"].copy()
            tg[idx] = v
            pl_mtm.append(C.mtm_metrics(pos, TE["t0"], tg, P, lo, hi)["sharpe"])
        pl, pl_mtm = np.array(pl), np.array(pl_mtm)
        res[nm] = dict(traded=int(t.sum()), actual=actual, actual_mtm_rt=actual_mtm,
                       market_adjusted=adj_sharpe,
                       placebo_mean=float(pl.mean()), placebo_p025_p975=[float(np.percentile(pl, 2.5)), float(np.percentile(pl, 97.5))],
                       share_placebo_ge_actual=float((pl >= actual).mean()),
                       placebo_mtm_mean=float(pl_mtm.mean()),
                       placebo_mtm_p025_p975=[float(np.percentile(pl_mtm, 2.5)), float(np.percentile(pl_mtm, 97.5))],
                       share_placebo_mtm_ge_actual=float((pl_mtm >= actual_mtm).mean()),
                       n_draws=n_draws)
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    out = {}
    jobs = [("30_main", C.load30_main, None, 300)] + \
           [(f"30_fold{k}", C.load30_fold, k, 100) for k in range(5)] + \
           [("500_main", C.load500_main, None, 100)] + \
           [(f"500_fold{Y}", C.load500_fold, Y, 40) for Y in C.FOLD_YEARS]
    for key, fn, arg, nd in jobs:
        S = fn() if arg is None else fn(arg)
        out[key] = dict(materiality=materiality(S, rng), placebo=placebo(S, rng, nd))
        mt, pl = out[key]["materiality"], out[key]["placebo"]
        print(f"== {key}: mat hop1 {mt['rate_hop1']:.3f} hop2 {mt['rate_hop2']} hop3 {mt['rate_hop3']} "
              f"placebo {mt['rate_placebo']:.3f} adm {mt['rate_admitted']:.3f} drop1 {mt['rate_first_hop_dropped']} | "
              f"AUC kappa {mt['auc_kappa']} hop1 {mt['auc_hop1']} |phi| {mt['auc_absphi']} "
              f"within-hop1 kappa {mt['auc_kappa_within_hop1']} |phi| {mt['auc_absphi_within_hop1']} "
              f"({round(time.time() - t0)}s)", flush=True)
        for nm, r in pl.items():
            print(f"   {nm:10s} actual {r['actual']:+.2f} (mtm {r['actual_mtm_rt']:+.2f}, mkt-adj {r['market_adjusted']:+.2f}) "
                  f"placebo {r['placebo_mean']:+.2f} {np.round(r['placebo_p025_p975'], 2)} share>= {r['share_placebo_ge_actual']:.3f} | "
                  f"mtm placebo {r['placebo_mtm_mean']:+.2f} share>= {r['share_placebo_mtm_ge_actual']:.3f}", flush=True)
    C.save(dict(results=out, runtime_s=round(time.time() - t0, 1)), "cr_materiality.json")


if __name__ == "__main__":
    main()
