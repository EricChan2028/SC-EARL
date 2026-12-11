#!/usr/bin/env python3
"""AAAI-27 rebuttal Task E6 (reviewer Q5): invariant / DRO learned gate baselines.

Question: the learned non-LLM gate (plain logistic, nested CV) reached
per-decision Sharpe 0.94 vs 2.57 for the LLM-confidence gate at matched ~450
trade selectivity. Do domain-generalization techniques close the gap?

Gates evaluated (all on STRUCTURAL + PRICE features only, NO LLM features;
feature set and harness identical to scripts/learned_gate.py):
  (a) GBM gate            : sklearn HistGradientBoostingClassifier, early
                            stopping, hyperparams by forward-chaining
                            (time-series) CV on train.
  (b) Time-env ensemble   : train split into 4 chronological environments,
                            one logistic gate per environment;
                            score = min over envs (worst-case/intersection)
                            and score = mean over envs.
  (c) IRM-style gate      : logistic model trained with the IRMv1 penalty
                            (variance-of-env-gradient of a shared dummy
                            classifier scale) across the 4 time environments.
  (d) Group-DRO gate      : same 4 environments, exponentiated-gradient
                            reweighting of the worst environment loss.

All gates trade the SAME graph direction as SC-EARL (sign(beta*gp)) and are
evaluated at the SAME matched selectivity (fraction of decisions the tuned LLM
gate lc>=0.4 accepts on test). Reference rows (LLM-conf / |phi| / plain
logistic / no-gate) are recomputed in-run with the exact learned_gate.py
procedure as a reproduction check.

Sharpe convention: per-decision Sharpe over traded decisions,
mean/std*sqrt(252), on the gross directional PnL beta*sign(gp)*fwd -- the SAME
convention as scripts/learned_gate.py and scripts/gate_comparison.py so the
numbers are directly comparable to the paper's 2.57 / 2.21 / 0.94 / 0.37.  A
net-of-cost variant (10bps one-way subtracted per traded decision) is also
reported for every row.

Run (cwd = sckg_trade):
  python scripts/aaai_robustgate.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scearl.agent import PropagationAgent
from scearl.data import load_market
from scearl.env import EventTradingEnv
from scearl.kg import SupplyChainKG
from scearl.utils import ensure_dir, load_config, save_json, set_seed, time_splits

TAG = "robustgate"
CACHE_PATH = f"outputs/cache_{TAG}/llm_cache.json"
N_ENVS = 4
TXN = 0.001            # 10 bps one-way, for the net-of-cost variant
SEEDS = [2026, 2027, 2028, 2029, 2030]   # for stochastic learners (GBM/IRM/DRO)


# --------------------------------------------------------------------------- #
# harness pieces copied verbatim from scripts/learned_gate.py (no edits there)
# --------------------------------------------------------------------------- #
def structural_features(env):
    """Non-LLM features for each decision: drop the LLM column (index 4)."""
    o = env.all_obs()
    keep = [i for i in range(o.shape[1]) if i != 4]
    return o[:, keep]


def gate_labels(env, beta):
    gp = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in env.stream])
    fwd = np.array([it["fwd"] for it in env.stream])
    pnl = beta * np.sign(gp) * fwd
    return (pnl > 0).astype(int), gp, fwd


def fit_logistic(X, y, l2=1.0, iters=300, lr=0.1):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xs = np.c_[Xs, np.ones(len(Xs))]
    w = np.zeros(Xs.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xs @ w))
        g = Xs.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0] / len(y)
        w -= lr * g
    return w, X.mean(0), X.std(0)


def predict_logistic(X, w, mu, sd):
    Xs = (X - mu) / (sd + 1e-8)
    Xs = np.c_[Xs, np.ones(len(Xs))]
    return 1 / (1 + np.exp(-Xs @ w))


def trade_at_frac(scores, gp, fwd, beta, frac):
    if frac <= 0:
        return np.zeros_like(fwd)
    k = max(1, int(round(frac * len(fwd))))
    thr = np.sort(scores)[::-1][min(k, len(fwd)) - 1]
    mask = scores >= thr
    return np.where(mask, beta * np.sign(gp), 0.0) * fwd


def per_dec_sharpe(pnl):
    p = np.asarray(pnl); p = p[p != 0]
    return float(p.mean() / (p.std() + 1e-9) * np.sqrt(252)) if len(p) > 1 and p.std() > 0 else 0.0


# --------------------------------------------------------------------------- #
# chronological environments / folds
# --------------------------------------------------------------------------- #
def chrono_blocks(dates, k):
    """Indices of k equal-size chronological blocks (sorted by decision date)."""
    order = np.argsort(np.asarray(dates, dtype="datetime64[ns]"), kind="stable")
    return np.array_split(order, k)


def env_assignment(dates, k):
    """Environment id per decision: k equal-size chronological blocks."""
    blocks = chrono_blocks(dates, k)
    env = np.zeros(len(dates), dtype=int)
    for e, ix in enumerate(blocks):
        env[ix] = e
    return env


def forward_chain_folds(dates, k):
    """[(train_idx, val_idx)] with strictly-forward chronological validation."""
    blocks = chrono_blocks(dates, k)
    out = []
    for i in range(1, k):
        tr = np.concatenate(blocks[:i]); va = blocks[i]
        out.append((tr, va))
    return out


# --------------------------------------------------------------------------- #
# (a) GBM gate
# --------------------------------------------------------------------------- #
def fit_score_gbm(Xtr, ytr, dtr, Xte, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier

    grid = [dict(learning_rate=lr, max_leaf_nodes=ml, l2_regularization=l2)
            for lr in (0.05, 0.1) for ml in (7, 15, 31) for l2 in (0.0, 1.0, 10.0)]
    folds = forward_chain_folds(dtr, N_ENVS)
    best, best_acc = grid[0], -1.0
    for hp in grid:
        accs = []
        for trn, val in folds:
            clf = HistGradientBoostingClassifier(
                early_stopping=True, validation_fraction=0.15, max_iter=500,
                random_state=seed, **hp)
            clf.fit(Xtr[trn], ytr[trn])
            accs.append(float((clf.predict(Xtr[val]) == ytr[val]).mean()))
        if np.mean(accs) > best_acc:
            best_acc, best = float(np.mean(accs)), hp
    clf = HistGradientBoostingClassifier(
        early_stopping=True, validation_fraction=0.15, max_iter=500,
        random_state=seed, **best)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1], dict(best, cv_acc=best_acc)


# --------------------------------------------------------------------------- #
# (b) time-environment logistic ensemble
# --------------------------------------------------------------------------- #
def fit_score_env_ensemble(Xtr, ytr, dtr, Xte, l2):
    envs = env_assignment(dtr, N_ENVS)
    scores = []
    for e in range(N_ENVS):
        ix = np.where(envs == e)[0]
        w, mu, sd = fit_logistic(Xtr[ix], ytr[ix], l2=l2)
        scores.append(predict_logistic(Xte, w, mu, sd))
    S = np.stack(scores)                       # (n_envs, n_test)
    return S.min(0), S.mean(0)


# --------------------------------------------------------------------------- #
# (c) IRMv1 gate + (d) Group-DRO gate (torch)
# --------------------------------------------------------------------------- #
def _torch_linear_train(X, y, envs, seed, mode, lam=0.0, eta_q=0.1,
                        iters=800, lr=0.01, wd=1e-3):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    lin = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    env_ix = [torch.tensor(np.where(envs == e)[0]) for e in range(int(envs.max()) + 1)]
    n_env = len(env_ix)
    q = torch.ones(n_env) / n_env              # Group-DRO weights
    dummy = torch.tensor(1.0, requires_grad=True)   # IRMv1 shared classifier scale
    for _ in range(iters):
        opt.zero_grad()
        risks, pens = [], []
        for ix in env_ix:
            logits = lin(Xt[ix]).squeeze(-1) * dummy
            r = F.binary_cross_entropy_with_logits(logits, yt[ix])
            if mode == "irm":
                g = torch.autograd.grad(r, [dummy], create_graph=True)[0]
                pens.append(g ** 2)
            risks.append(r)
        R = torch.stack(risks)
        if mode == "irm":
            loss = R.mean() + lam * torch.stack(pens).mean()
        elif mode == "dro":
            with torch.no_grad():              # exponentiated-gradient on worst env
                q = q * torch.exp(eta_q * R.detach())
                q = q / q.sum()
            loss = (q * R).sum()
        else:
            loss = R.mean()
        loss.backward()
        opt.step()

    def score(Xnew):
        with torch.no_grad():
            Z = torch.tensor((Xnew - mu) / sd, dtype=torch.float32)
            return torch.sigmoid(lin(Z).squeeze(-1)).numpy()
    return score


def fit_score_torch_cv(Xtr, ytr, dtr, Xte, seed, mode):
    """Forward-chaining CV over the method's key hyperparameter, then refit."""
    grid = [1.0, 10.0, 100.0, 1000.0] if mode == "irm" else [0.01, 0.1, 1.0]
    folds = forward_chain_folds(dtr, N_ENVS)
    best, best_acc = grid[0], -1.0
    for hp in grid:
        accs = []
        for trn, val in folds:
            envs = env_assignment(np.asarray(dtr)[trn], N_ENVS)
            kw = dict(lam=hp) if mode == "irm" else dict(eta_q=hp)
            sc = _torch_linear_train(Xtr[trn], ytr[trn], envs, seed, mode, **kw)
            accs.append(float(((sc(Xtr[val]) > 0.5).astype(int) == ytr[val]).mean()))
        if np.mean(accs) > best_acc:
            best_acc, best = float(np.mean(accs)), hp
    envs = env_assignment(dtr, N_ENVS)
    kw = dict(lam=best) if mode == "irm" else dict(eta_q=best)
    sc = _torch_linear_train(Xtr, ytr, envs, seed, mode, **kw)
    key = "lambda_irm" if mode == "irm" else "eta_q"
    return sc(Xte), {key: best, "cv_acc": best_acc}


# --------------------------------------------------------------------------- #
def row_metrics(pnl, llm_mask):
    p = np.asarray(pnl)
    traded = p != 0
    tp = p[traded]
    net = tp - TXN
    ov = float((traded & llm_mask).sum() / max(1, traded.sum()))
    return dict(
        sharpe=per_dec_sharpe(p),
        sharpe_net=float(net.mean() / (tp.std() + 1e-9) * np.sqrt(252)) if len(tp) > 1 else 0.0,
        hit=float((tp > 0).mean()) if len(tp) else 0.0,
        mean_pnl=float(tp.mean()) if len(tp) else 0.0,
        mean_pnl_net=float(net.mean()) if len(tp) else 0.0,
        traded=int(traded.sum()),
        overlap_with_llm_gate=ov,
    )


def main():
    cfg = load_config("configs/uploaded.yaml")
    cfg["agent"]["cache_path"] = CACHE_PATH          # private cache copy (concurrency rule)
    set_seed(cfg["seed"])
    m = load_market(cfg); kg = SupplyChainKG(m, cfg); ag = PropagationAgent(cfg)
    sp = time_splits(m.dates, cfg["data"]["train_ratio"], cfg["data"]["valid_ratio"])
    tr = EventTradingEnv(m, kg, ag, cfg, sp.train, 3, True)
    te = EventTradingEnv(m, kg, ag, cfg, sp.test, 3, True)
    print(f"[env] train decisions={tr.n} test decisions={te.n}")

    Xtr = structural_features(tr); Xte = structural_features(te)
    dtr = [it["date"] for it in tr.stream]
    gp_tr = np.array([it.get("graph_potential_obs", it["graph_potential"]) for it in tr.stream])
    fwd_tr = np.array([it["fwd"] for it in tr.stream])
    beta = 1.0 if (np.sign(gp_tr) * fwd_tr).mean() >= 0 else -1.0
    ytr, gp_tr, fwd_tr = gate_labels(tr, beta)
    _, gp_te, fwd_te = gate_labels(te, beta)
    lc_te = np.abs(te.all_obs()[:, 4])
    target_frac = float((lc_te >= 0.4).mean())
    llm_mask = trade_at_frac(lc_te, gp_te, fwd_te, beta, target_frac) != 0
    envs_tr = env_assignment(dtr, N_ENVS)
    env_sizes = [int((envs_tr == e).sum()) for e in range(N_ENVS)]
    env_rates = [float(ytr[envs_tr == e].mean()) for e in range(N_ENVS)]
    print(f"[setup] beta={beta} matched_frac={target_frac:.4f} "
          f"label_rate={ytr.mean():.3f} env_sizes={env_sizes} env_label_rates="
          + str([round(r, 3) for r in env_rates]))

    results, meta = {}, {}

    # ---- reference rows: exact learned_gate.py reproduction --------------- #
    results["LLM-confidence gate (SC-EARL)"] = trade_at_frac(lc_te, gp_te, fwd_te, beta, target_frac)
    results["|phi| gate (structural)"] = trade_at_frac(np.abs(gp_te), gp_te, fwd_te, beta, target_frac)
    results["no gate (all)"] = beta * np.sign(gp_te) * fwd_te
    # plain logistic with the ORIGINAL random-fold nested CV (reproduction)
    best_l2, best_acc = 1.0, -1.0
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.permutation(len(Xtr)); folds = np.array_split(idx, 4)
    for l2 in (0.1, 1.0, 10.0):
        accs = []
        for fi in range(4):
            val = folds[fi]; trn = np.concatenate([folds[j] for j in range(4) if j != fi])
            w, mu, sd = fit_logistic(Xtr[trn], ytr[trn], l2=l2)
            p = predict_logistic(Xtr[val], w, mu, sd)
            accs.append(((p > 0.5).astype(int) == ytr[val]).mean())
        if np.mean(accs) > best_acc:
            best_acc, best_l2 = float(np.mean(accs)), l2
    w, mu, sd = fit_logistic(Xtr, ytr, l2=best_l2)
    results["Plain logistic gate (nested CV)"] = trade_at_frac(
        predict_logistic(Xte, w, mu, sd), gp_te, fwd_te, beta, target_frac)
    meta["plain_logistic"] = dict(l2=best_l2, cv_acc=best_acc)

    # ---- (b) time-environment logistic ensemble (deterministic) ---------- #
    s_min, s_mean = fit_score_env_ensemble(Xtr, ytr, dtr, Xte, l2=best_l2)
    results["Env-ensemble logistic (min/worst-case)"] = trade_at_frac(s_min, gp_te, fwd_te, beta, target_frac)
    results["Env-ensemble logistic (mean)"] = trade_at_frac(s_mean, gp_te, fwd_te, beta, target_frac)
    meta["env_ensemble"] = dict(l2=best_l2, n_envs=N_ENVS,
                                env_sizes=env_sizes, env_label_rates=env_rates)

    # ---- (a) GBM, (c) IRM, (d) Group-DRO over seeds ----------------------- #
    multi = {"GBM gate (HistGB, early stop, ts-CV)": [],
             "IRM gate (IRMv1, 4 time envs)": [],
             "Group-DRO gate (4 time envs)": []}
    meta["per_seed_hp"] = {k: [] for k in multi}
    for seed in SEEDS:
        sc, hp = fit_score_gbm(Xtr, ytr, dtr, Xte, seed)
        multi["GBM gate (HistGB, early stop, ts-CV)"].append(
            trade_at_frac(sc, gp_te, fwd_te, beta, target_frac))
        meta["per_seed_hp"]["GBM gate (HistGB, early stop, ts-CV)"].append(hp)
        sc, hp = fit_score_torch_cv(Xtr, ytr, dtr, Xte, seed, "irm")
        multi["IRM gate (IRMv1, 4 time envs)"].append(
            trade_at_frac(sc, gp_te, fwd_te, beta, target_frac))
        meta["per_seed_hp"]["IRM gate (IRMv1, 4 time envs)"].append(hp)
        sc, hp = fit_score_torch_cv(Xtr, ytr, dtr, Xte, seed, "dro")
        multi["Group-DRO gate (4 time envs)"].append(
            trade_at_frac(sc, gp_te, fwd_te, beta, target_frac))
        meta["per_seed_hp"]["Group-DRO gate (4 time envs)"].append(hp)
        print(f"[seeds] done seed={seed}")

    # ---- assemble table ---------------------------------------------------- #
    table = {}
    for nm, pnl in results.items():
        table[nm] = row_metrics(pnl, llm_mask)
    for nm, pnls in multi.items():
        rows = [row_metrics(p, llm_mask) for p in pnls]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg["traded"] = int(round(agg["traded"]))
        agg["sharpe_std_across_seeds"] = float(np.std([r["sharpe"] for r in rows]))
        agg["sharpe_per_seed"] = [round(r["sharpe"], 4) for r in rows]
        table[nm] = agg
        results[nm] = pnls[0]        # seed=2026 vector for the paired test

    hdr = f"{'gate':44s} {'Sharpe':>8s} {'netShrp':>8s} {'hit':>6s} {'meanPnL':>9s} {'traded':>6s} {'ovLLM':>6s}"
    print("\n" + hdr)
    for nm, r in table.items():
        print(f"{nm:44s} {r['sharpe']:8.3f} {r['sharpe_net']:8.3f} {r['hit']:6.3f} "
              f"{r['mean_pnl']:9.5f} {r['traded']:6d} {r['overlap_with_llm_gate']:6.3f}")

    # ---- paired bootstrap of the Sharpe gap: LLM gate vs each gate -------- #
    # NOTE: a paired Wilcoxon on overlapping trades (as in learned_gate.py) is
    # DEGENERATE here: every gate trades the same direction beta*sign(gp), so
    # PnL differences on overlapping trades are identically zero. The right
    # test resamples test decisions jointly and compares per-decision Sharpe.
    base = results["LLM-confidence gate (SC-EARL)"]
    tests = {}
    B = 5000
    rng_b = np.random.default_rng(cfg["seed"])
    n_te2 = len(base)
    boot_ix = rng_b.integers(0, n_te2, size=(B, n_te2))
    base_s = np.array([per_dec_sharpe(base[ix]) for ix in boot_ix])
    for nm, pnl in results.items():
        if nm == "LLM-confidence gate (SC-EARL)":
            continue
        pnl = np.asarray(pnl)
        comp_s = np.array([per_dec_sharpe(pnl[ix]) for ix in boot_ix])
        diff = base_s - comp_s
        both = (pnl != 0) & (base != 0)
        tests[nm] = dict(
            p_boot_one_sided=float((diff <= 0).mean()),
            sharpe_gap_mean=float(diff.mean()),
            sharpe_gap_ci95=[float(np.percentile(diff, 2.5)),
                             float(np.percentile(diff, 97.5))],
            n_overlap_trades=int(both.sum()),
        )
    print("\nLLM gate vs learned gate, paired bootstrap (B=5000) of per-decision Sharpe gap:")
    for nm, t in tests.items():
        print(f"  vs {nm:42s} gap={t['sharpe_gap_mean']:+.2f} "
              f"CI95=[{t['sharpe_gap_ci95'][0]:+.2f},{t['sharpe_gap_ci95'][1]:+.2f}] "
              f"p={t['p_boot_one_sided']:.4f} overlap={t['n_overlap_trades']}")

    out = dict(
        task="E6 invariant/DRO gate learners (reviewer Q5)", tag=TAG,
        config="configs/uploaded.yaml", n_train=int(tr.n), n_test=int(te.n),
        beta=float(beta), matched_fraction=target_frac,
        label_base_rate_train=float(ytr.mean()),
        sharpe_convention=("per-decision Sharpe over traded decisions, gross "
                           "directional PnL beta*sign(gp)*fwd, mean/std*sqrt(252); "
                           "sharpe_net subtracts 10bps one-way per traded decision"),
        test_note=("paired bootstrap over test decisions; Wilcoxon on "
                   "overlapping trades is degenerate (all gates trade the same "
                   "direction, so overlapping PnLs are identical)"),
        seeds=SEEDS, n_envs=N_ENVS, table=table, bootstrap_vs_llm=tests, meta=meta,
    )
    od = ensure_dir(os.path.join(cfg["experiment"]["out_dir"], f"aaai_{TAG}"))
    save_json(out, os.path.join(od, "robust_gates.json"))
    print(f"\n[done] -> {od}/robust_gates.json")


if __name__ == "__main__":
    main()
