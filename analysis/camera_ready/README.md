# Camera-ready analyses

These scripts produce every number that the camera-ready version adds or changes. Like the rest of
`analysis/`, they only read `release/`, call no network and no LLM, and replay the frozen table of
LLM answers in `release/data_frozen_reasoner/`. Each loader first reproduces a published anchor (the
30-stock main split, Sharpe 1.4364 on 472 trades; the five 30-stock folds; the 500-stock main split,
Sharpe 0.98436 on 25,578 trades; the six yearly folds) and stops with an error if it cannot.

## What changed in the paper, and where it comes from

| Paper item | Output file in `outputs/` | Script |
|---|---|---|
| Table 1: MTM column, first-hop row, LLMOnly with each candidate's own relation | `cr_table1.json` | `cr_table1.py` |
| Table 2: rules on the same graph direction, walk-forward means | `cr_decompose.json`, `cr_firsthop.json` | `cr_decompose.py`, `cr_firsthop.py` |
| Table 3: costs at entry and exit, strict events, price-limit entries removed | `cr_firsthop.json`, `cr_accounting.json` | `cr_firsthop.py`, `cr_accounting.py` |
| Fig. 3a: LLM direction by relation in every window | `cr_llmrel.json` | `cr_llmrel.py` |
| Fig. 3c: SC-EARL against the first-hop rule per fold | `cr_firsthop.json`, `cr_decompose.json` | same |
| Day-level bootstrap gaps, random first-hop cells | `cr_firsthop.json` | `cr_firsthop.py` |
| Accounting: the per-decision gap of 0.77, the 500-stock weighting, price limits, common window | `cr_accounting.json` | `cr_accounting.py` |
| Look-ahead audit marked to market | `cr_audit_mtm.json` | `cr_audit_mtm.py` |
| Materiality without trading, random-target placebo, market-adjusted returns | `cr_materiality.json` | `cr_materiality.py` |
| LLMOnly per fold, next-close entry, holding horizons | `cr_llmdir.json`, `cr_llmonly.json` | `cr_llmdir.py`, `cr_llmonly.py` |
| Largest second- or third-hop potential | `cr_deep.json` | `cr_deep.py` |

`plotted_values_cr.json` records every value drawn in the camera-ready Figures 2 and 3, and
`regraph_44783.json`, `regraph500_44783.json` are copies of the graph rebuild used by Figure 2b.

## Conventions

- **Eq. (1)**, the convention of the released backtest and of Table 1: each decision's profit,
  net of 10 basis points charged once, is spread over the three calendar days from the event, and
  each day's return is the mean over all candidate decisions live that day, abstentions entering as
  zeros (`pm_series` in `cr_common.py`, an exact replica of `scearl/backtest.py`).
- **MTM**: every traded position is marked at each close of its holding window, pays 10 basis points
  at entry and at exit, open positions are equally weighted, and idle trading days earn zero
  (`mtm_series`; checked against a loop implementation).
- **Bootstrap**: paired stationary bootstrap over the days of the daily series, mean block 10,
  2,000 resamples (`stationary_boot_gap`).
- **LLMOnly** queries the LLM with each candidate's own relation. The released baseline
  `scearl.policy.baseline_llm_only` sent every payload as `relation=supplies_to`; `cr_llmdir.json`
  keeps both versions.

## Re-running

The 500-stock decision streams are derived files that the release omits; build them first with the
release's own scripts, which also write the 500-stock MDGNN, PPO and Random actions used by
`cr_table1.py`:

```bash
cd release
python scripts/aaai_fullscale_clean_edges.py   # graph drift report that aaai_fullscale_clean.py reads
python scripts/aaai_fullscale_pretest.py   # point-in-time stream and main_actions.npz
python scripts/aaai_fullscale_clean.py     # train-only stream and the six yearly fold streams
cd ..
```

Then, from the supplement folder (each script changes into `release/` itself):

```bash
python analysis/camera_ready/scripts/cr_firsthop.py
python analysis/camera_ready/scripts/cr_decompose.py
python analysis/camera_ready/scripts/cr_llmdir.py
python analysis/camera_ready/scripts/cr_llmrel.py
python analysis/camera_ready/scripts/cr_llmonly.py
python analysis/camera_ready/scripts/cr_table1.py
python analysis/camera_ready/scripts/cr_materiality.py
python analysis/camera_ready/scripts/cr_accounting.py
python analysis/camera_ready/scripts/cr_audit_mtm.py
python analysis/camera_ready/scripts/cr_deep.py
python analysis/camera_ready/scripts/fig_cr.py   release/outputs/reported analysis/camera_ready/outputs out
python analysis/camera_ready/scripts/verify_cr.py release/outputs/reported analysis/camera_ready/outputs main.tex
```

`SCEARL_RELEASE`, `SCEARL_CR_OUT` and `SCEARL_CR_CACHE` override the release folder, the output
folder and a small cache of event indices. We checked that every anchor reproduces exactly from
this package, with the 500-stock streams rebuilt as above. The one number that moves is the
500-stock selective logistic, which we attribute to the scikit-learn version: our re-run gives the
published Sharpe of 1.77 with 40,218 trades instead of 40,252, and Table 1 reports the MTM of these
re-run trades.
