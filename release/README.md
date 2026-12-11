# SC-EARL — Anonymous AAAI-27 Code and Data Supplement

SC-EARL studies event-driven trading under regime shift using a point-in-time
lead-lag graph and an LLM-derived materiality gate. The released implementation
matches the anonymous paper:

- graph polarity determines trade direction;
- frozen LLM confidence determines selective exposure;
- the graph is fitted only with returns available before deployment;
- all reported returns include 10 bps one-way transaction cost unless labeled
  gross;
- the strongest logistic selector is evaluated with thresholds fixed before
  each test interval.

This package is for scientific verification. It is not investment advice or a
trading product.

## Privacy and offline behavior

No credential, endpoint token, personal path, raw free-text LLM cache, or
identity metadata is included.

`agent.provider: frozen` is the default for paper reproduction. The files in
`data_frozen_reasoner/` contain only payload hashes, directions, confidences,
and empty rationale fields. They contain no prompt text, ticker, date, or
company identity. A missing hash raises an error; the released workflow never
falls back to a network call.

## Environment

The reported environment is Python 3.11.7. For the closest reproduction:

```bash
python -m venv .venv
# activate .venv using the command for your operating system
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

`requirements.txt` gives portable lower bounds; `requirements-lock.txt` records
the exact package versions used for the paper.

## Fast integrity test

From this directory:

```bash
python scripts/release_smoke_test.py
```

Expected anchor:

```text
ok=true
Sharpe=1.436426
n_traded=472
hit_rate=0.514831
provider=frozen
```

The test exercises data loading, point-in-time graph activation, frozen
reasoner lookup, train-only fusion fitting, test actions, and transaction-cost
accounting.

## Main reproduction workflows

### 30-stock point-in-time battery

```bash
python scripts/aaai_pt_core.py --part all
python scripts/aaai_pt_gatewf.py
python scripts/aaai_pt_baselines.py
python scripts/aaai_pt_llmfamily.py
python scripts/aaai_pt_horizon.py
python scripts/aaai_pt_regimediag.py
```

The fast smoke test is sufficient to validate the headline 30-stock row. The
full battery adds bootstraps, ablations, PPO seeds, selector comparisons,
walk-forward folds, reasoner variants, and horizon/timing analyses.

### 500-stock point-in-time and walk-forward battery

Derived columnar streams are intentionally omitted because they are large and
can be regenerated from the bundled data:

```bash
python scripts/aaai_fullscale_clean_edges.py
python scripts/aaai_fullscale_pretest.py
python scripts/aaai_fullscale_clean.py
python scripts/aaai_selective_logistic_threshold_audit.py
```

The first command reproduces the full-sample graph as an audit, then rebuilds
strict train-only and yearly pre-test graphs. The second builds the primary
pre-test stream. The third builds yearly walk-forward streams. The final audit
fits selective-logistic thresholds before every test interval.

The 500-stock pipeline is CPU- and memory-intensive. `--skip-ppo` and
`--skip-mdgnn` can be used when validating data, graph, fusion, and baseline
rows without retraining those controls.

## Data layout

```text
data_cleangraph30_pretest/  primary 30-stock prices, events, and pre-test graph
data_cleangraph30/          strict train-only 30-stock graph sensitivity
data_cleanfull/             500-stock prices/events plus strict and yearly graphs
data_fullsample_audit/      full-window graph retained only for leakage audit
data_uploaded/              announcement-aligned 30-stock provenance subset
data_frozen_reasoner/       privacy-minimized deterministic reasoner outputs
```

The statistically detected event labels are abnormal-return events, not curated
news labels. Announcement matching is a post-hoc provenance check and is not
used to form the test-return labels.

## Source layout

```text
configs/                    experiment configurations
scearl/kg.py                signed k-hop graph activation, paper Eq. (2)
scearl/agent.py             structured reasoner, paper Eqs. (3)–(4)
scearl/fusion_policy.py     constrained selector, paper Eqs. (5)–(6)
scearl/env.py               event decision stream and reward
scearl/backtest.py          costs, daily aggregation, and metrics
scripts/                    paper experiments and release checks
outputs/reported/           selected immutable result files in the ZIP
```

## Result boundaries

The released evidence supports a constrained mechanism, not uniform dominance:

- the LLM direction is unstable across regimes;
- LLM confidence is useful as an ordering/materiality signal;
- a deployable selective logistic baseline remains competitive and sometimes
  wins;
- full-sample graph fitting inflates apparent out-of-sample Sharpe;
- latency, transaction cost, horizon, model choice, and universe selection are
  binding limitations.

## Licensing

See `LICENSE` for code and `DATA_LICENSE.md` for the distinction between
author-generated annotations/graphs and third-party market records.
