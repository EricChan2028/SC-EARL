<div align="center">

# SC-EARL

### Trusting LLM Confidence, Not Direction, in Event-Anomaly Propagation on Point-in-Time Supply-Chain Graphs

**Jianyu Xiang**<sup>1</sup> &nbsp;·&nbsp; **Ziye Wang**<sup>1</sup> &nbsp;·&nbsp; **Changyuan Chen**<sup>2,3</sup>

<sup>1</sup>Eastern Michigan University &nbsp;&nbsp; <sup>2</sup>Yale University &nbsp;&nbsp; <sup>3</sup>The University of Hong Kong

**4th Workshop on Automated Spatial and Temporal Anomaly Detection (ASTAD) at AAAI-27**

<img src="https://img.shields.io/badge/AAAI--27-ASTAD%20Workshop-0b5cad" alt="ASTAD Workshop at AAAI-27">
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-2ea44f" alt="Code: MIT"></a>
<a href="release/DATA_LICENSE.md"><img src="https://img.shields.io/badge/data-CC%20BY%204.0-e8590c" alt="Data: CC BY 4.0"></a>
<img src="https://img.shields.io/badge/python-3.11-3776ab?logo=python&logoColor=white" alt="Python 3.11">
<img src="https://img.shields.io/badge/LLM-replayed%20offline-7048e8" alt="LLM answers replayed offline">

[**Key findings**](#key-findings) &nbsp;·&nbsp; [**Method**](#method) &nbsp;·&nbsp; [**Results**](#main-results) &nbsp;·&nbsp; [**Quick start**](#quick-start) &nbsp;·&nbsp; [**Data**](#data) &nbsp;·&nbsp; [**Citation**](#citation)

</div>

<br>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="SC-EARL pipeline: event detection, point-in-time k-hop activation, LLM materiality gate and constrained fusion">
</p>

> **TL;DR** &nbsp; Asked how a supply-chain shock will move a neighbor's stock, a frozen LLM gets the
> direction wrong, yet its confidence gates stably, because the confidence encodes graph structure:
> a first-hop rule without any LLM does as well. Price graphs fitted on the full sample, meanwhile,
> inflate out-of-sample Sharpe ratios three- to six-fold.

## News

- **2026-12** &nbsp; SC-EARL is accepted at the 4th ASTAD Workshop at AAAI-27.
- **2026-12** &nbsp; Code, data, the frozen LLM answers and every result file behind a reported number are released.

## Key findings

<table>
<tr>
<td width="33%" valign="top">

### Direction fails

The LLM reads `buys_from`, a label that only marks a negative lead–lag correlation, as shared
fortunes: its directional edge there is negative in **all 13** training windows. Where training lets
its direction veto trades, the Sharpe ratio falls in **all three** such folds.

</td>
<td width="33%" valign="top">

### Confidence gates

The confidence admits only first-hop links and mostly skips industry peers. Gating on it beats the
ungated graph direction in **all 11** walk-forward folds, yet a first-hop rule without any LLM
matches it, and the confidence does not predict which neighbors move abnormally, with an
**AUC of 0.50**.

</td>
<td width="33%" valign="top">

### Full-sample graphs leak

Price graphs fitted on the whole sample lift held-out Sharpe from **1.44 to 4.20** at 30 stocks and
from **0.98 to 5.81** at 500, because 92% and 99.6% of the edges they add carry the test period's
sign. Estimation windows belong to the evaluation protocol.

</td>
</tr>
</table>

<details>
<summary><b>Abstract</b></summary>
<br>

An abnormal return at one firm, or event anomaly, is often the first trace of a shock propagating to
its suppliers and customers. Early warning for these firms takes two judgments: materiality, whether
the shock will matter to a firm, and direction, which way it will push its price. However, most
existing systems fold both into one learned predictor of direction, the very quantity a regime
change is most likely to overturn. A second weakness is look-ahead: a price-derived graph fitted on
the full sample sees the test period. In this work, we separate the two judgments on a point-in-time
supply-chain graph, estimated only from data before the test period. Our pipeline, SC-EARL, asks a
frozen large language model (LLM) for a direction and a confidence, takes direction from the graph,
and uses the confidence only to gate materiality. Across two Chinese A-share universes of 30 and 500
stocks, eleven walk-forward folds and four LLM tiers, the LLM's direction fails while its confidence
holds, because the confidence encodes graph structure. The direction misreads relation labels that
only encode a lead–lag sign, and where training lets it veto trades it lowers the Sharpe ratio. The
confidence passes only first-hop links, mostly skipping industry peers: gating on it beats the
ungated graph direction in all eleven folds, yet a rule without any LLM that trades the same links
matches it, and neither predicts which neighbors move abnormally. A look-ahead audit shows that
full-sample graphs inflate out-of-sample Sharpe three- to six-fold, as 92% and 99.6% of the edges
they add carry the test period's sign. We offer a diagnosis, a baseline and an evaluation standard,
not a trading product.

</details>

## Method

| Step | What happens |
|:---|:---|
| **A. Event anomaly detection** | An abnormal return outside a 20-day band marks an event at the source firm. |
| **B1. Point-in-time k-hop activation** | A lead–lag graph, fitted only on data before the test period, propagates the shock up to three hops; the sign of the propagated potential gives the graph direction. |
| **B2. LLM materiality gate** | A frozen LLM sees only the event type, the relation, the hop and the link strength, with no ticker and no date, and returns a direction and a confidence κ. |
| **C. Constrained fusion** | The trade follows the graph direction when κ ≥ η. The LLM's direction can only scale a trade down when it disagrees, by a factor λ chosen on training data. |

## Main results

<table>
<thead>
<tr>
<th rowspan="2" align="left">Method</th>
<th colspan="3">30 stocks, test 2023 H2</th>
<th colspan="3">500 stocks, test 2024–25</th>
</tr>
<tr>
<th>Sharpe</th><th>MTM</th><th>Trades</th>
<th>Sharpe</th><th>MTM</th><th>Trades</th>
</tr>
</thead>
<tbody>
<tr><td><b>SC-EARL, gated</b></td><td align="right"><b>1.44</b></td><td align="right"><b>0.84</b></td><td align="right">472</td><td align="right"><b>0.98</b></td><td align="right"><b>−0.09</b></td><td align="right">25.6k</td></tr>
<tr><td>First-hop rule, no LLM</td><td align="right">0.79</td><td align="right">0.65</td><td align="right">486</td><td align="right">1.01</td><td align="right">−0.06</td><td align="right">33.5k</td></tr>
<tr><td>GraphOnly, ungated</td><td align="right">−2.59</td><td align="right">−2.69</td><td align="right">2,179</td><td align="right">−1.89</td><td align="right">−3.68</td><td align="right">934.9k</td></tr>
<tr><td>LLMOnly</td><td align="right">2.41</td><td align="right">0.39</td><td align="right">909</td><td align="right">−0.57</td><td align="right">−0.34</td><td align="right">100.0k</td></tr>
<tr><td>MDGNN</td><td align="right">−4.07</td><td align="right">−2.05</td><td align="right">2,179</td><td align="right">−3.00</td><td align="right">−2.13</td><td align="right">934.7k</td></tr>
<tr><td>Free PPO</td><td align="right">−0.10</td><td align="right">−1.32</td><td align="right">2,179</td><td align="right">1.74</td><td align="right">0.60</td><td align="right">934.9k</td></tr>
<tr><td>Selective logistic</td><td align="right">3.10</td><td align="right">−1.31</td><td align="right">388</td><td align="right">1.77</td><td align="right">−0.12</td><td align="right">40.3k</td></tr>
<tr><td>Random</td><td align="right">0.34</td><td align="right">−1.51</td><td align="right">1,472</td><td align="right">−9.91</td><td align="right">−13.39</td><td align="right">622.9k</td></tr>
<tr><td>BuyHold</td><td align="right">−5.22</td><td align="right">−2.36</td><td align="right">2,179</td><td align="right">1.74</td><td align="right">0.60</td><td align="right">934.9k</td></tr>
</tbody>
</table>

**Sharpe** follows Eq. (1) of the paper: each decision's profit, net of 10 basis points charged once,
is spread over the three days after its event, and each day's return averages all live candidates,
with abstentions counted as zero. **MTM** marks every position to market each day, with 10 basis
points at entry and at exit. Gating lifts the graph direction well above its ungated version,
but the first-hop rule earns about as much, and marked to market the 500-stock book is flat. The
selective logistic model leads the 30-stock split but loses that lead marked to market. The paper
adds walk-forward folds, day-level bootstrap intervals, placebo targets and stress tests.

<p align="center">
  <img src="assets/structure.png" width="100%" alt="Direction fails, structure gates">
  <br>
  <em><b>Direction fails, structure gates.</b> (a) The LLM's directional edge by relation in every
  training and test window. (b) Gates on the same graph direction at matched trade count, on the
  30-stock main split and over its five folds. (c) SC-EARL against the first-hop rule in every fold, in
  Eq. (1) and marked to market.</em>
</p>

<p align="center">
  <img src="assets/audit.png" width="100%" alt="The graph look-ahead audit">
  <br>
  <em><b>The look-ahead audit.</b> (a) Held-out Sharpe of SC-EARL under three estimation windows for the
  graph. (b) How often the edges that the full-sample fit adds, keeps or drops carry the test window's
  lead–lag sign. (c) Walk-forward Sharpe at 30 stocks with the full-sample graph and with graphs
  refitted before each fold.</em>
</p>

## Quick start

```bash
git clone https://github.com/EricChan2028/SC-EARL.git
cd SC-EARL/release
python -m venv .venv && source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
python scripts/release_smoke_test.py
```

The smoke test rebuilds the 30-stock main split end to end, from data loading through the
point-in-time graph, the frozen-LLM lookup and train-only fusion fitting to cost accounting. It
should report `"ok": true` with a Sharpe ratio of 1.436426 on 472 trades. No step calls a network or
an LLM: the LLM's answers are replayed from a frozen table, so every result is deterministic.

## Reproducing the paper

```bash
cd release

# 30-stock point-in-time battery: bootstraps, ablations, gates, LLM tiers, horizons
python scripts/aaai_pt_core.py --part all
python scripts/aaai_pt_gatewf.py
python scripts/aaai_pt_baselines.py
python scripts/aaai_pt_llmfamily.py
python scripts/aaai_pt_horizon.py
python scripts/aaai_pt_regimediag.py

# 500-stock graphs, streams and walk-forward folds (CPU- and memory-intensive)
python scripts/aaai_fullscale_clean_edges.py
python scripts/aaai_fullscale_pretest.py
python scripts/aaai_fullscale_clean.py
python scripts/aaai_selective_logistic_threshold_audit.py
```

The camera-ready analyses, namely the first-hop controls, marked-to-market accounting, materiality
and placebo tests, are listed with their run order in
[`analysis/camera_ready/README.md`](analysis/camera_ready/README.md). Every reported number has its
result file in `release/outputs/reported/`, indexed in
[`release/RESULTS_INDEX.md`](release/RESULTS_INDEX.md).

## Data

| Folder in `release/` | Contents |
|:---|:---|
| `data_cleangraph30_pretest/` | 30 stocks: prices, events and the point-in-time graph behind the main results |
| `data_cleangraph30/` | 30 stocks with the strict train-only graph |
| `data_cleanfull/` | 500 stocks: prices, events, and the strict and yearly point-in-time graphs |
| `data_fullsample_audit/` | 500 stocks with the full-sample graph, kept only for the look-ahead audit |
| `data_uploaded/` | the announcement-aligned 30-stock provenance subset |
| `data_frozen_reasoner/` | the frozen LLM answers: payload hash to direction and confidence |

| Panel | Tickers | Trading days |
|:---|:---|:---|
| 30 stocks | 30 Shenzhen main-board large caps, 000001 to 000938 | 2022-01-04 to 2023-12-29, 484 days |
| 500 stocks | 500 names with complete history | 2018-01-02 to 2025-12-31, 1,942 days |

Prices are daily back-adjusted closes from public market-data providers, included for research
verification, and they keep the terms of those providers and of the exchanges. Events are
abnormal-return events detected statistically, not curated news labels. `release/MANIFEST.sha256`
holds the checksum of every release file, so `sha256sum -c MANIFEST.sha256` inside `release/`
confirms an intact copy. Public sources such as `akshare` use a different adjustment base, so
panels extended with them will not reproduce the reported numbers to the last digit.

## Repository structure

```text
SC-EARL/
├── release/                       pipeline, data and reported results
│   ├── scearl/                    graph activation, LLM reasoner, fusion policy, backtest
│   ├── scripts/                   every experiment in the paper
│   ├── configs/                   experiment configurations
│   ├── data_*/                    price panels, events, graphs, frozen LLM answers
│   └── outputs/reported/          every result file behind a reported number
├── analysis/                      analyses for the submitted version
│   └── camera_ready/              analyses added for the camera-ready version
└── assets/                        figures for this page
```

## Citation

```bibtex
@inproceedings{xiang2027scearl,
  title     = {{SC-EARL}: Trusting {LLM} Confidence, Not Direction, in Event-Anomaly
               Propagation on Point-in-Time Supply-Chain Graphs},
  author    = {Xiang, Jianyu and Wang, Ziye and Chen, Changyuan},
  booktitle = {AAAI-27 Workshop on Automated Spatial and Temporal Anomaly Detection (ASTAD)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). Author-created data, namely graphs, events,
splits and the frozen LLM answers, are released under CC BY 4.0; the price records keep their
providers' terms, as [`release/DATA_LICENSE.md`](release/DATA_LICENSE.md) describes.

This is research code for scientific verification, not investment advice or a trading product.
Questions and bug reports are welcome as GitHub issues.
