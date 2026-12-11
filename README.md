# SC-EARL

Code and data for the paper

> **SC-EARL: Trusting LLM Confidence, Not Direction, in Event-Anomaly Propagation on Point-in-Time Supply-Chain Graphs**<br>
> Jianyu Xiang, Ziye Wang and Changyuan Chen<br>
> 4th Workshop on Automated Spatial and Temporal Anomaly Detection (ASTAD) at AAAI-27

An abnormal return at one firm is often the first trace of a shock that propagates to its suppliers
and customers. SC-EARL splits the response into two judgments. The direction of the move comes from
a lead–lag graph estimated only on data before the test period, and the confidence of a frozen
large language model decides whether to act at all. Across two Chinese A-share universes of 30 and
500 stocks and eleven walk-forward folds, the LLM's direction fails while its confidence gates
stably, because the confidence encodes graph structure; a first-hop rule without any LLM matches
it. A look-ahead audit shows that price graphs fitted on the full sample inflate out-of-sample
Sharpe ratios three- to six-fold.

This is research code for scientific verification, not investment advice or a trading product.

## What is here

| Folder | Contents |
|---|---|
| `release/` | The pipeline in `scearl/`, with the LLM prompt in `scearl/agent.py`; experiment scripts and configurations; derived data, namely events, point-in-time graphs and walk-forward splits; the frozen table of LLM answers in `data_frozen_reasoner/`; and every run output behind a reported number in `outputs/reported/`, indexed in `RESULTS_INDEX.md`. `release/README.md` describes the environment and the experiments. |
| `analysis/` | Read-only analyses for the submitted version: graph rebuilds, figures and number checks, described in `analysis/README.md`. |
| `analysis/camera_ready/` | The analyses behind every number that the camera-ready version adds or changes, with a map from each table and figure to its files in `analysis/camera_ready/README.md`. |

No script calls a network or an LLM. The LLM's answers are replayed from the frozen table, which
holds only payload hashes, directions and confidences, so every result is deterministic.

## Price data

The daily back-adjusted closing prices, `prices.csv` in each `release/data_*` folder, are not
redistributed here, because they remain subject to the terms of their original providers; see
`release/DATA_LICENSE.md`. The experiments use two distinct files:

| Panel | Folders | Tickers | Trading days |
|---|---|---|---|
| 30 stocks | `data_cleangraph30`, `data_cleangraph30_pretest`, `data_uploaded` | 30 Shenzhen main-board large caps, 000001 to 000938 | 2022-01-04 to 2023-12-29, 484 days |
| 500 stocks | `data_cleanfull`, `data_fullsample_audit` | 500 names with complete history | 2018-01-02 to 2025-12-31, 1,942 days |

Each file has a `date` column followed by one column of back-adjusted closes per six-digit ticker,
and `release/MANIFEST.sha256` lists the checksums of the exact files we used. Public sources such as
the Sina daily series in `akshare` use a different adjustment base. Their daily returns agree with
ours to within about 5e-4 around dividend dates, which is close but does not reproduce the reported
numbers to the last digit.

Without the price files you can still inspect every reported result in `release/outputs/reported/`
and `analysis/camera_ready/outputs/`, redraw the figures from them, and read every decision rule;
re-running the backtests needs the prices.

## Reproducing

The reported environment is Python 3.11, and `release/requirements-lock.txt` pins the versions we
used. `release/README.md` gives the commands for the experiments, and
`analysis/camera_ready/README.md` gives the order in which to run the camera-ready analyses. Each
camera-ready loader first reproduces a published anchor, such as the 30-stock main split with a
Sharpe ratio of 1.4364 on 472 trades, and stops with an error if it cannot.

## Citation

```bibtex
@inproceedings{xiang2027scearl,
  title     = {{SC-EARL}: Trusting {LLM} Confidence, Not Direction, in Event-Anomaly Propagation on Point-in-Time Supply-Chain Graphs},
  author    = {Xiang, Jianyu and Wang, Ziye and Chen, Changyuan},
  booktitle = {AAAI-27 Workshop on Automated Spatial and Temporal Anomaly Detection (ASTAD)},
  year      = {2027}
}
```

## License

The code is released under the MIT License in `LICENSE`. Author-created data, namely derived
graphs, events, splits and the frozen LLM answers, are released under CC BY 4.0, as
`release/DATA_LICENSE.md` describes.
