# Put your real A-share CSVs here

Then run:

```bash
python scripts/run_experiment.py --config configs/uploaded.yaml --tag real
python scripts/run_multiseed.py  --config configs/uploaded.yaml --seeds 5
```

## prices.csv  (REQUIRED)

Daily hfq-adjusted close. Rows = trading days, columns = 6-digit tickers.

```
date,600519,000001,000333
2022-01-04,1860.5,16.8,85.2
2022-01-05,1845.2,16.9,84.7
```

- first column header must be `date`, format `YYYY-MM-DD`
- hfq-adjusted close; missing values may be blank/NaN (forward-filled)
- suggested: 2022-01-01 .. 2023-12-31, 30-100 stocks (CSI300 subset)

akshare one-liner per stock:
`ak.stock_zh_a_hist(symbol=code, period="daily", start_date="20220101", end_date="20231231", adjust="hfq")`
keep columns `日期`(->date) and `收盘`(->the ticker column).

## supply_chain.csv  (optional but recommended -- the "supply-chain KG" evidence)

```
src,dst,relation,weight
600519,000858,supplies_to,0.8
000333,002050,buys_from,0.6
```

- directed `src -> dst`
- relation in {supplies_to, buys_from, same_industry, co_holder}
- weight in [0,1] (use 1.0 if unknown)
- source: annual-report top-5 suppliers/customers, or Wind/iFinD supply-chain export

If absent: a data-driven lead-lag + correlation proxy graph is built automatically.

## events.csv  (optional but recommended -- the "event-driven" evidence)

```
date,ticker,etype,sign,magnitude
2022-03-15,600519,major_contract,1,0.04
2022-05-20,000333,guidance_cut,-1,0.06
```

- etype in {major_contract, production_halt, price_hike, capacity_expansion, guidance_cut}
- sign +1/-1 (optional; inferred from etype if omitted)
- magnitude = announcement-day absolute abnormal return in [0,0.12]
  (optional; computed from prices if omitted)
- source: ak.stock_notice_report / ak.stock_zh_a_disclosure_report_cninfo, title keyword -> etype

If absent: events are detected statistically from abnormal returns in prices.csv.

## Optional: real Qwen LLM agent
In `configs/uploaded.yaml` set `agent.provider: qwen` and export your key:
```bash
export DASHSCOPE_API_KEY=sk-...
```
Calls are cached on disk and only fire on (sparse) events, so cost stays low.
