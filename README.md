# 📈 stock-quant-copilot

![CI](https://github.com/QuickStickk/stock-quant-copilot/actions/workflows/ci.yml/badge.svg)

A walk-forward stock-ranking and backtesting engine built with `Polars` and
`LightGBM`, with point-in-time SEC EDGAR fundamentals and an ablation that
reports a **negative result**.

> ⚠️ **Disclaimer:** Strictly for **educational, software engineering, and quantitative research purposes**. Nothing in this repository constitutes financial or investment advice.

**[▶ Open the interactive dashboard](https://quickstickk.github.io/stock-quant-copilot/)**
— a report card per company, a quality-vs-cheapness map, and the `$10,000`
replay with a start-day slider, each metric explained in plain English.

## 🔬 The result

On 35 hand-picked S&P 500 leaders with a 20-trading-day horizon, **no model
here shows a ranking edge that stands out from noise**, and adding quarterly
fundamentals and market-regime features did not change that.

- The bar: the 95th percentile of 20 models trained on shuffled labels is a mean
  rank IC of **+0.027** (measured with the V2 feature set).
- V1 (price and volume only) scores **+0.022**. V2 (plus fundamentals and regime)
  scores **+0.008**.
- V2 failed all five checks of a pass rule fixed before any V2 result existed.

Full scoreboard: **[reports/v2_phase1_ablation.md](reports/v2_phase1_ablation.md)**

### Rank IC, out of sample (`2022-01-03` → `2026-11-12`)

Rank IC is the daily correlation between predicted and realised order; 0 means
no skill. 2026 is a partial year.

| Model | 2022 | 2023 | 2024 | 2025 | 2026 | Mean |
|---|---|---|---|---|---|---|
| V1 (technicals) | +0.003 | +0.045 | +0.056 | +0.067 | -0.060 | **+0.022** |
| V1 + fundamentals | -0.078 | -0.015 | +0.097 | +0.021 | -0.039 | -0.003 |
| V1 + regime | -0.005 | +0.016 | +0.076 | +0.073 | -0.026 | +0.027 |
| V2 (all) | -0.046 | -0.019 | +0.104 | +0.042 | -0.042 | **+0.008** |
| Volatility only, no model | -0.011 | +0.130 | +0.138 | +0.117 | -0.028 | +0.069 |

Shuffled labels, 20 runs: -0.015 to +0.029.

### Portfolios: median [min, max] over all 20 possible start days

Top 5, equal weight, 20-day hold, 20 bps turnover fee. Drawdown is marked daily.
Sharpe subtracts no risk-free rate.

| Portfolio | Net CAGR | Net Sharpe | Max drawdown |
|---|---|---|---|
| V1 (technicals) | 27.4% [13.9%, 35.0%] | 1.22 [0.65, 1.51] | -26.2% [-35.1%, -17.7%] |
| V1 + fundamentals | 17.5% [10.9%, 24.1%] | 0.80 [0.57, 1.10] | -32.8% [-42.8%, -22.2%] |
| V1 + regime | 25.7% [13.1%, 34.2%] | 1.08 [0.62, 1.48] | -26.9% [-36.1%, -23.5%] |
| V2 (all) | 21.9% [11.7%, 28.7%] | 0.99 [0.60, 1.26] | -34.8% [-41.5%, -24.3%] |
| Volatility only | 29.0% [22.7%, 35.8%] | 1.15 [0.97, 1.39] | -31.8% [-35.2%, -25.3%] |
| **Equal weight, all 35** (no fees) | 17.8% [15.9%, 18.8%] | **1.34** [1.22, 1.49] | **-16.1%** [-16.3%, -15.9%] |
| `SPY` (no fees) | 11.4% [9.6%, 12.9%] | 0.80 [0.65, 0.91] | -22.2% [-24.5%, -22.1%] |

### What this corrects

An earlier version of this README quoted one backtest: 18.96% CAGR and -17.10%
max drawdown. That was a single start day, with drawdown measured only on
rebalance dates. The same V1 model ranges from 13.9% to 35.0% CAGR depending on
the start day alone, and its median daily-marked drawdown is -26.2%.

- **Part of the lead over `SPY` is the universe itself.** Holding all 35 names
  equally, with no model, returns 17.8% against 11.4%, at the best Sharpe and
  smallest drawdown in the table.
- **Sorting by volatility alone beats every model on rank IC.** It is probably an
  artifact of choosing today's winners, many of them volatile, but that has not
  been tested.

## 🧪 V2 Phase 1: point-in-time fundamentals + regime

**Added:** return on equity, pretax margin, revenue growth, debt-to-assets and
earnings yield from SEC EDGAR filings, plus `SPY` volatility and trend with
interaction terms.

**Guards against look-ahead and bad data:**

- A filing is usable from the trading day *after* its `filed` date.
- Each row uses only facts already filed; restatements never rewrite history.
- Share counts are matched to Yahoo's split-adjusted prices.
- Values are left empty rather than guessed: across spin-offs, mismatched XBRL
  tags and large prior-year restatements, and after 150 days without a filing.

**Why it may not have helped.** These are explanations consistent with the
result, not tested findings:

- Quarterly figures change about four times a year, a slow signal for a 20-day
  target.
- With 35 names the daily ranking is very noisy, so the noise band is wide.
- All 35 are large companies that survived and did well, which leaves little of
  the quality and value spread that fundamentals are meant to capture.

**Known gaps:** Visa has no share count in SEC's data; NEE and SO stop at their
Q1 2026 filings; debt ratios are omitted for JPM, BAC, GS, CAT and DE. Headline values
for only a few companies have been sanity-checked; none were audited against
the filing documents.

The features were not tuned after seeing the result.

## 🏗️ Pipeline

| Step | Module | What it does |
|---|---|---|
| 1 | `src/ingest/prices.py` | Daily OHLCV for 35 stocks + `SPY` (`yfinance`) |
| 2 | `src/features/technicals.py` | Backward-looking momentum, volatility, RSI, volume |
| 3 | `src/models/ranker.py` | Walk-forward `LGBMRanker`, 21-trading-day embargo |
| 4 | `src/backtest/simulator.py` | Single-start-day Top-5 backtest (V1) |
| 5 | `src/ingest/point_in_time.py` | SEC fundamentals as known on each filing date |
| 6 | `src/features/dataset.py` | As-of join, daily ranks, regime features |
| 7 | `src/backtest/ablation.py` | V1 vs V2 with baselines and the pass rule |

`src/ingest/fundamentals.py` fetches and caches SEC Company Facts, and on its own
writes an [XBRL tag coverage audit](reports/step0_tag_coverage.md).

## 🚀 Quickstart

```bash
uv sync
uv run python src/ingest/prices.py
uv run python src/features/technicals.py
uv run python src/models/ranker.py
uv run python src/backtest/simulator.py
```

For V2, copy `.env.example` to `.env` and put your own contact in
`SEC_EDGAR_USER_AGENT` (SEC requires it). `.env` is gitignored.

```bash
uv run --env-file .env python src/ingest/point_in_time.py
uv run python src/features/dataset.py
uv run python src/backtest/ablation.py
```

Raw data is not committed. `docs/data.json`, which the dashboard reads, holds
derived figures, including rebased prices. To rebuild and preview it:

```bash
uv run python src/site/export_data.py
uv run python -m http.server --directory docs
```

The figures above use data downloaded on 2026-12-13;
a later download will differ somewhat, because adjusted prices and filings change.

## 🗺️ Roadmap

- [x] Point-in-time SEC EDGAR fundamentals and regime features (negative result)
- [ ] An unbiased, point-in-time stock universe, which needs better data than the
  free Yahoo source used here
- [ ] `FinBERT` headline sentiment, only with a pass rule fixed beforehand
- [ ] RAG-grounded bull/bear thesis reports
