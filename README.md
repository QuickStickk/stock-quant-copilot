# 📈 stock-quant-copilot

![CI](https://github.com/QuickStickk/stock-quant-copilot/actions/workflows/ci.yml/badge.svg)

A leak-free **Walk-Forward Quantitative ML Stock Ranking & Backtesting Engine** built with `Polars` and `LightGBM`, benchmarking cross-sectional S&P 500 equity selection against `SPY`.

> ⚠️ **Disclaimer:** Strictly for **educational, software engineering, and quantitative research purposes**. Nothing in this repository constitutes financial or investment advice.

## 🏗️ V1 Pipeline Architecture
1. **`src/ingest/prices.py`** — Downloads split/dividend-adjusted daily OHLCV (`yfinance`) across a 35-stock multi-sector S&P 500 universe + `SPY`.
2. **`src/features/technicals.py`** — Computes strictly backward-looking momentum, volatility, RSI-14, and volume z-scores with `pytest` anti-leakage verification.
3. **`src/models/ranker.py`** — Expands training folds year-by-year (`LGBMRanker`) with a **21-trading-day embargo** to prevent overlapping target leakage.
4. **`src/backtest/simulator.py`** — Simulates equal-weight Top-5 20-day rebalancing net of **20 bps** round-trip turnover fees vs. `SPY`.

## 📊 Out-of-Sample Walk-Forward Results (`2022-01-03` → `2026-11-12`)

| Metric | Quant-ML Top 5 (Net of 20 bps) | `SPY` Benchmark |
|---|---|---|
| **$10,000 Grows To** | **$23,495.08** | $15,729.98 |
| **Annualized Return (CAGR)** | **18.96%** | 9.64% |
| **Annualized Sharpe Ratio** | **0.89** | 0.69 |
| **Max Drawdown** | **-17.10%** | -18.99% |
| **20d Win Rate vs. `SPY`** | **58.1%** | -- |

* **Research Caveats:** The fixed 35-ticker universe reflects current sector leaders (introducing survivorship bias relative to historical index constituents), and pure technical signals experienced regime inversion in 2026 (`-0.0602` Rank IC vs. `+0.0221` 5-year mean IC).

## 🚀 Quickstart

```bash
uv sync
uv run python src/ingest/prices.py
uv run python src/features/technicals.py
uv run python src/models/ranker.py
uv run python src/backtest/simulator.py
```

## 🗺️ V2 Roadmap
- [ ] Point-in-time SEC EDGAR fundamental valuation & quality factors
- [ ] `FinBERT` headline news sentiment scoring
- [ ] Textbook-grounded RAG Bull/Bear thesis report generator
