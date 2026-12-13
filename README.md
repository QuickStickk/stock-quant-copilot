# 📈 stock-quant-copilot

An automated **Quantitative ML & RAG Stock Research Copilot** combining point-in-time market fundamentals, `FinBERT` news sentiment, `LightGBM` cross-sectional stock ranking, and textbook-grounded bull/bear thesis generation.

> ⚠️ **Disclaimer:** This repository is strictly for **educational, software engineering, and quantitative research purposes**. Nothing in this codebase or its generated reports constitutes financial, investment, or trading advice.

## 🏗️ Pipeline Architecture
1. **`src/ingest/`** — Daily split-adjusted OHLCV (`yfinance`) & point-in-time SEC EDGAR filings
2. **`src/features/`** — Momentum, volatility, fundamental ratios, & `FinBERT` sentiment scores
3. **`src/models/`** — Walk-forward `LightGBM` ranker predicting 20-day excess return vs. `SPY`
4. **`src/backtest/`** — Fee-penalized portfolio simulation vs. S&P 500 benchmark
5. **`src/copilot/`** — Textbook RAG checklist + automated Bull/Bear markdown reports

## 🚀 Quickstart
```bash
uv sync
uv run python src/ingest/prices.py