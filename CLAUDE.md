# CLAUDE.md — Project Rules & Context for `stock-quant-copilot`

## Project Overview
A leak-free Walk-Forward Quantitative ML Stock Ranking & Backtesting Engine in Python 3.12 (`Polars` + `LightGBM`), benchmarking cross-sectional S&P 500 stock selection (35 sector leaders) against `SPY`.

## Environment & Mandatory Commands (Always use `uv`)
- Install packages: `uv add <pkg>` (or `uv add --dev <pkg>`) — NEVER use raw `pip`.
- Run pipeline in order:
  1. `uv run python src/ingest/prices.py`
  2. `uv run python src/features/technicals.py`
  3. `uv run python src/models/ranker.py`
  4. `uv run python src/backtest/simulator.py`
- V2 and dashboard (after the above):
  1. `uv run --env-file .env python src/ingest/point_in_time.py`
  2. `uv run python src/features/dataset.py`
  3. `uv run python src/backtest/ablation.py`
  4. `uv run python src/site/export_data.py` (writes `docs/data.json`)
- `docs/` is the public GitHub Pages site: static HTML/CSS/JS, no build step.
  `data.json` must stay under 600 KB, hold no `.env` values, and publish prices
  rebased to 100 only. Regenerate it with the exporter; never edit it by hand.
- Quality gate (MUST pass with zero errors before finishing any task):
  - `uv run ruff check --fix .`
  - `uv run pytest`

## Token & Context Hygiene (STRICT)
- NEVER read or print `uv.lock`, `.venv/`, or raw `.parquet` files under `data/`.
- To inspect schemas/rows, run short one-liners via `uv run python -c "import polars as pl; print(pl.read_parquet('...').schema)"`.
- Keep line lengths <= 88 chars and imports sorted (`ruff` rules `E`, `F`, `I`, `B`, `UP`).

## V1 Baseline Scoreboard (The Honest Bar to Beat)
Full table: `reports/v2_phase1_ablation.md`. Data downloaded `2026-12-13`.

- Walk-Forward Out-of-Sample Rank IC (`2022–2026`, 21-day embargo):
  - V1 Mean Rank IC: `+0.0221` (`2022`: `+0.0029`, `2023`: `+0.0446`, `2024`: `+0.0558`, `2025`: `+0.0674`, `2026`: `-0.0602`)
  - Noise bar: 95th percentile of 20 shuffled-label runs is `+0.0267` (V2 feature set). **V1 does not clear it.**
  - Volatility only (no model): `+0.0691`. V2 Phase 1: `+0.0077`, failed its pass rule.
- Walk-Forward Portfolio (`2022-01-03` -> `2026-11-12`, Top 5 equal-weight, 20d hold, 20 bps turnover fee). **Median [min, max] over all 20 start days**, drawdown marked daily:
  - V1: `27.4%` CAGR [`13.9%`, `35.0%`], `1.22` Sharpe, `-26.2%` Max DD.
  - Volatility only: `29.0%` CAGR, `1.15` Sharpe, `-31.8%` Max DD.
  - Equal weight, all 35 (no fees): `17.8%` CAGR, `1.34` Sharpe, `-16.1%` Max DD.
  - `SPY` (no fees): `11.4%` CAGR, `0.80` Sharpe, `-22.2%` Max DD.
- Never judge a change on a single start day: compare with `src/backtest/ablation.py`, and fix the pass rule before looking at results.

## Non-Negotiable Quant Anti-Leakage Laws
1. **Strict Point-in-Time Joins (`join_asof` backward ONLY):** Fundamental/SEC EDGAR metrics MUST be joined on their public `filed` date (never fiscal `end` date). News sentiment MUST be timestamped strictly prior to market close of signal date `t`.
2. **21-Trading-Day Embargo:** Never remove or reduce `EMBARGO_DAYS = 21` in `ranker.py` / `simulator.py`, because `target_excess_20d` spans `t` to `t+20`.
3. **Live-Scan Row Preservation:** Always keep the latest 20 trading days (`target_excess_20d = null`) in feature outputs so `ranker.py` can score today's live Top 5 picks, dropping nulls ONLY inside model training/evaluation folds.
4. **Truncation Unit Tests Required:** Every new feature module MUST include a `pytest` test proving that computing features on truncated data (`<= cutoff_date`) yields identical values at `cutoff_date` as computing on the full dataset.
5. **No Test-Fold Overfitting:** Do NOT tune hyperparameters specifically to fix 2026 after looking at out-of-sample scores. Every added feature group must justify itself via clean ablation against the V1 baseline.
