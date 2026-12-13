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
- Quality gate (MUST pass with zero errors before finishing any task):
  - `uv run ruff check --fix .`
  - `uv run pytest`

## Token & Context Hygiene (STRICT)
- NEVER read or print `uv.lock`, `.venv/`, or raw `.parquet` files under `data/`.
- To inspect schemas/rows, run short one-liners via `uv run python -c "import polars as pl; print(pl.read_parquet('...').schema)"`.
- Keep line lengths <= 88 chars and imports sorted (`ruff` rules `E`, `F`, `I`, `B`, `UP`).

## V1 Baseline Scoreboard (The Honest Bar to Beat)
- Walk-Forward Out-of-Sample Rank IC (`2022–2026`, 21-day embargo):
  - Mean Rank IC: `+0.0221` (`2022`: `+0.0029`, `2023`: `+0.0446`, `2024`: `+0.0558`, `2025`: `+0.0674`, `2026`: `-0.0602` regime inversion)
- Walk-Forward Portfolio (`2022-01-03` -> `2026-11-12`, Top 5 equal-weight, 20d hold, 20 bps turnover fee):
  - Net Growth of $10k: `$23,495.08` (`18.96%` CAGR, `0.89` Sharpe, `-17.10%` Max DD, `58.1%` win rate) vs `SPY` `$15,729.98` (`9.64%` CAGR, `0.69` Sharpe, `-18.99%` Max DD).

## Non-Negotiable Quant Anti-Leakage Laws
1. **Strict Point-in-Time Joins (`join_asof` backward ONLY):** Fundamental/SEC EDGAR metrics MUST be joined on their public `filed` date (never fiscal `end` date). News sentiment MUST be timestamped strictly prior to market close of signal date `t`.
2. **21-Trading-Day Embargo:** Never remove or reduce `EMBARGO_DAYS = 21` in `ranker.py` / `simulator.py`, because `target_excess_20d` spans `t` to `t+20`.
3. **Live-Scan Row Preservation:** Always keep the latest 20 trading days (`target_excess_20d = null`) in feature outputs so `ranker.py` can score today's live Top 5 picks, dropping nulls ONLY inside model training/evaluation folds.
4. **Truncation Unit Tests Required:** Every new feature module MUST include a `pytest` test proving that computing features on truncated data (`<= cutoff_date`) yields identical values at `cutoff_date` as computing on the full dataset.
5. **No Test-Fold Overfitting:** Do NOT tune hyperparameters specifically to fix 2026 after looking at out-of-sample scores. Every added feature group must justify itself via clean ablation against the V1 baseline.
