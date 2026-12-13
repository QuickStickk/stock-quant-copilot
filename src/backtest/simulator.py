import math
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.models.ranker import (
    EMBARGO_DAYS,
    FEATURES_PATH,
    RANK_COLS,
    _fit_ranker,
    add_quintile_labels,
    prepare_cross_sectional_ranks,
)

RAW_PRICES_PATH = Path("data/raw/daily_prices.parquet")
HOLDING_DAYS = 20
TOP_K = 5
ROUND_TRIP_COST_BPS = 20.0  # 0.20% round-trip spread + slippage + fees


def generate_oos_predictions(
    df: pl.DataFrame,
    features: list[str] = RANK_COLS,
    relabel: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Stitch strictly out-of-sample walk-forward predictions (zero peeking)."""
    trainable = add_quintile_labels(df.drop_nulls(subset=["target_excess_20d"]))
    all_dates = trainable["date"].unique().sort().to_list()

    oos_frames: list[pl.DataFrame] = []
    for test_year in [2022, 2023, 2024, 2025, 2026]:
        year_start = date(test_year, 1, 1)
        prior_dates = [d for d in all_dates if d < year_start]
        if len(prior_dates) <= EMBARGO_DAYS + 250:
            continue

        embargo_cutoff = prior_dates[-(EMBARGO_DAYS + 1)]
        train_fold = trainable.filter(pl.col("date") <= embargo_cutoff)
        test_fold = trainable.filter(pl.col("date").dt.year() == test_year)
        if test_fold.is_empty():
            continue

        if relabel:  # label-shuffle baseline: training labels only
            train_fold = relabel(train_fold)
        model = _fit_ranker(train_fold, features)
        preds = model.predict(test_fold.select(features).to_numpy())
        oos_frames.append(test_fold.with_columns(pl.Series("ai_score", preds)))

    return pl.concat(oos_frames).sort(["date", "ticker"])


def run_backtest() -> None:
    feat_df = prepare_cross_sectional_ranks(pl.read_parquet(FEATURES_PATH))
    oos_df = generate_oos_predictions(feat_df)

    spy_fwd = (
        pl.read_parquet(RAW_PRICES_PATH)
        .filter(pl.col("ticker") == "SPY")
        .sort("date")
        .select([
            pl.col("date"),
            (
                pl.col("adj_close").shift(-HOLDING_DAYS) / pl.col("adj_close") - 1.0
            ).alias("spy_ret_20d"),
        ])
    )
    oos_df = oos_df.join(spy_fwd, on="date", how="left").with_columns(
        (pl.col("target_excess_20d") + pl.col("spy_ret_20d")).alias("stock_ret_20d")
    )

    sim_dates = oos_df["date"].unique().sort().to_list()[::HOLDING_DAYS]
    strat_rets: list[float] = []
    spy_rets: list[float] = []
    prev_holdings: set[str] = set()

    for reb_date in sim_dates:
        day_slice = (
            oos_df.filter(pl.col("date") == reb_date)
            .sort("ai_score", descending=True)
            .head(TOP_K)
        )
        if len(day_slice) < TOP_K:
            continue

        picks = set(day_slice["ticker"].to_list())
        turnover = (
            1.0 if not prev_holdings else len(picks - prev_holdings) / float(TOP_K)
        )
        fee_drag = turnover * (ROUND_TRIP_COST_BPS / 10_000.0)

        gross_ret = float(day_slice["stock_ret_20d"].mean())
        strat_rets.append(gross_ret - fee_drag)
        spy_rets.append(float(day_slice["spy_ret_20d"][0]))
        prev_holdings = picks

    periods_per_yr = 252.0 / HOLDING_DAYS
    strat_arr = np.array(strat_rets)
    spy_arr = np.array(spy_rets)

    strat_eq = np.cumprod(1.0 + strat_arr)
    spy_eq = np.cumprod(1.0 + spy_arr)

    n_years = len(strat_arr) / periods_per_yr
    strat_cagr = float(strat_eq[-1] ** (1.0 / n_years) - 1.0)
    spy_cagr = float(spy_eq[-1] ** (1.0 / n_years) - 1.0)

    strat_sharpe = float(
        (strat_arr.mean() / (strat_arr.std() + 1e-8)) * math.sqrt(periods_per_yr)
    )
    spy_sharpe = float(
        (spy_arr.mean() / (spy_arr.std() + 1e-8)) * math.sqrt(periods_per_yr)
    )

    strat_dd = float(np.min(strat_eq / np.maximum.accumulate(strat_eq) - 1.0))
    spy_dd = float(np.min(spy_eq / np.maximum.accumulate(spy_eq) - 1.0))
    win_rate = float(np.mean(strat_arr > spy_arr))

    print(f"=== Walk-Forward Backtest ({sim_dates[0]} -> {sim_dates[-1]}) ===")
    print(
        f"Periods: {len(strat_arr)} ({HOLDING_DAYS}d hold) | "
        f"Top {TOP_K} Equal-Weight | Fee: {ROUND_TRIP_COST_BPS:.0f} bps"
    )
    print("-" * 64)
    print(f"{'Metric':<22} | {'Quant-ML Top 5 (Net)':<20} | {'SPY Benchmark':<14}")
    print("-" * 64)
    print(
        f"{'$10,000 Grows To':<22} | "
        f"${10_000 * strat_eq[-1]:>19,.2f} | ${10_000 * spy_eq[-1]:>13,.2f}"
    )
    print(
        f"{'Annualized Return':<22} | "
        f"{strat_cagr * 100:>19.2f}% | {spy_cagr * 100:>13.2f}%"
    )
    print(f"{'Sharpe Ratio':<22} | {strat_sharpe:>20.2f} | {spy_sharpe:>14.2f}")
    print(
        f"{'Max Drawdown':<22} | "
        f"{strat_dd * 100:>19.2f}% | {spy_dd * 100:>13.2f}%"
    )
    print(f"{'20d Win Rate vs SPY':<22} | {win_rate * 100:>19.1f}% | {'--':>14}")


if __name__ == "__main__":
    run_backtest()
