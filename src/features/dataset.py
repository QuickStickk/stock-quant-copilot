"""Technical features joined to point-in-time fundamentals and SPY regime.

Run with: uv run python src/features/dataset.py
"""

import math
from pathlib import Path

import polars as pl

from src.features.technicals import BENCHMARK
from src.ingest.point_in_time import (
    FUNDAMENTALS_PATH,
    SPINOFF_RATIOS,
    SPLITS_PATH,
    TRAILING_COLUMNS,
)
from src.models.ranker import FEATURES_PATH, prepare_cross_sectional_ranks

PRICES_PATH = Path("data/raw/daily_prices.parquet")
DATASET_PATH = Path("data/processed/dataset.parquet")
MAX_FILING_AGE = "150d"

FUND_COLS = [
    "roe_ttm",
    "pretax_margin_ttm",
    "revenue_yoy",
    "debt_to_assets",
    "earnings_yield",
]
FUND_RANK_COLS = [f"{c}_pct" for c in FUND_COLS]
REGIME_COLS = ["spy_vol_20d", "spy_vol_60d", "spy_ret_20d", "spy_ret_60d"]
INTERACTIONS = {
    f"{regime}_x_{stock}": (regime, f"{stock}_pct")
    for regime in ["spy_vol_20d", "spy_ret_60d"]
    for stock in ["volatility_20d", "ret_20d", "earnings_yield"]
}
MODEL_EXTRAS = [*FUND_RANK_COLS, *REGIME_COLS, *INTERACTIONS]


def spy_regime(prices: pl.DataFrame) -> pl.DataFrame:
    """Backward-looking SPY volatility and trend, one row per date."""
    daily = pl.col("adj_close") / pl.col("adj_close").shift(1) - 1.0
    return (
        prices.filter(pl.col("ticker") == BENCHMARK)
        .sort("date")
        .select(
            "date",
            (daily.rolling_std(20) * math.sqrt(252)).alias("spy_vol_20d"),
            (daily.rolling_std(60) * math.sqrt(252)).alias("spy_vol_60d"),
            (pl.col("adj_close") / pl.col("adj_close").shift(20) - 1.0).alias(
                "spy_ret_20d"
            ),
            (pl.col("adj_close") / pl.col("adj_close").shift(60) - 1.0).alias(
                "spy_ret_60d"
            ),
        )
    )


def _join_filings(data: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """Latest filing made strictly before each date, if recent enough.

    `filed` has no time of day, so a filing is usable from the next trading day.
    """
    return data.sort("date").join_asof(
        filings.sort("filed").drop("period_end"),
        left_on="date",
        right_on="filed",
        by="ticker",
        strategy="backward",
        allow_exact_matches=False,
        tolerance=MAX_FILING_AGE,
        check_sortedness=False,
    )


def _empty_after_spinoffs(data: pl.DataFrame, splits: pl.DataFrame) -> pl.DataFrame:
    """Trailing values filed before a spin-off no longer match the price."""
    low, high = SPINOFF_RATIOS
    spins = splits.filter((pl.col("ratio") > low) & (pl.col("ratio") < high))
    for ticker, day in zip(spins["ticker"], spins["date"], strict=True):
        stale = (
            (pl.col("ticker") == ticker)
            & (pl.col("filed") < day)
            & (pl.col("date") >= day)
        )
        data = data.with_columns(
            pl.when(stale).then(None).otherwise(pl.col(c)).alias(c)
            for c in TRAILING_COLUMNS
        )
    return data


def _daily_rank(column: str) -> pl.Expr:
    """0-1 percentile among the stocks that have a value on that date."""
    value = pl.col(column)
    others = value.count().over("date") - 1
    return (
        pl.when(others > 0)
        .then((value.rank().over("date") - 1.0) / others)
        .alias(f"{column}_pct")
    )


def build_dataset(
    technicals: pl.DataFrame,
    prices: pl.DataFrame,
    filings: pl.DataFrame,
    splits: pl.DataFrame,
) -> pl.DataFrame:
    data = prepare_cross_sectional_ranks(technicals).join(
        prices.select("date", "ticker", "close"), on=["date", "ticker"], how="left"
    )
    data = _empty_after_spinoffs(_join_filings(data, filings), splits)
    # `close` and `shares_adj` are both on today's split basis; `adj_close` is not.
    market_cap = pl.col("shares_adj") * pl.col("close")
    data = data.with_columns(
        (pl.col("net_income_ttm") / market_cap).alias("earnings_yield")
    )
    data = data.with_columns(_daily_rank(c) for c in FUND_COLS)
    data = data.join(spy_regime(prices), on="date", how="left").with_columns(
        (pl.col(regime) * (pl.col(rank) - 0.5)).alias(name)
        for name, (regime, rank) in INTERACTIONS.items()
    )
    keep = [*prepare_cross_sectional_ranks(technicals).columns, *FUND_COLS]
    return data.select([*keep, *MODEL_EXTRAS]).sort(["date", "ticker"])


def run_dataset_pipeline() -> Path:
    data = build_dataset(
        pl.read_parquet(FEATURES_PATH),
        pl.read_parquet(PRICES_PATH),
        pl.read_parquet(FUNDAMENTALS_PATH),
        pl.read_parquet(SPLITS_PATH),
    )
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.write_parquet(DATASET_PATH)

    print(f"Saved {len(data):,} rows to {DATASET_PATH}")
    for column in FUND_COLS:
        share = 1 - data[column].null_count() / len(data)
        print(f"  {column:<18} {share:.1%} of rows have a value")
    return DATASET_PATH


if __name__ == "__main__":
    run_dataset_pipeline()
