import math
from pathlib import Path

import polars as pl

RAW_PRICES_PATH = Path("data/raw/daily_prices.parquet")
PROCESSED_DIR = Path("data/processed")
BENCHMARK = "SPY"

FEATURE_COLS = [
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "dist_sma_20",
    "dist_sma_50",
    "volatility_20d",
    "rsi_14",
    "volume_zscore_20d",
]


def build_technical_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["ticker", "date"])

    # 1. Benchmark hurdle: SPY's future 20-trading-day return per date
    spy_fwd = df.filter(pl.col("ticker") == BENCHMARK).select([
        pl.col("date"),
        (pl.col("adj_close").shift(-20) / pl.col("adj_close") - 1.0).alias(
            "spy_fwd_20d"
        ),
    ])

    # 2. Strictly past-looking momentum, moving averages & volume stats per ticker
    stocks = df.filter(pl.col("ticker") != BENCHMARK).with_columns([
        (pl.col("adj_close") - pl.col("adj_close").shift(1).over("ticker")).alias(
            "_delta"
        ),
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("ticker") - 1.0).alias(
            "ret_1d"
        ),
        (pl.col("adj_close") / pl.col("adj_close").shift(5).over("ticker") - 1.0).alias(
            "ret_5d"
        ),
        (
            pl.col("adj_close") / pl.col("adj_close").shift(20).over("ticker") - 1.0
        ).alias("ret_20d"),
        (
            pl.col("adj_close") / pl.col("adj_close").shift(60).over("ticker") - 1.0
        ).alias("ret_60d"),
        pl.col("adj_close").rolling_mean(window_size=20).over("ticker").alias("sma_20"),
        pl.col("adj_close").rolling_mean(window_size=50).over("ticker").alias("sma_50"),
        pl.col("volume")
        .cast(pl.Float64)
        .rolling_mean(window_size=20)
        .over("ticker")
        .alias("vol_mean_20"),
        pl.col("volume")
        .cast(pl.Float64)
        .rolling_std(window_size=20)
        .over("ticker")
        .alias("vol_std_20"),
        (
            pl.col("adj_close").shift(-20).over("ticker") / pl.col("adj_close") - 1.0
        ).alias("stock_fwd_20d"),
    ])

    # 3. Compute RSI(14), annualized volatility, SMA stretch, and volume z-score
    stocks = (
        stocks.with_columns([
            pl.when(pl.col("_delta") > 0)
            .then(pl.col("_delta"))
            .otherwise(0.0)
            .alias("_gain"),
            pl.when(pl.col("_delta") < 0)
            .then(-pl.col("_delta"))
            .otherwise(0.0)
            .alias("_loss"),
        ])
        .with_columns([
            pl.col("_gain")
            .rolling_mean(window_size=14)
            .over("ticker")
            .alias("_avg_gain"),
            pl.col("_loss")
            .rolling_mean(window_size=14)
            .over("ticker")
            .alias("_avg_loss"),
            (
                pl.col("ret_1d").rolling_std(window_size=20).over("ticker")
                * math.sqrt(252)
            ).alias("volatility_20d"),
            (pl.col("adj_close") / pl.col("sma_20") - 1.0).alias("dist_sma_20"),
            (pl.col("adj_close") / pl.col("sma_50") - 1.0).alias("dist_sma_50"),
            (
                (pl.col("volume") - pl.col("vol_mean_20"))
                / (pl.col("vol_std_20") + 1e-8)
            ).alias("volume_zscore_20d"),
        ])
        .with_columns([
            (
                100.0
                - (100.0 / (1.0 + pl.col("_avg_gain") / (pl.col("_avg_loss") + 1e-8)))
            ).alias("rsi_14"),
        ])
    )

    # 4. Join SPY hurdle -> target_excess_20d (keep recent null targets for live scans!)
    return (
        stocks.join(spy_fwd, on="date", how="left")
        .with_columns([
            (pl.col("stock_fwd_20d") - pl.col("spy_fwd_20d")).alias(
                "target_excess_20d"
            ),
        ])
        .select(
            ["date", "ticker", "adj_close", *FEATURE_COLS, "target_excess_20d"]
        )
        .drop_nulls(subset=FEATURE_COLS)
        .sort(["ticker", "date"])
    )


def run_feature_pipeline() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pl.read_parquet(RAW_PRICES_PATH)
    feat_df = build_technical_features(raw_df)

    out_path = PROCESSED_DIR / "technical_features.parquet"
    feat_df.write_parquet(out_path)

    trainable = feat_df.drop_nulls(subset=["target_excess_20d"])
    live_rows = feat_df.filter(pl.col("target_excess_20d").is_null())
    print(f"Saved {len(feat_df):,} total feature rows to {out_path}")
    print(f"  -> Historical trainable rows: {len(trainable):,}")
    print(f"  -> Recent live-scan rows (future unknown): {len(live_rows):,}")
    print(feat_df.tail(5))
    return out_path


if __name__ == "__main__":
    run_feature_pipeline()
