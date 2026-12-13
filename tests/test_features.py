from datetime import date, timedelta

import polars as pl

from src.features.technicals import FEATURE_COLS, build_technical_features


def _make_dummy_prices() -> pl.DataFrame:
    start = date(2024, 1, 1)
    rows = []
    for i in range(90):
        d = start + timedelta(days=i)
        for ticker, base in [("SPY", 400.0), ("AAPL", 180.0)]:
            px = base + i * 0.5 + (i % 5) * 0.3
            rows.append({
                "date": d,
                "ticker": ticker,
                "open": px,
                "high": px + 1.0,
                "low": px - 1.0,
                "close": px,
                "adj_close": px,
                "volume": 1_000_000 + (i % 7) * 50_000,
            })
    return pl.DataFrame(rows)


def test_no_future_leakage_in_features() -> None:
    base_df = _make_dummy_prices()
    baseline_feats = build_technical_features(base_df)

    # Spike AAPL to $99,999 on the very last day
    last_day = base_df["date"].max()
    shocked_df = base_df.with_columns(
        pl.when((pl.col("ticker") == "AAPL") & (pl.col("date") == last_day))
        .then(99_999.0)
        .otherwise(pl.col("adj_close"))
        .alias("adj_close")
    )
    shocked_feats = build_technical_features(shocked_df)

    # Every single X feature BEFORE last_day must be 100% identical
    past_base = baseline_feats.filter(pl.col("date") < last_day).select(FEATURE_COLS)
    past_shock = shocked_feats.filter(pl.col("date") < last_day).select(FEATURE_COLS)
    assert past_base.equals(past_shock)
