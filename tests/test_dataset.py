from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.features.dataset import FUND_COLS, MODEL_EXTRAS, REGIME_COLS, build_dataset
from src.features.technicals import build_technical_features
from src.ingest.point_in_time import SCHEMA

START = date(2024, 1, 1)
TICKERS = ["AAA", "BBB", "CCC"]
SPLIT_SCHEMA = {"ticker": pl.String, "date": pl.Date, "ratio": pl.Float64}
NO_SPLITS = pl.DataFrame(schema=SPLIT_SCHEMA)


def make_prices(days: int = 140) -> pl.DataFrame:
    rows = []
    for i in range(days):
        for k, ticker in enumerate(["SPY", *TICKERS]):
            price = 100.0 + 50 * k + i * (0.2 + 0.1 * k) + ((i * (k + 3)) % 11)
            rows.append(
                {
                    "date": START + timedelta(days=i),
                    "ticker": ticker,
                    "close": price,
                    "adj_close": price,
                    "volume": 1_000_000 + ((i * (k + 1)) % 7) * 50_000,
                }
            )
    return pl.DataFrame(rows)


def filing(ticker: str, day: int, **values) -> dict:
    filed = START + timedelta(days=day)
    row = dict.fromkeys(SCHEMA)
    row |= {
        "ticker": ticker,
        "filed": filed,
        "period_end": filed - timedelta(days=30),
        "net_income_ttm": 1000.0,
        "shares_adj": 100.0,
        "roe_ttm": 0.1,
        "pretax_margin_ttm": 0.2,
        "revenue_yoy": 0.05,
        "debt_to_assets": 0.3,
    }
    return row | values


def make_filings(*extra: dict) -> pl.DataFrame:
    base = [
        filing(t, 10, roe_ttm=0.1 * (k + 1)) for k, t in enumerate(TICKERS)
    ]
    return pl.DataFrame([*base, *extra], schema=SCHEMA)


def build(prices=None, filings=None, splits=NO_SPLITS) -> pl.DataFrame:
    prices = make_prices() if prices is None else prices
    filings = make_filings() if filings is None else filings
    technicals = build_technical_features(prices)
    return build_dataset(technicals, prices, filings, splits)


def row(data: pl.DataFrame, ticker: str, day: int) -> dict:
    when = START + timedelta(days=day)
    found = data.filter((pl.col("ticker") == ticker) & (pl.col("date") == when))
    assert len(found) == 1
    return found.to_dicts()[0]


FEATURES = [*FUND_COLS, *MODEL_EXTRAS]


def test_truncating_prices_and_filings_keeps_values_at_the_cutoff() -> None:
    later = filing("AAA", 110, roe_ttm=0.9)
    full = build(filings=make_filings(later))
    cutoff = START + timedelta(days=100)

    cut_prices = make_prices().filter(pl.col("date") <= cutoff)
    truncated = build(prices=cut_prices, filings=make_filings())

    at_cutoff = pl.col("date") == cutoff
    columns = ["ticker", *FEATURES]
    assert_frame_equal(
        full.filter(at_cutoff).select(columns),
        truncated.filter(at_cutoff).select(columns),
    )


def test_a_filing_is_invisible_on_its_filing_date_and_visible_the_next_day() -> None:
    data = build(filings=make_filings(filing("AAA", 100, roe_ttm=0.9)))

    assert row(data, "AAA", 100)["roe_ttm"] == pytest.approx(0.1)
    assert row(data, "AAA", 101)["roe_ttm"] == pytest.approx(0.9)


def test_a_future_filing_changes_nothing_earlier() -> None:
    baseline = build()
    shocked = build(filings=make_filings(filing("AAA", 101, net_income_ttm=1e15)))

    until = pl.col("date") <= START + timedelta(days=100)
    assert_frame_equal(baseline.filter(until), shocked.filter(until))


def test_earnings_yield_is_income_over_adjusted_market_cap() -> None:
    data = build()

    price = make_prices().filter(
        (pl.col("ticker") == "AAA") & (pl.col("date") == START + timedelta(days=100))
    )["close"][0]
    assert row(data, "AAA", 100)["earnings_yield"] == pytest.approx(
        1000.0 / (100.0 * price)
    )


def test_a_split_does_not_move_earnings_yield() -> None:
    halved = make_prices().with_columns(
        pl.when(pl.col("ticker") == "AAA")
        .then(pl.col("close") / 2)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    filings = make_filings().with_columns(
        pl.when(pl.col("ticker") == "AAA")
        .then(pl.col("shares_adj") * 2)
        .otherwise(pl.col("shares_adj"))
        .alias("shares_adj")
    )

    split = build(prices=halved, filings=filings)

    assert row(split, "AAA", 100)["earnings_yield"] == pytest.approx(
        row(build(), "AAA", 100)["earnings_yield"]
    )


def test_values_older_than_150_days_go_empty() -> None:
    data = build(prices=make_prices(200))

    assert row(data, "AAA", 160)["roe_ttm"] is not None  # filed on day 10
    assert row(data, "AAA", 161)["roe_ttm"] is None


def test_spin_off_after_the_filing_empties_trailing_values() -> None:
    day = START + timedelta(days=100)
    splits = pl.DataFrame(
        [{"ticker": "AAA", "date": day, "ratio": 1.05}], schema=SPLIT_SCHEMA
    )

    data = build(splits=splits)

    assert row(data, "AAA", 99)["earnings_yield"] is not None
    after = row(data, "AAA", 100)
    for column in ["earnings_yield", "roe_ttm", "pretax_margin_ttm", "revenue_yoy"]:
        assert after[column] is None
    assert after["debt_to_assets"] == pytest.approx(0.3)


def test_ranks_ignore_missing_values() -> None:
    filings = make_filings().with_columns(
        pl.when(pl.col("ticker") == "BBB")
        .then(None)
        .otherwise(pl.col("roe_ttm"))
        .alias("roe_ttm")
    )

    data = build(filings=filings)

    assert row(data, "AAA", 100)["roe_ttm_pct"] == 0.0
    assert row(data, "BBB", 100)["roe_ttm_pct"] is None
    assert row(data, "CCC", 100)["roe_ttm_pct"] == 1.0


def test_regime_columns_vary_over_time_and_are_shared_across_stocks() -> None:
    data = build()

    for column in REGIME_COLS:
        assert data[column].n_unique() > 1
        assert data.group_by("date").agg(pl.col(column).n_unique())[column].max() == 1


def test_interaction_is_regime_times_centred_rank() -> None:
    found = row(build(), "CCC", 100)

    assert found["spy_vol_20d_x_volatility_20d"] == pytest.approx(
        found["spy_vol_20d"] * (found["volatility_20d_pct"] - 0.5)
    )


def test_keeps_every_technical_row() -> None:
    technicals = build_technical_features(make_prices())

    assert len(build()) == len(technicals)
