import json
import re
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.backtest.ablation import Ablation, Result
from src.features.dataset import FUND_COLS
from src.ingest.point_in_time import SCHEMA
from src.site.export_data import (
    MAX_BYTES,
    PORTFOLIOS,
    build_payload,
    null_reason,
    to_weekly,
    write_json,
)

START = date(2024, 1, 1)
DAYS = [START + timedelta(days=i) for i in range(300)]
AS_OF = DAYS[-1]
TICKERS = ["AAPL", "JPM", "V"]


def make_prices() -> pl.DataFrame:
    rows = []
    for i, day in enumerate(DAYS):
        for k, ticker in enumerate(["SPY", *TICKERS]):
            price = 100.0 * (k + 1) + i + (i % 7)
            rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "close": price,
                    "adj_close": price,
                    "volume": 1_000_000,
                }
            )
    return pl.DataFrame(rows)


def make_latest() -> pl.DataFrame:
    """Latest dataset row per ticker, with the gaps the real data has."""
    rows = []
    for k, ticker in enumerate(TICKERS):
        row = {"date": AS_OF, "ticker": ticker, "ret_60d": 0.1 * k}
        row["ret_60d_pct"] = k / 2
        for column in FUND_COLS:
            row[column] = 0.1 * (k + 1)
            row[f"{column}_pct"] = k / 2
        rows.append(row)
    rows[1]["debt_to_assets"] = rows[1]["debt_to_assets_pct"] = None  # bank
    rows[2]["earnings_yield"] = rows[2]["earnings_yield_pct"] = None  # no shares
    rows[0]["revenue_yoy"] = float("nan")
    return pl.DataFrame(rows)


def make_filings() -> pl.DataFrame:
    rows = []
    for ticker in TICKERS:
        row = dict.fromkeys(SCHEMA)
        row |= {
            "ticker": ticker,
            "filed": AS_OF - timedelta(days=40),
            "period_end": AS_OF - timedelta(days=70),
            "revenue_ttm": 500.0,
            "net_income_ttm": 50.0,
            "shares_adj": None if ticker == "V" else 1e9,
        }
        rows.append(row)
    return pl.DataFrame(rows, schema=SCHEMA)


def make_result(offset: int) -> Result:
    days = DAYS[offset : offset + 250]
    curve = np.linspace(1.0, 2.0, len(days))
    curve[100] = 0.5  # a one-day crash in the middle of a week
    return Result(0.2, 1.0, -0.6, 2.0, days, curve)


def make_ablation() -> Ablation:
    books = {name: [make_result(o) for o in range(20)] for name in PORTFOLIOS}
    ics = {"V1 (technicals)": {2024: 0.01}, "V2 (all)": {2024: float("nan")}}
    return Ablation(ics, books, [0.0, 0.01, 0.02], {"beats V1": False}, "a to b")


NO_SPLITS = pl.DataFrame(
    schema={"ticker": pl.String, "date": pl.Date, "ratio": pl.Float64}
)


@pytest.fixture(scope="module")
def payload() -> dict:
    ranks = {t: {"v1": i + 1, "v2": i + 1} for i, t in enumerate(TICKERS)}
    return build_payload(
        make_prices(),
        make_latest(),
        make_filings(),
        NO_SPLITS,
        make_ablation(),
        ranks,
    )


def stock(payload: dict, ticker: str) -> dict:
    return next(s for s in payload["stocks"] if s["ticker"] == ticker)


def test_top_level_shape(payload) -> None:
    assert set(payload) == {"as_of", "dates", "show_from", "stocks", "portfolio", "ic"}
    assert [s["ticker"] for s in payload["stocks"]] == [*TICKERS, "SPY"]
    for entry in payload["stocks"]:
        assert len(entry["price"]) == len(payload["dates"])
        assert len(entry["rsi"]) == len(payload["dates"]) - payload["show_from"]


def test_prices_are_rebased_to_100_where_the_chart_starts(payload) -> None:
    for entry in payload["stocks"]:
        assert entry["price"][payload["show_from"]] == 100.0


def test_blank_values_carry_a_reason(payload) -> None:
    debt = stock(payload, "JPM")["metrics"]["debt_to_assets"]
    assert debt["value"] is None and "bank" in debt["reason"].lower()
    cheap = stock(payload, "V")["metrics"]["earnings_yield"]
    assert cheap["value"] is None and "share count" in cheap["reason"]
    growth = stock(payload, "AAPL")["metrics"]["revenue_yoy"]
    assert growth["value"] is None and growth["reason"]


def test_pillars_are_scores_out_of_100(payload) -> None:
    pillars = stock(payload, "V")["pillars"]

    assert pillars["debt_safety"] == 0  # most indebted of the peers
    assert pillars["cheapness"] is None
    assert pillars["momentum"] == 100


def test_weekly_sampling_keeps_the_worst_day_of_each_week() -> None:
    result = make_result(0)
    weeks = sorted({d.isocalendar()[:2] for d in result.dates})

    equity, drawdown = to_weekly(result, weeks)

    assert len(equity) == len(drawdown) == len(weeks)
    worst = 0.5 / result.curve[:101].max() - 1
    assert min(drawdown) == round(worst * 1000)


def test_stale_and_spun_off_values_are_explained() -> None:
    old = {"filed": AS_OF - timedelta(days=200), "period_end": AS_OF, "ticker": "X"}
    assert "2024" in null_reason("roe_ttm", "X", old, AS_OF, [])

    recent = old | {"filed": AS_OF - timedelta(days=10)}
    spin = [(AS_OF - timedelta(days=30), 1.05)]
    assert "spin" in null_reason("roe_ttm", "X", recent, AS_OF, spin).lower()


def test_output_is_strict_json_with_nothing_personal(payload, tmp_path) -> None:
    path = tmp_path / "data.json"

    write_json(payload, path)

    text = path.read_text(encoding="utf-8")
    assert not re.search(r"NaN|Infinity", text)
    assert "@" not in text and "SEC_EDGAR" not in text
    assert json.loads(text)["ic"]["models"]["V2 (all)"] == [None]


def test_oversized_output_is_refused(tmp_path) -> None:
    with pytest.raises(SystemExit):
        write_json({"x": "a" * MAX_BYTES}, tmp_path / "data.json")

    assert not (tmp_path / "data.json").exists()
