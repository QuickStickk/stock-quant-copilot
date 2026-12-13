"""Export cached pipeline results to docs/data.json for the static dashboard.

Reads cached parquet only: no downloads and no `.env`. Prices are published
rebased to 100, not as dollar quotes.

Run with: uv run python src/site/export_data.py
"""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.ablation import VARIANTS, Ablation, Result, compute_ablation
from src.features.dataset import DATASET_PATH, FUND_COLS, PRICES_PATH
from src.features.technicals import BENCHMARK, build_technical_features
from src.ingest.point_in_time import (
    FUNDAMENTALS_PATH,
    NO_DEBT_RATIO,
    SPINOFF_RATIOS,
    SPLITS_PATH,
)
from src.models.ranker import _fit_ranker, add_quintile_labels

OUTPUT_PATH = Path("docs/data.json")
MAX_BYTES = 600 * 1024
SHOWN_DAYS = 504  # about two years of trading days
WARMUP_DAYS = 200  # history the 200-day average needs before the first shown day
STALE_DAYS = 150
START_CASH = 10_000

PORTFOLIOS = {
    "V1 (technicals)": "V1: price signals",
    "V2 (all)": "V2: + fundamentals and regime",
    "Volatility only": "5 most volatile, no model",
    "Equal weight, all 35 (no fees)": "All 35 equally, no model",
    "SPY (no fees)": "S&P 500 fund (SPY)",
}

# Hand-written labels: the pipeline has no sector or company-name data.
SECTORS = {
    "Technology & Internet": {
        "AAPL": "Apple",
        "MSFT": "Microsoft",
        "NVDA": "Nvidia",
        "GOOGL": "Alphabet (Google)",
        "AMZN": "Amazon",
        "AVGO": "Broadcom",
        "NFLX": "Netflix",
    },
    "Financials": {
        "JPM": "JPMorgan Chase",
        "V": "Visa",
        "MA": "Mastercard",
        "BAC": "Bank of America",
        "GS": "Goldman Sachs",
    },
    "Healthcare": {
        "UNH": "UnitedHealth",
        "LLY": "Eli Lilly",
        "JNJ": "Johnson & Johnson",
        "ABBV": "AbbVie",
        "MRK": "Merck",
    },
    "Consumer": {
        "COST": "Costco",
        "WMT": "Walmart",
        "PG": "Procter & Gamble",
        "KO": "Coca-Cola",
        "HD": "Home Depot",
    },
    "Industrials": {
        "CAT": "Caterpillar",
        "DE": "Deere",
        "HON": "Honeywell",
        "UNP": "Union Pacific",
        "LMT": "Lockheed Martin",
    },
    "Energy & Materials": {
        "XOM": "ExxonMobil",
        "CVX": "Chevron",
        "COP": "ConocoPhillips",
        "SLB": "SLB (Schlumberger)",
        "SHW": "Sherwin-Williams",
    },
    "Utilities & Property": {
        "NEE": "NextEra Energy",
        "SO": "Southern Company",
        "AMT": "American Tower",
    },
}
COMPANIES = {
    ticker: (name, sector)
    for sector, members in SECTORS.items()
    for ticker, name in members.items()
}


def null_reason(
    metric: str,
    ticker: str,
    filing: dict | None,
    as_of: date,
    spins: list[tuple[date, float]],
) -> str:
    """Why a fundamental value is blank, worked out from the cached data."""
    if metric == "debt_to_assets" and ticker in NO_DEBT_RATIO:
        return (
            "Left out on purpose: for banks and companies with in-house lending "
            "arms, debt is raw material, so the ratio is not comparable."
        )
    if filing is None:
        return "No filing data for this company."
    if (as_of - filing["filed"]).days > STALE_DAYS:
        return (
            f"Out of date: the newest filing in SEC's data is from "
            f"{filing['filed']}."
        )
    if metric != "debt_to_assets":
        low, high = SPINOFF_RATIOS
        window_start = filing["period_end"] - timedelta(days=365)
        if any(low < r < high and window_start < d <= as_of for d, r in spins):
            return (
                "Blank after a spin-off: the past year's figures still include "
                "the business that left."
            )
    if metric == "earnings_yield" and filing.get("shares_adj") is None:
        return "SEC data has no usable share count for this company."
    specific = {
        "roe_ttm": (
            "Not meaningful: shareholders' equity is zero or negative, or the "
            "year-earlier figure is missing."
        ),
        "pretax_margin_ttm": (
            "Could not be computed consistently from the filings, for example "
            "because last year's figure was restated."
        ),
        "revenue_yoy": (
            "Not comparable with a year earlier: the figures were restated or "
            "reported under a different label."
        ),
    }
    return specific.get(metric, "Not available in SEC data.")


def to_weekly(result: Result, weeks: list[tuple[int, int]]) -> tuple[list, list]:
    """Week-end dollar value and worst drawdown (tenths of a percent) per week."""
    drawdown = result.curve / np.maximum.accumulate(result.curve) - 1.0
    value: dict = {}
    worst: dict = {}
    for day, equity, dip in zip(result.dates, result.curve, drawdown, strict=True):
        week = day.isocalendar()[:2]
        value[week] = round(float(equity) * START_CASH)
        worst[week] = min(worst.get(week, 0), round(float(dip) * 1000))
    return [value.get(w) for w in weeks], [worst.get(w) for w in weeks]


def _percent(value: float | None) -> int | None:
    return None if value is None or math.isnan(value) else round(value * 100)


def _mean(values: list[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present)) if present else None


def _price_series(prices: pl.DataFrame, tickers: list[str]):
    """Shared date axis, rebased prices and RSI-14 for each ticker."""
    calendar = prices.filter(pl.col("ticker") == BENCHMARK).sort("date")["date"]
    dates = calendar.tail(SHOWN_DAYS + WARMUP_DAYS).to_list()
    show_from = max(0, len(dates) - SHOWN_DAYS)

    # The benchmark gets an RSI too, by treating a copy of it as a stock.
    copy = prices.filter(pl.col("ticker") == BENCHMARK).with_columns(
        ticker=pl.lit("_bench")
    )
    features = build_technical_features(pl.concat([prices, copy]))

    out = {}
    for ticker in tickers:
        own = prices.filter(pl.col("ticker") == ticker)
        close = dict(zip(own["date"], own["adj_close"], strict=True))
        key = "_bench" if ticker == BENCHMARK else ticker
        mine = features.filter(pl.col("ticker") == key)
        rsi = dict(zip(mine["date"], mine["rsi_14"], strict=True))
        base = close[dates[show_from]]
        out[ticker] = {
            "price": [
                round(100 * close[d] / base, 1) if d in close else None for d in dates
            ],
            "rsi": [round(rsi[d]) if d in rsi else None for d in dates[show_from:]],
        }
    return dates, show_from, out


def _stock(
    ticker: str,
    row: dict,
    filing: dict | None,
    as_of: date,
    spins: list[tuple[date, float]],
    close: float,
) -> dict:
    metrics = {}
    for column in FUND_COLS:
        value = row[column]
        blank = value is None or math.isnan(value)
        metrics[column] = {
            "value": None if blank else round(value, 4),
            "pct": None if blank else _percent(row[f"{column}_pct"]),
            "reason": (
                null_reason(column, ticker, filing, as_of, spins) if blank else None
            ),
        }
    pct = {name: metric["pct"] for name, metric in metrics.items()}
    debt = pct["debt_to_assets"]
    shares = filing.get("shares_adj") if filing else None
    fresh = filing is not None and (as_of - filing["filed"]).days <= STALE_DAYS
    return {
        "metrics": metrics,
        "pillars": {
            "profitability": _mean([pct["roe_ttm"], pct["pretax_margin_ttm"]]),
            "growth": pct["revenue_yoy"],
            "debt_safety": None if debt is None else 100 - debt,
            "cheapness": pct["earnings_yield"],
            "momentum": _percent(row["ret_60d_pct"]),
        },
        "ret_60d": round(row["ret_60d"], 4),
        "market_cap_bn": round(shares * close / 1e9) if shares and fresh else None,
        "filed": str(filing["filed"]) if filing else None,
    }


def build_payload(
    prices: pl.DataFrame,
    latest: pl.DataFrame,
    filings: pl.DataFrame,
    splits: pl.DataFrame,
    ablation: Ablation,
    ranks: dict[str, dict[str, int]],
) -> dict:
    """`latest` holds one dataset row per stock, all on the same date."""
    as_of = latest["date"].max()
    rows = {row["ticker"]: row for row in latest.to_dicts()}
    newest = {
        row["ticker"]: row
        for row in filings.filter(pl.col("filed") < as_of).sort("filed").to_dicts()
    }
    tickers = list(rows)
    dates, show_from, series = _price_series(prices, [*tickers, BENCHMARK])
    closes = dict(
        prices.filter(pl.col("date") == as_of).select("ticker", "close").iter_rows()
    )

    stocks = []
    for ticker in tickers:
        own = splits.filter(pl.col("ticker") == ticker)
        spins = list(zip(own["date"], own["ratio"], strict=True))
        name, sector = COMPANIES.get(ticker, (ticker, "Other"))
        stocks.append(
            {
                "ticker": ticker,
                "name": name,
                "sector": sector,
                **series[ticker],
                **_stock(
                    ticker,
                    rows[ticker],
                    newest.get(ticker),
                    as_of,
                    spins,
                    closes[ticker],
                ),
                "rank": ranks[ticker],
            }
        )
    stocks.append(
        {
            "ticker": BENCHMARK,
            "name": "S&P 500 index fund",
            "sector": "Benchmark",
            **series[BENCHMARK],
        }
    )

    books = ablation.books
    week_end: dict = {}
    every_day = {d for results in books.values() for r in results for d in r.dates}
    for day in sorted(every_day):
        week_end[day.isocalendar()[:2]] = day
    weeks = list(week_end)

    portfolios = []
    for name, label in PORTFOLIOS.items():
        weekly = [to_weekly(result, weeks) for result in books[name]]
        portfolios.append(
            {
                "key": name,
                "label": label,
                "equity": [equity for equity, _ in weekly],
                "drawdown": [dip for _, dip in weekly],
                "stats": [
                    {
                        "cagr": round(r.cagr, 6),
                        "sharpe": round(r.sharpe, 5),
                        "max_drawdown": round(r.max_drawdown, 6),
                        "final": round(r.final * START_CASH),
                        "start": str(r.dates[0]),
                    }
                    for r in books[name]
                ],
            }
        )

    years = sorted(next(iter(ablation.ics.values())))
    return {
        "as_of": str(as_of),
        "dates": [str(d) for d in dates],
        "show_from": show_from,
        "stocks": stocks,
        "portfolio": {
            "weeks": [str(week_end[w]) for w in weeks],
            "portfolios": portfolios,
        },
        "ic": {
            "years": years,
            "models": {
                name: [round(by_year[y], 4) for y in years]
                for name, by_year in ablation.ics.items()
            },
            "shuffled": [round(v, 4) for v in ablation.shuffled],
            "p95": round(ablation.p95, 4),
            "checks": ablation.checks,
        },
    }


def _strict(value):
    """Replace NaN and infinity, which are not valid JSON, with null."""
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_strict(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(payload: dict, path: Path = OUTPUT_PATH) -> int:
    text = json.dumps(_strict(payload), separators=(",", ":"), allow_nan=False)
    size = len(text.encode("utf-8"))
    if size >= MAX_BYTES:
        raise SystemExit(f"data.json would be {size:,} bytes; limit {MAX_BYTES:,}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return size


def live_ranks(data: pl.DataFrame) -> dict[str, dict[str, int]]:
    """Rank (1 = highest score) on the latest date from V1 and V2 models."""
    trainable = add_quintile_labels(data.drop_nulls(subset=["target_excess_20d"]))
    latest = data.filter(pl.col("date") == data["date"].max())
    ranks: dict[str, dict[str, int]] = {t: {} for t in latest["ticker"]}
    for key, variant in [("v1", "V1 (technicals)"), ("v2", "V2 (all)")]:
        features = VARIANTS[variant]
        model = _fit_ranker(trainable, features)
        scores = model.predict(latest.select(features).to_numpy())
        order = np.argsort(-scores, kind="stable")
        for position, index in enumerate(order, start=1):
            ranks[latest["ticker"][int(index)]][key] = position
    return ranks


def main() -> None:
    data = pl.read_parquet(DATASET_PATH)
    payload = build_payload(
        pl.read_parquet(PRICES_PATH),
        data.filter(pl.col("date") == data["date"].max()),
        pl.read_parquet(FUNDAMENTALS_PATH),
        pl.read_parquet(SPLITS_PATH),
        compute_ablation(),
        live_ranks(data),
    )
    size = write_json(payload)
    print(f"Wrote {OUTPUT_PATH} ({size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
