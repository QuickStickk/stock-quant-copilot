"""Point-in-time fundamentals table built from cached SEC Company Facts.

Each row uses only facts whose `filed` date is on or before that row's `filed`.
The next-trading-day usability rule belongs to the join onto prices.

Run with: uv run --env-file .env python src/ingest/point_in_time.py
"""

import math
from collections import defaultdict
from collections.abc import Callable
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

import polars as pl
import yfinance as yf

from src.ingest.fundamentals import (
    BANK_REVENUE_PARTS,
    BANK_REVENUE_TAGS,
    BANKS,
    REVENUE_TAGS,
    SHARE_TAGS,
    SIMPLE_ITEMS,
    fetch_company_facts,
    reference_filings,
)
from src.ingest.prices import STARTER_TICKERS

FUNDAMENTALS_PATH = Path("data/raw/fundamentals.parquet")
SPLITS_PATH = Path("data/raw/splits.parquet")
# Captive finance arms or banking balance sheets make debt ratios incomparable.
NO_DEBT_RATIO = BANKS | {"CAT", "DE"}
YEAR_DAYS = (350, 380)
TOLERANCE_DAYS = 20
# A prior-year figure restated by more than this is on a different basis.
BASIS_CHANGE = 0.10
# Yahoo lists spin-offs as small price-adjustment "splits" such as 1.06 or 0.95.
SPINOFF_RATIOS = (0.8, 1.25)  # exclusive bounds
# Two revenue tags differing by more than this on a shared period are not comparable.
TAG_AGREEMENT = 0.05
# With no shared period to compare, growth beyond this across tags is not trusted.
UNVERIFIED_GROWTH_LIMIT = 0.40
TRAILING_COLUMNS = [
    "revenue_ttm",
    "net_income_ttm",
    "roe_ttm",
    "pretax_margin_ttm",
    "revenue_yoy",
]

SCHEMA = {
    "ticker": pl.String,
    "filed": pl.Date,
    "period_end": pl.Date,
    "revenue_ttm": pl.Float64,
    "net_income_ttm": pl.Float64,
    "shares_adj": pl.Float64,
    "roe_ttm": pl.Float64,
    "pretax_margin_ttm": pl.Float64,
    "revenue_yoy": pl.Float64,
    "debt_to_assets": pl.Float64,
}

Period = tuple[date | None, date]  # (start, end); start is None for balances
Series = dict[Period, tuple[float, date]]  # value and the date it was filed
SeriesAt = Callable[[date | None], Series]  # the series as known on a date


class _Known:
    """What was public up to a moment: rows are added in filing-date order."""

    def __init__(self) -> None:
        self._values: dict[str, dict[Period, list]] = defaultdict(dict)

    def add(self, tag: str, period: Period, value: float, filed: date) -> None:
        self._values[tag].setdefault(period, []).append((value, filed))

    def series(self, tags: list[str], as_of: date | None = None) -> Series:
        """Per period, the latest value of the first tag in `tags` that has it."""
        merged: Series = {}
        for tag in tags:
            for period, history in self._values.get(tag, {}).items():
                if period in merged:
                    continue
                for value, filed in reversed(history):
                    if as_of is None or filed <= as_of:
                        merged[period] = (value, filed)
                        break
        return merged

    def tag_of(self, tags: list[str], period: Period) -> str | None:
        """The tag `series` takes this period from (None for derived values)."""
        return next((t for t in tags if period in self._values.get(t, {})), None)

    def at(self, tags: list[str]) -> SeriesAt:
        return lambda as_of=None: self.series(tags, as_of)


def _rows_by_filing_date(facts: dict) -> list[tuple[date, str, Period, float]]:
    rows = []
    for tag, body in facts["facts"].get("us-gaap", {}).items():
        for unit_rows in body["units"].values():
            for row in unit_rows:
                start = row.get("start")
                period = (
                    date.fromisoformat(start) if start else None,
                    date.fromisoformat(row["end"]),
                )
                filed = date.fromisoformat(row["filed"])
                rows.append((filed, tag, period, row["val"]))
    rows.sort(key=lambda r: r[0])
    return rows


def _close(a: int, b: int) -> bool:
    return abs(a - b) <= TOLERANCE_DAYS


def _nearest_end(series: Series, target: date) -> date | None:
    ends = [end for _, end in series if _close((end - target).days, 0)]
    return min(ends, key=lambda end: abs((end - target).days), default=None)


def _ttm(
    series_at: SeriesAt, end: date, used: set[Period] | None = None
) -> float | None:
    """Trailing year: the full year, else last year + YTD - prior-year YTD.

    Empty if the prior-year figure was restated after the full year was filed,
    because the parts would then describe different businesses.
    """
    series = series_at(None)
    durations = {
        (end_ - start).days: (start, value)
        for (start, end_), (value, _) in series.items()
        if start is not None and end_ == end
    }
    used = set() if used is None else used
    for days, (start, value) in durations.items():
        if YEAR_DAYS[0] <= days <= YEAR_DAYS[1]:
            used.add((start, end))
            return value
    partial = [d for d in durations if 75 <= d < YEAR_DAYS[0]]
    if not partial:
        return None
    ytd_days = max(partial)
    ytd_start, ytd = durations[ytd_days]

    last_year = prior_ytd = None
    for (start, end_), (value, filed) in series.items():
        if start is None:
            continue
        days = (end_ - start).days
        if YEAR_DAYS[0] <= days <= YEAR_DAYS[1] and 0 <= (ytd_start - end_).days <= 10:
            last_year, last_year_filed = value, filed
            last_period = (start, end_)
        if _close(days, ytd_days) and _close((end - end_).days, 365):
            prior_ytd, prior_period = value, (start, end_)
    if last_year is None or prior_ytd is None:
        return None
    original = series_at(last_year_filed).get(prior_period)
    if original and abs(prior_ytd - original[0]) > BASIS_CHANGE * abs(original[0]):
        return None
    used.update({(ytd_start, end), last_period, prior_period})
    return last_year + ytd - prior_ytd


def _combine(parts: list[Series], signs: list[int]) -> Series:
    """Signed sum over the periods every part reports."""
    periods = set.intersection(*(set(part) for part in parts))
    return {
        p: (
            sum(s * part[p][0] for s, part in zip(signs, parts, strict=True)),
            max(part[p][1] for part in parts),
        )
        for p in periods
    }


def _revenue_at(known: _Known, ticker: str) -> SeriesAt:
    if ticker not in BANKS:
        return known.at(REVENUE_TAGS)

    def series(as_of: date | None = None) -> Series:
        revenue = known.series(BANK_REVENUE_TAGS, as_of)
        parts = [known.series([t], as_of) for t in BANK_REVENUE_PARTS]
        for period, value in _combine(parts, [1, -1, 1]).items():
            revenue.setdefault(period, value)
        return revenue

    return series


def _growth(
    known: _Known, ticker: str, current: float | None, end: date
) -> float | None:
    """Revenue over the year before, unless that compares different measures."""
    revenue_at = _revenue_at(known, ticker)
    prior_end = _nearest_end(revenue_at(None), end - timedelta(days=365))
    if current is None or prior_end is None:
        return None
    used: set[Period] = set()
    _ttm(revenue_at, end, used)
    ratio = _divide(current, _ttm(revenue_at, prior_end, used))
    if ratio is None:
        return None

    tags = BANK_REVENUE_TAGS if ticker in BANKS else REVENUE_TAGS
    mixed = {known.tag_of(tags, period) for period in used}
    series = {
        t: known.series([t]) if t else revenue_at(None) for t in mixed
    }  # None stands for the derived bank total
    for a, b in combinations(mixed, 2):
        shared = [p for p in series[a].keys() & series[b].keys() if series[b][p][0]]
        gaps = [abs(series[a][p][0] / series[b][p][0] - 1) for p in shared]
        if any(gap > TAG_AGREEMENT for gap in gaps):
            return None
        if not gaps and abs(ratio - 1) > UNVERIFIED_GROWTH_LIMIT:
            return None
    return ratio - 1.0


def _pretax_ttm(known: _Known, end: date) -> float | None:
    tagged = _ttm(known.at(SIMPLE_ITEMS["pretax_income"]), end)
    if tagged is not None:
        return tagged

    def combined(as_of: date | None = None) -> Series:
        income = known.series(SIMPLE_ITEMS["net_income"], as_of)
        tax = known.series(["IncomeTaxExpenseBenefit"], as_of)
        return _combine([income, tax], [1, 1])

    return _ttm(combined, end)


def _balance(known: _Known, tags: list[str], end: date) -> float | None:
    value = known.series(tags).get((None, end))
    return None if value is None else value[0]


def _total_debt(known: _Known, end: date) -> float | None:
    """Long-term plus short-term debt; a lower bound if parts are untagged."""
    long_term = _balance(known, ["LongTermDebt"], end)
    if long_term is None:
        long_term = _balance(
            known,
            ["LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"],
            end,
        )
    for noncurrent, current in [
        ("LongTermDebtNoncurrent", "LongTermDebtCurrent"),
        (
            "LongTermDebtAndCapitalLeaseObligations",
            "LongTermDebtAndCapitalLeaseObligationsCurrent",
        ),
    ]:
        if long_term is None:
            base = _balance(known, [noncurrent], end)
            if base is not None:
                long_term = base + (_balance(known, [current], end) or 0.0)
    if long_term is None:
        return None
    # CommercialPaper is part of ShortTermBorrowings, so only one is added.
    return long_term + (_balance(known, SIMPLE_ITEMS["short_term_debt"], end) or 0.0)


def _divide(a: float | None, b: float | None) -> float | None:
    """a / b, or None when either is missing or b is not positive."""
    if a is None or b is None or b <= 0:
        return None
    result = a / b
    return result if math.isfinite(result) else None


def _metrics(known: _Known, ticker: str, end: date) -> dict:
    revenue_ttm = _ttm(_revenue_at(known, ticker), end)
    year_ago = end - timedelta(days=365)

    net_income = _ttm(known.at(SIMPLE_ITEMS["net_income"]), end)

    equity = known.series(SIMPLE_ITEMS["equity"])
    equity_now = _balance(known, SIMPLE_ITEMS["equity"], end)
    prior_equity_end = _nearest_end(equity, year_ago)
    average_equity = None
    if equity_now is not None and equity_now > 0 and prior_equity_end:
        average_equity = (equity_now + equity[(None, prior_equity_end)][0]) / 2

    debt_ratio = None
    if ticker not in NO_DEBT_RATIO:
        debt_ratio = _divide(
            _total_debt(known, end), _balance(known, SIMPLE_ITEMS["assets"], end)
        )

    return {
        "revenue_ttm": revenue_ttm,
        "net_income_ttm": net_income,
        "roe_ttm": _divide(net_income, average_equity),
        "pretax_margin_ttm": _divide(_pretax_ttm(known, end), revenue_ttm),
        "revenue_yoy": _growth(known, ticker, revenue_ttm, end),
        "debt_to_assets": debt_ratio,
    }


def _spans_spinoff(
    splits: list[tuple[date, float]], end: date, filed: date
) -> bool:
    """True if a trailing year ending `end` includes a business since spun off.

    Net income keeps discontinued operations, so restatement checks miss this,
    while the market value after the spin-off no longer includes the business.
    """
    low, high = SPINOFF_RATIOS
    return any(
        low < ratio < high and end - timedelta(days=365) < day <= filed
        for day, ratio in splits
    )


def _filing_shares(
    facts: dict, periods: dict[str, date]
) -> dict[str, tuple[float, date]]:
    """Per accession: its latest-period share count and that count's basis date.

    Comparative counts for earlier periods are ignored. A count is restated for
    any split before the filing date, except a cover-page (`dei`) count with a
    genuine measurement date after the period end, which is as of that date.
    """
    best: dict[str, tuple[tuple, float, date]] = {}
    for rank, (taxonomy, tag) in enumerate(SHARE_TAGS):
        units = facts["facts"].get(taxonomy, {}).get(tag, {}).get("units", {})
        for row in units.get("shares", []):
            end = date.fromisoformat(row["end"])
            start = row.get("start")
            days = (end - date.fromisoformat(start)).days if start else 0
            key = (rank, -end.toordinal(), days)
            accn = row["accn"]
            if accn not in best or key < best[accn][0]:
                measured = taxonomy == "dei" and end > periods.get(accn, end)
                basis = end if measured else date.fromisoformat(row["filed"])
                best[accn] = (key, row["val"], basis)
    return {accn: (value, basis) for accn, (_, value, basis) in best.items()}


def build_filing_table(
    facts: dict, ticker: str, splits: list[tuple[date, float]]
) -> pl.DataFrame:
    """One row per 10-K/10-Q filing date, using only what was public then."""
    periods = reference_filings(facts)
    filed_on = {
        row["accn"]: date.fromisoformat(row["filed"])
        for row in facts["facts"]["us-gaap"]["Assets"]["units"]["USD"]
        if row["accn"] in periods
    }
    shares = _filing_shares(facts, periods)
    pending = _rows_by_filing_date(facts)
    known = _Known()
    position = 0
    newest_end = date.min
    rows: dict[date, dict] = {}

    for accn in sorted(periods, key=lambda a: (filed_on[a], periods[a])):
        filed, end = filed_on[accn], periods[accn]
        while position < len(pending) and pending[position][0] <= filed:
            row_filed, tag, period, value = pending[position]
            known.add(tag, period, value, row_filed)
            position += 1
        # A late filing for an old period must not displace newer figures.
        if end < newest_end:
            continue
        newest_end = end

        share_count = None
        if accn in shares and shares[accn][0] > 0:
            count, basis = shares[accn]
            factors = [ratio for day, ratio in splits if day > basis]
            share_count = count * math.prod(factors)

        metrics = _metrics(known, ticker, end)
        if _spans_spinoff(splits, end, filed):
            metrics.update(dict.fromkeys(TRAILING_COLUMNS))
        rows[filed] = {
            "ticker": ticker,
            "filed": filed,
            "period_end": end,
            "shares_adj": share_count,
            **metrics,
        }

    return pl.DataFrame(list(rows.values()), schema=SCHEMA)


def fetch_splits(tickers: list[str]) -> pl.DataFrame:
    """Split factors as Yahoo applies them to `close` (spin-offs included)."""
    rows = []
    for ticker in tickers:
        print(f"Splits for {ticker}...")
        for timestamp, ratio in yf.Ticker(ticker).splits.items():
            rows.append(
                {"ticker": ticker, "date": timestamp.date(), "ratio": float(ratio)}
            )
    schema = {"ticker": pl.String, "date": pl.Date, "ratio": pl.Float64}
    return pl.DataFrame(rows, schema=schema).sort(["ticker", "date"])


def main() -> None:
    tickers = [t for t in STARTER_TICKERS if t != "SPY"]
    all_facts = fetch_company_facts(tickers)

    splits = fetch_splits(tickers)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits.write_parquet(SPLITS_PATH)

    tables = []
    for ticker in tickers:
        own = splits.filter(pl.col("ticker") == ticker)
        factors = list(zip(own["date"], own["ratio"], strict=True))
        tables.append(build_filing_table(all_facts[ticker], ticker, factors))
    table = pl.concat(tables).sort(["ticker", "filed"])
    table.write_parquet(FUNDAMENTALS_PATH)

    print(f"\nSaved {len(table):,} filing rows to {FUNDAMENTALS_PATH}")


if __name__ == "__main__":
    main()
