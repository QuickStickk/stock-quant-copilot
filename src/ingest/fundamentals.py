"""SEC EDGAR Company Facts: cached fetch and XBRL tag coverage audit.

Run with: uv run --env-file .env python src/ingest/fundamentals.py
"""

import gzip
import json
import os
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from src.ingest.prices import STARTER_TICKERS

CACHE_DIR = Path("data/raw/sec")
AUDIT_PATH = Path("reports/step0_tag_coverage.md")
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
REQUEST_PAUSE_SECONDS = 0.2  # at most 5 requests per second
AUDIT_START = date(2016, 1, 1)
PERIODIC_FORMS = {"10-K", "10-Q"}
BANKS = {"JPM", "BAC", "GS"}
# Earlier SEC registrants of the same business, whose history must be merged in.
PREDECESSOR_CIKS = {
    "AVGO": [1649338],  # Broadcom Ltd, to early 2018
    "XOM": [34088],  # Exxon Mobil Corporation, before the 2026 holding company
}

REVENUE_TAGS = [
    "Revenues",
    "SalesRevenueNet",  # net: outranks MA's gross contract-revenue figure
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueGoodsNet",
    "RegulatedAndUnregulatedOperatingRevenue",
]
BANK_REVENUE_TAGS = ["Revenues", "RevenuesNetOfInterestExpense"]
BANK_REVENUE_PARTS = (
    "InterestAndDividendIncomeOperating",
    "InterestExpense",
    "NoninterestIncome",
)
SIMPLE_ITEMS = {
    "net_income": [
        "NetIncomeLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "ProfitLoss",
    ],
    "pretax_income": [
        (
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
            "ExtraordinaryItemsNoncontrollingInterest"
        ),
        (
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
            "MinorityInterestAndIncomeLossFromEquityMethodInvestments"
        ),
    ],
    "assets": ["Assets"],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "short_term_debt": ["ShortTermBorrowings", "CommercialPaper"],
}
SHARE_TAGS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
]
ITEMS = [
    "revenue",
    "net_income",
    "pretax_income",
    "assets",
    "equity",
    "long_term_debt",
    "short_term_debt",
    "shares",
]


def _user_agent() -> str:
    agent = os.environ.get("SEC_EDGAR_USER_AGENT", "").strip()
    if not agent or "your.email@example.com" in agent:
        raise SystemExit(
            "Set SEC_EDGAR_USER_AGENT in .env and run with `uv run --env-file .env`."
        )
    return agent


def _get_json(url: str, cache_path: Path) -> dict:
    if not cache_path.exists():
        request = urllib.request.Request(
            url,
            headers={"User-Agent": _user_agent(), "Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(body)
        time.sleep(REQUEST_PAUSE_SECONDS)
    return json.loads(cache_path.read_bytes())


def fetch_company_facts(tickers: list[str]) -> dict[str, dict]:
    listing = _get_json(TICKERS_URL, CACHE_DIR / "company_tickers.json")
    ciks = {row["ticker"]: int(row["cik_str"]) for row in listing.values()}

    facts = {}
    for ticker in tickers:
        parts = []
        for cik in [ciks[ticker], *PREDECESSOR_CIKS.get(ticker, [])]:
            print(f"Fetching {ticker} (CIK {cik:010d})...")
            parts.append(
                _get_json(
                    FACTS_URL.format(cik=cik), CACHE_DIR / f"CIK{cik:010d}.json"
                )
            )
        facts[ticker] = merge_facts(parts)
    return facts


def merge_facts(parts: list[dict]) -> dict:
    """Concatenate the rows of several registrants' Company Facts."""
    merged: dict = {"facts": {}}
    for part in parts:
        for taxonomy, tags in part["facts"].items():
            for tag, body in tags.items():
                target = merged["facts"].setdefault(taxonomy, {})
                units = target.setdefault(tag, {"units": {}})["units"]
                for unit, rows in body["units"].items():
                    units.setdefault(unit, []).extend(rows)
    return merged


def _rows(facts: dict, tag: str, taxonomy: str = "us-gaap") -> list[dict]:
    units = facts["facts"].get(taxonomy, {}).get(tag, {}).get("units", {})
    return units.get("USD") or units.get("shares") or []


def reference_filings(facts: dict) -> dict[str, date]:
    """Map each 10-K/10-Q accession to the period end of its balance sheet."""
    periods: dict[str, date] = {}
    for row in _rows(facts, "Assets"):
        if row["form"] not in PERIODIC_FORMS:
            continue
        if date.fromisoformat(row["filed"]) < AUDIT_START:
            continue
        end = date.fromisoformat(row["end"])
        accn = row["accn"]
        periods[accn] = max(end, periods.get(accn, end))
    return periods


def _current_facts(
    facts: dict, tag: str, filings: dict[str, date]
) -> dict[str, tuple[int, float]]:
    """(duration, value) each filing reports for its own period.

    The longest duration wins: that is the year-to-date or full-year figure.
    """
    best: dict[str, tuple[int, float]] = {}
    for row in _rows(facts, tag):
        accn = row["accn"]
        if accn not in filings or date.fromisoformat(row["end"]) != filings[accn]:
            continue
        days = 0
        if "start" in row:
            days = (filings[accn] - date.fromisoformat(row["start"])).days
            if not 80 <= days <= 380:
                continue
        if accn not in best or days > best[accn][0]:
            best[accn] = (days, row["val"])
    return best


def _current_values(
    facts: dict, tag: str, filings: dict[str, date]
) -> dict[str, float]:
    return {a: value for a, (_, value) in _current_facts(facts, tag, filings).items()}


def _first_of(
    facts: dict, tags: list[str], filings: dict[str, date]
) -> dict[str, str]:
    """Map accession to the first tag, in fallback order, that the filing has."""
    used: dict[str, str] = {}
    for tag in tags:
        for accn in _current_values(facts, tag, filings):
            used.setdefault(accn, tag)
    return used


def resolve_item(
    facts: dict, ticker: str, item: str, filings: dict[str, date]
) -> dict[str, str]:
    if item == "revenue" and ticker in BANKS:
        used = _first_of(facts, BANK_REVENUE_TAGS, filings)
        parts = [set(_current_values(facts, t, filings)) for t in BANK_REVENUE_PARTS]
        for accn in set.intersection(*parts):
            used.setdefault(accn, "NetInterest+Noninterest")
        return used
    if item == "revenue":
        return _first_of(facts, REVENUE_TAGS, filings)
    if item == "long_term_debt":
        used = _first_of(facts, ["LongTermDebt"], filings)
        for base in ["LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"]:
            noncurrent = f"{base}Noncurrent" if base == "LongTermDebt" else base
            current = _current_values(facts, f"{base}Current", filings)
            for accn in _current_values(facts, noncurrent, filings):
                suffix = "+Current" if accn in current else " (noncurrent only)"
                used.setdefault(accn, noncurrent + suffix)
        total = "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"
        for accn in _current_values(facts, total, filings):
            used.setdefault(accn, total)
        return used
    if item == "shares":
        used = {}
        for taxonomy, tag in SHARE_TAGS:
            for row in _rows(facts, tag, taxonomy):
                if row["accn"] in filings:
                    used.setdefault(row["accn"], tag)
        return used
    used = _first_of(facts, SIMPLE_ITEMS[item], filings)
    if item == "pretax_income":
        income = set(resolve_item(facts, ticker, "net_income", filings))
        for accn in income & set(
            _current_values(facts, "IncomeTaxExpenseBenefit", filings)
        ):
            used.setdefault(accn, "NetIncome+IncomeTax")
    return used


def revenue_conflicts(
    facts: dict, ticker: str, filings: dict[str, date]
) -> list[tuple[str, str, int, float]]:
    """Filings where a lower-priority revenue tag differs from the chosen one."""
    tags = BANK_REVENUE_TAGS if ticker in BANKS else REVENUE_TAGS
    values = {tag: _current_facts(facts, tag, filings) for tag in tags}
    gaps: dict[tuple[str, str], list[float]] = defaultdict(list)
    for accn in filings:
        present = [tag for tag in tags if accn in values[tag]]
        for other in present[1:]:
            chosen_days, chosen_val = values[present[0]][accn]
            other_days, other_val = values[other][accn]
            if abs(chosen_days - other_days) > 7:
                continue
            if chosen_val and abs(other_val / chosen_val - 1.0) > 0.01:
                gaps[(present[0], other)].append(other_val / chosen_val - 1.0)
    return [
        (chosen, other, len(diffs), max(diffs, key=abs))
        for (chosen, other), diffs in gaps.items()
    ]


def run_audit(all_facts: dict[str, dict]) -> str:
    lines = [
        "# Step 0: SEC XBRL tag coverage",
        "",
        (
            f"10-K and 10-Q filings filed since {AUDIT_START}. Coverage counts "
            "the filings that report the item for their own period."
        ),
        "",
    ]
    summary = ["| Ticker | Filings | Period range | " + " | ".join(ITEMS) + " |"]
    summary.append("|---" * (len(ITEMS) + 3) + "|")
    detail = ["| Ticker | Item | Covered | Tag (filings) | Missing period ends |"]
    detail.append("|---|---|---|---|---|")
    conflicts = ["| Ticker | Chosen tag | Other tag | Filings | Largest gap |"]
    conflicts.append("|---|---|---|---|---|")

    for ticker, facts in all_facts.items():
        filings = reference_filings(facts)
        total = len(filings)
        cells = []
        for item in ITEMS:
            used = resolve_item(facts, ticker, item, filings)
            cells.append(f"{len(used) / total:.0%}" if total else "n/a")
            missing = sorted(filings[a] for a in filings if a not in used)
            shown = ", ".join(str(d) for d in missing[:4])
            if len(missing) > 4:
                shown += f", +{len(missing) - 4} more (last {missing[-1]})"
            tags = ", ".join(f"{t} ({n})" for t, n in Counter(used.values()).items())
            detail.append(
                f"| {ticker} | {item} | {len(used)}/{total} | {tags or '-'} "
                f"| {shown or '-'} |"
            )
        ends = sorted(filings.values())
        span = f"{ends[0]} to {ends[-1]}" if ends else "-"
        summary.append(f"| {ticker} | {total} | {span} | " + " | ".join(cells) + " |")
        for chosen, other, count, gap in revenue_conflicts(facts, ticker, filings):
            conflicts.append(
                f"| {ticker} | {chosen} | {other} | {count} | {gap:+.0%} |"
            )

    lines += ["## Summary", "", *summary, "", "## Revenue tag disagreements", ""]
    lines += [*conflicts, "", "## Detail", "", *detail, ""]
    return "\n".join(lines)


def main() -> None:
    tickers = [t for t in STARTER_TICKERS if t != "SPY"]
    report = run_audit(fetch_company_facts(tickers))
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report.split("## Detail")[0])
    print(f"Full audit written to {AUDIT_PATH}")


if __name__ == "__main__":
    main()
